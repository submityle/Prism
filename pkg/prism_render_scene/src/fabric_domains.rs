//! Deterministic CPU producers for the non-surface Render Fabric domains.
//!
//! These builders lower existing domain-owned data into Fabric values and
//! semantic resource declarations. They deliberately do not allocate, import,
//! or bind GPU resources, and they never manufacture `SceneHandle` identities.

pub mod consumers;
#[cfg(feature = "legacy-bevy")]
pub mod gpu;
#[cfg(feature = "legacy-bevy")]
pub mod owners;
pub mod resources;

use prism_render_architecture::{
    hair::HairGroup,
    motion::MotionSource,
    render_fabric::{
        DecalMaterial, DecalReceiver, DomainObjectHandle, DomainPayload, FrameRenderItem,
        PayloadRole, PayloadValue, RenderDomain, RenderFabricFrame, RenderFabricFrameError,
        RenderObjectId, ValuePayload,
    },
    volumetric::{
        budget::{VolumetricJobKind, VolumetricPlan},
        CloudLayerHandle,
    },
};
use prism_render_shading::gi::decal::DecalProjector;
use std::collections::BTreeSet;
use thiserror::Error;

use resources::resource_items;

/// Role namespace for lossless Hair groom descriptor vectors.
pub const HAIR_GROOM_COUNTS_ROLE: PayloadRole = PayloadRole(0x200);
pub const HAIR_GROOM_LAYOUT_ROLE: PayloadRole = PayloadRole(0x201);
pub const HAIR_GROOM_IDENTITY_ROLE: PayloadRole = PayloadRole(0x202);
/// First role in the four-column Decal projector transform descriptor.
pub const DECAL_TRANSFORM_X_ROLE: PayloadRole = PayloadRole(0x300);
/// Role for Decal projection direction and fade parameters.
pub const DECAL_PROJECTION_ROLE: PayloadRole = PayloadRole(0x304);
pub const DECAL_MATERIAL_ALBEDO_ROLE: PayloadRole = PayloadRole(0x306);
pub const DECAL_MATERIAL_NORMAL_ROLE: PayloadRole = PayloadRole(0x307);
pub const DECAL_MATERIAL_SCALAR_ROLE: PayloadRole = PayloadRole(0x308);
pub const DECAL_RECEIVER_POSITION_ROLE: PayloadRole = PayloadRole(0x309);
pub const DECAL_RECEIVER_NORMAL_ROLE: PayloadRole = PayloadRole(0x30a);
pub const DECAL_RECEIVER_ALBEDO_ROLE: PayloadRole = PayloadRole(0x30b);
pub const DECAL_RECEIVER_SCALAR_ROLE: PayloadRole = PayloadRole(0x30c);
/// Base role; the job-kind ordinal is added to produce four distinct roles.
pub const VOLUME_JOB_ROLE_BASE: u16 = 0x400;

/// Stable non-surface identity and history stream supplied by the owning domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DomainFrameIdentity {
    pub object: DomainObjectHandle,
    pub history_key: u32,
    /// Classification supplied by the owning producer; the builder does not
    /// guess whether a domain object is static, rigid, skinned or simulated.
    pub motion_source: MotionSource,
}

/// One actual Hair groom selected for this frame.
#[derive(Clone, Copy, Debug)]
pub struct HairDomainInput<'a> {
    pub identity: DomainFrameIdentity,
    pub groom: &'a HairGroup,
}

/// One actual cloud-layer row in a real volumetric budget plan.
#[derive(Clone, Copy, Debug)]
pub struct VolumeDomainInput<'a> {
    pub identity: DomainFrameIdentity,
    pub layer: CloudLayerHandle,
    pub plan: &'a VolumetricPlan,
}

/// One actual CPU-reference decal projector selected for this frame.
#[derive(Clone, Copy, Debug)]
pub struct DecalDomainInput<'a> {
    pub identity: DomainFrameIdentity,
    pub projector: &'a DecalProjector,
    pub material: &'a DecalMaterial,
    pub receiver: &'a DecalReceiver,
}

/// Immutable non-surface Fabric output extracted for one source frame.
///
/// It contains only Hair, Volume, and Decal entries. The payloads retain their
/// domain-owned identities and semantic resource declarations, so this batch
/// can merge with the shared Surface frame without fabricating GPU Scene rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FabricDomainFrame {
    frame: u64,
    items: Vec<FrameRenderItem>,
}

impl FabricDomainFrame {
    /// Creates a frame-local domain batch from the actual selected inputs.
    pub fn from_inputs(
        frame: u64,
        hair: &[HairDomainInput<'_>],
        volume: &[VolumeDomainInput<'_>],
        decals: &[DecalDomainInput<'_>],
    ) -> Result<Self, FabricDomainFrameError> {
        let mut items = build_hair_domain_items(hair)?;
        items.extend(build_volume_domain_items(volume)?);
        items.extend(build_decal_domain_items(decals)?);
        normalize_frame_items(&mut items)?;
        Ok(Self { frame, items })
    }

    /// Produces an empty frame with an explicit source frame number.
    #[must_use]
    pub const fn empty(frame: u64) -> Self {
        Self {
            frame,
            items: Vec::new(),
        }
    }

    /// Source frame sequence shared with the Surface extraction.
    #[must_use]
    pub const fn frame(&self) -> u64 {
        self.frame
    }

    /// Deterministically ordered Hair, Volume, and Decal Fabric items.
    pub fn items(&self) -> &[FrameRenderItem] {
        &self.items
    }

    /// Transfers the validated items to the render-world contribution seam
    /// without retaining a second frame-local allocation.
    #[must_use]
    pub fn into_items(self) -> Vec<FrameRenderItem> {
        self.items
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Builds deterministic Hair descriptors plus the three declared Fabric
/// resources consumed by Hair visibility. All integer descriptor lanes are
/// split into exact 16-bit halves before conversion to `f32`.
pub fn build_hair_domain_items(
    inputs: &[HairDomainInput<'_>],
) -> Result<Vec<FrameRenderItem>, FabricDomainBuildError> {
    validate_input_identities(
        RenderDomain::Hair,
        inputs.iter().map(|input| input.identity),
    )?;
    let mut items = Vec::with_capacity(inputs.len().saturating_mul(6));
    for input in inputs {
        let groom = input.groom;
        let guides = split_u32(groom.guide_strand_count);
        let render_strands = split_u32(groom.max_render_strands);
        items.push(value_item(
            RenderDomain::Hair,
            input.identity,
            input.identity.motion_source,
            HAIR_GROOM_COUNTS_ROLE,
            [guides[0], guides[1], render_strands[0], render_strands[1]],
        )?);
        items.extend(resource_items(RenderDomain::Hair, input.identity)?);
        let segments = split_u32(groom.segments_per_strand);
        let deformation = split_u32(groom.deformation.0);
        items.push(value_item(
            RenderDomain::Hair,
            input.identity,
            input.identity.motion_source,
            HAIR_GROOM_LAYOUT_ROLE,
            [segments[0], segments[1], deformation[0], deformation[1]],
        )?);
        let groom_handle = split_u32(groom.handle.0);
        items.push(value_item(
            RenderDomain::Hair,
            input.identity,
            input.identity.motion_source,
            HAIR_GROOM_IDENTITY_ROLE,
            [
                groom_handle[0],
                groom_handle[1],
                groom.native_form.coarseness() as f32,
                0.0,
            ],
        )?);
    }
    normalize_and_validate(items)
}

/// Builds Volume job descriptors and the declared Fabric resources required by
/// every admitted layer. The payload stores exact `cost` and `priority` lanes
/// as 16-bit halves; deferred jobs produce neither descriptor nor resource
/// declaration for the current frame.
pub fn build_volume_domain_items(
    inputs: &[VolumeDomainInput<'_>],
) -> Result<Vec<FrameRenderItem>, FabricDomainBuildError> {
    validate_input_identities(
        RenderDomain::Volume,
        inputs.iter().map(|input| input.identity),
    )?;
    let scheduled_count = inputs.iter().fold(0usize, |count, input| {
        count.saturating_add(
            input
                .plan
                .scheduled
                .iter()
                .filter(|job| job.handle == input.layer)
                .count(),
        )
    });
    let mut items =
        Vec::with_capacity(scheduled_count.saturating_add(inputs.len().saturating_mul(3)));
    for input in inputs {
        let first_item = items.len();
        for job in input
            .plan
            .scheduled
            .iter()
            .filter(|job| job.handle == input.layer)
        {
            let kind = volume_job_kind_index(job.kind);
            let cost = split_u32(job.cost);
            let priority = split_u32(job.priority);
            items.push(value_item(
                RenderDomain::Volume,
                input.identity,
                input.identity.motion_source,
                PayloadRole(VOLUME_JOB_ROLE_BASE + kind as u16),
                [cost[0], cost[1], priority[0], priority[1]],
            )?);
        }
        if items.len() != first_item {
            items.extend(resource_items(RenderDomain::Volume, input.identity)?);
        }
    }
    normalize_and_validate(items)
}

/// Builds Decal projector, material, receiver descriptors and the six Fabric
/// resources consumed by the clustered projection/resolve path.
pub fn build_decal_domain_items(
    inputs: &[DecalDomainInput<'_>],
) -> Result<Vec<FrameRenderItem>, FabricDomainBuildError> {
    validate_input_identities(
        RenderDomain::Decal,
        inputs.iter().map(|input| input.identity),
    )?;
    let mut items = Vec::with_capacity(inputs.len().saturating_mul(19));
    for input in inputs {
        let projector = input.projector;
        let columns = [
            projector.world_to_decal.x_axis,
            projector.world_to_decal.y_axis,
            projector.world_to_decal.z_axis,
            projector.world_to_decal.w_axis,
        ];
        for (index, column) in columns.into_iter().enumerate() {
            items.push(value_item(
                RenderDomain::Decal,
                input.identity,
                input.identity.motion_source,
                PayloadRole(DECAL_TRANSFORM_X_ROLE.0 + index as u16),
                [column.x, column.y, column.z, column.w],
            )?);
        }
        items.push(value_item(
            RenderDomain::Decal,
            input.identity,
            input.identity.motion_source,
            DECAL_PROJECTION_ROLE,
            [
                projector.projection_dir.x,
                projector.projection_dir.y,
                projector.projection_dir.z,
                projector.angle_fade_start,
            ],
        )?);
        items.extend(resource_items(RenderDomain::Decal, input.identity)?);
        // Keep the final fade parameter lossless as a second scalar item rather
        // than silently dropping it or packing two values into a lossy format.
        items.push(value_item(
            RenderDomain::Decal,
            input.identity,
            input.identity.motion_source,
            PayloadRole(DECAL_PROJECTION_ROLE.0 + 1),
            [projector.angle_fade_end, projector.edge_fade, 0.0, 0.0],
        )?);
        let material = input.material;
        let receiver = input.receiver;
        for (role, value) in [
            (DECAL_MATERIAL_ALBEDO_ROLE, material.albedo),
            (DECAL_MATERIAL_NORMAL_ROLE, material.normal),
            (DECAL_MATERIAL_SCALAR_ROLE, material.scalar_blend),
            (DECAL_RECEIVER_POSITION_ROLE, receiver.world_position),
            (DECAL_RECEIVER_NORMAL_ROLE, receiver.world_normal),
            (DECAL_RECEIVER_ALBEDO_ROLE, receiver.albedo),
            (DECAL_RECEIVER_SCALAR_ROLE, receiver.scalar),
        ] {
            items.push(value_item(
                RenderDomain::Decal,
                input.identity,
                input.identity.motion_source,
                role,
                value,
            )?);
        }
    }
    normalize_and_validate(items)
}

fn value_item(
    domain: RenderDomain,
    identity: DomainFrameIdentity,
    motion_source: MotionSource,
    role: PayloadRole,
    value: [f32; 4],
) -> Result<FrameRenderItem, FabricDomainBuildError> {
    let object_id = match domain {
        RenderDomain::Particle => RenderObjectId::Particle(identity.object),
        RenderDomain::Volume => RenderObjectId::Volume(identity.object),
        RenderDomain::Hair => RenderObjectId::Hair(identity.object),
        RenderDomain::Decal => RenderObjectId::Decal(identity.object),
        RenderDomain::Surface => {
            return Err(FabricDomainBuildError::UnsupportedDomain { domain });
        }
    };
    Ok(FrameRenderItem {
        object_id,
        domain,
        history_key: identity.history_key,
        motion_source,
        payload: DomainPayload::Value(ValuePayload {
            value: PayloadValue::Vector(value),
            role,
        }),
    })
}

fn normalize_and_validate(
    items: Vec<FrameRenderItem>,
) -> Result<Vec<FrameRenderItem>, FabricDomainBuildError> {
    // Validate and canonicalize in place, then return the original allocation.
    Ok(RenderFabricFrame::from_items(0, items)?.into_items())
}

fn normalize_frame_items(items: &mut [FrameRenderItem]) -> Result<(), FabricDomainBuildError> {
    items.sort_unstable_by_key(|item| {
        (
            item.object_id,
            item.domain as u32,
            item.history_key,
            item.payload_role(),
        )
    });
    for pair in items.windows(2) {
        let first = pair[0];
        let second = pair[1];
        if first.object_id == second.object_id
            && first.domain == second.domain
            && first.history_key == second.history_key
            && first.payload_role() == second.payload_role()
        {
            return Err(FabricDomainBuildError::DuplicateItem {
                object: first.object_id,
                history_key: first.history_key,
                role: first.payload_role(),
            });
        }
    }
    Ok(())
}

fn validate_input_identities(
    domain: RenderDomain,
    identities: impl IntoIterator<Item = DomainFrameIdentity>,
) -> Result<(), FabricDomainBuildError> {
    let mut seen = BTreeSet::new();
    for identity in identities {
        if identity.object.index() == u32::MAX {
            return Err(FabricDomainBuildError::InvalidIdentity {
                object: render_object_id(domain, identity.object)?,
            });
        }
        if !seen.insert((identity.object, identity.history_key)) {
            return Err(FabricDomainBuildError::DuplicateIdentity {
                object: render_object_id(domain, identity.object)?,
                history_key: identity.history_key,
            });
        }
    }
    Ok(())
}

fn render_object_id(
    domain: RenderDomain,
    object: DomainObjectHandle,
) -> Result<RenderObjectId, FabricDomainBuildError> {
    match domain {
        RenderDomain::Particle => Ok(RenderObjectId::Particle(object)),
        RenderDomain::Volume => Ok(RenderObjectId::Volume(object)),
        RenderDomain::Hair => Ok(RenderObjectId::Hair(object)),
        RenderDomain::Decal => Ok(RenderObjectId::Decal(object)),
        RenderDomain::Surface => Err(FabricDomainBuildError::UnsupportedDomain { domain }),
    }
}

fn split_u32(value: u32) -> [f32; 2] {
    [(value & 0xffff) as f32, (value >> 16) as f32]
}

fn volume_job_kind_index(kind: VolumetricJobKind) -> u8 {
    match kind {
        VolumetricJobKind::Raymarch => 0,
        VolumetricJobKind::Modeling => 1,
        VolumetricJobKind::Upsample => 2,
        VolumetricJobKind::Multiscatter => 3,
    }
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum FabricDomainBuildError {
    #[error(transparent)]
    Resource(#[from] resources::DomainResourceError),
    #[error("Render Fabric domain {domain:?} is not supported by this domain builder")]
    UnsupportedDomain { domain: RenderDomain },
    #[error("domain object identity {object:?} uses the reserved invalid index")]
    InvalidIdentity { object: RenderObjectId },
    #[error("domain object {object:?} has non-finite payload values for role {role:?}")]
    NonFinitePayload {
        object: RenderObjectId,
        role: PayloadRole,
    },
    #[error("domain object {object:?} repeats history stream {history_key} role {role:?}")]
    DuplicateItem {
        object: RenderObjectId,
        history_key: u32,
        role: PayloadRole,
    },
    #[error("domain object {object:?} repeats history stream {history_key}")]
    DuplicateIdentity {
        object: RenderObjectId,
        history_key: u32,
    },
    #[error(transparent)]
    InvalidFrame(RenderFabricFrameError),
}

impl From<RenderFabricFrameError> for FabricDomainBuildError {
    fn from(error: RenderFabricFrameError) -> Self {
        match error {
            RenderFabricFrameError::NonFiniteValue { object, role } => {
                Self::NonFinitePayload { object, role }
            }
            RenderFabricFrameError::DuplicateItem {
                object,
                history_key,
                role,
                ..
            } => Self::DuplicateItem {
                object,
                history_key,
                role,
            },
            error => Self::InvalidFrame(error),
        }
    }
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum FabricDomainFrameError {
    #[error(transparent)]
    Build(#[from] FabricDomainBuildError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_math::Mat4;
    use prism_render_architecture::{
        deformation::DeformationHandle, hair::HairLodTier, volumetric::budget::VolumetricJobRequest,
    };

    fn identity(index: u32, generation: u32, history_key: u32) -> DomainFrameIdentity {
        DomainFrameIdentity {
            object: DomainObjectHandle::new(index, generation),
            history_key,
            motion_source: MotionSource::Rigid,
        }
    }

    #[test]
    fn normalization_accepts_canonical_resources_and_matches_shared_frame_order() {
        for domain in [
            RenderDomain::Hair,
            RenderDomain::Volume,
            RenderDomain::Decal,
        ] {
            let id = identity(7, 2, 9);
            let declarations = resource_items(domain, id).unwrap();
            let mut items = declarations.clone();
            items.push(value_item(domain, id, id.motion_source, PayloadRole(0), [1.0; 4]).unwrap());
            items.reverse();
            let mut shared = RenderFabricFrame::default();
            shared.replace(0, items.iter().copied()).unwrap();
            let allocation = items.as_ptr();
            let capacity = items.capacity();

            let normalized = normalize_and_validate(items).unwrap();
            assert_eq!(normalized.as_ptr(), allocation);
            assert_eq!(normalized.capacity(), capacity);
            assert_eq!(normalized.as_slice(), shared.items());
            assert!(declarations.iter().all(|item| normalized.contains(item)));
            assert_eq!(normalized.len(), declarations.len() + 1);
            assert_eq!(
                normalize_and_validate(normalized.clone()).unwrap(),
                normalized
            );
        }
        assert!(normalize_and_validate(Vec::new()).unwrap().is_empty());
    }

    #[test]
    fn normalization_uses_shared_validation_for_all_inline_value_shapes() {
        let id = identity(7, 2, 9);
        let base = value_item(
            RenderDomain::Hair,
            id,
            id.motion_source,
            PayloadRole(0),
            [0.0; 4],
        )
        .unwrap();
        let mut values = vec![
            PayloadValue::Scalar(1.0),
            PayloadValue::Vector([1.0; 4]),
            PayloadValue::Bounds {
                min: [-1.0; 3],
                max: [1.0; 3],
            },
        ];
        let items: Vec<_> = values
            .iter()
            .copied()
            .enumerate()
            .map(|(index, value)| FrameRenderItem {
                payload: DomainPayload::Value(ValuePayload {
                    value,
                    role: PayloadRole(index as u16),
                }),
                ..base
            })
            .collect();
        assert_eq!(normalize_and_validate(items.clone()).unwrap(), items);

        values.clear();
        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            values.push(PayloadValue::Scalar(non_finite));
            for lane in 0..4 {
                let mut vector = [0.0; 4];
                vector[lane] = non_finite;
                values.push(PayloadValue::Vector(vector));
            }
            for lane in 0..3 {
                let mut bound = [0.0; 3];
                bound[lane] = non_finite;
                values.push(PayloadValue::Bounds {
                    min: bound,
                    max: [1.0; 3],
                });
                values.push(PayloadValue::Bounds {
                    min: [-1.0; 3],
                    max: bound,
                });
            }
        }
        for value in values {
            // Resource declarations before the invalid value must not mask its
            // original object/role with a spurious NonFinitePayload error.
            let mut items = resource_items(RenderDomain::Hair, id).unwrap();
            items.push(FrameRenderItem {
                payload: DomainPayload::Value(ValuePayload {
                    value,
                    role: base.payload_role(),
                }),
                ..base
            });
            assert_eq!(
                normalize_and_validate(items),
                Err(FabricDomainBuildError::NonFinitePayload {
                    object: base.object_id,
                    role: base.payload_role(),
                })
            );
        }
    }

    #[test]
    fn normalization_preserves_duplicate_item_error_for_resources_and_values() {
        let id = identity(7, 2, 9);
        let resource = resource_items(RenderDomain::Hair, id).unwrap()[0];
        let value = value_item(
            RenderDomain::Hair,
            id,
            id.motion_source,
            resource.payload_role(),
            [1.0; 4],
        )
        .unwrap();
        for items in [
            vec![resource, resource],
            vec![value, value],
            vec![resource, value],
        ] {
            assert_eq!(
                normalize_and_validate(items),
                Err(FabricDomainBuildError::DuplicateItem {
                    object: resource.object_id,
                    history_key: id.history_key,
                    role: resource.payload_role(),
                })
            );
        }
    }

    #[test]
    fn normalization_retains_other_shared_errors_without_reporting_non_finite() {
        let id = identity(7, 2, 9);
        let resource = resource_items(RenderDomain::Hair, id).unwrap()[0];
        let DomainPayload::Resource(payload) = resource.payload else {
            panic!("canonical resource item must contain a resource payload");
        };
        let zero_size = FrameRenderItem {
            payload: DomainPayload::Resource(
                prism_render_architecture::render_fabric::ResourcePayload { size: 0, ..payload },
            ),
            ..resource
        };
        let invalid_alignment = FrameRenderItem {
            payload: DomainPayload::Resource(
                prism_render_architecture::render_fabric::ResourcePayload {
                    alignment: 3,
                    ..payload
                },
            ),
            ..resource
        };
        let mismatched = FrameRenderItem {
            domain: RenderDomain::Decal,
            ..resource
        };
        let inverted = FrameRenderItem {
            payload: DomainPayload::Value(ValuePayload {
                value: PayloadValue::Bounds {
                    min: [1.0; 3],
                    max: [0.0; 3],
                },
                role: payload.role,
            }),
            ..resource
        };
        for (item, error) in [
            (
                zero_size,
                RenderFabricFrameError::ZeroResourceSize {
                    object: resource.object_id,
                    role: payload.role,
                },
            ),
            (
                invalid_alignment,
                RenderFabricFrameError::InvalidResourceAlignment {
                    object: resource.object_id,
                    role: payload.role,
                    alignment: 3,
                },
            ),
            (
                mismatched,
                RenderFabricFrameError::DomainIdentityMismatch {
                    object: resource.object_id,
                    declared: RenderDomain::Decal,
                },
            ),
            (
                inverted,
                RenderFabricFrameError::InvertedBounds {
                    object: resource.object_id,
                    role: payload.role,
                },
            ),
        ] {
            assert_eq!(
                normalize_and_validate(vec![item]),
                Err(FabricDomainBuildError::InvalidFrame(error))
            );
        }
    }

    #[test]
    fn hair_items_are_real_ordered_groom_descriptors_without_scene_identity() {
        let a = HairGroup {
            handle: prism_render_architecture::hair::HairGroupHandle(9),
            guide_strand_count: 128,
            max_render_strands: 4096,
            segments_per_strand: 16,
            deformation: DeformationHandle(3),
            native_form: HairLodTier::Strands,
        };
        let b = HairGroup {
            handle: prism_render_architecture::hair::HairGroupHandle(2),
            ..a
        };
        let inputs = [
            HairDomainInput {
                identity: identity(8, 2, 4),
                groom: &a,
            },
            HairDomainInput {
                identity: identity(1, 7, 5),
                groom: &b,
            },
        ];
        let items = build_hair_domain_items(&inputs).unwrap();
        assert_eq!(items.len(), 12);
        assert!(items
            .windows(2)
            .all(|pair| pair[0].object_id <= pair[1].object_id));
        assert!(items
            .iter()
            .all(|item| item.object_id.scene_handle().is_none()));
        assert!(items.iter().all(|item| item.domain == RenderDomain::Hair));
        assert_eq!(
            items
                .iter()
                .filter(|item| matches!(item.payload, DomainPayload::Resource(_)))
                .count(),
            6
        );
        let reversed = build_hair_domain_items(&[inputs[1], inputs[0]]).unwrap();
        assert_eq!(items, reversed);
    }

    #[test]
    fn volume_items_follow_only_scheduled_real_plan_jobs_and_keep_u32_exact() {
        let layer = CloudLayerHandle(4);
        let plan = VolumetricPlan {
            scheduled: vec![
                VolumetricJobRequest {
                    handle: layer,
                    kind: VolumetricJobKind::Raymarch,
                    cost: u32::MAX,
                    priority: u32::MAX,
                },
                VolumetricJobRequest {
                    handle: layer,
                    kind: VolumetricJobKind::Modeling,
                    cost: 12,
                    priority: 7,
                },
                VolumetricJobRequest {
                    handle: CloudLayerHandle(5),
                    kind: VolumetricJobKind::Raymarch,
                    cost: 1,
                    priority: 1,
                },
            ],
            deferred: vec![],
            ..VolumetricPlan::default()
        };
        let input = VolumeDomainInput {
            identity: identity(4, 3, 9),
            layer,
            plan: &plan,
        };
        let items = build_volume_domain_items(&[input]).unwrap();
        assert_eq!(items.len(), 5);
        assert!(items
            .iter()
            .all(|item| item.object_id.scene_handle().is_none()));
        assert!(items
            .windows(2)
            .all(|pair| pair[0].payload_role() < pair[1].payload_role()));
        assert_eq!(
            items
                .iter()
                .filter(|item| matches!(item.payload, DomainPayload::Resource(_)))
                .count(),
            3
        );
    }

    #[test]
    fn decal_items_preserve_projector_matrix_and_fades() {
        let projector = DecalProjector::new(Mat4::IDENTITY, 0.8, 0.2, 0.1);
        let material = DecalMaterial::default();
        let receiver = DecalReceiver::default();
        let items = build_decal_domain_items(&[DecalDomainInput {
            identity: identity(11, 6, 2),
            projector: &projector,
            material: &material,
            receiver: &receiver,
        }])
        .unwrap();
        assert_eq!(items.len(), 19);
        assert!(items
            .iter()
            .all(|item| item.object_id.scene_handle().is_none()));
        let fade = items
            .iter()
            .find(|item| item.payload_role() == PayloadRole(DECAL_PROJECTION_ROLE.0 + 1))
            .unwrap();
        assert_eq!(
            fade.payload,
            DomainPayload::Value(ValuePayload {
                value: PayloadValue::Vector([0.2, 0.1, 0.0, 0.0]),
                role: fade.payload_role(),
            })
        );
    }

    #[test]
    fn duplicate_identity_history_role_and_non_finite_projector_are_rejected() {
        let groom = HairGroup {
            handle: prism_render_architecture::hair::HairGroupHandle(1),
            guide_strand_count: 1,
            max_render_strands: 1,
            segments_per_strand: 1,
            deformation: DeformationHandle(1),
            native_form: HairLodTier::Strands,
        };
        let same = identity(2, 1, 8);
        let duplicate = [
            HairDomainInput {
                identity: same,
                groom: &groom,
            },
            HairDomainInput {
                identity: same,
                groom: &groom,
            },
        ];
        assert!(matches!(
            build_hair_domain_items(&duplicate),
            Err(FabricDomainBuildError::DuplicateIdentity { .. })
        ));

        let mut invalid = DecalProjector::new(Mat4::IDENTITY, 0.8, 0.2, 0.1);
        invalid.world_to_decal.x_axis.x = f32::NAN;
        assert!(matches!(
            build_decal_domain_items(&[DecalDomainInput {
                identity: same,
                projector: &invalid,
                material: &DecalMaterial::default(),
                receiver: &DecalReceiver::default(),
            }]),
            Err(FabricDomainBuildError::NonFinitePayload { .. })
        ));
    }

    #[test]
    fn history_streams_remain_distinct_and_volume_kind_roles_are_unique() {
        let layer = CloudLayerHandle(3);
        let plan = VolumetricPlan {
            scheduled: [
                VolumetricJobKind::Raymarch,
                VolumetricJobKind::Modeling,
                VolumetricJobKind::Upsample,
                VolumetricJobKind::Multiscatter,
            ]
            .into_iter()
            .map(|kind| VolumetricJobRequest {
                handle: layer,
                kind,
                cost: 3,
                priority: 2,
            })
            .collect(),
            ..VolumetricPlan::default()
        };
        let items = build_volume_domain_items(&[
            VolumeDomainInput {
                identity: identity(1, 1, 10),
                layer,
                plan: &plan,
            },
            VolumeDomainInput {
                identity: identity(1, 1, 11),
                layer,
                plan: &plan,
            },
        ])
        .unwrap();
        assert_eq!(items.len(), 14);
        assert!(items.windows(2).all(|pair| {
            (
                pair[0].object_id,
                pair[0].history_key,
                pair[0].payload_role(),
            ) <= (
                pair[1].object_id,
                pair[1].history_key,
                pair[1].payload_role(),
            )
        }));
    }

    #[test]
    fn repeated_volume_job_role_for_same_identity_and_history_is_rejected() {
        let layer = CloudLayerHandle(3);
        let request = VolumetricJobRequest {
            handle: layer,
            kind: VolumetricJobKind::Raymarch,
            cost: 3,
            priority: 2,
        };
        let plan = VolumetricPlan {
            scheduled: vec![request, request],
            ..VolumetricPlan::default()
        };
        assert!(matches!(
            build_volume_domain_items(&[VolumeDomainInput {
                identity: identity(7, 2, 5),
                layer,
                plan: &plan,
            }]),
            Err(FabricDomainBuildError::DuplicateItem { .. })
        ));
    }

    #[test]
    fn extracted_domain_frame_merges_real_hair_volume_and_decal_inputs_in_source_frame_order() {
        let groom = HairGroup {
            handle: prism_render_architecture::hair::HairGroupHandle(7),
            guide_strand_count: 3,
            max_render_strands: 12,
            segments_per_strand: 4,
            deformation: DeformationHandle(5),
            native_form: HairLodTier::Strands,
        };
        let layer = CloudLayerHandle(9);
        let plan = VolumetricPlan {
            scheduled: vec![VolumetricJobRequest {
                handle: layer,
                kind: VolumetricJobKind::Raymarch,
                cost: 24,
                priority: 6,
            }],
            ..VolumetricPlan::default()
        };
        let projector = DecalProjector::new(Mat4::IDENTITY, 0.8, 0.2, 0.1);

        let frame = FabricDomainFrame::from_inputs(
            37,
            &[HairDomainInput {
                identity: identity(3, 1, 4),
                groom: &groom,
            }],
            &[VolumeDomainInput {
                identity: identity(2, 1, 5),
                layer,
                plan: &plan,
            }],
            &[DecalDomainInput {
                identity: identity(1, 1, 6),
                projector: &projector,
                material: &DecalMaterial::default(),
                receiver: &DecalReceiver::default(),
            }],
        )
        .unwrap();

        assert_eq!(frame.frame(), 37);
        assert_eq!(frame.items().len(), 29);
        assert!(frame.items().windows(2).all(|pair| {
            (
                pair[0].object_id,
                pair[0].domain as u32,
                pair[0].history_key,
                pair[0].payload_role(),
            ) <= (
                pair[1].object_id,
                pair[1].domain as u32,
                pair[1].history_key,
                pair[1].payload_role(),
            )
        }));
        assert!(frame
            .items()
            .iter()
            .all(|item| item.object_id.scene_handle().is_none()));
        assert!(frame
            .items()
            .iter()
            .any(|item| item.domain == RenderDomain::Hair));
        assert!(frame
            .items()
            .iter()
            .any(|item| item.domain == RenderDomain::Volume));
        assert!(frame
            .items()
            .iter()
            .any(|item| item.domain == RenderDomain::Decal));
    }

    #[test]
    fn non_surface_builder_rejects_surface_explicitly() {
        let result = value_item(
            RenderDomain::Surface,
            identity(1, 1, 1),
            MotionSource::Rigid,
            PayloadRole(1),
            [0.0; 4],
        );
        assert!(matches!(
            result,
            Err(FabricDomainBuildError::UnsupportedDomain {
                domain: RenderDomain::Surface
            })
        ));
    }
}
