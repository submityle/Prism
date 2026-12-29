//! Typed visibility and geometry inputs for Hair, Volume, and Decal.
//!
//! These consumers validate the complete extracted descriptor and semantic
//! resource declaration set for one domain object. They do not expose physical
//! GPU resources because this crate does not own their allocation or binding.

use prism_render_architecture::{
    motion::MotionSource,
    render_fabric::{
        DomainObjectHandle, DomainPayload, FrameRenderItem, PayloadRole, PayloadValue,
        RenderDomain, RenderObjectId, ResourceKey, ResourcePayload,
    },
};
use thiserror::Error;

use super::{
    resources::{contract, template, DomainResourceError},
    DomainFrameIdentity, DECAL_MATERIAL_ALBEDO_ROLE, DECAL_MATERIAL_NORMAL_ROLE,
    DECAL_MATERIAL_SCALAR_ROLE, DECAL_PROJECTION_ROLE, DECAL_RECEIVER_ALBEDO_ROLE,
    DECAL_RECEIVER_NORMAL_ROLE, DECAL_RECEIVER_POSITION_ROLE, DECAL_RECEIVER_SCALAR_ROLE,
    DECAL_TRANSFORM_X_ROLE, HAIR_GROOM_COUNTS_ROLE, HAIR_GROOM_IDENTITY_ROLE,
    HAIR_GROOM_LAYOUT_ROLE, VOLUME_JOB_ROLE_BASE,
};

/// Validated Hair visibility input. Resource entries are semantic declarations.
#[derive(Clone, Debug, PartialEq)]
pub struct HairVisibilityConsumer {
    object: RenderObjectId,
    descriptors: [FrameRenderItem; 3],
    resources: [FrameRenderItem; 3],
}

impl HairVisibilityConsumer {
    pub const fn object(&self) -> RenderObjectId {
        self.object
    }

    pub const fn descriptors(&self) -> &[FrameRenderItem; 3] {
        &self.descriptors
    }

    pub const fn resource_declarations(&self) -> &[FrameRenderItem; 3] {
        &self.resources
    }
}

/// Validated Volume visibility input. Jobs remain in deterministic role order.
#[derive(Clone, Debug, PartialEq)]
pub struct VolumeVisibilityConsumer {
    object: RenderObjectId,
    jobs: Vec<FrameRenderItem>,
    resources: [FrameRenderItem; 3],
}

impl VolumeVisibilityConsumer {
    pub const fn object(&self) -> RenderObjectId {
        self.object
    }

    pub fn jobs(&self) -> &[FrameRenderItem] {
        &self.jobs
    }

    pub const fn resource_declarations(&self) -> &[FrameRenderItem; 3] {
        &self.resources
    }
}

/// Validated Decal projection/resolve input. Descriptors preserve projector,
/// material and receiver semantics.
#[derive(Clone, Debug, PartialEq)]
pub struct DecalVisibilityConsumer {
    object: RenderObjectId,
    descriptors: Vec<FrameRenderItem>,
    resources: Vec<FrameRenderItem>,
}

impl DecalVisibilityConsumer {
    pub const fn object(&self) -> RenderObjectId {
        self.object
    }

    pub fn descriptors(&self) -> &[FrameRenderItem] {
        &self.descriptors
    }

    pub fn resource_declarations(&self) -> &[FrameRenderItem] {
        &self.resources
    }
}

/// Validates the exact Hair resource declarations and descriptors consumed by visibility.
pub fn prepare_hair_visibility(
    items: &[FrameRenderItem],
    identity: DomainFrameIdentity,
) -> Result<HairVisibilityConsumer, DomainConsumerError> {
    let validated = validated_items(
        items,
        RenderDomain::Hair,
        identity,
        &[
            HAIR_GROOM_COUNTS_ROLE,
            HAIR_GROOM_LAYOUT_ROLE,
            HAIR_GROOM_IDENTITY_ROLE,
        ],
        false,
    )?;
    Ok(HairVisibilityConsumer {
        object: validated.object,
        descriptors: [
            validated.descriptors[0],
            validated.descriptors[1],
            validated.descriptors[2],
        ],
        resources: validated
            .resources
            .try_into()
            .expect("Hair resource contract cardinality"),
    })
}

/// Validates admitted Volume work and the exact froxel resource declarations.
/// A layer with no scheduled job has no current-frame visibility input.
pub fn prepare_volume_visibility(
    items: &[FrameRenderItem],
    identity: DomainFrameIdentity,
) -> Result<VolumeVisibilityConsumer, DomainConsumerError> {
    let validated = validated_items(items, RenderDomain::Volume, identity, &[], true)?;
    if validated.descriptors.is_empty() {
        return Err(DomainConsumerError::MissingVolumeJob {
            object: validated.object,
            history_key: identity.history_key,
        });
    }
    Ok(VolumeVisibilityConsumer {
        object: validated.object,
        jobs: validated.descriptors,
        resources: validated
            .resources
            .try_into()
            .expect("Volume resource contract cardinality"),
    })
}

/// Validates the exact Decal resource declarations and projector descriptors.
pub fn prepare_decal_visibility(
    items: &[FrameRenderItem],
    identity: DomainFrameIdentity,
) -> Result<DecalVisibilityConsumer, DomainConsumerError> {
    let validated = validated_items(
        items,
        RenderDomain::Decal,
        identity,
        &[
            DECAL_TRANSFORM_X_ROLE,
            PayloadRole(DECAL_TRANSFORM_X_ROLE.0 + 1),
            PayloadRole(DECAL_TRANSFORM_X_ROLE.0 + 2),
            PayloadRole(DECAL_TRANSFORM_X_ROLE.0 + 3),
            DECAL_PROJECTION_ROLE,
            PayloadRole(DECAL_PROJECTION_ROLE.0 + 1),
            DECAL_MATERIAL_ALBEDO_ROLE,
            DECAL_MATERIAL_NORMAL_ROLE,
            DECAL_MATERIAL_SCALAR_ROLE,
            DECAL_RECEIVER_POSITION_ROLE,
            DECAL_RECEIVER_NORMAL_ROLE,
            DECAL_RECEIVER_ALBEDO_ROLE,
            DECAL_RECEIVER_SCALAR_ROLE,
        ],
        false,
    )?;
    Ok(DecalVisibilityConsumer {
        object: validated.object,
        descriptors: validated.descriptors,
        resources: validated.resources,
    })
}

struct ValidatedItems {
    object: RenderObjectId,
    descriptors: Vec<FrameRenderItem>,
    resources: Vec<FrameRenderItem>,
}

fn validated_items(
    items: &[FrameRenderItem],
    domain: RenderDomain,
    identity: DomainFrameIdentity,
    descriptor_roles: &[PayloadRole],
    volume_jobs: bool,
) -> Result<ValidatedItems, DomainConsumerError> {
    let object = object_id(domain, identity.object)?;
    let mut matched: Vec<_> = items
        .iter()
        .copied()
        .filter(|item| {
            item.object_id == object
                && item.domain == domain
                && item.history_key == identity.history_key
        })
        .collect();
    matched.sort_unstable_by_key(|item| item.payload_role());

    let resource_contract = contract(domain)?;
    let mut descriptors = Vec::with_capacity(descriptor_roles.len().max(matched.len()));
    let mut resources = Vec::with_capacity(resource_contract.requirements.len());
    let mut seen = std::collections::BTreeSet::new();
    for item in matched {
        let role = item.payload_role();
        if !seen.insert(role) {
            return Err(DomainConsumerError::DuplicateRole {
                object,
                history_key: identity.history_key,
                role,
            });
        }
        // Motion classification is supplied by the domain owner, not inferred
        // from the role. Resources and descriptors must agree with that owner.
        if item.motion_source != identity.motion_source {
            return Err(DomainConsumerError::MotionSourceMismatch {
                object,
                role,
                expected: identity.motion_source,
                actual: item.motion_source,
            });
        }
        if let Some(requirement) = resource_contract
            .requirements
            .iter()
            .find(|requirement| requirement.role == role)
        {
            let DomainPayload::Resource(payload) = item.payload else {
                return Err(DomainConsumerError::ResourcePayloadExpected { object, role });
            };
            validate_resource_payload(payload, requirement.key, role, object)?;
            resources.push(item);
            continue;
        }
        let allowed_descriptor = descriptor_roles.contains(&role)
            || volume_jobs && (VOLUME_JOB_ROLE_BASE..(VOLUME_JOB_ROLE_BASE + 4)).contains(&role.0);
        if !allowed_descriptor {
            return Err(DomainConsumerError::UnexpectedRole { object, role });
        }
        let DomainPayload::Value(value) = item.payload else {
            return Err(DomainConsumerError::ValuePayloadExpected { object, role });
        };
        if !value_is_finite(value.value) {
            return Err(DomainConsumerError::NonFiniteValue { object, role });
        }
        if let PayloadValue::Bounds { min, max } = value.value {
            if min.iter().zip(max.iter()).any(|(min, max)| min > max) {
                return Err(DomainConsumerError::InvertedBounds { object, role });
            }
        }
        // Every descriptor role above has a four-lane Vector ABI. Shared
        // frame validation allows other shapes but cannot validate this ABI.
        if !matches!(value.value, PayloadValue::Vector(_)) {
            return Err(DomainConsumerError::VectorPayloadExpected { object, role });
        }
        descriptors.push(item);
    }

    for requirement in resource_contract.requirements {
        if !seen.contains(&requirement.role) {
            return Err(DomainConsumerError::MissingResourcePayload {
                object,
                role: requirement.role,
            });
        }
    }
    for &role in descriptor_roles {
        if !seen.contains(&role) {
            return Err(DomainConsumerError::MissingDescriptor { object, role });
        }
    }
    descriptors.sort_unstable_by_key(|item| item.payload_role());
    resources.sort_unstable_by_key(|item| item.payload_role());
    if resources.len() != resource_contract.requirements.len() {
        return Err(DomainConsumerError::ResourceContractCardinality { object, domain });
    }
    Ok(ValidatedItems {
        object,
        descriptors,
        resources,
    })
}

fn validate_resource_payload(
    payload: ResourcePayload,
    expected_key: ResourceKey,
    role: PayloadRole,
    object: RenderObjectId,
) -> Result<(), DomainConsumerError> {
    let template = template(expected_key)?;
    let size = payload
        .layout
        .size()
        .ok_or(DomainConsumerError::InvalidResourceLayout { object, role })?;
    if payload.resource != expected_key
        || payload.lifetime != template.lifetime
        || payload.size != size
        || payload.layout != template.layout
        || payload.alignment != template.alignment
    {
        return Err(DomainConsumerError::ResourceDeclarationMismatch {
            object,
            role,
            key: expected_key,
        });
    }
    Ok(())
}

fn value_is_finite(value: PayloadValue) -> bool {
    match value {
        PayloadValue::Scalar(value) => value.is_finite(),
        PayloadValue::Vector(values) => values.into_iter().all(f32::is_finite),
        PayloadValue::Bounds { min, max } => min.into_iter().chain(max).all(f32::is_finite),
    }
}

fn object_id(
    domain: RenderDomain,
    object: DomainObjectHandle,
) -> Result<RenderObjectId, DomainConsumerError> {
    match domain {
        RenderDomain::Hair => Ok(RenderObjectId::Hair(object)),
        RenderDomain::Volume => Ok(RenderObjectId::Volume(object)),
        RenderDomain::Decal => Ok(RenderObjectId::Decal(object)),
        RenderDomain::Surface | RenderDomain::Particle => {
            Err(DomainConsumerError::UnsupportedDomain { domain })
        }
    }
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum DomainConsumerError {
    #[error(transparent)]
    Resource(#[from] DomainResourceError),
    #[error("Render Fabric domain {domain:?} is not supported by this consumer")]
    UnsupportedDomain { domain: RenderDomain },
    #[error("domain object {object:?} repeats payload role {role:?} for one history stream")]
    DuplicateRole {
        object: RenderObjectId,
        history_key: u32,
        role: PayloadRole,
    },
    #[error("domain object {object:?} has an unexpected payload role {role:?}")]
    UnexpectedRole {
        object: RenderObjectId,
        role: PayloadRole,
    },
    #[error("domain object {object:?} is missing descriptor role {role:?}")]
    MissingDescriptor {
        object: RenderObjectId,
        role: PayloadRole,
    },
    #[error("domain object {object:?} is missing resource payload role {role:?}")]
    MissingResourcePayload {
        object: RenderObjectId,
        role: PayloadRole,
    },
    #[error("domain object {object:?} needs a ResourcePayload for role {role:?}")]
    ResourcePayloadExpected {
        object: RenderObjectId,
        role: PayloadRole,
    },
    #[error("domain object {object:?} needs a ValuePayload for role {role:?}")]
    ValuePayloadExpected {
        object: RenderObjectId,
        role: PayloadRole,
    },
    #[error("domain object {object:?} needs a vector descriptor for role {role:?}")]
    VectorPayloadExpected {
        object: RenderObjectId,
        role: PayloadRole,
    },
    #[error("domain object {object:?} has inverted bounds at descriptor role {role:?}")]
    InvertedBounds {
        object: RenderObjectId,
        role: PayloadRole,
    },
    #[error("domain object {object:?} role {role:?} has motion source {actual:?}, expected {expected:?}")]
    MotionSourceMismatch {
        object: RenderObjectId,
        role: PayloadRole,
        expected: MotionSource,
        actual: MotionSource,
    },
    #[error("domain object {object:?} has non-finite descriptor role {role:?}")]
    NonFiniteValue {
        object: RenderObjectId,
        role: PayloadRole,
    },
    #[error("domain object {object:?} has an invalid resource layout at role {role:?}")]
    InvalidResourceLayout {
        object: RenderObjectId,
        role: PayloadRole,
    },
    #[error("domain object {object:?} resource role {role:?} does not match canonical declaration {key:?}")]
    ResourceDeclarationMismatch {
        object: RenderObjectId,
        role: PayloadRole,
        key: ResourceKey,
    },
    #[error("domain object {object:?} has an invalid {domain:?} resource contract cardinality")]
    ResourceContractCardinality {
        object: RenderObjectId,
        domain: RenderDomain,
    },
    #[error("volume object {object:?} history stream {history_key} has no admitted job")]
    MissingVolumeJob {
        object: RenderObjectId,
        history_key: u32,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fabric_domains::{
        build_decal_domain_items, build_hair_domain_items, build_volume_domain_items,
        resources::HAIR_STRAND_RESOURCE_ROLE, DecalDomainInput, HairDomainInput, VolumeDomainInput,
    };
    use prism_math::Mat4;
    use prism_render_architecture::{
        deformation::DeformationHandle,
        hair::{HairGroup, HairGroupHandle, HairLodTier},
        render_fabric::{RenderFabricFrame, RenderFabricFrameError, ValuePayload},
        volumetric::{
            budget::{VolumetricJobKind, VolumetricJobRequest, VolumetricPlan},
            CloudLayerHandle,
        },
    };
    use prism_render_shading::gi::decal::DecalProjector;

    fn identity(index: u32) -> DomainFrameIdentity {
        DomainFrameIdentity {
            object: DomainObjectHandle::new(index, 2),
            history_key: 11,
            motion_source: MotionSource::Rigid,
        }
    }

    fn canonical_batches() -> [(RenderDomain, DomainFrameIdentity, Vec<FrameRenderItem>); 3] {
        let groom = HairGroup {
            handle: HairGroupHandle(1),
            guide_strand_count: 4,
            max_render_strands: 16,
            segments_per_strand: 8,
            deformation: DeformationHandle(2),
            native_form: HairLodTier::Strands,
        };
        let hair_id = identity(1);
        let hair_items = build_hair_domain_items(&[HairDomainInput {
            identity: hair_id,
            groom: &groom,
        }])
        .unwrap();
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
                cost: 12,
                priority: 4,
            })
            .collect(),
            ..VolumetricPlan::default()
        };
        let volume_id = identity(2);
        let volume_items = build_volume_domain_items(&[VolumeDomainInput {
            identity: volume_id,
            layer,
            plan: &plan,
        }])
        .unwrap();
        let decal_id = identity(3);
        let projector = DecalProjector::new(Mat4::IDENTITY, 0.8, 0.2, 0.1);
        let material = prism_render_architecture::render_fabric::DecalMaterial::default();
        let receiver = prism_render_architecture::render_fabric::DecalReceiver::default();
        let decal_items = build_decal_domain_items(&[DecalDomainInput {
            identity: decal_id,
            projector: &projector,
            material: &material,
            receiver: &receiver,
        }])
        .unwrap();
        [
            (RenderDomain::Hair, hair_id, hair_items),
            (RenderDomain::Volume, volume_id, volume_items),
            (RenderDomain::Decal, decal_id, decal_items),
        ]
    }

    fn prepare_visibility(
        domain: RenderDomain,
        items: &[FrameRenderItem],
        identity: DomainFrameIdentity,
    ) -> Result<(), DomainConsumerError> {
        match domain {
            RenderDomain::Hair => prepare_hair_visibility(items, identity).map(|_| ()),
            RenderDomain::Volume => prepare_volume_visibility(items, identity).map(|_| ()),
            RenderDomain::Decal => prepare_decal_visibility(items, identity).map(|_| ()),
            _ => panic!("unsupported test domain: {domain:?}"),
        }
    }

    #[test]
    fn consumers_accept_complete_canonical_domain_declarations_without_physical_bindings() {
        let batches = canonical_batches();
        let mut items: Vec<_> = batches
            .iter()
            .flat_map(|(_, _, items)| items.iter().copied())
            .collect();
        items.reverse();
        let shared = RenderFabricFrame::from_items(23, items).unwrap();
        for (domain, identity, _) in &batches {
            prepare_visibility(*domain, shared.items(), *identity).unwrap();
        }
        let hair = prepare_hair_visibility(shared.items(), batches[0].1).unwrap();
        assert_eq!(hair.descriptors().len(), 3);
        assert_eq!(hair.resource_declarations().len(), 3);
        assert!(hair.object().scene_handle().is_none());
        let volume = prepare_volume_visibility(shared.items(), batches[1].1).unwrap();
        assert_eq!(volume.jobs().len(), 4);
        assert_eq!(volume.resource_declarations().len(), 3);
        let decal = prepare_decal_visibility(shared.items(), batches[2].1).unwrap();
        assert_eq!(decal.descriptors().len(), 6);
        assert_eq!(decal.resource_declarations().len(), 3);
    }

    #[test]
    fn consumers_reject_nonvector_descriptors_after_shared_frame_validation() {
        for (domain, identity, items) in canonical_batches() {
            for (index, item) in items.iter().enumerate() {
                if !matches!(item.payload, DomainPayload::Value(_)) {
                    continue;
                }
                for value in [
                    PayloadValue::Scalar(1.0),
                    PayloadValue::Bounds {
                        min: [-1.0; 3],
                        max: [1.0; 3],
                    },
                ] {
                    let mut malformed = items.clone();
                    malformed[index].payload = DomainPayload::Value(ValuePayload {
                        value,
                        role: item.payload_role(),
                    });
                    // Shape is domain ABI, not a shared-frame responsibility.
                    let shared = RenderFabricFrame::from_items(23, malformed).unwrap();
                    assert_eq!(
                        prepare_visibility(domain, shared.items(), identity),
                        Err(DomainConsumerError::VectorPayloadExpected {
                            object: item.object_id,
                            role: item.payload_role(),
                        })
                    );
                }
            }
        }
    }

    #[test]
    fn consumers_reject_inverted_bounds_on_every_axis() {
        for (domain, identity, items) in canonical_batches() {
            for (index, item) in items.iter().enumerate() {
                if !matches!(item.payload, DomainPayload::Value(_)) {
                    continue;
                }
                for axis in 0..3 {
                    let mut min = [0.0; 3];
                    min[axis] = 2.0;
                    let mut malformed = items.clone();
                    malformed[index].payload = DomainPayload::Value(ValuePayload {
                        value: PayloadValue::Bounds { min, max: [1.0; 3] },
                        role: item.payload_role(),
                    });
                    assert_eq!(
                        prepare_visibility(domain, &malformed, identity),
                        Err(DomainConsumerError::InvertedBounds {
                            object: item.object_id,
                            role: item.payload_role(),
                        })
                    );
                    assert_eq!(
                        RenderFabricFrame::from_items(23, malformed),
                        Err(RenderFabricFrameError::InvertedBounds {
                            object: item.object_id,
                            role: item.payload_role(),
                        })
                    );
                }
            }
        }
    }

    #[test]
    fn consumers_reject_nonfinite_descriptors_before_shape_validation() {
        for (domain, identity, items) in canonical_batches() {
            for (index, item) in items.iter().enumerate() {
                if !matches!(item.payload, DomainPayload::Value(_)) {
                    continue;
                }
                for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut values = vec![PayloadValue::Scalar(invalid)];
                    for lane in 0..4 {
                        let mut vector = [0.0; 4];
                        vector[lane] = invalid;
                        values.push(PayloadValue::Vector(vector));
                    }
                    for lane in 0..3 {
                        let mut bounds = [0.0; 3];
                        bounds[lane] = invalid;
                        values.push(PayloadValue::Bounds {
                            min: bounds,
                            max: [1.0; 3],
                        });
                        values.push(PayloadValue::Bounds {
                            min: [0.0; 3],
                            max: bounds,
                        });
                    }
                    for value in values {
                        let mut malformed = items.clone();
                        malformed[index].payload = DomainPayload::Value(ValuePayload {
                            value,
                            role: item.payload_role(),
                        });
                        assert_eq!(
                            prepare_visibility(domain, &malformed, identity),
                            Err(DomainConsumerError::NonFiniteValue {
                                object: item.object_id,
                                role: item.payload_role(),
                            })
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn consumers_reject_motion_mismatch_for_every_descriptor_and_resource() {
        for (domain, identity, items) in canonical_batches() {
            for (index, item) in items.iter().enumerate() {
                let mut malformed = items.clone();
                malformed[index].motion_source = MotionSource::Camera;
                // Motion classification is checked against the domain owner,
                // even though the stable shared-frame sort key excludes it.
                let shared = RenderFabricFrame::from_items(23, malformed).unwrap();
                assert_eq!(
                    prepare_visibility(domain, shared.items(), identity),
                    Err(DomainConsumerError::MotionSourceMismatch {
                        object: item.object_id,
                        role: item.payload_role(),
                        expected: identity.motion_source,
                        actual: MotionSource::Camera,
                    })
                );
            }
            let mismatched_identity = DomainFrameIdentity {
                motion_source: MotionSource::Camera,
                ..identity
            };
            assert!(matches!(
                prepare_visibility(domain, &items, mismatched_identity),
                Err(DomainConsumerError::MotionSourceMismatch {
                    expected: MotionSource::Camera,
                    actual: MotionSource::Rigid,
                    ..
                })
            ));
        }
    }

    #[test]
    fn consumers_isolate_motion_validation_by_object_generation_and_history() {
        for (domain, identity, items) in canonical_batches() {
            let other_generation = DomainFrameIdentity {
                object: DomainObjectHandle::new(
                    identity.object.index(),
                    identity.object.generation() + 1,
                ),
                motion_source: MotionSource::Camera,
                ..identity
            };
            let other_history = DomainFrameIdentity {
                history_key: identity.history_key + 1,
                motion_source: MotionSource::Particle,
                ..identity
            };
            let mut combined = Vec::new();
            for other in [other_generation, other_history] {
                combined.extend(items.iter().copied().map(|mut item| {
                    item.object_id = object_id(domain, other.object).unwrap();
                    item.history_key = other.history_key;
                    item.motion_source = other.motion_source;
                    item
                }));
            }
            let unrelated = RenderFabricFrame::from_items(23, combined).unwrap();
            assert!(matches!(
                prepare_visibility(domain, unrelated.items(), identity),
                Err(DomainConsumerError::MissingResourcePayload { .. })
            ));
            let mut combined = unrelated.into_items();
            combined.extend(items);
            let shared = RenderFabricFrame::from_items(23, combined).unwrap();
            for requested in [identity, other_generation, other_history] {
                prepare_visibility(domain, shared.items(), requested).unwrap();
            }
        }
    }

    #[test]
    fn consumer_rejects_missing_and_noncanonical_resource_declarations() {
        let groom = HairGroup {
            handle: HairGroupHandle(1),
            guide_strand_count: 4,
            max_render_strands: 16,
            segments_per_strand: 8,
            deformation: DeformationHandle(2),
            native_form: HairLodTier::Strands,
        };
        let id = identity(1);
        let mut missing = build_hair_domain_items(&[HairDomainInput {
            identity: id,
            groom: &groom,
        }])
        .unwrap();
        missing.retain(|item| item.payload_role() != HAIR_STRAND_RESOURCE_ROLE);
        assert!(matches!(
            prepare_hair_visibility(&missing, id),
            Err(DomainConsumerError::MissingResourcePayload { .. })
        ));

        let mut malformed = build_hair_domain_items(&[HairDomainInput {
            identity: id,
            groom: &groom,
        }])
        .unwrap();
        let item = malformed
            .iter_mut()
            .find(|item| item.payload_role() == HAIR_STRAND_RESOURCE_ROLE)
            .unwrap();
        assert!(matches!(item.payload, DomainPayload::Resource(_)));
        if let DomainPayload::Resource(payload) = &mut item.payload {
            payload.alignment = payload.alignment.saturating_add(1);
        }
        assert!(matches!(
            prepare_hair_visibility(&malformed, id),
            Err(DomainConsumerError::ResourceDeclarationMismatch { .. })
        ));
    }
}
