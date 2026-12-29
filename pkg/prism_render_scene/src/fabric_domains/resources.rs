//! Semantic resource contracts for non-surface Fabric domain frames.
//!
//! Domain extraction declares the resources its work requires using the
//! canonical Fabric templates. It does not allocate, import, bind, or claim
//! ownership of physical GPU storage; those operations belong to a later
//! render-runtime integration layer.

use prism_render_architecture::render_fabric::{
    builtin_resource_templates, DomainObjectHandle, DomainPayload, FrameRenderItem, PayloadRole,
    RenderDomain, RenderObjectId, ResourceKey, ResourcePayload, ResourceTemplate,
};
use thiserror::Error;

use super::DomainFrameIdentity;

/// Hair resource role: strand/deformation input and generated strand stream.
pub const HAIR_STRAND_RESOURCE_ROLE: PayloadRole = PayloadRole(0x210);
/// Hair resource role: visibility output consumed by the raster/resolve path.
pub const HAIR_VISIBILITY_RESOURCE_ROLE: PayloadRole = PayloadRole(0x211);
/// Hair resource role: deep-opacity output used by hair lighting.
pub const HAIR_DEEP_OPACITY_RESOURCE_ROLE: PayloadRole = PayloadRole(0x212);
/// Volume resource role: density-field storage.
pub const VOLUME_DENSITY_RESOURCE_ROLE: PayloadRole = PayloadRole(0x410);
/// Volume resource role: froxel-grid storage.
pub const VOLUME_FROXEL_RESOURCE_ROLE: PayloadRole = PayloadRole(0x411);
/// Volume resource role: velocity-field storage.
pub const VOLUME_VELOCITY_RESOURCE_ROLE: PayloadRole = PayloadRole(0x412);
/// Particle resource role: renderer-input live particle stream.
pub const PARTICLE_STREAM_RESOURCE_ROLE: PayloadRole = PayloadRole(0x103);
/// Particle resource role: renderer-produced alive/visibility stream.
pub const PARTICLE_ALIVE_RESOURCE_ROLE: PayloadRole = PayloadRole(0x104);
/// Decal resource role: projector-instance storage.
pub const DECAL_INSTANCE_RESOURCE_ROLE: PayloadRole = PayloadRole(0x310);
/// Decal resource role: material records selected by projector instances.
pub const DECAL_MATERIAL_RESOURCE_ROLE: PayloadRole = PayloadRole(0x311);
/// Decal resource role: receiver/G-buffer records.
pub const DECAL_RECEIVER_RESOURCE_ROLE: PayloadRole = PayloadRole(0x312);
/// Decal resource role: clustered candidate ranges.
pub const DECAL_CLUSTER_RANGE_RESOURCE_ROLE: PayloadRole = PayloadRole(0x313);
/// Decal resource role: clustered candidate indices.
pub const DECAL_CLUSTER_INDEX_RESOURCE_ROLE: PayloadRole = PayloadRole(0x314);
/// Decal resource role: resolved receiver material output.
pub const DECAL_RESOLVE_RESOURCE_ROLE: PayloadRole = PayloadRole(0x315);

/// One semantic resource required by a domain visibility or geometry consumer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DomainResourceRequirement {
    pub key: ResourceKey,
    pub role: PayloadRole,
}

/// The complete semantic resource contract for one supported non-surface domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DomainResourceContract {
    pub domain: RenderDomain,
    pub requirements: &'static [DomainResourceRequirement],
}

const HAIR_REQUIREMENTS: &[DomainResourceRequirement] = &[
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::HAIR_STRAND_RESOURCE,
        role: HAIR_STRAND_RESOURCE_ROLE,
    },
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::HAIR_VISIBILITY_RESOURCE,
        role: HAIR_VISIBILITY_RESOURCE_ROLE,
    },
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::HAIR_DEEP_OPACITY_RESOURCE,
        role: HAIR_DEEP_OPACITY_RESOURCE_ROLE,
    },
];
const VOLUME_REQUIREMENTS: &[DomainResourceRequirement] = &[
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::VOLUME_DENSITY_RESOURCE,
        role: VOLUME_DENSITY_RESOURCE_ROLE,
    },
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::VOLUME_FROXEL_RESOURCE,
        role: VOLUME_FROXEL_RESOURCE_ROLE,
    },
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::VOLUME_VELOCITY_RESOURCE,
        role: VOLUME_VELOCITY_RESOURCE_ROLE,
    },
];
const PARTICLE_REQUIREMENTS: &[DomainResourceRequirement] = &[
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::PARTICLE_STREAM_RESOURCE,
        role: PARTICLE_STREAM_RESOURCE_ROLE,
    },
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::PARTICLE_ALIVE_RESOURCE,
        role: PARTICLE_ALIVE_RESOURCE_ROLE,
    },
];
const DECAL_REQUIREMENTS: &[DomainResourceRequirement] = &[
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::DECAL_INSTANCE_RESOURCE,
        role: DECAL_INSTANCE_RESOURCE_ROLE,
    },
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::DECAL_MATERIAL_RESOURCE,
        role: DECAL_MATERIAL_RESOURCE_ROLE,
    },
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::DECAL_RECEIVER_RESOURCE,
        role: DECAL_RECEIVER_RESOURCE_ROLE,
    },
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::DECAL_CLUSTER_RANGE_RESOURCE,
        role: DECAL_CLUSTER_RANGE_RESOURCE_ROLE,
    },
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::DECAL_CLUSTER_INDEX_RESOURCE,
        role: DECAL_CLUSTER_INDEX_RESOURCE_ROLE,
    },
    DomainResourceRequirement {
        key: prism_render_architecture::render_fabric::DECAL_RESOLVE_RESOURCE,
        role: DECAL_RESOLVE_RESOURCE_ROLE,
    },
];

/// Returns the resource contract for domains with Fabric resource declarations.
pub fn contract(domain: RenderDomain) -> Result<DomainResourceContract, DomainResourceError> {
    let requirements = match domain {
        RenderDomain::Hair => HAIR_REQUIREMENTS,
        RenderDomain::Volume => VOLUME_REQUIREMENTS,
        RenderDomain::Particle => PARTICLE_REQUIREMENTS,
        RenderDomain::Decal => DECAL_REQUIREMENTS,
        RenderDomain::Surface => {
            return Err(DomainResourceError::UnsupportedDomain { domain });
        }
    };
    Ok(DomainResourceContract {
        domain,
        requirements,
    })
}

/// Finds the canonical Fabric template for a declared semantic resource.
pub fn template(key: ResourceKey) -> Result<ResourceTemplate, DomainResourceError> {
    builtin_resource_templates()
        .iter()
        .copied()
        .find(|template| template.key == key)
        .ok_or(DomainResourceError::MissingTemplate { key })
}

/// Creates canonical resource declarations for one extracted domain identity.
///
/// These are graph-level resource requirements, not physical resource bindings.
pub(super) fn resource_items(
    domain: RenderDomain,
    identity: DomainFrameIdentity,
) -> Result<Vec<FrameRenderItem>, DomainResourceError> {
    let contract = contract(domain)?;
    let mut items = Vec::with_capacity(contract.requirements.len());
    for requirement in contract.requirements {
        let template = template(requirement.key)?;
        let size = template
            .layout
            .size()
            .ok_or(DomainResourceError::InvalidTemplate {
                key: requirement.key,
            })?;
        items.push(FrameRenderItem {
            object_id: object_id(domain, identity.object)?,
            domain,
            history_key: identity.history_key,
            motion_source: identity.motion_source,
            payload: DomainPayload::Resource(ResourcePayload {
                resource: requirement.key,
                lifetime: template.lifetime,
                size,
                alignment: template.alignment,
                layout: template.layout,
                role: requirement.role,
            }),
        });
    }
    Ok(items)
}

fn object_id(
    domain: RenderDomain,
    object: DomainObjectHandle,
) -> Result<RenderObjectId, DomainResourceError> {
    match domain {
        RenderDomain::Hair => Ok(RenderObjectId::Hair(object)),
        RenderDomain::Volume => Ok(RenderObjectId::Volume(object)),
        RenderDomain::Particle => Ok(RenderObjectId::Particle(object)),
        RenderDomain::Decal => Ok(RenderObjectId::Decal(object)),
        RenderDomain::Surface => Err(DomainResourceError::UnsupportedDomain { domain }),
    }
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum DomainResourceError {
    #[error("Render Fabric domain {domain:?} has no non-surface resource contract")]
    UnsupportedDomain { domain: RenderDomain },
    #[error("Render Fabric template for {key:?} is absent")]
    MissingTemplate { key: ResourceKey },
    #[error("Render Fabric template for {key:?} has an invalid layout")]
    InvalidTemplate { key: ResourceKey },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_supported_domain_has_exact_canonical_semantic_resource_contract() {
        for domain in [
            RenderDomain::Hair,
            RenderDomain::Volume,
            RenderDomain::Particle,
            RenderDomain::Decal,
        ] {
            let contract = contract(domain).unwrap();
            assert_eq!(contract.domain, domain);
            assert_eq!(
                contract.requirements.len(),
                if domain == RenderDomain::Particle {
                    2
                } else if domain == RenderDomain::Decal {
                    6
                } else {
                    3
                }
            );
            for requirement in contract.requirements {
                let template = template(requirement.key).unwrap();
                assert!(template.layout.size().is_some());
            }
        }
    }

    #[test]
    fn surface_does_not_claim_domain_resource_contracts() {
        for domain in [RenderDomain::Surface] {
            assert!(matches!(
                contract(domain),
                Err(DomainResourceError::UnsupportedDomain { .. })
            ));
        }
    }

    #[test]
    fn resource_items_rejects_surface_without_panicking() {
        let identity = DomainFrameIdentity {
            object: DomainObjectHandle::new(1, 1),
            history_key: 1,
            motion_source: prism_render_architecture::motion::MotionSource::Rigid,
        };
        assert!(matches!(
            resource_items(RenderDomain::Surface, identity),
            Err(DomainResourceError::UnsupportedDomain {
                domain: RenderDomain::Surface
            })
        ));
    }

    #[test]
    fn particle_resource_items_use_particle_object_ids() {
        let identity = DomainFrameIdentity {
            object: DomainObjectHandle::new(9, 4),
            history_key: 3,
            motion_source: prism_render_architecture::motion::MotionSource::Particle,
        };
        let items = resource_items(RenderDomain::Particle, identity).unwrap();
        assert_eq!(items.len(), 2);
        assert!(items.iter().all(|item| {
            item.domain == RenderDomain::Particle
                && item.object_id == RenderObjectId::Particle(identity.object)
        }));
    }
}
