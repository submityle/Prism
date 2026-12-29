//! Static TAA declarations in the device-lifetime scene selection.
//!
//! Both paths are selected once. The host records exactly one active pass,
//! after its actual HDR/motion/reactive producers; no upstream execution is
//! certified through an invented Fabric dependency. Only the history path
//! declares a previous-frame read.

use bevy_math::UVec2;
use prism_render_architecture::{
    backend::capability::CapabilitySet,
    render_fabric::{
        AccessKind, FeatureDefinition, FeatureId, FeatureVariant, FrameLag, PassKey, PassTemplate,
        QueueClass, RenderDomain, RenderQualityTier, ResourceInput, ResourceKey, ResourceLayout,
        ResourceScope, ResourceTemplate, ResourceUse, ServiceSet, TextureDimension, TextureFormat,
        TextureUsages, VariantId, TAA_HISTORY_RESOURCE,
    },
};
use prism_render_graph::frame_graph::ResourceLifetime;

use super::super::composition::COMPOSITION_HDR_RESOURCE;

pub(crate) const TAA_FEATURE_ID: FeatureId = FeatureId(0x1104);
pub(crate) const TAA_HISTORY_PASS: PassKey = PassKey(0x7210);
pub(crate) const TAA_FALLBACK_PASS: PassKey = PassKey(0x7211);
pub(crate) const TAA_MOTION_RESOURCE: ResourceKey = ResourceKey::engine(0x7209);
pub(crate) const TAA_REACTIVE_RESOURCE: ResourceKey = ResourceKey::engine(0x720a);

pub(crate) const TAA_RESOURCES: &[ResourceKey] = &[
    COMPOSITION_HDR_RESOURCE,
    TAA_HISTORY_RESOURCE,
    TAA_MOTION_RESOURCE,
    TAA_REACTIVE_RESOURCE,
];

const CURRENT_ACCESSES: [ResourceUse; 4] = [
    ResourceUse {
        input: ResourceInput::Initial,
        key: COMPOSITION_HDR_RESOURCE,
        access: AccessKind::SampledRead,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
    ResourceUse {
        input: ResourceInput::Initial,
        key: TAA_MOTION_RESOURCE,
        access: AccessKind::SampledRead,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
    ResourceUse {
        input: ResourceInput::Initial,
        key: TAA_REACTIVE_RESOURCE,
        access: AccessKind::SampledRead,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
    ResourceUse {
        input: ResourceInput::Initial,
        key: TAA_HISTORY_RESOURCE,
        access: AccessKind::StorageWrite,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
];

const HISTORY_ACCESSES: [ResourceUse; 5] = [
    CURRENT_ACCESSES[0],
    CURRENT_ACCESSES[1],
    CURRENT_ACCESSES[2],
    CURRENT_ACCESSES[3],
    ResourceUse {
        input: ResourceInput::Initial,
        key: TAA_HISTORY_RESOURCE,
        access: AccessKind::SampledRead,
        scope: ResourceScope::Whole,
        frame_lag: FrameLag::new(1),
    },
];

const TAA_PASSES: &[PassTemplate] = &[
    PassTemplate {
        id: TAA_HISTORY_PASS,
        depends_on: &[],
        queue: QueueClass::Compute,
        accesses: &HISTORY_ACCESSES,
    },
    PassTemplate {
        id: TAA_FALLBACK_PASS,
        depends_on: &[],
        queue: QueueClass::Compute,
        accesses: &CURRENT_ACCESSES,
    },
];

const TAA_VARIANTS: &[FeatureVariant] = &[FeatureVariant {
    id: VariantId(0x5009),
    rank: 0,
    min_quality: RenderQualityTier::Low,
    required_caps: CapabilitySet::EMPTY,
    requires_services_extra: ServiceSet::EMPTY,
    passes: TAA_PASSES,
    shader_permutation: None,
}];

pub(crate) const TAA_FEATURES: &[FeatureDefinition] = &[FeatureDefinition::subsystem(
    TAA_FEATURE_ID,
    RenderDomain::Surface,
    ServiceSet::EMPTY,
    TAA_VARIANTS,
)
.with_pass_alternatives(&[&[TAA_HISTORY_PASS, TAA_FALLBACK_PASS]])];

/// Allocation-sized metadata matching visibility and TAA texture usages.
///
/// These are producer lifetime declarations: history is persistent, the other
/// images are frame-local. A recorder importing the three external images
/// must lower their lifetime to `Imported` at its execution-stage boundary.
/// The current compiler rejects `Initial` reads of unproduced Transient images
/// and rejects external bindings for them; this function does not hide that
/// distinction by relabeling the producer declarations.
pub(crate) fn taa_templates(size: UVec2) -> [ResourceTemplate; 4] {
    let texture = |key, lifetime, format, usage| ResourceTemplate {
        key,
        lifetime,
        layout: ResourceLayout::Texture {
            extent: [size.x, size.y, 1],
            dimension: TextureDimension::D2,
            format,
            mip_levels: 1,
            samples: 1,
            usage,
        },
        alignment: 1,
    };
    let storage = TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING;
    [
        texture(
            COMPOSITION_HDR_RESOURCE,
            ResourceLifetime::Transient,
            TextureFormat::Rgba16Float,
            storage | TextureUsages::COPY_DST,
        ),
        texture(
            TAA_HISTORY_RESOURCE,
            ResourceLifetime::Persistent,
            TextureFormat::Rgba16Float,
            storage,
        ),
        texture(
            TAA_MOTION_RESOURCE,
            ResourceLifetime::Transient,
            TextureFormat::Rg16Float,
            storage | TextureUsages::RENDER_ATTACHMENT,
        ),
        texture(
            TAA_REACTIVE_RESOURCE,
            ResourceLifetime::Transient,
            TextureFormat::R8Unorm,
            TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
        ),
    ]
}

/// Adapt host-produced images to imports at the scheduled TAA slice boundary.
/// The history output remains the caller's exact persistent allocation.
pub(crate) fn taa_import_templates(size: UVec2) -> [ResourceTemplate; 4] {
    let mut templates = taa_templates(size);
    for template in &mut templates {
        if template.key != TAA_HISTORY_RESOURCE {
            template.lifetime = ResourceLifetime::Imported;
        }
    }
    templates
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::fabric::SceneFabric;
    use prism_render_architecture::render_fabric::{
        builtin_resource_templates, CompiledFeatureGraph, FabricCompileError, FrameResourceBinding,
        GraphLimits, PhysicalResource, TextureId,
    };

    const FRAME: u64 = 12;

    fn scene() -> SceneFabric {
        super::super::super::composition::scene_fabric(CapabilitySet::WEBGPU_BASELINE)
    }

    fn templates(size: UVec2, import_inputs: bool) -> Vec<ResourceTemplate> {
        let mut templates = builtin_resource_templates().to_vec();
        let taa = if import_inputs {
            taa_import_templates(size)
        } else {
            taa_templates(size)
        };
        for template in super::super::super::composition::default_composition_templates()
            .into_iter()
            .chain(taa)
        {
            if let Some(existing) = templates.iter_mut().find(|entry| entry.key == template.key) {
                *existing = template;
            } else {
                templates.push(template);
            }
        }
        templates
    }

    // CPU compiler metadata only. IDs do not represent GPU allocations or
    // assert that queue completion/history publication has occurred.
    fn bindings(size: UVec2, with_previous: bool) -> Vec<FrameResourceBinding> {
        let mut bindings: Vec<_> = taa_templates(size)
            .into_iter()
            .enumerate()
            .map(|(index, template)| FrameResourceBinding {
                key: template.key,
                frame: FRAME,
                version: 3,
                physical: PhysicalResource::Texture(TextureId::from_parts(index as u32 + 1, 1)),
                layout: template.layout,
                alignment: template.alignment,
            })
            .collect();
        if with_previous {
            let current = bindings
                .iter()
                .find(|binding| binding.key == TAA_HISTORY_RESOURCE)
                .unwrap();
            bindings.push(FrameResourceBinding {
                frame: FRAME - 1,
                version: 7,
                physical: PhysicalResource::Texture(TextureId::from_parts(5, 2)),
                ..*current
            });
        }
        bindings
    }

    fn compile(
        scene: &SceneFabric,
        size: UVec2,
        bindings: &[FrameResourceBinding],
        pass: PassKey,
    ) -> Result<CompiledFeatureGraph, FabricCompileError> {
        scene.0.compile_active(
            &templates(size, true),
            FRAME,
            bindings,
            &[],
            &[pass],
            &[],
            GraphLimits::default(),
        )
    }

    #[test]
    fn taa_history_and_fallback_cannot_be_recorded_together() {
        let scene = scene();
        let size = UVec2::ONE;
        assert_eq!(
            scene
                .0
                .compile_active(
                    &templates(size, true),
                    FRAME,
                    &bindings(size, true),
                    &[],
                    &[TAA_HISTORY_PASS, TAA_FALLBACK_PASS],
                    &[],
                    GraphLimits::default(),
                )
                .unwrap_err(),
            FabricCompileError::ConflictingAlternativePasses {
                feature: TAA_FEATURE_ID,
                first: TAA_HISTORY_PASS,
                second: TAA_FALLBACK_PASS,
            },
        );
    }

    #[test]
    fn taa_one_frozen_scene_selection_compiles_both_imported_active_slices() {
        let scene = scene();
        let selection = scene.0.selection().clone();
        let admitted = scene.0.admit(TAA_FEATURE_ID).unwrap();
        assert_eq!(admitted.passes().len(), 2);
        assert_eq!(admitted.passes()[0].id, TAA_HISTORY_PASS);
        assert_eq!(admitted.passes()[1].id, TAA_FALLBACK_PASS);
        let size = UVec2::new(1920, 1080);
        for (pass, previous) in [(TAA_HISTORY_PASS, true), (TAA_FALLBACK_PASS, false)] {
            let graph = compile(&scene, size, &bindings(size, previous), pass).unwrap();
            assert_eq!(graph.passes().len(), 1);
            assert_eq!(graph.passes()[0].key(), pass);
            assert_eq!(graph.passes()[0].feature(), TAA_FEATURE_ID);
            assert_eq!(graph.resources().len(), if previous { 5 } else { 4 });
            assert_eq!(scene.0.selection(), &selection);
        }
    }

    #[test]
    fn taa_history_requires_exact_lag1_binding_and_preserves_its_identity() {
        let scene = scene();
        let size = UVec2::new(37, 21);
        assert_eq!(
            compile(&scene, size, &bindings(size, false), TAA_HISTORY_PASS).unwrap_err(),
            FabricCompileError::MissingBinding {
                resource: TAA_HISTORY_RESOURCE,
                frame: FRAME - 1
            },
        );
        let supplied = bindings(size, true);
        let previous = *supplied.last().unwrap();
        let graph = compile(&scene, size, &supplied, TAA_HISTORY_PASS).unwrap();
        let resource = graph
            .resources()
            .iter()
            .find(|resource| resource.key == TAA_HISTORY_RESOURCE && resource.frame == FRAME - 1)
            .unwrap();
        assert_eq!(resource.external, Some(previous));
        let access = graph.passes()[0]
            .accesses()
            .iter()
            .find(|access| access.declaration.frame_lag == FrameLag::new(1))
            .unwrap();
        assert_eq!(access.frame, previous.frame);
        assert_eq!(access.input_content_version, previous.version);
        assert_eq!(access.producer, None);
        assert_eq!(access.ssa_version, 0);

        let mut wrong = supplied.clone();
        wrong.last_mut().unwrap().frame = FRAME - 2;
        assert_eq!(
            compile(&scene, size, &wrong, TAA_HISTORY_PASS).unwrap_err(),
            FabricCompileError::UnexpectedBinding {
                resource: TAA_HISTORY_RESOURCE,
                frame: FRAME - 2
            },
        );
        let mut aliased = supplied;
        let current = aliased
            .iter()
            .find(|binding| binding.key == TAA_HISTORY_RESOURCE && binding.frame == FRAME)
            .unwrap()
            .physical;
        aliased.last_mut().unwrap().physical = current;
        assert!(matches!(
            compile(&scene, size, &aliased, TAA_HISTORY_PASS),
            Err(FabricCompileError::OverlappingBindings { .. })
        ));
    }

    #[test]
    fn taa_fallback_has_no_history_read_or_fabricated_dependency() {
        let scene = scene();
        let size = UVec2::ONE;
        let graph = compile(&scene, size, &bindings(size, false), TAA_FALLBACK_PASS).unwrap();
        assert!(graph.resource_id(TAA_HISTORY_RESOURCE, FRAME - 1).is_none());
        assert!(graph
            .resources()
            .iter()
            .all(|resource| resource.frame == FRAME));
        for pass in TAA_PASSES {
            assert!(pass.depends_on.is_empty());
            assert!(pass
                .accesses
                .iter()
                .all(|access| access.input == ResourceInput::Initial));
        }
        let accesses = graph.passes()[0].accesses();
        assert_eq!(accesses.len(), 4);
        assert!(accesses
            .iter()
            .all(|access| access.declaration.frame_lag.is_none()));
        assert_eq!(
            accesses
                .iter()
                .filter(|access| { access.declaration.key == TAA_HISTORY_RESOURCE })
                .count(),
            1
        );
        assert!(accesses.iter().any(|access| {
            access.declaration.key == TAA_HISTORY_RESOURCE
                && access.declaration.access == AccessKind::StorageWrite
        }));
        assert_eq!(
            compile(&scene, size, &bindings(size, true), TAA_FALLBACK_PASS).unwrap_err(),
            FabricCompileError::UnexpectedBinding {
                resource: TAA_HISTORY_RESOURCE,
                frame: FRAME - 1
            },
        );
    }

    #[test]
    fn taa_templates_cover_exact_dimensions_formats_usages_and_lifetimes() {
        let scene = scene();
        let storage = TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING;
        for size in [UVec2::ONE, UVec2::new(1919, 1079), UVec2::new(3840, 2160)] {
            let templates = taa_templates(size);
            let imported = taa_import_templates(size);
            for (index, (format, usage, bytes)) in [
                (
                    TextureFormat::Rgba16Float,
                    storage | TextureUsages::COPY_DST,
                    8,
                ),
                (TextureFormat::Rgba16Float, storage, 8),
                (
                    TextureFormat::Rg16Float,
                    storage | TextureUsages::RENDER_ATTACHMENT,
                    4,
                ),
                (
                    TextureFormat::R8Unorm,
                    TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
                    1,
                ),
            ]
            .into_iter()
            .enumerate()
            {
                let template = templates[index];
                assert_eq!(
                    imported[index],
                    ResourceTemplate {
                        lifetime: if template.key == TAA_HISTORY_RESOURCE {
                            ResourceLifetime::Persistent
                        } else {
                            ResourceLifetime::Imported
                        },
                        ..template
                    }
                );
                assert_eq!(template.key, TAA_RESOURCES[index]);
                assert_eq!(template.alignment, 1);
                assert_eq!(
                    template.lifetime,
                    if template.key == TAA_HISTORY_RESOURCE {
                        ResourceLifetime::Persistent
                    } else {
                        ResourceLifetime::Transient
                    }
                );
                assert_eq!(
                    template.layout,
                    ResourceLayout::Texture {
                        extent: [size.x, size.y, 1],
                        dimension: TextureDimension::D2,
                        format,
                        mip_levels: 1,
                        samples: 1,
                        usage,
                    }
                );
                assert_eq!(
                    template.layout.size(),
                    Some(u64::from(size.x) * u64::from(size.y) * bytes)
                );
            }
            compile(&scene, size, &bindings(size, true), TAA_HISTORY_PASS).unwrap();
            compile(&scene, size, &bindings(size, false), TAA_FALLBACK_PASS).unwrap();
        }
    }

    #[test]
    fn taa_transient_producer_templates_require_explicit_import_boundary() {
        let scene = scene();
        let size = UVec2::ONE;
        for pass in [TAA_HISTORY_PASS, TAA_FALLBACK_PASS] {
            assert_eq!(
                scene
                    .0
                    .compile_active(
                        &templates(size, false),
                        FRAME,
                        &bindings(size, pass == TAA_HISTORY_PASS),
                        &[],
                        &[pass],
                        &[],
                        GraphLimits::default(),
                    )
                    .unwrap_err(),
                FabricCompileError::MissingProducer(COMPOSITION_HDR_RESOURCE)
            );
        }
    }
}
