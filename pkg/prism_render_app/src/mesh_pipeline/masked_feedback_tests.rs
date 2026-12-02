use super::*;
use crate::{
    forward_lit::SurfaceEncodeProvider,
    pipeline_pass::{PassDescriptorClass, PassRole, ShaderPackageIdentity},
};
use prism_render_architecture::render_fabric::{FeatureId, VariantId};
use prism_render_driver::{DeviceDescriptor, Instance, RequestAdapterOptions};
use prism_render_driver_null::{NullDevice, NullInstance};

fn fixture() -> (NullDevice, SurfaceEncodeProvider, MeshPipelineKey) {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap();
    let device = instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .unwrap()
        .0;
    let provider = SurfaceEncodeProvider::new(&device);
    let variant = MeshPipelineKey {
        execution_family: ExecutionFamily::FusedBuiltin,
        response_module_id: ModuleId::SPINE,
        permutation_index: PermutationIndex::ZERO,
        fallback_permutation: None,
        color_format: Some(TextureFormat::Rgba16Float),
        depth_format: Some(TextureFormat::Depth32Float),
        sample_count: 1,
        topology: PrimitiveTopology::TriangleList,
    };
    (device, provider, variant)
}

#[test]
fn masked_surface_recipe_keeps_program_identity_out_of_fixed_function_state() {
    let (device, provider, variant) = fixture();
    let mut cache = MeshPipelineSpecializer::new();
    let opaque_descriptor = provider.descriptor(&variant);
    let masked_descriptor = provider
        .masked_feedback_descriptor(&variant, false, false)
        .unwrap();
    assert_eq!(
        PipelineState::from_descriptor(&opaque_descriptor),
        PipelineState::from_descriptor(&masked_descriptor)
    );
    let opaque = cache
        .specialize_with(&device, variant, &[], |_| opaque_descriptor.clone())
        .id();
    let identity = provider.masked_feedback_identity().unwrap();
    let masked = cache
        .specialize_masked_surface(&device, None, variant, &[], identity, |_| {
            masked_descriptor.clone()
        })
        .unwrap()
        .id();
    assert_ne!(
        opaque, masked,
        "a different entry point/layout is a different program"
    );
    assert_eq!(
        masked,
        cache
            .specialize_masked_surface(&device, None, variant, &[], identity, |_| masked_descriptor
                .clone())
            .unwrap()
            .id()
    );
    let mut changed = identity.clone();
    changed.binding_layout_digest[0] ^= 1;
    assert_ne!(
        masked,
        cache
            .specialize_masked_surface(&device, None, variant, &[], &changed, |_| masked_descriptor
                .clone())
            .unwrap()
            .id()
    );
    cache.clear(&device);
}

#[test]
fn masked_surface_recipe_checks_original_frozen_selection_before_lowering() {
    let (device, provider, variant) = fixture();
    let mut cache = MeshPipelineSpecializer::new();
    let pass = PassDescriptor {
        role: PassRole::Surface,
        execution_family: variant.execution_family,
        response_module_id: variant.response_module_id,
        permutation_index: variant.permutation_index,
        fallback_permutation: None,
        render_phase: crate::RenderPhase::Opaque,
        draw: None,
        sort_class: PassDescriptorClass::SURFACE,
        shader_package: Some(ShaderPackageIdentity {
            feature_id: FeatureId(12),
            variant_id: VariantId(7),
            package_id: ShaderPackageId::new("masked-frozen-parent-test"),
            binding_digest: ArtifactDigest([1; 32]),
            selection_digest: ArtifactDigest([2; 32]),
            checked_permutation_index: PermutationIndex::ZERO,
        }),
    };
    let build = |variant: &MeshPipelineKey| {
        provider
            .masked_feedback_descriptor(variant, false, false)
            .unwrap()
    };
    let identity = provider.masked_feedback_identity().unwrap();
    let good = cache
        .specialize_masked_surface(&device, Some(&pass), variant, &[], identity, build)
        .unwrap()
        .id();
    let mut stale = pass;
    stale.shader_package.as_mut().unwrap().selection_digest = ArtifactDigest([3; 32]);
    assert!(cache
        .specialize_masked_surface(&device, Some(&stale), variant, &[], identity, build)
        .is_err());
    let mismatch = MeshPipelineKey {
        response_module_id: ModuleId(999),
        ..variant
    };
    assert!(cache
        .specialize_masked_surface(&device, Some(&pass), mismatch, &[], identity, |_| panic!(
            "invalid provenance must fail before descriptor creation"
        ))
        .is_err());
    assert_eq!(
        good,
        cache
            .specialize_masked_surface(&device, Some(&pass), variant, &[], identity, build)
            .unwrap()
            .id()
    );
    let other_module = ModuleId(998);
    cache.register_response_module(other_module, PermutationSpace::try_new([2]).unwrap(), None);
    let other_variant = MeshPipelineKey {
        response_module_id: other_module,
        permutation_index: PermutationIndex::ZERO,
        ..variant
    };
    let mut other_pass = pass;
    other_pass.response_module_id = other_module;
    other_pass.shader_package.as_mut().unwrap().package_id =
        ShaderPackageId::new("masked-frozen-other-parent");
    assert_eq!(
        good,
        cache
            .specialize_masked_surface(
                &device,
                Some(&other_pass),
                other_variant,
                &[],
                identity,
                build
            )
            .unwrap()
            .id(),
        "independently validated material packages share the same host raster recipe"
    );
    cache.clear(&device);
}
