// Layout contracts for the composite lane's environment reflection provider.
//
// The provider spends five group-0 slots (two cubes, one sampler, the DFG
// lookup table and a 16-byte uniform). None of them may be a storage buffer:
// the row form already sits exactly on the portability floor of eight, and the
// bindless form only buys its ninth slot when the adapter opts in. These tests
// are the CPU half of that budget; the GPU half is the dispatch in
// `lighting_reflection_gpu.rs`.

use super::{
    composite_shader_source_for_test, composite_static_layout_descriptor,
    composite_storage_buffer_count, COMPOSITE_STORAGE_BUFFER_LIMIT,
};
use crate::reflection::composite::{ReflectionUniforms, REFLECTION_SAMPLING_WGSL};
use crate::reflection::{
    DFG_LUT_BINDING, ENV_CUBE_BINDING, ENV_SAMPLER_BINDING, IRRADIANCE_CUBE_BINDING,
    REFLECTION_UNIFORM_BINDING, REFLECTION_UNIFORM_BYTES,
};
use prism_render_driver::{
    BindingType, BufferBindingType, SamplerBindingType, ShaderStages, TextureViewDimension,
};

/// Every reflection slot the composite static group must declare.
const REFLECTION_SLOTS: [u32; 5] = [
    ENV_CUBE_BINDING,
    IRRADIANCE_CUBE_BINDING,
    ENV_SAMPLER_BINDING,
    DFG_LUT_BINDING,
    REFLECTION_UNIFORM_BINDING,
];

fn entry(binding: u32) -> prism_render_driver::BindGroupLayoutEntry {
    composite_static_layout_descriptor()
        .entries
        .into_iter()
        .find(|entry| entry.binding == binding)
        .unwrap_or_else(|| panic!("binding {binding} missing from the composite static group"))
}

#[test]
fn the_reflection_slots_are_declared_once_each_and_never_storage() {
    let descriptor = composite_static_layout_descriptor();
    let mut seen = Vec::new();
    for entry in &descriptor.entries {
        assert!(
            !seen.contains(&entry.binding),
            "binding {} is declared twice",
            entry.binding
        );
        seen.push(entry.binding);
        if REFLECTION_SLOTS.contains(&entry.binding) {
            assert!(
                !matches!(
                    entry.ty,
                    BindingType::Buffer {
                        ty: BufferBindingType::Storage { .. },
                        ..
                    }
                ),
                "reflection binding {} must not spend a storage slot",
                entry.binding
            );
            assert_eq!(
                entry.visibility,
                ShaderStages::COMPUTE,
                "reflection binding {} is composite-only",
                entry.binding
            );
        }
    }
}

#[test]
fn the_environment_and_irradiance_cubes_are_filterable_cube_textures() {
    for binding in [ENV_CUBE_BINDING, IRRADIANCE_CUBE_BINDING] {
        match entry(binding).ty {
            BindingType::Texture {
                sample_type,
                view_dimension,
                multisampled,
            } => {
                assert_eq!(sample_type, prism_render_driver::TextureSampleType::Float);
                assert_eq!(view_dimension, TextureViewDimension::Cube);
                assert!(!multisampled);
            }
            other => panic!("binding {binding} is {other:?}, expected a cube texture"),
        }
    }
}

#[test]
fn the_dfg_lookup_table_is_a_filterable_2d_texture() {
    match entry(DFG_LUT_BINDING).ty {
        BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        } => {
            assert_eq!(sample_type, prism_render_driver::TextureSampleType::Float);
            assert_eq!(view_dimension, TextureViewDimension::D2);
            assert!(!multisampled);
        }
        other => panic!("the DFG slot is {other:?}, expected a 2d texture"),
    }
}

#[test]
fn the_sampler_filters_and_the_uniform_matches_the_uploaded_record() {
    assert_eq!(
        entry(ENV_SAMPLER_BINDING).ty,
        BindingType::Sampler(SamplerBindingType::Filtering),
        "mip-chained environment lookups need a filtering sampler"
    );
    match entry(REFLECTION_UNIFORM_BINDING).ty {
        BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size,
        } => {
            assert_eq!(ty, BufferBindingType::Uniform);
            assert!(!has_dynamic_offset);
            assert_eq!(min_binding_size, Some(REFLECTION_UNIFORM_BYTES));
        }
        other => panic!("the uniform slot is {other:?}, expected a uniform buffer"),
    }
    assert_eq!(
        ReflectionUniforms::absent().to_bytes().len() as u64,
        REFLECTION_UNIFORM_BYTES,
        "the declared uniform size must match the value the lane uploads"
    );
}

#[test]
fn the_reflection_slots_leave_the_storage_budget_at_eight_and_nine() {
    assert_eq!(composite_storage_buffer_count(false), 8);
    assert_eq!(composite_storage_buffer_count(true), 9);
    assert_eq!(COMPOSITE_STORAGE_BUFFER_LIMIT, 8);
}

#[test]
fn the_composite_shader_links_the_reflection_provider() {
    let source = composite_shader_source_for_test();
    assert!(
        source.contains("composite_environment_reflection"),
        "the composite shader must link the reflection provider entry point"
    );
    assert!(
        source.contains(REFLECTION_SAMPLING_WGSL.trim_start()),
        "the composite shader must embed the provider's bindings and helpers verbatim"
    );
    for binding in REFLECTION_SLOTS {
        assert!(
            source.contains(&format!("@binding({binding})")),
            "the composite shader must declare @binding({binding})"
        );
    }
}
