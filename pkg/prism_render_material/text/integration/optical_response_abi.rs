//! Shader-local payload mirrors must evolve together with the common link ABI.

use super::wesl_fields;

/// Shader linking strips the common optical declarations from GI's variant
/// section, so its retained struct must expose exactly the same new fields.
#[test]
fn gi_optical_sample_and_parameter_mirrors_match_the_canonical_link() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    let source = std::fs::read_to_string(
        root.join("prism_render_app/src/shaders/native_gi_material_evaluator.wesl"),
    )
    .unwrap();
    assert_eq!(
        wesl_fields(
            prism_render_material::OPTICAL_RESPONSE_ABI,
            "RegisteredLayerSample"
        ),
        wesl_fields(&source, "RegisteredLayerSample")
    );
    let canonical = prism_render_material::response_source::RESPONSE_FUNCTION_ABI;
    assert_eq!(
        wesl_fields(canonical, "RegisteredParameters"),
        wesl_fields(&source, "RegisteredParameters")
    );
    let parameters = wesl_fields(canonical, "RegisteredParameters");
    for field in prism_render_material::SURFACE_FIELDS {
        let expected = match field.storage_type {
            "f32" => "f32",
            "vec4f" => "vec4<f32>",
            other => panic!("unhandled parameter blend type {other}"),
        };
        assert!(
            parameters
                .iter()
                .any(|(name, ty)| name == field.surface_field && ty == expected),
            "parameter blend payload lost {} or changed its type",
            field.surface_field
        );
    }
}
