#![allow(missing_docs, reason = "integration tests are self-describing")]

use std::collections::BTreeSet;

use prism_render_material::instance::{
    InstanceColorSpace, InstanceInvalidation, InstanceUnit, InstanceValueRange,
};
use prism_render_material::optical::{MediumModel, MediumScattering};
use prism_render_material::spectral::FilmSpectrum;
use prism_render_material::{ClosureSchemaId, OpticalBudget, OpticalNodeId, OpticalOp};
use prism_render_material_authoring::compile_report::{
    CompileBudgetStatus, CompileCapability, CompileDecision, CompileFallback, CompileObservation,
    CompilePath, CompileReportDiagnostic, CompileReportDiagnosticCode, CompileReportEdge,
    CompileReportProfile, CompileResource, COMPILE_REPORT_VERSION,
};
use prism_render_material_authoring::*;

fn surface(schema: u64, hash: u64) -> SurfaceIdentity {
    SurfaceIdentity::new(ClosureSchemaId::new(schema), hash).expect("valid surface identity")
}

fn layer(
    id: &str,
    schema: u64,
    hash: u64,
    eta_a: f32,
    eta_b: f32,
    absorption: [f32; 3],
    thickness: f32,
) -> LayerSpec {
    LayerSpec::new(
        id,
        surface(schema, hash),
        eta_a,
        eta_b,
        absorption,
        thickness,
    )
    .expect("valid layer spec")
}

fn ids(stack: &LayerStack) -> Vec<&str> {
    stack.layers().iter().map(LayerSpec::id).collect()
}

/// `coat` is the topmost layer over `base`, which sits on the substrate.
fn two_layer_stack() -> LayerStack {
    let mut stack =
        LayerStack::new("stack", "material", surface(4, 10)).expect("valid empty stack");
    stack
        .add_bottom_layer(layer("base", 4, 12, 1.5, 1.0, [0.0; 3], 0.0))
        .expect("add base");
    stack
        .add_top_layer(layer("coat", 4, 11, 1.0, 1.5, [0.1, 0.2, 0.3], 0.25))
        .expect("add coat");
    stack
}

fn profile(
    capabilities: &[CompileCapability],
    schemas: &[u64],
    optical_budget: OpticalBudget,
) -> CompileReportProfile {
    let mut profile = CompileReportProfile::new("target/test", optical_budget);
    profile.capabilities = capabilities.iter().copied().collect();
    profile.schemas = schemas
        .iter()
        .map(|schema| ClosureSchemaId::new(*schema))
        .collect();
    profile
}

fn capable_profile(schemas: &[u64]) -> CompileReportProfile {
    profile(
        &[
            CompileCapability::StaticOpticalProgram,
            CompileCapability::OrderedLayer,
            CompileCapability::RuntimeOpticalParameters,
        ],
        schemas,
        OpticalBudget::default(),
    )
}

fn node_index(report: &CompileReport, id: OpticalNodeId) -> usize {
    report
        .nodes
        .iter()
        .position(|node| node.source.node == id)
        .expect("node present in report")
}

fn diagnostic<'a>(
    diagnostics: &'a [CompileReportDiagnostic],
    code: CompileReportDiagnosticCode,
) -> &'a CompileReportDiagnostic {
    diagnostics
        .iter()
        .find(|item| item.code == code)
        .unwrap_or_else(|| panic!("missing diagnostic {code:?}"))
}

#[test]
fn parameter_descriptors_expose_units_color_space_ranges_and_dynamic_flags() {
    let eta = LayerParameter::InterfaceEtaA.descriptor();
    assert_eq!(eta.parameter, LayerParameter::InterfaceEtaA);
    assert_eq!(eta.materialx_type, "float");
    assert_eq!(eta.unit, InstanceUnit::Unitless);
    assert_eq!(eta.color_space, InstanceColorSpace::NonColor);
    assert_eq!(
        eta.range,
        Some(InstanceValueRange {
            min: f32::MIN_POSITIVE,
            max: f32::MAX,
        })
    );
    assert!(eta.dynamic);
    assert!(!eta.affects_permutation);
    assert!(eta.invalidation.contains(InstanceInvalidation::PARAMETERS));
    assert!(eta
        .invalidation
        .contains(InstanceInvalidation::SHADING_CACHE));
    assert!(eta
        .invalidation
        .contains(InstanceInvalidation::TEMPORAL_HISTORY));
    assert!(!eta.invalidation.contains(InstanceInvalidation::RESOURCES));
    assert_eq!(
        eta.invalidation,
        InstanceInvalidation::PARAMETERS
            .union(InstanceInvalidation::SHADING_CACHE)
            .union(InstanceInvalidation::TEMPORAL_HISTORY)
    );

    let eta_b = LayerParameter::InterfaceEtaB.descriptor();
    assert_eq!(eta_b.parameter, LayerParameter::InterfaceEtaB);
    assert_eq!(eta_b.range, eta.range);

    let roughness = LayerParameter::InterfaceRoughness.descriptor();
    assert_eq!(roughness.parameter, LayerParameter::InterfaceRoughness);
    assert_eq!(roughness.materialx_type, "float");
    assert_eq!(roughness.unit, InstanceUnit::Unitless);
    assert_eq!(roughness.color_space, InstanceColorSpace::NonColor);
    assert_eq!(
        roughness.range,
        Some(InstanceValueRange {
            min: 0.0,
            max: 1.0,
        })
    );
    assert!(roughness.dynamic);
    assert!(!roughness.affects_permutation);
    assert_eq!(
        roughness.invalidation,
        InstanceInvalidation::PARAMETERS
            .union(InstanceInvalidation::SHADING_CACHE)
            .union(InstanceInvalidation::TEMPORAL_HISTORY)
    );
    assert!(!roughness.invalidation.contains(InstanceInvalidation::RESOURCES));

    let absorption = LayerParameter::MediumAbsorption.descriptor();
    assert_eq!(absorption.parameter, LayerParameter::MediumAbsorption);
    assert_eq!(absorption.materialx_type, "color3");
    assert_eq!(absorption.unit, InstanceUnit::InverseSceneLength);
    assert_eq!(absorption.color_space, InstanceColorSpace::LinearSrgb);
    assert_eq!(
        absorption.range,
        Some(InstanceValueRange {
            min: 0.0,
            max: f32::MAX,
        })
    );
    assert!(absorption.dynamic);
    assert!(!absorption.affects_permutation);

    let thickness = LayerParameter::MediumThickness.descriptor();
    assert_eq!(thickness.parameter, LayerParameter::MediumThickness);
    assert_eq!(thickness.materialx_type, "float");
    assert_eq!(thickness.unit, InstanceUnit::SceneLength);
    assert_eq!(thickness.color_space, InstanceColorSpace::NonColor);
    assert_eq!(
        thickness.range,
        Some(InstanceValueRange {
            min: 0.0,
            max: f32::MAX,
        })
    );
    assert!(thickness.dynamic);
    assert!(!thickness.affects_permutation);

    for parameter in [
        LayerParameter::SurfaceSchema,
        LayerParameter::SurfaceContentHash,
    ] {
        let descriptor = parameter.descriptor();
        assert_eq!(descriptor.parameter, parameter);
        assert_eq!(descriptor.materialx_type, "string");
        assert_eq!(descriptor.unit, InstanceUnit::Unitless);
        assert_eq!(descriptor.color_space, InstanceColorSpace::NonColor);
        assert_eq!(descriptor.range, None);
        assert!(!descriptor.dynamic);
        assert!(descriptor.affects_permutation);
        assert!(descriptor
            .invalidation
            .contains(InstanceInvalidation::PARAMETERS));
        assert!(descriptor
            .invalidation
            .contains(InstanceInvalidation::RESOURCES));
        assert!(descriptor
            .invalidation
            .contains(InstanceInvalidation::SHADING_CACHE));
        assert!(descriptor
            .invalidation
            .contains(InstanceInvalidation::TEMPORAL_HISTORY));
    }

    // Descriptor metadata, kind predicates and names are self-consistent.
    assert_eq!(LayerParameter::ALL.len(), 17);
    let names: BTreeSet<_> = LayerParameter::ALL.iter().map(|p| p.name()).collect();
    assert_eq!(names.len(), LayerParameter::ALL.len());
    for parameter in LayerParameter::ALL {
        let descriptor = parameter.descriptor();
        assert_eq!(descriptor.parameter, parameter);
        assert_eq!(descriptor.dynamic, parameter.is_dynamic());
        assert_eq!(
            descriptor.affects_permutation,
            parameter.affects_permutation()
        );
        assert_eq!(parameter.is_dynamic(), !parameter.affects_permutation());
        assert_eq!(
            descriptor.invalidation,
            if parameter.is_dynamic() {
                InstanceInvalidation::PARAMETERS
                    .union(InstanceInvalidation::SHADING_CACHE)
                    .union(InstanceInvalidation::TEMPORAL_HISTORY)
            } else {
                InstanceInvalidation::PARAMETERS
                    .union(InstanceInvalidation::RESOURCES)
                    .union(InstanceInvalidation::SHADING_CACHE)
                    .union(InstanceInvalidation::TEMPORAL_HISTORY)
            }
        );
    }
    assert_eq!(LayerParameter::SurfaceSchema.name(), "surface_schema");
    assert_eq!(
        LayerParameter::SurfaceContentHash.name(),
        "surface_content_hash"
    );
    assert_eq!(LayerParameter::InterfaceEtaA.name(), "interface_eta_a");
    assert_eq!(LayerParameter::InterfaceEtaB.name(), "interface_eta_b");
    assert_eq!(
        LayerParameter::InterfaceRoughness.name(),
        "interface_roughness"
    );
    assert_eq!(LayerParameter::MediumAbsorption.name(), "medium_absorption");
    assert_eq!(LayerParameter::MediumThickness.name(), "medium_thickness");
    assert_eq!(
        LayerParameter::InterfaceAnisotropy.name(),
        "interface_anisotropy"
    );
    assert_eq!(
        LayerParameter::InterfaceRotation.name(),
        "interface_rotation"
    );
    // Both anisotropy parameters are static: they change the emitted lobe, so
    // they belong to the permutation-invalidating set, not to the runtime
    // override catalogue.
    for parameter in [
        LayerParameter::InterfaceAnisotropy,
        LayerParameter::InterfaceRotation,
    ] {
        let descriptor = parameter.descriptor();
        assert_eq!(descriptor.materialx_type, "float");
        assert!(!descriptor.dynamic);
        assert!(descriptor.affects_permutation);
    }
    assert_eq!(
        LayerParameter::ALL
            .iter()
            .filter(|parameter| parameter.is_dynamic())
            .count(),
        6
    );
    assert_eq!(
        LayerParameter::MediumAnisotropy.name(),
        "medium_anisotropy"
    );
    // Phase anisotropy is baked into the emitted `layer_sct` register through
    // forward delta scaling, so it is static like the glint and fibre pairs.
    let anisotropy = LayerParameter::MediumAnisotropy.descriptor();
    assert_eq!(anisotropy.materialx_type, "float");
    assert!(!anisotropy.dynamic);
    assert!(anisotropy.affects_permutation);
    assert_eq!(anisotropy.range, Some(InstanceValueRange { min: -0.99, max: 0.99 }));
}

#[test]
fn edit_operations_preserve_top_to_bottom_order_and_reject_invalid_indexes_or_ids() {
    let mut stack =
        LayerStack::new("stack", "material", surface(4, 10)).expect("valid empty stack");
    assert_eq!(stack.layer_count(), 0);
    assert_eq!(stack.layers(), &[]);

    stack
        .add_bottom_layer(layer("a", 4, 1, 1.0, 1.5, [0.0; 3], 0.1))
        .unwrap();
    stack
        .add_top_layer(layer("b", 4, 2, 1.2, 1.4, [0.1, 0.0, 0.0], 0.2))
        .unwrap();
    assert_eq!(ids(&stack), ["b", "a"]);

    // Inserting at an interior index keeps the remaining relative order.
    stack
        .insert_layer(1, layer("c", 4, 3, 1.3, 1.3, [0.0, 0.1, 0.0], 0.3))
        .unwrap();
    assert_eq!(ids(&stack), ["b", "c", "a"]);
    assert_eq!(stack.layer_count(), 3);
    assert_eq!(stack.layer_index("c"), Some(1));
    assert_eq!(stack.layer_index("missing"), None);
    assert_eq!(stack.layer("c").unwrap().id(), "c");

    // Appending at index == len is equivalent to add_bottom_layer.
    stack
        .insert_layer(3, layer("d", 4, 4, 1.4, 1.2, [0.0, 0.0, 0.1], 0.4))
        .unwrap();
    assert_eq!(ids(&stack), ["b", "c", "a", "d"]);

    stack.swap_layers(0, 3).unwrap();
    assert_eq!(ids(&stack), ["d", "c", "a", "b"]);

    stack.move_layer(0, 3).unwrap();
    assert_eq!(ids(&stack), ["c", "a", "b", "d"]);
    stack.move_layer(3, 1).unwrap();
    assert_eq!(ids(&stack), ["c", "d", "a", "b"]);
    stack.move_layer(2, 2).unwrap();
    assert_eq!(ids(&stack), ["c", "d", "a", "b"]);

    let removed = stack.remove_layer("a").unwrap();
    assert_eq!(removed.id(), "a");
    assert_eq!(ids(&stack), ["c", "d", "b"]);

    // Unknown ids and out-of-range indexes are explicit and leave state intact.
    assert!(matches!(
        stack.remove_layer("missing"),
        Err(LayerStackError::UnknownLayer(id)) if id == "missing"
    ));
    assert!(matches!(
        stack.insert_layer(4, layer("x", 4, 5, 1.0, 1.5, [0.0; 3], 0.1)),
        Err(LayerStackError::InvalidIndex { index: 4, len: 3 })
    ));
    assert!(matches!(
        stack.swap_layers(0, 3),
        Err(LayerStackError::InvalidIndex { index: 3, len: 3 })
    ));
    assert!(matches!(
        stack.move_layer(3, 0),
        Err(LayerStackError::InvalidIndex { index: 3, len: 3 })
    ));
    assert!(matches!(
        stack.parameter("missing", LayerParameter::InterfaceEtaA),
        Err(LayerStackError::UnknownLayer(id)) if id == "missing"
    ));
    assert_eq!(ids(&stack), ["c", "d", "b"]);

    // Duplicate layer ids are rejected without changing order.
    assert!(matches!(
        stack.add_top_layer(layer("c", 4, 9, 1.0, 1.5, [0.0; 3], 0.1)),
        Err(LayerStackError::DuplicateLayer(id)) if id == "c"
    ));
    assert!(matches!(
        stack.insert_layer(0, layer("b", 4, 9, 1.0, 1.5, [0.0; 3], 0.1)),
        Err(LayerStackError::DuplicateLayer(id)) if id == "b"
    ));
    assert_eq!(ids(&stack), ["c", "d", "b"]);

    // Identity rules for layers, stacks, graphs and the reserved substrate id.
    let good_surface = surface(4, 10);
    let bad_identity = |result: Result<LayerSpec, LayerStackError>, field: &str| {
        assert!(
            matches!(result, Err(LayerStackError::InvalidIdentity { field: actual, .. }) if actual == field),
            "expected invalid {field}"
        );
    };
    bad_identity(
        LayerSpec::new("", good_surface, 1.0, 1.5, [0.0; 3], 0.1),
        "layer id",
    );
    bad_identity(
        LayerSpec::new("bad id", good_surface, 1.0, 1.5, [0.0; 3], 0.1),
        "layer id",
    );
    bad_identity(
        LayerSpec::new("-lay-er", good_surface, 1.0, 1.5, [0.0; 3], 0.1),
        "layer id",
    );
    bad_identity(
        LayerSpec::new("substrate", good_surface, 1.0, 1.5, [0.0; 3], 0.1),
        "layer id",
    );
    assert!(matches!(
        LayerStack::new("", "material", good_surface),
        Err(LayerStackError::InvalidIdentity {
            field: "stack name",
            ..
        })
    ));
    assert!(matches!(
        LayerStack::new("stack", "bad/graph", good_surface),
        Err(LayerStackError::InvalidIdentity {
            field: "graph name",
            ..
        })
    ));
    assert!(matches!(
        LayerStack::new("stack", "material", good_surface)
            .and_then(|mut s| { s.set_substrate(surface(4, 10)) }),
        Ok(())
    ));
    assert!(matches!(
        SurfaceIdentity::new(ClosureSchemaId::new(0), 0),
        Err(LayerStackError::InvalidValue {
            parameter: LayerParameter::SurfaceSchema,
            ..
        })
    ));

    stack.validate().unwrap();
}

#[test]
fn parameter_edits_validate_unit_range_kind_and_leave_state_on_failure() {
    let mut stack = two_layer_stack();

    stack
        .set_parameter(
            "coat",
            LayerParameter::InterfaceEtaA,
            LayerParameterValue::Scalar(1.33),
        )
        .unwrap();
    assert_eq!(
        stack
            .parameter("coat", LayerParameter::InterfaceEtaA)
            .unwrap(),
        LayerParameterValue::Scalar(1.33)
    );
    // Editing one parameter never disturbs its sibling.
    assert_eq!(
        stack
            .parameter("coat", LayerParameter::InterfaceEtaB)
            .unwrap(),
        LayerParameterValue::Scalar(1.5)
    );

    // Zero thickness and zero absorption are valid boundary values.
    stack
        .set_parameter(
            "coat",
            LayerParameter::MediumThickness,
            LayerParameterValue::Scalar(0.0),
        )
        .unwrap();
    stack
        .set_parameter(
            "coat",
            LayerParameter::MediumAbsorption,
            LayerParameterValue::Color([0.0, 0.25, 0.5]),
        )
        .unwrap();
    assert_eq!(
        stack
            .parameter("coat", LayerParameter::MediumAbsorption)
            .unwrap(),
        LayerParameterValue::Color([0.0, 0.25, 0.5])
    );

    // Static surface parameters are edited through the same API.
    stack
        .set_parameter(
            "coat",
            LayerParameter::SurfaceContentHash,
            LayerParameterValue::ContentHash(0),
        )
        .unwrap();
    assert_eq!(
        stack
            .parameter("coat", LayerParameter::SurfaceContentHash)
            .unwrap(),
        LayerParameterValue::ContentHash(0)
    );
    assert_eq!(stack.layer("coat").unwrap().surface().content_hash(), 0);
    stack
        .set_parameter(
            "coat",
            LayerParameter::SurfaceSchema,
            LayerParameterValue::Schema(ClosureSchemaId::new(5)),
        )
        .unwrap();
    assert_eq!(
        stack
            .parameter("coat", LayerParameter::SurfaceSchema)
            .unwrap(),
        LayerParameterValue::Schema(ClosureSchemaId::new(5))
    );
    assert_eq!(stack.layer("coat").unwrap().surface().schema().get(), 5);

    // Out-of-range / non-finite interface IOR values are rejected.
    for value in [
        0.0f32,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE / 2.0,
    ] {
        let error = stack
            .set_parameter(
                "coat",
                LayerParameter::InterfaceEtaA,
                LayerParameterValue::Scalar(value),
            )
            .unwrap_err();
        assert!(
            matches!(
                error,
                LayerStackError::InvalidValue {
                    parameter: LayerParameter::InterfaceEtaA,
                    ..
                }
            ),
            "unexpected error for {value}: {error:?}"
        );
        let text = error.to_string();
        assert!(text.contains("interface_eta_a"), "{text}");
        assert!(text.contains("Unitless"), "{text}");
        assert!(
            text.contains("greater than 0") || text.contains("must be finite"),
            "{text}"
        );
    }
    assert_eq!(
        stack
            .parameter("coat", LayerParameter::InterfaceEtaA)
            .unwrap(),
        LayerParameterValue::Scalar(1.33)
    );

    // Thickness uses scene length and may be zero but never negative or non-finite.
    for value in [-0.1f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = stack
            .set_parameter(
                "coat",
                LayerParameter::MediumThickness,
                LayerParameterValue::Scalar(value),
            )
            .unwrap_err();
        assert!(
            matches!(
                error,
                LayerStackError::InvalidValue {
                    parameter: LayerParameter::MediumThickness,
                    ..
                }
            ),
            "unexpected error for {value}: {error:?}"
        );
        assert!(error.to_string().contains("SceneLength"), "{error}");
    }
    assert_eq!(
        stack
            .parameter("coat", LayerParameter::MediumThickness)
            .unwrap(),
        LayerParameterValue::Scalar(0.0)
    );

    // Absorption is a linear-sRGB inverse-scene-length color; components are validated individually.
    for color in [
        [-0.01, 0.0, 0.0],
        [0.0, f32::NAN, 0.0],
        [0.0, 0.0, f32::INFINITY],
        [0.0, 0.0, f32::NEG_INFINITY],
    ] {
        let error = stack
            .set_parameter(
                "coat",
                LayerParameter::MediumAbsorption,
                LayerParameterValue::Color(color),
            )
            .unwrap_err();
        assert!(
            matches!(
                error,
                LayerStackError::InvalidValue {
                    parameter: LayerParameter::MediumAbsorption,
                    ..
                }
            ),
            "unexpected error for {color:?}: {error:?}"
        );
        let text = error.to_string();
        assert!(text.contains("component"), "{text}");
        assert!(text.contains("InverseSceneLength"), "{text}");
        assert!(text.contains("LinearSrgb"), "{text}");
    }
    assert_eq!(
        stack
            .parameter("coat", LayerParameter::MediumAbsorption)
            .unwrap(),
        LayerParameterValue::Color([0.0, 0.25, 0.5])
    );

    // Schema identity zero is never a valid terminal schema.
    let error = stack
        .set_parameter(
            "coat",
            LayerParameter::SurfaceSchema,
            LayerParameterValue::Schema(ClosureSchemaId::new(0)),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        LayerStackError::InvalidValue {
            parameter: LayerParameter::SurfaceSchema,
            ..
        }
    ));
    assert_eq!(stack.layer("coat").unwrap().surface().schema().get(), 5);

    // Value kinds are checked against the parameter's declared MaterialX type.
    assert!(matches!(
        stack.set_parameter(
            "coat",
            LayerParameter::MediumAbsorption,
            LayerParameterValue::Scalar(1.0),
        ),
        Err(LayerStackError::MismatchedValue {
            parameter: LayerParameter::MediumAbsorption,
            expected: "color",
            actual: "scalar",
        })
    ));
    assert!(matches!(
        stack.set_parameter(
            "coat",
            LayerParameter::MediumThickness,
            LayerParameterValue::Color([0.0; 3]),
        ),
        Err(LayerStackError::MismatchedValue {
            parameter: LayerParameter::MediumThickness,
            expected: "scalar",
            actual: "color",
        })
    ));
    assert!(matches!(
        stack.set_parameter(
            "coat",
            LayerParameter::InterfaceEtaA,
            LayerParameterValue::Schema(ClosureSchemaId::new(4)),
        ),
        Err(LayerStackError::MismatchedValue {
            parameter: LayerParameter::InterfaceEtaA,
            expected: "scalar",
            actual: "schema",
        })
    ));
    assert!(matches!(
        stack.set_parameter(
            "coat",
            LayerParameter::SurfaceSchema,
            LayerParameterValue::ContentHash(1),
        ),
        Err(LayerStackError::MismatchedValue {
            parameter: LayerParameter::SurfaceSchema,
            expected: "schema",
            actual: "content hash",
        })
    ));
    assert!(matches!(
        stack.set_parameter(
            "coat",
            LayerParameter::SurfaceContentHash,
            LayerParameterValue::Scalar(1.0),
        ),
        Err(LayerStackError::MismatchedValue {
            parameter: LayerParameter::SurfaceContentHash,
            expected: "content hash",
            actual: "scalar",
        })
    ));
    assert!(matches!(
        stack.set_parameter(
            "missing",
            LayerParameter::InterfaceEtaA,
            LayerParameterValue::Scalar(1.0),
        ),
        Err(LayerStackError::UnknownLayer(id)) if id == "missing"
    ));

    stack.validate().unwrap();
}

#[test]
fn xml_roundtrip_preserves_layer_order_and_every_parameter() {
    let stack = two_layer_stack();
    assert_eq!(ids(&stack), ["coat", "base"]);
    assert_eq!(stack.name(), "stack");
    assert_eq!(stack.graph(), "material");
    assert_eq!(stack.substrate().schema().get(), 4);
    assert_eq!(stack.substrate().content_hash(), 10);
    assert_eq!(stack.layer("coat").unwrap().interface(), (1.0, 1.5));
    assert_eq!(
        stack.layer("coat").unwrap().medium(),
        ([0.1, 0.2, 0.3], 0.25)
    );
    assert_eq!(stack.layer("base").unwrap().interface(), (1.5, 1.0));
    assert_eq!(stack.layer("base").unwrap().medium(), ([0.0; 3], 0.0));

    let xml = stack.to_xml().unwrap();
    assert!(xml.contains("<materialx"));
    assert!(xml.contains("prism_layer_stack"));
    // Top layer is serialized before the layer below it.
    let coat_name = xml.find("name=\"coat\"").expect("coat in xml");
    let base_name = xml.find("name=\"base\"").expect("base in xml");
    let substrate_input = xml
        .find("name=\"substrate_schema\"")
        .expect("substrate input in xml");
    assert!(coat_name < base_name);
    assert!(substrate_input < coat_name);

    let restored = LayerStack::from_xml(&xml).unwrap();
    assert_eq!(restored, stack);
    assert_eq!(ids(&restored), ["coat", "base"]);
    assert_eq!(restored.substrate(), stack.substrate());
    for (original, parsed) in stack.layers().iter().zip(restored.layers()) {
        assert_eq!(parsed.id(), original.id());
        assert_eq!(parsed.surface(), original.surface());
        assert_eq!(parsed.interface(), original.interface());
        assert_eq!(parsed.medium(), original.medium());
        for parameter in LayerParameter::ALL {
            assert_eq!(
                parsed.parameter(parameter).unwrap(),
                original.parameter(parameter).unwrap()
            );
        }
    }
    // Serialization is canonical and deterministic.
    assert_eq!(restored.to_xml().unwrap(), xml);

    // A reordered and edited stack also survives a full import/export cycle.
    let mut edited = stack.clone();
    edited.swap_layers(0, 1).unwrap();
    assert_eq!(ids(&edited), ["base", "coat"]);
    edited
        .set_parameter(
            "coat",
            LayerParameter::MediumAbsorption,
            LayerParameterValue::Color([0.75, 0.5, 0.25]),
        )
        .unwrap();
    edited
        .set_parameter(
            "coat",
            LayerParameter::MediumThickness,
            LayerParameterValue::Scalar(0.125),
        )
        .unwrap();
    edited
        .set_parameter(
            "base",
            LayerParameter::InterfaceEtaB,
            LayerParameterValue::Scalar(1.75),
        )
        .unwrap();
    edited
        .set_parameter(
            "base",
            LayerParameter::SurfaceContentHash,
            LayerParameterValue::ContentHash(999),
        )
        .unwrap();
    let xml_edited = edited.to_xml().unwrap();
    let restored_edited = LayerStack::from_xml(&xml_edited).unwrap();
    assert_eq!(restored_edited, edited);
    assert_eq!(ids(&restored_edited), ["base", "coat"]);
    assert_eq!(
        restored_edited.layer("base").unwrap().interface(),
        (1.5, 1.75)
    );
    assert_eq!(
        restored_edited
            .layer("base")
            .unwrap()
            .surface()
            .content_hash(),
        999
    );
    assert_eq!(
        restored_edited.layer("coat").unwrap().medium(),
        ([0.75, 0.5, 0.25], 0.125)
    );

    // An empty stack roundtrips with its substrate identity intact.
    let empty = LayerStack::new("empty", "material", surface(7, 42)).unwrap();
    let empty_xml = empty.to_xml().unwrap();
    assert_eq!(LayerStack::from_xml(&empty_xml).unwrap(), empty);

    // Numeric precision: full f32 values roundtrip without textual truncation.
    let mut precise = stack.clone();
    precise
        .set_parameter(
            "coat",
            LayerParameter::InterfaceEtaA,
            LayerParameterValue::Scalar(1.000_000_1),
        )
        .unwrap();
    precise
        .set_parameter(
            "coat",
            LayerParameter::MediumAbsorption,
            LayerParameterValue::Color([1.0e-6, 0.333_333_34, 12_345.678]),
        )
        .unwrap();
    let restored_precise = LayerStack::from_xml(&precise.to_xml().unwrap()).unwrap();
    assert_eq!(restored_precise, precise);
}

#[test]
fn apply_to_document_replaces_one_stack_and_keeps_other_elements() {
    let stack = two_layer_stack();

    // Roundtrip through the shared MaterialX document IR.
    let document = parse_materialx(&stack.to_xml().unwrap()).unwrap();
    assert_eq!(LayerStack::from_document(&document).unwrap(), stack);
    assert_eq!(
        LayerStack::from_document_element(&document.elements[0]).unwrap(),
        stack
    );

    // Applying into a document containing the stack plus foreign elements replaces
    // only the stack, preserves the foreign elements, and exports valid MaterialX.
    let foreign = parse_materialx(
        "<materialx version=\"1.39\"><custom_element name=\"keep\"><input name=\"x\" type=\"float\" value=\"1\" /></custom_element></materialx>",
    )
    .unwrap();
    assert_eq!(foreign.elements.len(), 1);
    let mut document = document;
    document.elements.extend(foreign.elements.clone());

    let mut edited = stack.clone();
    edited.swap_layers(0, 1).unwrap();
    edited.apply_to_document(&mut document).unwrap();
    assert_eq!(document.elements.len(), 2);
    assert_eq!(
        document
            .elements
            .iter()
            .filter(|element| element.category == LAYER_STACK_CATEGORY)
            .count(),
        1
    );
    assert_eq!(LayerStack::from_document(&document).unwrap(), edited);

    let exported = export_materialx(&document);
    assert!(exported.contains("custom_element"));
    let reparsed = parse_materialx(&exported).unwrap();
    assert_eq!(LayerStack::from_document(&reparsed).unwrap(), edited);
    assert!(reparsed
        .elements
        .iter()
        .any(|element| element.category == "custom_element"));

    // Applying into an empty document appends the stack element.
    let mut empty = Document::default();
    stack.apply_to_document(&mut empty).unwrap();
    assert_eq!(empty.elements.len(), 1);
    assert_eq!(empty.elements[0].category, LAYER_STACK_CATEGORY);
    assert_eq!(LayerStack::from_document(&empty).unwrap(), stack);

    // A document with an existing stack named differently still has one stack slot.
    let other = LayerStack::new("other", "material", surface(4, 10)).unwrap();
    let mut other_doc = Document::default();
    other.apply_to_document(&mut other_doc).unwrap();
    stack.apply_to_document(&mut other_doc).unwrap();
    assert_eq!(other_doc.elements.len(), 1);
    assert_eq!(LayerStack::from_document(&other_doc).unwrap(), stack);

    // Zero / duplicate stack elements are explicit errors.
    let missing = parse_materialx("<materialx version=\"1.39\"></materialx>").unwrap();
    assert!(matches!(
        LayerStack::from_document(&missing),
        Err(LayerStackError::MissingStack)
    ));
    let doubled_xml = format!(
        "<materialx version=\"1.39\">{}{}</materialx>",
        strip_root(&stack.to_xml().unwrap()),
        strip_root(&other.to_xml().unwrap()),
    );
    let doubled = parse_materialx(&doubled_xml).unwrap();
    assert_eq!(doubled.elements.len(), 2);
    assert!(matches!(
        LayerStack::from_document(&doubled),
        Err(LayerStackError::MultipleStacks { count: 2 })
    ));
    let mut target = doubled;
    assert!(matches!(
        stack.apply_to_document(&mut target),
        Err(LayerStackError::MultipleStacks { count: 2 })
    ));

    // XML export/parse preserves the element's identity and order.
    let xml = stack.to_xml().unwrap();
    assert_eq!(LayerStack::from_xml(&xml).unwrap(), stack);
}

/// Extracts the inner body of a single-root `<materialx>` wrapper.
fn strip_root(xml: &str) -> String {
    let root = xml.find("<materialx").expect("root open tag");
    let start = xml[root..].find('>').expect("root open tag end") + root + 1;
    let end = xml.rfind("</materialx>").expect("root close tag");
    xml[start..end].to_owned()
}

fn minimal_stack(inner: &str) -> String {
    format!(
        "<materialx version=\"1.39\"><prism_layer_stack {inner}></prism_layer_stack></materialx>"
    )
}

fn stack_body(body: &str) -> String {
    format!(
        "<materialx version=\"1.39\"><prism_layer_stack name=\"s\" graph=\"g\" version=\"1\">{body}</prism_layer_stack></materialx>"
    )
}

#[test]
fn malformed_layer_stack_documents_are_rejected_explicitly() {
    let valid_substrate = "<input name=\"substrate_schema\" type=\"string\" value=\"4\" /><input name=\"substrate_content_hash\" type=\"string\" value=\"10\" />";
    let valid_layer = "<prism_layer name=\"coat\"><input name=\"surface_schema\" type=\"string\" value=\"4\" /><input name=\"surface_content_hash\" type=\"string\" value=\"11\" /><input name=\"interface_eta_a\" type=\"float\" value=\"1\" /><input name=\"interface_eta_b\" type=\"float\" value=\"1.5\" /><input name=\"medium_absorption\" type=\"color3\" value=\"0.1, 0.2, 0.3\" /><input name=\"medium_thickness\" type=\"float\" value=\"0.25\" /></prism_layer>";

    let malformed = |xml: &str, fragment: &str| {
        let error = LayerStack::from_xml(xml).unwrap_err();
        assert!(
            matches!(error, LayerStackError::MalformedDocument { .. }),
            "expected MalformedDocument for fragment '{fragment}', got {error:?}"
        );
        let text = error.to_string();
        assert!(
            text.contains(fragment),
            "expected error text to contain '{fragment}', got: {text}"
        );
    };

    // Not well-formed XML.
    assert!(matches!(
        LayerStack::from_xml("<materialx><unclosed>"),
        Err(LayerStackError::InvalidXml(_))
    ));

    // Root / version contract.
    malformed(
        "<materialx version=\"1.39\"><prism_layer_stack name=\"s\" graph=\"g\"></prism_layer_stack></materialx>",
        "version attribute",
    );
    malformed(
        &minimal_stack("name=\"s\" graph=\"g\" version=\"2\""),
        "unsupported layer stack version",
    );
    malformed(
        &minimal_stack("graph=\"g\" version=\"1\""),
        "requires a name attribute",
    );
    malformed(
        &minimal_stack("name=\"s\" version=\"1\""),
        "requires a graph attribute",
    );
    malformed(
        &minimal_stack("name=\"s\" graph=\"g\" version=\"1\" extra=\"x\""),
        "unknown layer stack attribute 'extra'",
    );
    assert!(matches!(
        LayerStack::from_xml("<materialx version=\"1.39\"><other name=\"x\" /></materialx>"),
        Err(LayerStackError::MissingStack)
    ));

    // Unknown children.
    malformed(
        &format!(
            "<materialx version=\"1.39\"><prism_layer_stack name=\"s\" graph=\"g\" version=\"1\">{valid_substrate}<other name=\"x\" /></prism_layer_stack></materialx>"
        ),
        "unexpected child element <other>",
    );

    // Substrate input contract.
    malformed(
        &minimal_stack("name=\"s\" graph=\"g\" version=\"1\""),
        "missing input 'substrate_schema'",
    );
    malformed(
        &stack_body(&format!("{valid_substrate}<prism_layer name=\"coat\" />")),
        "missing input 'surface_schema'",
    );
    malformed(
        &stack_body(&format!("<input name=\"substrate_schema\" type=\"float\" value=\"4\" /><input name=\"substrate_content_hash\" type=\"string\" value=\"10\" />")),
        "must declare type 'string'",
    );
    let duplicate = LayerStack::from_xml(&stack_body(&format!(
        "<input name=\"substrate_schema\" type=\"string\" value=\"4\" /><input name=\"substrate_content_hash\" type=\"string\" value=\"10\" /><input name=\"substrate_schema\" type=\"string\" value=\"4\" />"
    )))
    .unwrap_err();
    assert!(
        matches!(duplicate, LayerStackError::InvalidXml(_)),
        "unexpected error {duplicate:?}"
    );
    assert!(duplicate.to_string().contains("duplicate"), "{duplicate}");
    malformed(
        &stack_body(&format!(
            "{valid_substrate}<input name=\"extra\" type=\"float\" value=\"1\" />"
        )),
        "unknown input 'extra'",
    );

    // Layer input contract.
    malformed(
        &stack_body(&format!("{valid_substrate}<prism_layer name=\"coat\"><input name=\"surface_schema\" type=\"string\" value=\"4\" /></prism_layer>")),
        "missing input 'surface_content_hash'",
    );
    malformed(
        &stack_body(&format!("{valid_substrate}<prism_layer name=\"coat\"><input name=\"surface_schema\" type=\"string\" value=\"4\" /><input name=\"surface_content_hash\" type=\"string\" value=\"11\" /><input name=\"interface_eta_a\" type=\"string\" value=\"1\" /></prism_layer>")),
        "must declare type 'float'",
    );
    let with_extra_attr = valid_layer.replace(
        "<prism_layer name=\"coat\">",
        "<prism_layer name=\"coat\" extra=\"x\">",
    );
    malformed(
        &stack_body(&format!("{valid_substrate}{with_extra_attr}")),
        "unknown layer attribute 'extra'",
    );

    // Layer identity attributes.
    let unnamed_layer = valid_layer.replace(" name=\"coat\"", "");
    malformed(
        &stack_body(&format!("{valid_substrate}{unnamed_layer}")),
        "requires a name attribute",
    );
    malformed(
        &stack_body(&format!(
            "{valid_substrate}<prism_layer name=\"coat\" foo=\"bar\" />"
        )),
        "unknown layer attribute 'foo'",
    );

    // Semantic validation of literal values surfaces as typed errors.
    let duplicated = format!(
        "<materialx version=\"1.39\"><prism_layer_stack name=\"s\" graph=\"g\" version=\"1\">{valid_substrate}{valid_layer}{valid_layer}</prism_layer_stack></materialx>"
    );
    assert!(matches!(
        LayerStack::from_xml(&duplicated),
        Err(LayerStackError::DuplicateLayer(id)) if id == "coat"
    ));

    let zero_ior = valid_layer.replace("value=\"1\"", "value=\"0\"");
    let zero_ior_xml = format!(
        "<materialx version=\"1.39\"><prism_layer_stack name=\"s\" graph=\"g\" version=\"1\">{valid_substrate}{zero_ior}</prism_layer_stack></materialx>"
    );
    let error = LayerStack::from_xml(&zero_ior_xml).unwrap_err();
    assert!(
        matches!(
            error,
            LayerStackError::MalformedDocument { .. } | LayerStackError::InvalidValue { .. }
        ),
        "unexpected error {error:?}"
    );

    let bad_absorption = valid_layer.replace("value=\"0.1, 0.2, 0.3\"", "value=\"0.1, -0.2\"");
    let bad_absorption_xml = format!(
        "<materialx version=\"1.39\"><prism_layer_stack name=\"s\" graph=\"g\" version=\"1\">{valid_substrate}{bad_absorption}</prism_layer_stack></materialx>"
    );
    assert!(LayerStack::from_xml(&bad_absorption_xml).is_err());

    let zero_schema = valid_substrate.replace("value=\"4\"", "value=\"0\"");
    let zero_schema_xml = format!(
        "<materialx version=\"1.39\"><prism_layer_stack name=\"s\" graph=\"g\" version=\"1\">{zero_schema}</prism_layer_stack></materialx>"
    );
    assert!(matches!(
        LayerStack::from_xml(&zero_schema_xml),
        Err(LayerStackError::MalformedDocument { .. })
    ));

    // Valid minimal document still parses (control check).
    let minimal = stack_body(&format!("{valid_substrate}{valid_layer}"));
    let parsed = LayerStack::from_xml(&minimal).unwrap();
    assert_eq!(ids(&parsed), ["coat"]);
    assert_eq!(parsed.substrate(), surface(4, 10));
}

#[test]
fn preview_reports_admitted_layer_stack_fields_for_supported_target() {
    let stack = two_layer_stack();
    let profile = capable_profile(&[4]);
    let preview = stack.preview(&profile);
    assert_eq!(preview.strategy, LayerStackStrategy::KeepAuthored);
    assert!(preview.target_admitted());
    assert!(preview.blocking_diagnostics().is_empty());

    let program = preview.program.as_ref().expect("admitted program");
    assert_eq!(program.hash(), preview.report.topology_hash.unwrap());
    assert_eq!(Some(program.cost()), preview.report.optical_cost);
    assert_eq!(program.nodes().len(), 9);

    let report = &preview.report;
    assert_eq!(report.version, COMPILE_REPORT_VERSION);
    assert_eq!(COMPILE_REPORT_VERSION, 4);
    assert_eq!(report.path, CompilePath::StaticOpticalProgram);
    assert_eq!(report.fallback, None);
    // The preview runs the production bound directional code generator and
    // charges its actual sources and runtime parameter layout.
    assert_eq!(report.decision, CompileDecision::Admitted);
    assert!(report.diagnostics.is_empty());
    let response_source = preview
        .response_source
        .as_deref()
        .expect("preview generated a bound response body");
    let coverage_source = preview
        .coverage_source
        .as_deref()
        .expect("preview generated a bound coverage body");
    assert_eq!(
        report.costs.get(&CompileResource::OpticalSourceBytes),
        Some(&CompileObservation::Known(response_source.len() as u64))
    );
    assert_eq!(
        report.costs.get(&CompileResource::OpticalCoverageSourceBytes),
        Some(&CompileObservation::Known(coverage_source.len() as u64))
    );
    let layout = preview
        .parameter_layout
        .as_ref()
        .expect("preview compiled the runtime parameter layout");
    {
        use prism_render_material::directional_codegen::{
            compile_bound_directional_coverage_body, compile_bound_directional_response_body,
        };
        let program = preview.program.as_ref().expect("admitted program");
        assert!(layout.matches(program));
        assert_eq!(
            response_source,
            compile_bound_directional_response_body(program, layout).unwrap()
        );
        assert_eq!(
            coverage_source,
            compile_bound_directional_coverage_body(program, layout).unwrap()
        );
    }
    assert_eq!(
        report.costs.get(&CompileResource::RuntimeOpticalParameterWords),
        Some(&CompileObservation::Known(u64::from(layout.word_count())))
    );
    assert_eq!(
        report.costs.get(&CompileResource::RuntimeOpticalTerminals),
        Some(&CompileObservation::Known(layout.slots().len() as u64))
    );
    assert!(preview.source_diagnostic.is_none());

    // Layer stack evidence carried by the compile report.
    assert_eq!(
        report.costs.get(&CompileResource::LayerNodes),
        Some(&CompileObservation::Known(2))
    );
    assert_eq!(
        report.costs.get(&CompileResource::TerminalNodes),
        Some(&CompileObservation::Known(3))
    );
    assert_eq!(
        report.costs.get(&CompileResource::OpticalNodes),
        Some(&CompileObservation::Known(9))
    );
    assert_eq!(report.schemas, BTreeSet::from([ClosureSchemaId::new(4)]));
    assert!(report
        .required_capabilities
        .contains(&CompileCapability::StaticOpticalProgram));
    assert!(report
        .required_capabilities
        .contains(&CompileCapability::OrderedLayer));
    assert!(report
        .required_capabilities
        .contains(&CompileCapability::RuntimeOpticalParameters));
    assert_eq!(report.nodes.len(), 9);

    // Layer mapping follows authored top-to-bottom order.
    assert_eq!(preview.layer_nodes.len(), 2);
    assert_eq!(
        preview
            .layer_nodes
            .iter()
            .map(|map| map.layer.as_str())
            .collect::<Vec<_>>(),
        vec!["coat", "base"]
    );
    let top = &preview.layer_nodes[0];
    let bottom = &preview.layer_nodes[1];
    let substrate_node = preview.substrate_node.expect("substrate node");

    // Top layer: coat on base.
    let top_index = node_index(report, top.layer_node);
    let top_node = &report.nodes[top_index];
    assert_eq!(
        top_node.operation,
        OpticalOp::Layer {
            top: top.surface,
            bottom: bottom.layer_node,
            interface: top.interface,
            medium: top.medium,
        }
    );
    assert_eq!(
        top_node.inputs,
        vec![
            CompileReportEdge {
                input: "top",
                node: node_index(report, top.surface),
            },
            CompileReportEdge {
                input: "bottom",
                node: node_index(report, bottom.layer_node),
            },
            CompileReportEdge {
                input: "interface",
                node: node_index(report, top.interface),
            },
            CompileReportEdge {
                input: "medium",
                node: node_index(report, top.medium),
            },
        ]
    );
    // Bottom layer: base on substrate.
    let bottom_index = node_index(report, bottom.layer_node);
    assert_eq!(
        report.nodes[bottom_index].operation,
        OpticalOp::Layer {
            top: bottom.surface,
            bottom: substrate_node,
            interface: bottom.interface,
            medium: bottom.medium,
        }
    );

    // Stable source identities for layer and subnodes.
    let source = |node: OpticalNodeId| {
        report.nodes[node_index(report, node)]
            .source
            .source
            .clone()
            .expect("layer stack source id")
    };
    assert_eq!(source(substrate_node).node, SUBSTRATE_SOURCE_NODE);
    assert_eq!(source(top.surface).node, "coat/surface");
    assert_eq!(source(top.interface).node, "coat/interface");
    assert_eq!(source(top.medium).node, "coat/medium");
    assert_eq!(source(top.layer_node).node, "coat");
    assert_eq!(source(bottom.surface).node, "base/surface");
    assert_eq!(source(bottom.interface).node, "base/interface");
    assert_eq!(source(bottom.medium).node, "base/medium");
    assert_eq!(source(bottom.layer_node).node, "base");
    for map in &preview.layer_nodes {
        for node in [map.surface, map.interface, map.medium, map.layer_node] {
            let report_source = source(node);
            assert_eq!(report_source.document, "stack");
            assert_eq!(report_source.graph, "material");
            assert_eq!(report_source.location, None);
        }
    }

    // Operations match authored parameters and substrate content.
    let operation = |node: OpticalNodeId| report.nodes[node_index(report, node)].operation.clone();
    assert_eq!(
        operation(substrate_node),
        OpticalOp::SurfaceClosure {
            schema: ClosureSchemaId::new(4),
            content_hash: 10,
        }
    );
    assert_eq!(
        operation(top.surface),
        OpticalOp::SurfaceClosure {
            schema: ClosureSchemaId::new(4),
            content_hash: 11,
        }
    );
    assert_eq!(
        operation(top.interface),
        OpticalOp::Interface {
            eta_a: 1.0,
            eta_b: 1.5
        }
    );
    assert_eq!(
        operation(top.medium),
        OpticalOp::Medium {
            absorption: [0.1, 0.2, 0.3],
            thickness: 0.25,
        }
    );
    assert_eq!(
        operation(bottom.interface),
        OpticalOp::Interface {
            eta_a: 1.5,
            eta_b: 1.0
        }
    );
    assert_eq!(
        operation(bottom.medium),
        OpticalOp::Medium {
            absorption: [0.0; 3],
            thickness: 0.0,
        }
    );

    // Only terminal surface nodes carry the closure schema.
    for node in &report.nodes {
        let expected = matches!(node.operation, OpticalOp::SurfaceClosure { .. });
        assert_eq!(node.schema.is_some(), expected);
    }

    // Root is the topmost layer operation; edges are dependency-first indices.
    let root = report.root.expect("root index");
    assert_eq!(root, top_index);
    assert_eq!(root, report.nodes.len() - 1);
    assert_eq!(report.nodes[root].source.node, top.layer_node);
    for (index, node) in report.nodes.iter().enumerate() {
        for edge in &node.inputs {
            assert!(
                edge.node < index,
                "edge {} must point backwards",
                edge.input
            );
        }
    }
}

#[test]
fn preview_empty_stack_reports_substrate_without_layer_requirement() {
    let stack = LayerStack::new("empty", "material", surface(4, 10)).unwrap();
    let profile = capable_profile(&[4]);
    let preview = stack.preview(&profile);
    assert_eq!(preview.strategy, LayerStackStrategy::KeepAuthored);
    assert!(preview.target_admitted());
    assert!(preview.layer_nodes.is_empty());
    assert_eq!(preview.report.nodes.len(), 1);
    assert_eq!(
        preview.report.costs.get(&CompileResource::LayerNodes),
        Some(&CompileObservation::Known(0))
    );
    assert!(!preview
        .report
        .required_capabilities
        .contains(&CompileCapability::OrderedLayer));
    assert!(preview
        .report
        .required_capabilities
        .contains(&CompileCapability::StaticOpticalProgram));
    let root = preview.report.root.expect("root");
    assert_eq!(
        preview.report.nodes[root].source.node,
        preview.substrate_node.unwrap()
    );
    assert_eq!(
        preview.report.nodes[root].operation,
        OpticalOp::SurfaceClosure {
            schema: ClosureSchemaId::new(4),
            content_hash: 10,
        }
    );

    // An unsupported substrate schema still diagnoses the empty stack explicitly.
    let no_schema = capable_profile(&[]);
    let rejected = stack.preview(&no_schema);
    assert!(!rejected.target_admitted());
    assert_eq!(rejected.report.decision, CompileDecision::Rejected);
}

#[test]
fn dynamic_and_static_parameter_edits_keep_layer_identities_and_update_expected_evidence() {
    let mut stack = two_layer_stack();
    let profile = capable_profile(&[4, 5]);
    let before = stack.preview(&profile);
    let before_hash = before.report.topology_hash.unwrap();
    let before_nodes = before.layer_nodes.clone();
    let coat_map = before_nodes[0].clone();
    let coat_interface = coat_map.interface;
    let coat_medium = coat_map.medium;
    let coat_surface = coat_map.surface;
    assert_eq!(coat_map.layer, "coat");

    // Dynamic edits keep node ids stable but change the IR identity.
    stack
        .set_parameter(
            "coat",
            LayerParameter::InterfaceEtaB,
            LayerParameterValue::Scalar(1.7),
        )
        .unwrap();
    stack
        .set_parameter(
            "coat",
            LayerParameter::MediumThickness,
            LayerParameterValue::Scalar(0.5),
        )
        .unwrap();
    let after_dynamic = stack.preview(&profile);
    assert_eq!(after_dynamic.strategy, LayerStackStrategy::KeepAuthored);
    assert_eq!(after_dynamic.layer_nodes, before_nodes);
    assert_ne!(after_dynamic.report.topology_hash.unwrap(), before_hash);

    let operation = |preview: &LayerStackPreview, node: OpticalNodeId| {
        preview.report.nodes[node_index(&preview.report, node)]
            .operation
            .clone()
    };
    assert_eq!(
        operation(&after_dynamic, coat_interface),
        OpticalOp::Interface {
            eta_a: 1.0,
            eta_b: 1.7
        }
    );
    assert_eq!(
        operation(&after_dynamic, coat_medium),
        OpticalOp::Medium {
            absorption: [0.1, 0.2, 0.3],
            thickness: 0.5,
        }
    );
    // Source identity and layer mapping are untouched by dynamic edits.
    let dynamic_source = after_dynamic.report.nodes
        [node_index(&after_dynamic.report, coat_interface)]
    .source
    .source
    .clone()
    .unwrap();
    assert_eq!(dynamic_source.node, "coat/interface");
    assert_eq!(
        after_dynamic.report.nodes[node_index(&after_dynamic.report, coat_interface)].schema,
        None
    );

    // Dynamic override names address every runtime-mutable interface/medium
    // parameter, including the rough-capable interface's roughness lane.
    let names = coat_map.dynamic_override_names();
    assert_eq!(
        names.eta_a,
        format!("optical:{}:eta_a", coat_interface.get())
    );
    assert_eq!(
        names.eta_b,
        format!("optical:{}:eta_b", coat_interface.get())
    );
    assert_eq!(
        names.roughness,
        format!("optical:{}:roughness", coat_interface.get())
    );
    assert_eq!(
        names.normal_variance,
        format!("optical:{}:normal_variance", coat_interface.get())
    );
    assert_eq!(
        names.absorption,
        format!("optical:{}:absorption", coat_medium.get())
    );
    assert_eq!(
        names.thickness,
        format!("optical:{}:thickness", coat_medium.get())
    );
    assert!(!names.eta_a.contains("surface"));
    assert!(!names.absorption.contains("substrate"));
    assert_ne!(names.eta_a, names.eta_b);
    assert_ne!(names.absorption, names.thickness);
    for name in [
        &names.eta_a,
        &names.eta_b,
        &names.roughness,
        &names.normal_variance,
        &names.absorption,
        &names.thickness,
    ] {
        assert!(name.starts_with("optical:"), "{name}");
    }
    let unique: BTreeSet<_> = [
        &names.eta_a,
        &names.eta_b,
        &names.roughness,
        &names.normal_variance,
        &names.absorption,
        &names.thickness,
    ]
    .into_iter()
    .collect();
    assert_eq!(unique.len(), 6);

    // A static content-hash edit changes only the surface closure, not node ids.
    stack
        .set_parameter(
            "coat",
            LayerParameter::SurfaceContentHash,
            LayerParameterValue::ContentHash(42),
        )
        .unwrap();
    let after_static = stack.preview(&profile);
    assert_eq!(after_static.layer_nodes, before_nodes);
    assert_eq!(
        operation(&after_static, coat_surface),
        OpticalOp::SurfaceClosure {
            schema: ClosureSchemaId::new(4),
            content_hash: 42,
        }
    );

    // A static schema edit changes the required schema set.
    stack
        .set_parameter(
            "coat",
            LayerParameter::SurfaceSchema,
            LayerParameterValue::Schema(ClosureSchemaId::new(5)),
        )
        .unwrap();
    let after_schema = stack.preview(&profile);
    assert_eq!(after_schema.strategy, LayerStackStrategy::KeepAuthored);
    assert_eq!(after_schema.layer_nodes, before_nodes);
    assert_eq!(
        after_schema.report.schemas,
        BTreeSet::from([ClosureSchemaId::new(4), ClosureSchemaId::new(5)])
    );
    assert_eq!(
        operation(&after_schema, coat_surface),
        OpticalOp::SurfaceClosure {
            schema: ClosureSchemaId::new(5),
            content_hash: 42,
        }
    );

    // Substrate surface identity is also authoritative for lowering.
    stack.set_substrate(surface(5, 77)).unwrap();
    let after_substrate = stack.preview(&profile);
    assert_eq!(after_substrate.strategy, LayerStackStrategy::KeepAuthored);
    assert_eq!(
        operation(&after_substrate, after_substrate.substrate_node.unwrap()),
        OpticalOp::SurfaceClosure {
            schema: ClosureSchemaId::new(5),
            content_hash: 77,
        }
    );
    assert!(after_substrate
        .report
        .schemas
        .contains(&ClosureSchemaId::new(5)));
}

#[test]
fn layer_edit_order_and_count_change_node_ids_and_layer_semantics() {
    let mut stack = two_layer_stack();
    let profile = capable_profile(&[4]);

    let original = stack.preview(&profile);
    let original_ids: Vec<OpticalNodeId> = original
        .layer_nodes
        .iter()
        .flat_map(|map| [map.surface, map.interface, map.medium, map.layer_node])
        .collect();

    stack.swap_layers(0, 1).unwrap();
    let swapped = stack.preview(&profile);
    assert_eq!(
        swapped
            .layer_nodes
            .iter()
            .map(|map| map.layer.as_str())
            .collect::<Vec<_>>(),
        vec!["base", "coat"]
    );
    // Swapping order changes which layer is layered on the substrate and which
    // is the root, so node ids and topology change.
    assert_ne!(swapped.layer_nodes, original.layer_nodes);
    assert_eq!(
        swapped.report.nodes[node_index(&swapped.report, swapped.layer_nodes[0].layer_node)]
            .operation,
        OpticalOp::Layer {
            top: swapped.layer_nodes[0].surface,
            bottom: swapped.layer_nodes[1].layer_node,
            interface: swapped.layer_nodes[0].interface,
            medium: swapped.layer_nodes[0].medium,
        }
    );
    assert_eq!(
        swapped.report.nodes[node_index(&swapped.report, swapped.layer_nodes[1].layer_node)]
            .operation,
        OpticalOp::Layer {
            top: swapped.layer_nodes[1].surface,
            bottom: swapped.substrate_node.unwrap(),
            interface: swapped.layer_nodes[1].interface,
            medium: swapped.layer_nodes[1].medium,
        }
    );
    // The root is the topmost layer operation (base is now above coat).
    let root = swapped.report.root.unwrap();
    assert_eq!(
        swapped.report.nodes[root].source.node,
        swapped.layer_nodes[0].layer_node
    );
    // Each layer's own node ids change when its position in the stack changes.
    let swapped_ids: Vec<OpticalNodeId> = swapped
        .layer_nodes
        .iter()
        .flat_map(|map| [map.surface, map.interface, map.medium, map.layer_node])
        .collect();
    assert_eq!(swapped_ids.len(), original_ids.len());
    let node_id = |nodes: &[LayerNodeMap], layer: &str| {
        nodes
            .iter()
            .find(|map| map.layer == layer)
            .map(|map| map.layer_node)
            .expect("layer node present")
    };
    assert_ne!(
        node_id(&swapped.layer_nodes, "coat"),
        node_id(&original.layer_nodes, "coat")
    );
    assert_ne!(
        node_id(&swapped.layer_nodes, "base"),
        node_id(&original.layer_nodes, "base")
    );

    // Removing a layer reduces the layer node count and removes only its nodes.
    stack.swap_layers(0, 1).unwrap();
    stack.remove_layer("coat").unwrap();
    let single = stack.preview(&profile);
    assert_eq!(single.layer_nodes.len(), 1);
    assert_eq!(single.layer_nodes[0].layer, "base");
    assert_eq!(
        single.report.costs.get(&CompileResource::LayerNodes),
        Some(&CompileObservation::Known(1))
    );
    assert_eq!(single.report.nodes.len(), 5);
    assert_eq!(
        single.report.nodes[node_index(&single.report, single.layer_nodes[0].layer_node)].operation,
        OpticalOp::Layer {
            top: single.layer_nodes[0].surface,
            bottom: single.substrate_node.unwrap(),
            interface: single.layer_nodes[0].interface,
            medium: single.layer_nodes[0].medium,
        }
    );

    // Adding a layer back changes the topology and preserves top-to-bottom order.
    stack
        .add_top_layer(layer("gloss", 4, 21, 1.1, 1.6, [0.05, 0.05, 0.05], 0.3))
        .unwrap();
    let two_again = stack.preview(&profile);
    assert_eq!(
        two_again
            .layer_nodes
            .iter()
            .map(|map| map.layer.as_str())
            .collect::<Vec<_>>(),
        vec!["gloss", "base"]
    );
    assert_eq!(
        two_again.report.nodes[node_index(&two_again.report, two_again.layer_nodes[0].surface)]
            .operation,
        OpticalOp::SurfaceClosure {
            schema: ClosureSchemaId::new(4),
            content_hash: 21,
        }
    );
}

#[test]
fn preview_diagnoses_unsupported_capability_schema_and_offers_explicit_fallback() {
    let stack = two_layer_stack();
    let fallback = CompileFallback {
        asset: "materials/fallback_layer_stack.mtlx@rev7".to_owned(),
        reason: "target lacks ordered layer support".to_owned(),
    };

    // Case A: target lacks the OrderedLayer capability.
    let no_layer = profile(
        &[
            CompileCapability::StaticOpticalProgram,
            CompileCapability::RuntimeOpticalParameters,
        ],
        &[4],
        OpticalBudget::default(),
    );
    let preview = stack.preview(&no_layer);
    assert!(!preview.target_admitted());
    assert!(matches!(
        preview.strategy,
        LayerStackStrategy::RetainAndReject { .. }
    ));
    assert_eq!(preview.report.decision, CompileDecision::Rejected);
    let blocking = preview.blocking_diagnostics();
    assert!(!blocking.is_empty());
    assert!(blocking
        .iter()
        .all(|item| item.decision == CompileDecision::Rejected));
    let missing = diagnostic(
        &preview.report.diagnostics,
        CompileReportDiagnosticCode::MissingCapability,
    );
    assert_eq!(missing.decision, CompileDecision::Rejected);
    assert!(
        missing.reason.contains("OrderedLayer"),
        "{}",
        missing.reason
    );
    assert!(!missing.nodes.is_empty());
    let mut flagged_layers: Vec<_> = missing
        .nodes
        .iter()
        .map(|node| {
            node.source
                .as_ref()
                .expect("layer source retained")
                .node
                .clone()
        })
        .collect();
    flagged_layers.sort();
    assert_eq!(flagged_layers, vec!["base", "coat"]);
    for node in &missing.nodes {
        let source = node.source.as_ref().expect("layer source retained");
        assert_eq!(source.document, "stack");
        assert_eq!(source.graph, "material");
        assert!(source.node == "base" || source.node == "coat");
    }
    // The program stays inspectable so the author can see what was rejected.
    assert!(preview.program.is_some());
    assert_eq!(preview.layer_nodes.len(), 2);
    let LayerStackStrategy::RetainAndReject { reason } = &preview.strategy else {
        unreachable!()
    };
    assert!(reason.contains("MissingCapability"), "{reason}");

    // Offering a replacement records it explicitly without rewriting authorship
    // or silently upgrading the decision.
    let offered = stack.preview_with_replacement(&no_layer, Some(fallback.clone()));
    assert_eq!(
        offered.strategy,
        LayerStackStrategy::OfferReplacement(fallback.clone())
    );
    assert_eq!(offered.report.fallback, Some(fallback.clone()));
    assert_eq!(offered.report.decision, CompileDecision::Rejected);
    assert!(!offered.target_admitted());
    assert_eq!(offered.report.topology_hash, preview.report.topology_hash);
    assert_eq!(offered.layer_nodes, preview.layer_nodes);
    assert_eq!(stack, two_layer_stack());

    // A supported target is authored as-is; no substitution happens.
    let supported = capable_profile(&[4]);
    let ignored = stack.preview_with_replacement(&supported, Some(fallback.clone()));
    assert_eq!(ignored.strategy, LayerStackStrategy::KeepAuthored);
    assert_eq!(ignored.report.fallback, None);
    assert!(ignored.target_admitted());

    // Case B: target lacks the terminal closure schema.
    let no_schema = profile(
        &[
            CompileCapability::StaticOpticalProgram,
            CompileCapability::OrderedLayer,
            CompileCapability::RuntimeOpticalParameters,
        ],
        &[],
        OpticalBudget::default(),
    );
    let schema_preview = stack.preview(&no_schema);
    assert!(!schema_preview.target_admitted());
    assert_eq!(schema_preview.report.decision, CompileDecision::Rejected);
    let schema_diag = diagnostic(
        &schema_preview.report.diagnostics,
        CompileReportDiagnosticCode::UnsupportedSchema,
    );
    assert!(schema_diag.reason.contains("4"), "{}", schema_diag.reason);
    assert!(!schema_diag.nodes.is_empty());
    for node in &schema_diag.nodes {
        let source_id = &node.source.as_ref().expect("schema node source").node;
        assert!(
            source_id == SUBSTRATE_SOURCE_NODE || source_id.ends_with("/surface"),
            "unexpected schema node source {source_id}"
        );
    }
    let LayerStackStrategy::RetainAndReject { reason } = &schema_preview.strategy else {
        panic!("expected retain-and-reject strategy");
    };
    assert!(reason.contains("UnsupportedSchema"), "{reason}");
    let schema_offered = stack.preview_with_replacement(&no_schema, Some(fallback.clone()));
    assert_eq!(
        schema_offered.strategy,
        LayerStackStrategy::OfferReplacement(fallback)
    );
    assert_eq!(schema_offered.report.decision, CompileDecision::Rejected);

    // Case C: a target that supports only the used schema still stays rejected
    // when the static layer capability is missing; all blocking reasons are listed.
    let no_layer_no_schema = profile(
        &[CompileCapability::StaticOpticalProgram],
        &[],
        OpticalBudget::default(),
    );
    let multiple = stack.preview(&no_layer_no_schema);
    let codes: BTreeSet<_> = multiple
        .blocking_diagnostics()
        .iter()
        .map(|item| item.code)
        .collect();
    assert!(codes.contains(&CompileReportDiagnosticCode::MissingCapability));
    assert!(codes.contains(&CompileReportDiagnosticCode::UnsupportedSchema));
    let LayerStackStrategy::RetainAndReject { reason } = &multiple.strategy else {
        panic!("expected retain-and-reject strategy");
    };
    assert!(reason.contains("MissingCapability"), "{reason}");
    assert!(reason.contains("UnsupportedSchema"), "{reason}");
}

#[test]
fn preview_diagnoses_over_budget_and_offers_explicit_fallback() {
    let stack = two_layer_stack();
    let fallback = CompileFallback {
        asset: "assets/fallback.mtlx@rev2".to_owned(),
        reason: "optical node budget exceeded".to_owned(),
    };

    // The stack lowers to 9 optical nodes, so a limit of 5 nodes is exceeded.
    let tight_budget = OpticalBudget::new(5, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX);
    let tight = profile(
        &[
            CompileCapability::StaticOpticalProgram,
            CompileCapability::OrderedLayer,
            CompileCapability::RuntimeOpticalParameters,
        ],
        &[4],
        tight_budget,
    );
    let preview = stack.preview(&tight);
    assert!(!preview.target_admitted());
    assert_eq!(preview.report.decision, CompileDecision::Rejected);
    assert_eq!(preview.report.optical_cost.map(|cost| cost.nodes), Some(9));
    let exceeded = diagnostic(
        &preview.report.diagnostics,
        CompileReportDiagnosticCode::BudgetExceeded,
    );
    assert_eq!(exceeded.decision, CompileDecision::Rejected);
    assert!(
        exceeded.reason.contains("OpticalNodes"),
        "{}",
        exceeded.reason
    );
    assert!(exceeded.reason.contains("exceeds"), "{}", exceeded.reason);
    assert_eq!(exceeded.nodes.len(), 1);
    assert_eq!(
        exceeded.nodes[0].source.as_ref().expect("root source").node,
        "coat"
    );
    assert!(preview.report.budgets.iter().any(|budget| budget.status
        == CompileBudgetStatus::Exceeded
        && budget.resource == CompileResource::OpticalNodes
        && budget.limit == 5
        && budget.observation == CompileObservation::Known(9)));
    assert!(preview
        .blocking_diagnostics()
        .iter()
        .any(|item| item.code == CompileReportDiagnosticCode::BudgetExceeded));
    let LayerStackStrategy::RetainAndReject { reason } = &preview.strategy else {
        panic!("expected retain-and-reject strategy");
    };
    assert!(reason.contains("BudgetExceeded"), "{reason}");
    assert!(reason.contains("exceeds target limit 5"), "{reason}");

    let offered = stack.preview_with_replacement(&tight, Some(fallback.clone()));
    assert_eq!(
        offered.strategy,
        LayerStackStrategy::OfferReplacement(fallback.clone())
    );
    assert_eq!(offered.report.fallback, Some(fallback));
    assert_eq!(offered.report.decision, CompileDecision::Rejected);
    assert_eq!(stack, two_layer_stack());

    // A stack exactly at the limit is within budget.
    let exact_budget = OpticalBudget::new(9, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX);
    let exact = profile(
        &[
            CompileCapability::StaticOpticalProgram,
            CompileCapability::OrderedLayer,
            CompileCapability::RuntimeOpticalParameters,
        ],
        &[4],
        exact_budget,
    );
    let admitted = stack.preview(&exact);
    assert!(admitted.target_admitted());
    assert_eq!(admitted.strategy, LayerStackStrategy::KeepAuthored);
    assert!(admitted
        .report
        .budgets
        .iter()
        .all(|budget| budget.status != CompileBudgetStatus::Exceeded));

    // A constrained non-IR resource tighter than the layer node count also
    // rejects explicitly through the same report contract.
    let mut tight_layers = exact.clone();
    tight_layers.limits.insert(CompileResource::LayerNodes, 1);
    let rejected = stack.preview(&tight_layers);
    assert!(!rejected.target_admitted());
    assert_eq!(rejected.report.decision, CompileDecision::Rejected);
    let layer_exceeded = diagnostic(
        &rejected.report.diagnostics,
        CompileReportDiagnosticCode::BudgetExceeded,
    );
    assert!(
        layer_exceeded.reason.contains("LayerNodes"),
        "{}",
        layer_exceeded.reason
    );
    assert!(
        layer_exceeded.reason.contains("2"),
        "{}",
        layer_exceeded.reason
    );
}

#[test]
fn interface_roughness_roundtrips_and_rejects_out_of_range_or_non_finite_values() {
    let mut stack = two_layer_stack();
    // Backward-compatible default: layers start rough-capable with roughness 0.
    assert_eq!(stack.layer("coat").unwrap().interface_roughness(), 0.0);
    assert_eq!(
        stack
            .parameter("coat", LayerParameter::InterfaceRoughness)
            .unwrap(),
        LayerParameterValue::Scalar(0.0)
    );
    assert!(LayerParameter::InterfaceRoughness.is_dynamic());
    assert!(!LayerParameter::InterfaceRoughness.affects_permutation());

    // Edit and full XML round-trip preserve the roughness value.
    stack
        .set_parameter(
            "coat",
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(0.4),
        )
        .unwrap();
    assert_eq!(stack.layer("coat").unwrap().interface_roughness(), 0.4);
    assert_eq!(
        stack
            .parameter("coat", LayerParameter::InterfaceRoughness)
            .unwrap(),
        LayerParameterValue::Scalar(0.4)
    );
    let xml = stack.to_xml().unwrap();
    assert!(xml.contains("name=\"interface_roughness\""), "{xml}");
    let restored = LayerStack::from_xml(&xml).unwrap();
    assert_eq!(restored, stack);
    assert_eq!(restored.layer("coat").unwrap().interface_roughness(), 0.4);
    assert_eq!(restored.layer("base").unwrap().interface_roughness(), 0.0);

    // Boundary values are admitted.
    for value in [0.0, 1.0] {
        stack
            .set_parameter(
                "base",
                LayerParameter::InterfaceRoughness,
                LayerParameterValue::Scalar(value),
            )
            .unwrap();
        assert_eq!(stack.layer("base").unwrap().interface_roughness(), value);
    }
    stack
        .set_parameter(
            "base",
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(0.0),
        )
        .unwrap();

    // Invalid numeric values fail with InvalidValue and leave the layer unchanged.
    for invalid in [-0.1, 1.1, f32::NAN, f32::INFINITY] {
        let error = stack
            .set_parameter(
                "coat",
                LayerParameter::InterfaceRoughness,
                LayerParameterValue::Scalar(invalid),
            )
            .unwrap_err();
        assert!(
            matches!(
                error,
                LayerStackError::InvalidValue {
                    parameter: LayerParameter::InterfaceRoughness,
                    ..
                }
            ),
            "unexpected error for {invalid}: {error:?}"
        );
        let text = error.to_string();
        if invalid.is_finite() {
            assert!(text.contains("GGX roughness"), "{text}");
        }
        assert!(text.contains("Unitless"), "{text}");
        assert!(text.contains("NonColor"), "{text}");
        assert_eq!(stack.layer("coat").unwrap().interface_roughness(), 0.4);
    }

    // Legacy XML without interface_roughness defaults to roughness 0 (still rough-capable).
    let legacy = "<materialx version=\"1.39\"><prism_layer_stack name=\"s\" graph=\"g\" version=\"1\"><input name=\"substrate_schema\" type=\"string\" value=\"4\" /><input name=\"substrate_content_hash\" type=\"string\" value=\"10\" /><prism_layer name=\"coat\"><input name=\"surface_schema\" type=\"string\" value=\"4\" /><input name=\"surface_content_hash\" type=\"string\" value=\"11\" /><input name=\"interface_eta_a\" type=\"float\" value=\"1\" /><input name=\"interface_eta_b\" type=\"float\" value=\"1.5\" /><input name=\"medium_absorption\" type=\"color3\" value=\"0.1, 0.2, 0.3\" /><input name=\"medium_thickness\" type=\"float\" value=\"0.25\" /></prism_layer></prism_layer_stack></materialx>";
    let legacy_stack = LayerStack::from_xml(legacy).unwrap();
    assert_eq!(legacy_stack.layer("coat").unwrap().interface_roughness(), 0.0);
    // Re-exporting writes the attribute canonically and stays lossless.
    let legacy_export = legacy_stack.to_xml().unwrap();
    assert!(
        legacy_export.contains("name=\"interface_roughness\""),
        "{legacy_export}"
    );
    assert_eq!(
        LayerStack::from_xml(&legacy_export).unwrap(),
        legacy_stack
    );

    // Out-of-range roughness in XML is rejected as InvalidValue.
    for invalid in ["-0.1", "1.1"] {
        let bad = xml.replace(
            "name=\"interface_roughness\" type=\"float\" value=\"0.4\"",
            &format!(
                "name=\"interface_roughness\" type=\"float\" value=\"{invalid}\""
            ),
        );
        assert_ne!(bad, xml);
        let error = LayerStack::from_xml(&bad).unwrap_err();
        assert!(
            matches!(
                error,
                LayerStackError::InvalidValue {
                    parameter: LayerParameter::InterfaceRoughness,
                    ..
                }
            ),
            "unexpected error for {invalid}: {error:?}"
        );
    }
    // Non-finite XML literals report InvalidValue instead of a parser error.
    for invalid in ["NaN", "inf", "-inf"] {
        let bad = xml.replace(
            "name=\"interface_roughness\" type=\"float\" value=\"0.4\"",
            &format!(
                "name=\"interface_roughness\" type=\"float\" value=\"{invalid}\""
            ),
        );
        assert_ne!(bad, xml);
        let error = LayerStack::from_xml(&bad).unwrap_err();
        assert!(
            matches!(
                error,
                LayerStackError::InvalidValue {
                    parameter: LayerParameter::InterfaceRoughness,
                    ..
                }
            ),
            "unexpected error for {invalid}: {error:?}"
        );
    }

    // A non-finite literal in the document model is rejected as InvalidValue.
    let mut element = stack.to_document_element().unwrap();
    let coat = element
        .children
        .iter_mut()
        .find(|child| child.name.as_deref() == Some("coat"))
        .expect("coat child");
    let roughness_input = coat
        .inputs
        .iter_mut()
        .find(|input| input.name == "interface_roughness")
        .expect("roughness input");
    roughness_input.value = Some(TypedValue {
        type_name: "float".to_owned(),
        value: "NaN".to_owned(),
    });
    let error = LayerStack::from_document_element(&element).unwrap_err();
    assert!(
        matches!(
            error,
            LayerStackError::InvalidValue {
                parameter: LayerParameter::InterfaceRoughness,
                ..
            }
        ),
        "unexpected error: {error:?}"
    );
}

#[test]
fn normal_variance_roundtrips_defaults_to_zero_and_rejects_out_of_range_values() {
    let mut stack = two_layer_stack();
    // Default: layers carry zero authored normal variance.
    assert_eq!(stack.layer("coat").unwrap().interface_normal_variance(), 0.0);
    assert_eq!(
        stack
            .parameter("coat", LayerParameter::NormalVariance)
            .unwrap(),
        LayerParameterValue::Scalar(0.0)
    );
    let descriptor = LayerParameter::NormalVariance.descriptor();
    assert_eq!(descriptor.parameter, LayerParameter::NormalVariance);
    assert_eq!(descriptor.materialx_type, "float");
    assert_eq!(descriptor.unit, InstanceUnit::Unitless);
    assert_eq!(descriptor.color_space, InstanceColorSpace::NonColor);
    assert_eq!(
        descriptor.range,
        Some(InstanceValueRange {
            min: 0.0,
            max: 1.0,
        })
    );
    assert!(descriptor.dynamic);
    assert!(!descriptor.affects_permutation);
    assert!(LayerParameter::NormalVariance.is_dynamic());
    assert!(!LayerParameter::NormalVariance.affects_permutation());
    assert_eq!(
        descriptor.invalidation,
        InstanceInvalidation::PARAMETERS
            .union(InstanceInvalidation::SHADING_CACHE)
            .union(InstanceInvalidation::TEMPORAL_HISTORY)
    );

    // Edit and full XML round-trip preserve the variance value.
    stack
        .set_parameter(
            "coat",
            LayerParameter::NormalVariance,
            LayerParameterValue::Scalar(0.25),
        )
        .unwrap();
    assert_eq!(
        stack.layer("coat").unwrap().interface_normal_variance(),
        0.25
    );
    let xml = stack.to_xml().unwrap();
    assert!(xml.contains("name=\"normal_variance\""), "{xml}");
    assert!(
        xml.contains("name=\"normal_variance\" type=\"float\" value=\"0.25\""),
        "{xml}"
    );
    let restored = LayerStack::from_xml(&xml).unwrap();
    assert_eq!(restored, stack);
    assert_eq!(
        restored.layer("coat").unwrap().interface_normal_variance(),
        0.25
    );
    assert_eq!(
        restored.layer("base").unwrap().interface_normal_variance(),
        0.0
    );

    // Boundary values are admitted.
    for value in [0.0, 1.0] {
        stack
            .set_parameter(
                "base",
                LayerParameter::NormalVariance,
                LayerParameterValue::Scalar(value),
            )
            .unwrap();
        assert_eq!(
            stack.layer("base").unwrap().interface_normal_variance(),
            value
        );
    }
    stack
        .set_parameter(
            "base",
            LayerParameter::NormalVariance,
            LayerParameterValue::Scalar(0.0),
        )
        .unwrap();

    // Invalid numeric values fail with InvalidValue and leave the layer unchanged.
    for invalid in [-0.1, 1.1, f32::NAN, f32::INFINITY] {
        let error = stack
            .set_parameter(
                "coat",
                LayerParameter::NormalVariance,
                LayerParameterValue::Scalar(invalid),
            )
            .unwrap_err();
        assert!(
            matches!(
                error,
                LayerStackError::InvalidValue {
                    parameter: LayerParameter::NormalVariance,
                    ..
                }
            ),
            "unexpected error for {invalid}: {error:?}"
        );
        assert_eq!(
            stack.layer("coat").unwrap().interface_normal_variance(),
            0.25
        );
    }

    // Legacy XML without normal_variance defaults to zero variance.
    let legacy = "<materialx version=\"1.39\"><prism_layer_stack name=\"s\" graph=\"g\" version=\"1\"><input name=\"substrate_schema\" type=\"string\" value=\"4\" /><input name=\"substrate_content_hash\" type=\"string\" value=\"10\" /><prism_layer name=\"coat\"><input name=\"surface_schema\" type=\"string\" value=\"4\" /><input name=\"surface_content_hash\" type=\"string\" value=\"11\" /><input name=\"interface_eta_a\" type=\"float\" value=\"1\" /><input name=\"interface_eta_b\" type=\"float\" value=\"1.5\" /><input name=\"medium_absorption\" type=\"color3\" value=\"0.1, 0.2, 0.3\" /><input name=\"medium_thickness\" type=\"float\" value=\"0.25\" /></prism_layer></prism_layer_stack></materialx>";
    let legacy_stack = LayerStack::from_xml(legacy).unwrap();
    assert_eq!(
        legacy_stack.layer("coat").unwrap().interface_normal_variance(),
        0.0
    );
    let legacy_export = legacy_stack.to_xml().unwrap();
    assert!(
        legacy_export.contains("name=\"normal_variance\""),
        "{legacy_export}"
    );
    assert_eq!(
        LayerStack::from_xml(&legacy_export).unwrap(),
        legacy_stack
    );

    // Out-of-range and non-finite XML literals are rejected as InvalidValue.
    for invalid in ["-0.1", "1.1", "NaN"] {
        let bad = xml.replace(
            "name=\"normal_variance\" type=\"float\" value=\"0.25\"",
            &format!("name=\"normal_variance\" type=\"float\" value=\"{invalid}\"")
        );
        assert_ne!(bad, xml, "fixture must contain the variance input");
        let error = LayerStack::from_xml(&bad).unwrap_err();
        assert!(
            matches!(
                error,
                LayerStackError::InvalidValue {
                    parameter: LayerParameter::NormalVariance,
                    ..
                }
            ),
            "unexpected error for {invalid}: {error:?}"
        );
    }
}

#[test]
fn lowered_normal_variance_reaches_the_program_and_keeps_zero_hash_identical() {
    let mut stack = two_layer_stack();
    let profile = capable_profile(&[4]);
    let zero = stack.preview(&profile);
    let zero_program = zero.program.as_ref().unwrap();
    let zero_hash = zero_program.hash();
    let coat_interface = zero.layer_nodes[0].interface;
    assert_eq!(zero_program.interface_normal_variance(coat_interface), 0.0);

    stack
        .set_parameter(
            "coat",
            LayerParameter::NormalVariance,
            LayerParameterValue::Scalar(0.4),
        )
        .unwrap();
    let filtered = stack.preview(&profile);
    let filtered_program = filtered.program.as_ref().unwrap();
    assert_eq!(filtered_program.interface_normal_variance(coat_interface), 0.4);
    // Roughness stays authored; the variance factors into the lobe width only.
    assert_eq!(filtered_program.interface_roughness(coat_interface), 0.0);
    assert_ne!(filtered_program.hash(), zero_hash);
    assert_eq!(filtered_program.hash(), filtered.report.topology_hash.unwrap());
    // The runtime override name is published for the new lane.
    assert_eq!(
        filtered.layer_nodes[0].dynamic_override_names().normal_variance,
        format!("optical:{}:normal_variance", coat_interface.get())
    );
    let names = filtered.layer_nodes[0].dynamic_override_names();
    let mut all = std::vec::Vec::from([
        names.eta_a.clone(),
        names.eta_b.clone(),
        names.absorption.clone(),
        names.thickness.clone(),
        names.roughness.clone(),
        names.normal_variance.clone(),
    ]);
    all.sort();
    all.dedup();
    assert_eq!(all.len(), 6, "every dynamic override name is distinct");
}

#[test]
fn preview_lowers_rough_capable_interface_and_tracks_default_roughness_hash() {
    use prism_render_material::directional_parameters::DirectionalParameterLayout;

    let mut stack = two_layer_stack();
    let profile = capable_profile(&[4]);
    let initial = stack.preview(&profile);
    let initial_hash = initial.report.topology_hash.unwrap();
    let initial_program = initial.program.as_ref().expect("lowered program");
    assert_eq!(initial_program.hash(), initial_hash);
    let coat_interface = initial.layer_nodes[0].interface;
    let base_interface = initial.layer_nodes[1].interface;
    // Layers stack lowers every interface as rough-capable, default 0.
    assert!(initial_program.is_rough_capable(coat_interface));
    assert!(initial_program.is_rough_capable(base_interface));
    assert_eq!(initial_program.interface_roughness(coat_interface), 0.0);
    assert_eq!(initial_program.interface_roughness(base_interface), 0.0);
    let names = initial.layer_nodes[0].dynamic_override_names();
    assert_eq!(
        names,
        LayerOverrideNames {
            eta_a: format!("optical:{}:eta_a", coat_interface.get()),
            eta_b: format!("optical:{}:eta_b", coat_interface.get()),
            roughness: format!("optical:{}:roughness", coat_interface.get()),
            normal_variance: format!("optical:{}:normal_variance", coat_interface.get()),
            absorption: format!("optical:{}:absorption", initial.layer_nodes[0].medium.get()),
            thickness: format!("optical:{}:thickness", initial.layer_nodes[0].medium.get()),
        }
    );

    // Explicit 0.0 is the same default: same program hash and node ids.
    stack
        .set_parameter(
            "coat",
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(0.0),
        )
        .unwrap();
    let zero = stack.preview(&profile);
    assert_eq!(zero.report.topology_hash.unwrap(), initial_hash);
    assert_eq!(zero.layer_nodes, initial.layer_nodes);
    assert_eq!(
        zero.program
            .as_ref()
            .unwrap()
            .interface_roughness(coat_interface),
        0.0
    );

    // Editing the default roughness changes the optical program hash (the hash
    // records the default value) while node ids, layer order and override names
    // stay stable, and the rough-capable topology stays on the same bound
    // layout topology/dimensions. A layout compiled for the previous default no
    // longer `matches` the new program because `matches` checks the exact graph
    // hash; recompiling the layout yields the same layout topology hash.
    stack
        .set_parameter(
            "coat",
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(0.4),
        )
        .unwrap();
    let rough = stack.preview(&profile);
    assert_eq!(rough.strategy, LayerStackStrategy::KeepAuthored);
    assert_eq!(rough.layer_nodes, initial.layer_nodes);
    let rough_program = rough.program.as_ref().expect("rough program");
    assert_eq!(rough_program.interface_roughness(coat_interface), 0.4);
    assert_eq!(rough_program.interface_roughness(base_interface), 0.0);
    assert!(rough_program.is_rough_capable(coat_interface));
    assert_ne!(rough.report.topology_hash.unwrap(), initial_hash);
    assert_eq!(rough_program.hash(), rough.report.topology_hash.unwrap());
    let initial_layout = DirectionalParameterLayout::compile(initial_program).unwrap();
    let rough_layout = DirectionalParameterLayout::compile(rough_program).unwrap();
    assert_eq!(initial_layout.hash(), rough_layout.hash());
    assert_eq!(initial_layout.word_count(), rough_layout.word_count());
    assert_eq!(initial_layout.slots(), rough_layout.slots());
    assert_eq!(
        initial_layout
            .inputs()
            .iter()
            .map(|slot| (slot.node, slot.offset_words, slot.rough_capable))
            .collect::<Vec<_>>(),
        rough_layout
            .inputs()
            .iter()
            .map(|slot| (slot.node, slot.offset_words, slot.rough_capable))
            .collect::<Vec<_>>()
    );
    // The layout's topology hash is unchanged, but `matches` checks the exact
    // graph hash, which includes the recorded default roughness value.
    assert!(!initial_layout.matches(rough_program));
    assert!(initial_layout.matches(initial_program));
    assert!(rough_layout.matches(rough_program));
    // The interface operation itself stays unchanged; roughness is input data.
    let rough_node = &rough.report.nodes[node_index(&rough.report, coat_interface)];
    assert_eq!(
        rough_node.operation,
        OpticalOp::Interface {
            eta_a: 1.0,
            eta_b: 1.5
        }
    );
    // Dynamic overrides address the same interface node id.
    assert_eq!(rough.layer_nodes[0].dynamic_override_names(), names);

    // Clearing roughness returns to the original default hash and identity.
    stack
        .set_parameter(
            "coat",
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(0.0),
        )
        .unwrap();
    let cleared = stack.preview(&profile);
    assert_eq!(cleared.report.topology_hash.unwrap(), initial_hash);
    assert_eq!(
        cleared
            .program
            .as_ref()
            .unwrap()
            .interface_roughness(coat_interface),
        0.0
    );

    // The upper boundary 1.0 lowers as well.
    stack
        .set_parameter(
            "base",
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(1.0),
        )
        .unwrap();
    let full = stack.preview(&profile);
    assert_eq!(full.strategy, LayerStackStrategy::KeepAuthored);
    assert_eq!(
        full.program
            .as_ref()
            .unwrap()
            .interface_roughness(base_interface),
        1.0
    );
    assert_eq!(
        full.program
            .as_ref()
            .unwrap()
            .interface_roughness(coat_interface),
        0.0
    );

    // The rough stack also survives export/import unchanged.
    let restored = LayerStack::from_xml(&stack.to_xml().unwrap()).unwrap();
    assert_eq!(restored, stack);
    assert_eq!(restored.layer("base").unwrap().interface_roughness(), 1.0);
}

#[test]
fn preview_nested_rough_layer_stacks_compile_bounded_bound_directional_source() {
    use prism_render_material::directional_codegen::compile_bound_directional_response_body;
    use prism_render_material::directional_parameters::DirectionalParameterLayout;
    use prism_render_material::directional_transport::DirectionalTransportPlan;

    for (layer_count, expected_scopes, roughnesses) in [
        (2usize, 73usize, vec![("coat", 0.4f32)]),
        (3usize, 585usize, vec![("mid", 0.5), ("coat", 0.4)]),
    ] {
        let mut stack =
            LayerStack::new("nested", "material", surface(4, 10)).expect("valid empty stack");
        stack
            .add_bottom_layer(layer("base", 4, 12, 1.5, 1.0, [0.0; 3], 0.0))
            .expect("add base");
        if layer_count == 3 {
            stack
                .add_top_layer(layer("mid", 4, 13, 1.0, 1.5, [0.05; 3], 0.1))
                .expect("add mid");
        }
        stack
            .add_top_layer(layer("coat", 4, 11, 1.0, 1.5, [0.1, 0.2, 0.3], 0.25))
            .expect("add coat");
        for (id, roughness) in roughnesses {
            stack
                .set_parameter(
                    id,
                    LayerParameter::InterfaceRoughness,
                    LayerParameterValue::Scalar(roughness),
                )
                .unwrap();
        }
        let preview = stack.preview(&capable_profile(&[4]));
        assert_eq!(preview.strategy, LayerStackStrategy::KeepAuthored);
        let program = preview.program.as_ref().expect("lowered program");
        let plan = DirectionalTransportPlan::compile(program, 64 * 1024).unwrap();
        assert_eq!(plan.scopes.len(), expected_scopes);
        assert!(
            plan.interface_lobes.values().all(|lobes| *lobes == 8),
            "every rough-capable stack interface keeps all eight runtime lobes"
        );
        let layout = DirectionalParameterLayout::compile(program).unwrap();
        let source = compile_bound_directional_response_body(program, &layout).unwrap();
        assert!(
            source.len() < 56 * 1024,
            "{layer_count}-layer bound source ({} bytes) must stay well below the 64 KiB budget",
            source.len()
        );
        assert_eq!(source.matches('{').count(), source.matches('}').count());
    }
}

#[test]
fn preview_blocks_when_bound_directional_source_exceeds_fixed_budget() {
    let mut stack =
        LayerStack::new("large", "material", surface(4, 10)).expect("valid empty stack");
    for index in 0..16_u32 {
        stack
            .add_bottom_layer(layer(
                &format!("layer{index}"),
                4,
                100 + u64::from(index),
                1.5,
                1.0,
                [0.0; 3],
                0.0,
            ))
            .expect("add layer");
    }
    let preview = stack.preview(&capable_profile(&[4]));
    assert!(!preview.target_admitted());
    assert!(matches!(
        preview.strategy,
        LayerStackStrategy::RetainAndReject { .. }
    ));
    assert_eq!(preview.report.decision, CompileDecision::Rejected);
    assert_eq!(preview.report.fallback, None);
    assert!(preview.response_source.is_none());
    assert!(preview.coverage_source.is_none());
    // Layout compilation succeeded before response generation failed, so it is
    // still exposed and charged exactly.
    let layout = preview
        .parameter_layout
        .as_ref()
        .expect("layout compiled before the response budget failure");
    assert_eq!(
        preview.report.costs.get(&CompileResource::RuntimeOpticalParameterWords),
        Some(&CompileObservation::Known(u64::from(layout.word_count())))
    );
    assert_eq!(
        preview.report.costs.get(&CompileResource::RuntimeOpticalTerminals),
        Some(&CompileObservation::Known(layout.slots().len() as u64))
    );
    let diagnostic = preview
        .source_diagnostic
        .as_ref()
        .expect("structured source blocker");
    assert_eq!(diagnostic.version, LAYER_STACK_SOURCE_DIAGNOSTIC_VERSION);
    assert_eq!(diagnostic.version, 1);
    assert_eq!(diagnostic.stage, LayerStackSourceStage::ResponseBody);
    assert_eq!(
        diagnostic.code,
        LayerStackSourceDiagnosticCode::SourceTooLarge
    );
    assert_eq!(
        diagnostic.reason,
        "generated optical response source is too large"
    );
    assert_eq!(diagnostic.limit_bytes, Some(64 * 1024));
    assert_eq!(diagnostic.observed_bytes, None);
    // The exact code generator failure is also a version 4 report rejection.
    assert!(preview.report.diagnostics.iter().any(|item| {
        item.code == CompileReportDiagnosticCode::CodegenRejected
            && item.decision == CompileDecision::Rejected
            && item.reason == diagnostic.reason
    }));
    assert_eq!(
        preview.report.costs.get(&CompileResource::OpticalSourceBytes),
        Some(&CompileObservation::Unknown(
            compile_report::CompileUnknown::CompilationFailed
        ))
    );

    // An explicit replacement is offered when the bound source cannot fit.
    let fallback = CompileFallback {
        asset: "materials/fallback_layer_stack.mtlx@rev7".to_owned(),
        reason: "bound directional response exceeds the source budget".to_owned(),
    };
    let offered = stack.preview_with_replacement(&capable_profile(&[4]), Some(fallback.clone()));
    assert_eq!(
        offered.strategy,
        LayerStackStrategy::OfferReplacement(fallback)
    );
    assert_eq!(offered.report.decision, CompileDecision::Rejected);
    assert_eq!(offered.source_diagnostic, preview.source_diagnostic);
    assert_eq!(
        offered.report.costs.get(&CompileResource::OpticalSourceBytes),
        preview.report.costs.get(&CompileResource::OpticalSourceBytes)
    );
}

#[test]
fn glint_parameters_round_trip_and_reject_out_of_range_values() {
    let mut stack = two_layer_stack();
    // Defaults: the glint-free interface, i.e. density zero at full scale.
    assert_eq!(stack.layers()[0].glint_density(), 0.0);
    assert_eq!(stack.layers()[0].glint_scale(), 1.0);
    assert_eq!(stack.layers()[0].glint(), None);
    assert_eq!(
        stack.layers()[0].parameter(LayerParameter::GlintDensity).unwrap(),
        LayerParameterValue::Scalar(0.0)
    );
    assert_eq!(
        stack.layers()[0].parameter(LayerParameter::GlintScale).unwrap(),
        LayerParameterValue::Scalar(1.0)
    );

    stack
        .set_parameter(
            "coat",
            LayerParameter::GlintDensity,
            LayerParameterValue::Scalar(0.35),
        )
        .expect("valid density");
    stack
        .set_parameter(
            "coat",
            LayerParameter::GlintScale,
            LayerParameterValue::Scalar(0.25),
        )
        .expect("valid scale");
    let coat = &stack.layers()[0];
    assert_eq!(coat.glint_density(), 0.35);
    assert_eq!(coat.glint_scale(), 0.25);
    assert_eq!(
        coat.glint(),
        Some(prism_render_material::InterfaceGlint::new(0.25, 0.35).unwrap())
    );
    assert_eq!(
        coat.parameter(LayerParameter::GlintDensity).unwrap(),
        LayerParameterValue::Scalar(0.35)
    );
    assert_eq!(
        coat.parameter(LayerParameter::GlintScale).unwrap(),
        LayerParameterValue::Scalar(0.25)
    );

    // Untrusted range rejection goes through the same descriptor ranges the
    // runtime override API uses.
    for (parameter, value) in [
        (LayerParameter::GlintDensity, 1.5f32),
        (LayerParameter::GlintDensity, -0.1),
        (LayerParameter::GlintDensity, f32::NAN),
        (LayerParameter::GlintScale, 0.0),
        (LayerParameter::GlintScale, 1.05),
        (LayerParameter::GlintScale, f32::INFINITY),
    ] {
        let mut candidate = stack.clone();
        let error = candidate
            .set_parameter("coat", parameter, LayerParameterValue::Scalar(value))
            .expect_err("out-of-range glint value must be rejected");
        match error {
            LayerStackError::InvalidValue {
                parameter: reported,
                ..
            } => assert_eq!(reported, parameter),
            other => panic!("unexpected error for {parameter:?}: {other:?}"),
        }
        assert_eq!(candidate.layers()[0].glint_density(), 0.35);
        assert_eq!(candidate.layers()[0].glint_scale(), 0.25);
    }
    // Range boundaries are accepted.
    let mut edge = stack.clone();
    for (parameter, value) in [
        (LayerParameter::GlintDensity, 0.0f32),
        (LayerParameter::GlintDensity, 1.0),
        (LayerParameter::GlintScale, 0.01),
        (LayerParameter::GlintScale, 1.0),
    ] {
        edge.set_parameter("coat", parameter, LayerParameterValue::Scalar(value))
            .expect("boundary value is inside the closed range");
    }
    // A scale of one is the identity mixture: the parameters survive but the
    // lowered interface is glint-free.
    let mut identity = stack.clone();
    identity
        .set_parameter(
            "coat",
            LayerParameter::GlintScale,
            LayerParameterValue::Scalar(1.0),
        )
        .unwrap();
    assert_eq!(identity.layers()[0].glint(), None);
    let mut zero_density = stack.clone();
    zero_density
        .set_parameter(
            "coat",
            LayerParameter::GlintDensity,
            LayerParameterValue::Scalar(0.0),
        )
        .unwrap();
    assert_eq!(zero_density.layers()[0].glint(), None);

    // The XML extension always writes both inputs and reads them back.
    let xml = stack.to_xml().expect("serialised stack");
    assert!(
        xml.contains("name=\"glint_density\""),
        "glint density must be written: {xml}"
    );
    assert!(
        xml.contains("name=\"glint_scale\""),
        "glint scale must be written: {xml}"
    );
    let parsed = LayerStack::from_xml(&xml).expect("round-trip");
    assert_eq!(parsed, stack);
    assert_eq!(parsed.layers()[0].glint_density(), 0.35);
    assert_eq!(parsed.layers()[0].glint_scale(), 0.25);

    // A document written before glint existed has neither input and keeps the
    // glint-free default.
    let legacy = xml
        .lines()
        .filter(|line| {
            !line.contains("name=\"glint_density\"") && !line.contains("name=\"glint_scale\"")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let legacy_stack = LayerStack::from_xml(&legacy).expect("legacy document still parses");
    assert_eq!(legacy_stack.layers()[0].glint_density(), 0.0);
    assert_eq!(legacy_stack.layers()[0].glint_scale(), 1.0);

    // A non-finite literal is rejected with the parameter-specific error
    // instead of a generic parse failure.
    let non_finite = xml
        .lines()
        .map(|line| {
            if line.contains("name=\"glint_density\"") {
                line.replace("value=\"0.35\"", "value=\"NaN\"")
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let error = LayerStack::from_xml(&non_finite).expect_err("NaN glint density is rejected");
    match error {
        LayerStackError::InvalidValue { parameter, .. } => {
            assert_eq!(parameter, LayerParameter::GlintDensity);
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn lowered_glint_parameters_reach_the_interface_and_identity_keeps_the_program() {
    let base = two_layer_stack();
    let profile = capable_profile(&[4]);
    let glint_free = base.preview(&profile);
    let glint_free_hash = glint_free.report.topology_hash.expect("admitted stack");
    let glint_free_program = glint_free.program.expect("lowered stack");
    assert!(
        glint_free_program
            .nodes()
            .iter()
            .all(|node| glint_free_program.interface_glint(node.id).is_none()),
        "a stack without an authored glint must not carry glint metadata"
    );

    // Authoring the scale alone keeps the identity: density is the on/off
    // switch, so the previous program hash is preserved.
    let mut stack = base.clone();
    stack
        .set_parameter(
            "coat",
            LayerParameter::GlintScale,
            LayerParameterValue::Scalar(0.2),
        )
        .unwrap();
    let scale_only = stack.preview(&profile);
    assert_eq!(
        scale_only.report.topology_hash.expect("admitted stack"),
        glint_free_hash,
        "the glint scale alone must not change the program"
    );

    // A positive density lowers a genuine two-scale mixture into the interface.
    stack
        .set_parameter(
            "coat",
            LayerParameter::GlintDensity,
            LayerParameterValue::Scalar(0.3),
        )
        .unwrap();
    let glinted = stack.preview(&profile);
    let glinted_hash = glinted.report.topology_hash.expect("admitted glinted stack");
    assert_ne!(
        glinted_hash, glint_free_hash,
        "an authored glint must change the program hash"
    );
    let program = glinted.program.expect("lowered glinted stack");
    let with_glint = program
        .nodes()
        .iter()
        .filter_map(|node| {
            program
                .interface_glint(node.id)
                .map(|glint| (node.id, glint))
        })
        .collect::<Vec<_>>();
    assert_eq!(with_glint.len(), 1, "exactly the coat interface carries a glint");
    assert_eq!(
        with_glint[0].1,
        prism_render_material::InterfaceGlint::new(0.2, 0.3).unwrap()
    );

    // The lowered body carries the narrowed sub-lobe and the stratified gate.
    let glinted_body = glinted.response_source.as_deref().unwrap_or_default();
    let glint_free_body = glint_free.response_source.as_deref().unwrap_or_default();
    assert!(
        glinted_body.contains("layer_gd") && glinted_body.contains("layer_gt"),
        "the glinted stack must lower into the two-scale mixture"
    );
    assert!(
        glinted_body.contains("layer_rpnd") && glinted_body.contains("layer_rqnd"),
        "both sub-lobes must be emitted"
    );
    assert!(
        !glint_free_body.contains("layer_gd") && !glint_free_body.contains("layer_rpnd"),
        "the glint-free stack must not carry mixture code"
    );

    // Dropping the density removes the mixture again, restoring the exact
    // glint-free program.
    stack
        .set_parameter(
            "coat",
            LayerParameter::GlintDensity,
            LayerParameterValue::Scalar(0.0),
        )
        .unwrap();
    let restored = stack.preview(&profile);
    assert_eq!(
        restored.report.topology_hash.expect("admitted stack"),
        glint_free_hash,
        "dropping the density must restore the glint-free program"
    );
    assert_eq!(
        restored.response_source, glint_free.response_source,
        "dropping the density must restore the exact generated body"
    );
}

#[test]
fn interface_anisotropy_parameters_round_trip_and_reject_out_of_range_values() {
    let mut stack = two_layer_stack();
    // Defaults are the isotropic identity on both parameters.
    assert_eq!(stack.layers()[0].interface_anisotropy(), 0.0);
    assert_eq!(stack.layers()[0].interface_rotation(), 0.0);
    stack
        .set_parameter(
            "coat",
            LayerParameter::InterfaceAnisotropy,
            LayerParameterValue::Scalar(0.4),
        )
        .expect("valid anisotropy");
    stack
        .set_parameter(
            "coat",
            LayerParameter::InterfaceRotation,
            LayerParameterValue::Scalar(-0.75),
        )
        .expect("valid rotation");
    let coat = &stack.layers()[0];
    assert_eq!(coat.interface_anisotropy(), 0.4);
    assert_eq!(coat.interface_rotation(), -0.75);
    assert_eq!(
        coat.parameter(LayerParameter::InterfaceAnisotropy).unwrap(),
        LayerParameterValue::Scalar(0.4)
    );
    assert_eq!(
        coat.parameter(LayerParameter::InterfaceRotation).unwrap(),
        LayerParameterValue::Scalar(-0.75)
    );

    // Untrusted range rejection goes through the same descriptor ranges the
    // runtime override API uses.
    for (parameter, value) in [
        (LayerParameter::InterfaceAnisotropy, 1.5f32),
        (LayerParameter::InterfaceAnisotropy, -0.1),
        (LayerParameter::InterfaceAnisotropy, f32::NAN),
        (LayerParameter::InterfaceRotation, 3.5),
        (LayerParameter::InterfaceRotation, -3.5),
        (LayerParameter::InterfaceRotation, f32::INFINITY),
    ] {
        let mut candidate = stack.clone();
        let error = candidate
            .set_parameter("coat", parameter, LayerParameterValue::Scalar(value))
            .expect_err("out-of-range value must be rejected");
        match error {
            LayerStackError::InvalidValue {
                parameter: reported,
                ..
            } => assert_eq!(reported, parameter),
            other => panic!("unexpected error for {parameter:?}: {other:?}"),
        }
        // A rejected edit leaves the stack unchanged.
        assert_eq!(candidate.layers()[0].interface_anisotropy(), 0.4);
        assert_eq!(candidate.layers()[0].interface_rotation(), -0.75);
    }
    // Range boundaries are accepted.
    let mut edge = stack.clone();
    for (parameter, value) in [
        (LayerParameter::InterfaceAnisotropy, 0.0f32),
        (LayerParameter::InterfaceAnisotropy, 1.0),
        (LayerParameter::InterfaceRotation, -3.141_592_7),
        (LayerParameter::InterfaceRotation, 3.141_592_7),
    ] {
        edge.set_parameter("coat", parameter, LayerParameterValue::Scalar(value))
            .expect("boundary value is inside the closed range");
    }

    // The XML extension always writes both inputs and reads them back.
    let xml = stack.to_xml().expect("serialised stack");
    assert!(
        xml.contains("name=\"interface_anisotropy\""),
        "anisotropy must be written: {xml}"
    );
    assert!(
        xml.contains("name=\"interface_rotation\""),
        "rotation must be written: {xml}"
    );
    let parsed = LayerStack::from_xml(&xml).expect("round-trip");
    assert_eq!(parsed, stack);
    assert_eq!(parsed.layers()[0].interface_anisotropy(), 0.4);
    assert_eq!(parsed.layers()[0].interface_rotation(), -0.75);

    // A document written before anisotropy existed has neither input and keeps
    // the isotropic default.
    let legacy = xml
        .replace(
            &format!("<input name=\"interface_anisotropy\" type=\"float\" value=\"0.4\" />"),
            "",
        )
        .replace(
            &format!("<input name=\"interface_rotation\" type=\"float\" value=\"-0.75\" />"),
            "",
        );
    if legacy != xml {
        let parsed = LayerStack::from_xml(&legacy).expect("legacy document still parses");
        assert_eq!(parsed.layers()[0].interface_anisotropy(), 0.0);
        assert_eq!(parsed.layers()[0].interface_rotation(), 0.0);
    }
    // A non-finite literal is rejected with the parameter-specific error
    // instead of a generic parse failure.
    let non_finite = xml.replace(
        "name=\"interface_anisotropy\" type=\"float\" value=\"0.4\"",
        "name=\"interface_anisotropy\" type=\"float\" value=\"NaN\"",
    );
    if non_finite != xml {
        let error = LayerStack::from_xml(&non_finite).expect_err("NaN anisotropy is rejected");
        match error {
            LayerStackError::InvalidValue { parameter, .. } => {
                assert_eq!(parameter, LayerParameter::InterfaceAnisotropy);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
}

#[test]
fn lowered_interface_anisotropy_changes_the_program_only_when_non_zero() {
    let base = two_layer_stack();
    let profile = capable_profile(&[4]);
    let isotropic = base.preview(&profile);
    let isotropic_hash = isotropic
        .report
        .topology_hash
        .expect("admitted topology hash");

    // Explicitly authored zero anisotropy is the isotropic identity: the
    // program hash and the generated body must not change at all.
    let mut zero = base.clone();
    zero.set_parameter(
        "coat",
        LayerParameter::InterfaceAnisotropy,
        LayerParameterValue::Scalar(0.0),
    )
    .unwrap();
    zero.set_parameter(
        "coat",
        LayerParameter::InterfaceRotation,
        LayerParameterValue::Scalar(0.0),
    )
    .unwrap();
    let zero_preview = zero.preview(&profile);
    assert_eq!(
        zero_preview.report.topology_hash,
        Some(isotropic_hash),
        "an authored zero anisotropy must keep the previous program hash"
    );
    assert_eq!(
        zero_preview.response_source, isotropic.response_source,
        "an authored zero anisotropy must keep the exact generated body"
    );

    // Non-zero anisotropy is a permutation change: different hash, and the
    // generated body carries the anisotropic lobe.
    let mut stretched = base.clone();
    stretched
        .set_parameter(
            "coat",
            LayerParameter::InterfaceAnisotropy,
            LayerParameterValue::Scalar(0.6),
        )
        .unwrap();
    let stretched_preview = stretched.preview(&profile);
    let stretched_hash = stretched_preview
        .report
        .topology_hash
        .expect("admitted anisotropic topology");
    assert_ne!(
        stretched_hash, isotropic_hash,
        "non-zero anisotropy must change the program hash"
    );
    let isotropic_body = isotropic.response_source.as_deref().unwrap_or_default();
    let stretched_body = stretched_preview.response_source.as_deref().unwrap_or_default();
    assert!(
        !isotropic_body.contains("layer_oax"),
        "the isotropic stack must not carry anisotropy code"
    );
    assert!(
        stretched_body.contains("layer_oax") && stretched_body.contains("layer_rat"),
        "the anisotropic stack must lower into the anisotropic lobe"
    );

    // Rotation alone is a distinct permutation of the same anisotropy.
    let mut rotated = stretched.clone();
    rotated
        .set_parameter(
            "coat",
            LayerParameter::InterfaceRotation,
            LayerParameterValue::Scalar(0.5),
        )
        .unwrap();
    let rotated_hash = rotated
        .preview(&profile)
        .report
        .topology_hash
        .expect("admitted rotated topology");
    assert_ne!(
        rotated_hash, stretched_hash,
        "the frame rotation must change the program hash"
    );
}

#[test]
fn film_parameters_lower_into_the_interface_and_default_to_no_film() {
    let mut stack = two_layer_stack();
    let profile = capable_profile(&[4]);
    let film_free = stack.preview(&profile);
    let film_free_hash = film_free.report.topology_hash.expect("admitted stack");
    let film_free_program = film_free.program.expect("lowered stack");
    assert!(
        film_free_program
            .nodes()
            .iter()
            .all(|node| film_free_program.interface_film(node.id).is_none()),
        "a stack without an authored film must not carry film metadata"
    );

    // Authoring an index alone keeps the interface film-free: the thickness is
    // the film's on/off switch, so the previous program hash is preserved.
    stack
        .set_parameter(
            "coat",
            LayerParameter::FilmIor,
            LayerParameterValue::Scalar(1.38),
        )
        .unwrap();
    let index_only = stack.preview(&profile);
    assert_eq!(
        index_only.report.topology_hash.expect("admitted stack"),
        film_free_hash,
        "the film index alone must not change the program"
    );
    assert_eq!(stack.layers()[0].film_ior(), 1.38);
    assert_eq!(stack.layers()[0].film_thickness_nm(), 0.0);
    assert_eq!(stack.layers()[0].film().unwrap(), None);

    // A positive thickness lowers a genuine film into the interface.
    stack
        .set_parameter(
            "coat",
            LayerParameter::FilmThickness,
            LayerParameterValue::Scalar(120.0),
        )
        .unwrap();
    let filmed = stack.preview(&profile);
    let filmed_hash = filmed.report.topology_hash.expect("admitted filmed stack");
    assert_ne!(
        filmed_hash, film_free_hash,
        "an authored film must change the program hash"
    );
    let program = filmed.program.expect("lowered filmed stack");
    let with_film = program
        .nodes()
        .iter()
        .filter_map(|node| program.interface_film(node.id).map(|film| (node.id, film)))
        .collect::<Vec<_>>();
    assert_eq!(with_film.len(), 1, "exactly the coat interface carries a film");
    assert_eq!(with_film[0].1.ior(), 1.38);
    assert_eq!(with_film[0].1.thickness_nm(), 120.0);
    let film = stack.layers()[0].film().unwrap().expect("authored film");
    assert_eq!(film.ior(), 1.38);
    assert_eq!(film.thickness_nm(), 120.0);

    // Removing the thickness removes the film again, restoring the exact
    // film-free program.
    stack
        .set_parameter(
            "coat",
            LayerParameter::FilmThickness,
            LayerParameterValue::Scalar(0.0),
        )
        .unwrap();
    let restored = stack.preview(&profile);
    assert_eq!(
        restored.report.topology_hash.expect("admitted stack"),
        film_free_hash,
        "dropping the thickness must restore the film-free program"
    );

    // Film inputs round-trip through the MaterialX extension.
    stack
        .set_parameter(
            "coat",
            LayerParameter::FilmThickness,
            LayerParameterValue::Scalar(275.5),
        )
        .unwrap();
    let xml = stack.to_xml().expect("serialized stack");
    let parsed = LayerStack::from_xml(&xml).expect("parsed stack");
    assert_eq!(parsed, stack);
    assert_eq!(parsed.layers()[0].film_ior(), 1.38);
    assert_eq!(parsed.layers()[0].film_thickness_nm(), 275.5);
    // Older documents without the film inputs stay film-free.
    let legacy = xml
        .lines()
        .filter(|line| {
            !line.contains("name=\"film_ior\"") && !line.contains("name=\"film_thickness\"")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let legacy_stack = LayerStack::from_xml(&legacy).expect("parsed legacy stack");
    assert_eq!(legacy_stack.layers()[0].film_ior(), 1.5);
    assert_eq!(legacy_stack.layers()[0].film_thickness_nm(), 0.0);

    // Out-of-range or non-finite film values are rejected without mutating the
    // stack.
    let before = stack.clone();
    for (parameter, value) in [
        (LayerParameter::FilmIor, 0.5f32),
        (LayerParameter::FilmIor, 4.5),
        (LayerParameter::FilmIor, f32::NAN),
        (LayerParameter::FilmThickness, -1.0),
        (LayerParameter::FilmThickness, 5_000.0),
        (LayerParameter::FilmThickness, f32::INFINITY),
    ] {
        let error = stack
            .set_parameter(
                "coat",
                parameter,
                LayerParameterValue::Scalar(value),
            )
            .expect_err("out-of-range film values must be rejected");
        assert!(
            matches!(error, LayerStackError::InvalidValue { .. }),
            "unexpected error for {parameter:?}={value}: {error:?}"
        );
        assert_eq!(stack, before, "a rejected film edit must not mutate the stack");
    }
    assert!(
        !LayerParameter::FilmIor.is_dynamic() && !LayerParameter::FilmThickness.is_dynamic(),
        "the film is baked into the emitted response and is static metadata"
    );
    assert!(LayerParameter::FilmIor.affects_permutation());
    assert!(LayerParameter::FilmThickness.affects_permutation());
    let descriptors = LayerParameter::ALL
        .iter()
        .map(|parameter| parameter.name())
        .collect::<BTreeSet<_>>();
    assert!(descriptors.contains("film_ior") && descriptors.contains("film_thickness"));
}

#[test]
fn film_spectrum_is_an_optional_stack_attribute_with_a_strict_parser() {
    let mut stack = two_layer_stack();
    let default_xml = stack.to_xml().expect("serialized default stack");
    assert!(
        !default_xml.contains("film_spectrum"),
        "the historical mode must stay out of the bytes:\n{default_xml}"
    );
    assert_eq!(stack.film_spectrum(), FilmSpectrum::ThreeChannel);

    // Selecting the spectral path writes exactly one optional attribute.
    stack.set_film_spectrum(FilmSpectrum::Spectral);
    assert_eq!(stack.film_spectrum(), FilmSpectrum::Spectral);
    let spectral_xml = stack.to_xml().expect("serialized spectral stack");
    assert_eq!(
        spectral_xml.matches("film_spectrum=\"spectral\"").count(),
        1,
        "{spectral_xml}"
    );
    let parsed = LayerStack::from_xml(&spectral_xml).expect("spectral stack parses");
    assert_eq!(parsed, stack);
    // Round-tripping the parsed document is byte stable: the attribute is not
    // duplicated and attribute order is unchanged.
    assert_eq!(
        parsed.to_xml().expect("re-serialized spectral stack"),
        spectral_xml
    );

    // An explicit historical spelling is accepted and normalises away, so it
    // reproduces the legacy bytes exactly.
    let explicit_default = spectral_xml.replace(
        "film_spectrum=\"spectral\"",
        "film_spectrum=\"three_channel\"",
    );
    let normalised = LayerStack::from_xml(&explicit_default).expect("explicit default parses");
    assert_eq!(normalised.film_spectrum(), FilmSpectrum::ThreeChannel);
    assert_eq!(
        normalised.to_xml().expect("normalised stack"),
        default_xml,
        "an explicit three_channel mode must not change the serialized bytes"
    );

    // Unknown spellings are malformed documents, never silently ignored.
    let unknown = default_xml.replacen(
        "<prism_layer_stack",
        "<prism_layer_stack film_spectrum=\"rainbow\"",
        1,
    );
    let error = LayerStack::from_xml(&unknown).expect_err("unknown mode must be rejected");
    assert!(
        matches!(error, LayerStackError::MalformedDocument { .. }),
        "unexpected error: {error:?}"
    );
    assert!(
        error
            .to_string()
            .contains("unknown film_spectrum 'rainbow'"),
        "{error}"
    );

    // Duplicate attributes stay rejected at the XML layer.
    let duplicate = default_xml.replacen(
        "<prism_layer_stack",
        "<prism_layer_stack film_spectrum=\"spectral\" film_spectrum=\"three_channel\"",
        1,
    );
    let error = LayerStack::from_xml(&duplicate).expect_err("duplicate attribute must be rejected");
    assert!(
        error.to_string().contains("is already defined"),
        "unexpected error: {error}"
    );
}

#[test]
fn film_spectrum_selection_changes_the_bound_source_but_not_the_program() {
    let mut stack = two_layer_stack();
    stack
        .set_parameter(
            "coat",
            LayerParameter::FilmIor,
            LayerParameterValue::Scalar(2.35),
        )
        .expect("author a strongly dispersive film index");
    stack
        .set_parameter(
            "coat",
            LayerParameter::FilmThickness,
            LayerParameterValue::Scalar(700.0),
        )
        .expect("author a film thickness");
    let profile = capable_profile(&[4]);

    let three = stack.preview(&profile);
    assert_eq!(three.film_spectrum, FilmSpectrum::ThreeChannel);
    let three_source = three.response_source.as_deref().expect("three channel body");
    assert!(
        !three_source.contains("layer_film_wl"),
        "the historical path must not bake spectral registers"
    );
    let three_hash = three.report.topology_hash.expect("admitted program");

    // The mode is a code-generation choice: the lowered optical program and
    // its transport cost are identical, so the report cannot change.
    stack.set_film_spectrum(FilmSpectrum::Spectral);
    let spectral = stack.preview(&profile);
    assert_eq!(spectral.film_spectrum, FilmSpectrum::Spectral);
    assert_eq!(
        spectral.report.topology_hash.expect("admitted program"),
        three_hash,
        "selecting a spectrum mode must not change the optical IR"
    );
    assert_eq!(spectral.transport_cost, three.transport_cost);
    let spectral_source = spectral
        .response_source
        .as_deref()
        .expect("spectral body");
    assert!(
        spectral_source.contains("let layer_film_wl=vec4<f32>"),
        "the spectral body must bake the wavelength register"
    );
    let three_bytes = three_source.len();
    let spectral_bytes = spectral_source.len();
    let delta = spectral_bytes as i64 - three_bytes as i64;
    eprintln!(
        "[authoring-spectral] three_bytes={three_bytes} spectral_bytes={spectral_bytes} delta={delta:+}B"
    );
    assert!(
        delta >= 700,
        "the baked sampler plus one spectrally evaluated interface must cost bytes: {delta:+}B"
    );
    assert!(
        spectral_source != three_source,
        "the two modes must not emit identical bodies"
    );

    // Deselecting the spectral path restores the exact historical bytes.
    stack.set_film_spectrum(FilmSpectrum::ThreeChannel);
    let restored = stack.preview(&profile);
    assert_eq!(restored.film_spectrum, FilmSpectrum::ThreeChannel);
    assert_eq!(restored.response_source.as_deref(), Some(three_source));
}

// -------------------------------------------------------------------------
// Layer identity
// -------------------------------------------------------------------------

/// One `<prism_layer>` element with a valid parameter set and an optional
/// identity attribute.
fn layer_element(name: &str, identity: Option<&str>) -> String {
    let identity = identity
        .map(|identity| format!(" id=\"{identity}\""))
        .unwrap_or_default();
    format!(
        "<prism_layer name=\"{name}\"{identity}>\
         <input name=\"surface_schema\" type=\"string\" value=\"4\" />\
         <input name=\"surface_content_hash\" type=\"string\" value=\"11\" />\
         <input name=\"interface_eta_a\" type=\"float\" value=\"1\" />\
         <input name=\"interface_eta_b\" type=\"float\" value=\"1.5\" />\
         <input name=\"medium_absorption\" type=\"color3\" value=\"0.1, 0.2, 0.3\" />\
         <input name=\"medium_thickness\" type=\"float\" value=\"0.25\" />\
         </prism_layer>"
    )
}

/// A well-formed stack document whose layers are given in parse order.
fn layer_document(layers: &str) -> String {
    format!(
        "<materialx version=\"1.39\"><prism_layer_stack name=\"s\" graph=\"g\" version=\"1\">\
         <input name=\"substrate_schema\" type=\"string\" value=\"4\" />\
         <input name=\"substrate_content_hash\" type=\"string\" value=\"10\" />\
         {layers}</prism_layer_stack></materialx>"
    )
}

/// Identities are allocated monotonically, survive reordering and are never
/// recycled, so a removed layer cannot be resurrected by a later insertion.
#[test]
fn layer_identities_are_monotonic_and_never_reused() {
    let mut stack = two_layer_stack();
    let base_identity = stack.layer("base").expect("base layer").identity();
    let coat_identity = stack.layer("coat").expect("coat layer").identity();
    assert_eq!(base_identity.get(), 1, "base was inserted first");
    assert_eq!(coat_identity.get(), 2);
    assert_eq!(base_identity.to_string(), "L1");
    assert_eq!(format!("{coat_identity}"), "L2");

    // Reordering changes positions only.
    stack.swap_layers(0, 1).expect("swap");
    assert_eq!(stack.layers()[0].identity(), base_identity);
    assert_eq!(stack.layers()[1].identity(), coat_identity);
    stack.move_layer(0, 1).expect("move");
    assert_eq!(stack.layers()[0].identity(), coat_identity);
    assert_eq!(stack.layer_index_of_identity(base_identity), Some(1));

    // Parameters are addressable by identity, which survives the reorder.
    stack
        .set_parameter_by_identity(
            base_identity,
            LayerParameter::FilmThickness,
            LayerParameterValue::Scalar(12.5),
        )
        .expect("identity still present");
    assert_eq!(
        stack.layer("base").expect("base layer").film_thickness_nm(),
        12.5
    );

    // Removing and reinserting allocates a new identity.
    let removed = stack.remove_layer("coat").expect("remove coat");
    assert_eq!(removed.identity(), coat_identity);
    stack
        .add_top_layer(layer("glaze", 4, 14, 1.0, 1.5, [0.2; 3], 0.1))
        .expect("add glaze");
    let glaze_identity = stack.layer("glaze").expect("glaze layer").identity();
    assert_ne!(glaze_identity, coat_identity);
    assert!(glaze_identity.get() > coat_identity.get());

    // The retired identity resolves to nothing and says so.
    assert_eq!(stack.layer_index_of_identity(coat_identity), None);
    assert_eq!(stack.layer_index_of_identity(glaze_identity), Some(0));
    let error = stack
        .layer_by_identity(coat_identity)
        .expect_err("retired identity");
    assert_eq!(
        error,
        LayerStackError::UnknownLayerIdentity {
            identity: coat_identity
        }
    );
    assert_eq!(error.to_string(), "unknown layer identity L2");
    assert_eq!(
        stack
            .set_parameter_by_identity(
                coat_identity,
                LayerParameter::FilmThickness,
                LayerParameterValue::Scalar(1.0),
            )
            .expect_err("retired identity"),
        LayerStackError::UnknownLayerIdentity {
            identity: coat_identity
        }
    );
}

/// Documents without `id` attributes keep their byte shape: synthetic
/// identities are never written, and only real divergence is spelled out.
#[test]
fn xml_writes_only_identities_that_differ_from_the_parse_order() {
    let legacy = layer_document(&format!(
        "{}{}",
        layer_element("coat", None),
        layer_element("base", None)
    ));
    let parsed = LayerStack::from_xml(&legacy).expect("legacy document");
    assert_eq!(ids(&parsed), ["coat", "base"]);
    assert_eq!(
        parsed.layer("coat").expect("coat layer").identity().get(),
        1,
        "an absent id is synthesised from the parse order"
    );
    assert_eq!(parsed.layer("base").expect("base layer").identity().get(), 2);

    // Round-trip is byte-stable: no `id` is introduced for synthetic values.
    let exported = parsed.to_xml().expect("serializable");
    assert!(!exported.contains(" id=\""), "unexpected id in {exported}");
    assert_eq!(
        LayerStack::from_xml(&exported).expect("reparsable"),
        parsed
    );
    assert_eq!(LayerStack::from_xml(&exported).expect("reparsable").to_xml().expect("serializable"), exported);

    // After a reorder the identities differ from the parse order, so they are
    // written out; the document then keeps them.
    let mut reordered = parsed.clone();
    reordered.swap_layers(0, 1).expect("swap");
    let xml = reordered.to_xml().expect("serializable");
    assert!(xml.contains("name=\"coat\" id=\"1\""), "missing id in {xml}");
    assert!(xml.contains("name=\"base\" id=\"2\""), "missing id in {xml}");
    let reparsed = LayerStack::from_xml(&xml).expect("reparsable");
    assert_eq!(reparsed, reordered);
    assert_eq!(reparsed.layers()[0].identity().get(), 2, "base keeps L2");
    assert_eq!(reparsed.layers()[1].identity().get(), 1, "coat keeps L1");
    assert_eq!(reparsed.to_xml().expect("serializable"), xml);

    // A fresh insertion receives a new identity that is also persisted.
    reordered
        .add_top_layer(layer("glaze", 4, 15, 1.0, 1.5, [0.3; 3], 0.2))
        .expect("add glaze");
    let xml = reordered.to_xml().expect("serializable");
    assert!(xml.contains("name=\"glaze\" id=\"3\""), "missing id in {xml}");
    assert_eq!(
        LayerStack::from_xml(&xml).expect("reparsable"),
        reordered,
        "identities survive a reordered round trip"
    );
}

/// `id` is strictly a nonzero decimal integer, and duplicates are refused
/// rather than silently renumbered.
#[test]
fn xml_layer_identity_attribute_is_strict() {
    for raw in ["0", "abc", "", "-1", "1.5"] {
        let xml = layer_document(&layer_element("coat", Some(raw)));
        let error = match LayerStack::from_xml(&xml) {
            Ok(_) => panic!("id '{raw}' must be rejected"),
            Err(error) => error,
        };
        assert!(
            matches!(error, LayerStackError::MalformedDocument { .. }),
            "id '{raw}' produced {error:?}"
        );
    }

    // Two layers cannot share an identity.
    let duplicate = layer_document(&format!(
        "{}{}",
        layer_element("coat", Some("7")),
        layer_element("base", Some("7"))
    ));
    let error = LayerStack::from_xml(&duplicate).expect_err("duplicate identity");
    assert!(
        matches!(error, LayerStackError::MalformedDocument { .. }),
        "{error:?}"
    );
    assert!(error.to_string().contains("L7"), "{error}");

    // Unknown attributes are still refused and are not read as identities.
    let unknown = layer_document(&layer_element("coat", None).replace(
        "<prism_layer name=\"coat\">",
        "<prism_layer name=\"coat\" hue=\"1\">",
    ));
    let error = LayerStack::from_xml(&unknown).expect_err("unknown attribute");
    assert!(
        matches!(error, LayerStackError::MalformedDocument { .. }),
        "{error:?}"
    );
    assert!(error.to_string().contains("hue"), "{error}");
}

// ---------------------------------------------------------------------------
// Single-scatter media (L26).
//
// `MediumScattering` is deliberately not a `LayerParameter`: the authored
// parameter set is frozen, so scattering travels as an optional per-layer input
// that is written only when it is non-zero. These tests pin the three things
// that contract depends on: the input round-trips, the lowered program is the
// same in both directions, and sigma_s == 0 leaves no trace at all.
// ---------------------------------------------------------------------------

#[test]
fn medium_scattering_round_trips_and_keeps_the_lowered_program() {
    let mut stack = two_layer_stack();
    let profile = capable_profile(&[4]);
    assert_eq!(stack.medium_model(), MediumModel::AbsorptionOnly);

    // A stack that authors no scattering writes no input at all.
    let scatter_free_xml = stack.to_xml().unwrap();
    assert!(
        !scatter_free_xml.contains("medium_scattering"),
        "a scatter-free stack must not grow a medium_scattering input: {scatter_free_xml}"
    );
    let parsed = LayerStack::from_xml(&scatter_free_xml).unwrap();
    assert!(parsed.layer("coat").unwrap().medium_scattering().is_none());
    assert_eq!(parsed.medium_model(), MediumModel::AbsorptionOnly);
    assert_eq!(parsed, stack);

    stack
        .set_medium_scattering("coat", Some(MediumScattering::isotropic(0.35).unwrap()))
        .unwrap();
    assert_eq!(stack.medium_model(), MediumModel::SingleScatter);
    assert_eq!(
        stack
            .layer("coat")
            .unwrap()
            .medium_scattering()
            .unwrap()
            .sigma_s(),
        0.35
    );
    assert!(stack.layer("base").unwrap().medium_scattering().is_none());
    // The absorption and thickness of the layer are untouched by scattering.
    assert_eq!(stack.layer("coat").unwrap().medium(), ([0.1, 0.2, 0.3], 0.25));

    let in_memory = stack.preview(&profile);
    let in_memory_hash = in_memory.report.topology_hash.expect("admitted stack");
    let scatter_free_hash = LayerStack::from_xml(&scatter_free_xml)
        .unwrap()
        .preview(&profile)
        .report
        .topology_hash
        .expect("admitted stack");
    assert_ne!(
        in_memory_hash, scatter_free_hash,
        "authored scattering must change the lowered program"
    );

    let xml = stack.to_xml().unwrap();
    assert!(
        xml.contains("<input name=\"medium_scattering\" type=\"float\" value=\"0.35\" />"),
        "{xml}"
    );
    let restored = LayerStack::from_xml(&xml).unwrap();
    assert_eq!(restored.medium_model(), MediumModel::SingleScatter);
    assert_eq!(
        restored
            .layer("coat")
            .unwrap()
            .medium_scattering()
            .unwrap()
            .sigma_s(),
        0.35
    );
    assert!(restored.layer("base").unwrap().medium_scattering().is_none());
    // The parsed stack lowers to the very same program as the authored one.
    assert_eq!(
        restored.preview(&profile).report.topology_hash.unwrap(),
        in_memory_hash
    );
    // Serialization stays canonical and deterministic.
    assert_eq!(restored, stack);
    assert_eq!(restored.to_xml().unwrap(), xml);
}

#[test]
fn medium_anisotropy_round_trips_only_on_scattering_layers() {
    let mut stack = two_layer_stack();
    let profile = capable_profile(&[4]);
    let isotropic_hash = stack.preview(&profile).report.topology_hash.unwrap();

    // No scattering medium, no anisotropy: the authored value is refused
    // instead of silently going nowhere.
    let error = stack
        .set_parameter(
            "coat",
            LayerParameter::MediumAnisotropy,
            LayerParameterValue::Scalar(0.5),
        )
        .expect_err("anisotropy needs a scattering medium");
    assert_eq!(
        error,
        LayerStackError::InvalidValue {
            parameter: LayerParameter::MediumAnisotropy,
            reason: "medium anisotropy needs a scattering medium on the layer".to_owned(),
        }
    );
    assert_eq!(stack, two_layer_stack());

    stack
        .set_medium_scattering("coat", Some(MediumScattering::isotropic(0.4).unwrap()))
        .unwrap();
    // An isotropic medium still writes no anisotropy input.
    let isotropic_xml = stack.to_xml().unwrap();
    assert!(!isotropic_xml.contains("medium_anisotropy"));

    stack
        .set_parameter(
            "coat",
            LayerParameter::MediumAnisotropy,
            LayerParameterValue::Scalar(0.6),
        )
        .unwrap();
    let forward = stack
        .layer("coat")
        .unwrap()
        .medium_scattering()
        .expect("scattering survives the anisotropy edit");
    assert_eq!(forward.sigma_s(), 0.4);
    assert_eq!(forward.g(), 0.6);
    // `1 - 0.6` is not exactly `0.4` in `f32`, so the delta-scaled coefficient
    // is compared at the tolerance the register itself would differ by.
    assert!(
        (forward.forward_scattering() - 0.16).abs() < 1.0e-6,
        "{}",
        forward.forward_scattering()
    );
    // The emitted register carries the delta-scaled coefficient, so the
    // program hash moves even though `sigma_s` did not.
    let forward_hash = stack.preview(&profile).report.topology_hash.unwrap();
    assert_ne!(forward_hash, isotropic_hash);

    // XML carries `g` and only `g`, and the round trip is canonical.
    let xml = stack.to_xml().unwrap();
    assert!(
        xml.contains("<input name=\"medium_anisotropy\" type=\"float\" value=\"0.6\" />"),
        "{xml}"
    );
    let restored = LayerStack::from_xml(&xml).unwrap();
    assert_eq!(restored, stack);
    assert_eq!(restored.to_xml().unwrap(), xml);
    assert_eq!(
        restored.preview(&profile).report.topology_hash.unwrap(),
        forward_hash
    );

    // A document that carries `g` without the scattering record is malformed.
    let stripped: String = xml
        .lines()
        .filter(|line| !line.contains("name=\"medium_scattering\""))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(matches!(
        LayerStack::from_xml(&stripped),
        Err(LayerStackError::MalformedDocument { .. })
    ));

    // Clearing the scattering record clears `g` with it.
    stack.set_medium_scattering("coat", None).unwrap();
    assert_eq!(
        stack.preview(&profile).report.topology_hash.unwrap(),
        isotropic_hash
    );
    assert!(!stack.to_xml().unwrap().contains("medium_anisotropy"));
}

#[test]
fn zero_medium_scattering_removes_the_input_and_restores_the_program_hash() {
    let mut stack = two_layer_stack();
    let profile = capable_profile(&[4]);
    let baseline = stack.preview(&profile).report.topology_hash.unwrap();

    stack
        .set_medium_scattering("coat", Some(MediumScattering::isotropic(0.4).unwrap()))
        .unwrap();
    assert!(stack.to_xml().unwrap().contains("medium_scattering"));

    // An explicit zero normalizes to "no scattering": no input is written.
    stack
        .set_medium_scattering("coat", Some(MediumScattering::isotropic(0.0).unwrap()))
        .unwrap();
    assert!(stack.layer("coat").unwrap().medium_scattering().is_none());
    assert_eq!(stack.medium_model(), MediumModel::AbsorptionOnly);
    assert!(!stack.to_xml().unwrap().contains("medium_scattering"));

    // Authoring scattering again and removing it returns the exact program.
    stack
        .set_medium_scattering("coat", Some(MediumScattering::isotropic(0.4).unwrap()))
        .unwrap();
    let scattered = stack.preview(&profile).report.topology_hash.unwrap();
    assert_ne!(scattered, baseline);
    stack.set_medium_scattering("coat", None).unwrap();
    assert_eq!(
        stack.preview(&profile).report.topology_hash.unwrap(),
        baseline,
        "removing scattering must restore the bit-identical absorption-only program"
    );
    assert_eq!(
        stack.to_xml().unwrap().contains("medium_scattering"),
        false
    );
    // The whole stack is byte-identical to the never-scattered one.
    assert_eq!(stack, two_layer_stack());
}

#[test]
fn medium_scattering_input_rejects_malformed_values() {
    let valid_substrate = "<input name=\"substrate_schema\" type=\"string\" value=\"4\" /><input name=\"substrate_content_hash\" type=\"string\" value=\"10\" />";
    let layer_with = |scattering: &str| {
        format!(
            "<prism_layer name=\"coat\"><input name=\"surface_schema\" type=\"string\" value=\"4\" /><input name=\"surface_content_hash\" type=\"string\" value=\"11\" /><input name=\"interface_eta_a\" type=\"float\" value=\"1\" /><input name=\"interface_eta_b\" type=\"float\" value=\"1.5\" /><input name=\"medium_absorption\" type=\"color3\" value=\"0.1, 0.2, 0.3\" /><input name=\"medium_thickness\" type=\"float\" value=\"0.25\" />{scattering}</prism_layer>"
        )
    };
    let malformed = |scattering: &str, fragment: &str| {
        let xml = stack_body(&format!("{valid_substrate}{}", layer_with(scattering)));
        let error = LayerStack::from_xml(&xml).unwrap_err();
        assert!(
            matches!(error, LayerStackError::MalformedDocument { .. }),
            "expected MalformedDocument for '{scattering}', got {error:?}"
        );
        let text = error.to_string();
        assert!(text.contains(fragment), "unexpected error text: {text}");
    };

    // The shared XML reader rejects non-numeric floats before the stack ever
    // sees them, so that failure is an `InvalidXml` rather than a malformed
    // layer stack.
    let non_numeric = LayerStack::from_xml(&stack_body(&format!(
        "{valid_substrate}{}",
        layer_with("<input name=\"medium_scattering\" type=\"float\" value=\"abc\" />")
    )))
    .unwrap_err();
    assert!(
        matches!(non_numeric, LayerStackError::InvalidXml(_)),
        "unexpected error {non_numeric:?}"
    );
    assert!(non_numeric.to_string().contains("abc"), "{non_numeric}");

    // Negative and non-finite values are refused by the scattering type itself,
    // so they surface as a malformed document that names the input.
    malformed(
        "<input name=\"medium_scattering\" type=\"float\" value=\"-0.5\" />",
        "medium_scattering",
    );
    malformed(
        "<input name=\"medium_scattering\" type=\"float\" value=\"-0.5\" />",
        "medium_scattering",
    );
    let non_finite = LayerStack::from_xml(&stack_body(&format!(
        "{valid_substrate}{}",
        layer_with("<input name=\"medium_scattering\" type=\"float\" value=\"NaN\" />")
    )))
    .unwrap_err();
    assert!(
        matches!(non_finite, LayerStackError::InvalidXml(_)),
        "unexpected error {non_finite:?}"
    );
    // The input contract is strict about its type as well.
    malformed(
        "<input name=\"medium_scattering\" type=\"color3\" value=\"0.1, 0.2, 0.3\" />",
        "medium_scattering",
    );

    // A zero value is accepted and means "no scattering".
    let xml = stack_body(&format!(
        "{valid_substrate}{}",
        layer_with("<input name=\"medium_scattering\" type=\"float\" value=\"0\" />")
    ));
    let parsed = LayerStack::from_xml(&xml).unwrap();
    assert!(parsed.layer("coat").unwrap().medium_scattering().is_none());
    assert_eq!(parsed.medium_model(), MediumModel::AbsorptionOnly);
}

#[test]
fn medium_scattering_edit_bumps_the_revision_and_survives_the_document() {
    let mut workbench = LayerStackWorkbench::from_layer_stack(two_layer_stack()).unwrap();
    let profile = capable_profile(&[4]);
    let baseline = workbench.revision();
    let baseline_hash = workbench
        .preview(&profile)
        .unwrap()
        .report
        .topology_hash
        .expect("admitted stack");
    assert!(!workbench.is_dirty());

    workbench
        .set_medium_scattering("coat", Some(MediumScattering::isotropic(0.5).unwrap()))
        .unwrap();
    assert_eq!(workbench.revision(), baseline + 1);
    assert!(workbench.is_dirty());
    assert_eq!(workbench.layer_stack().unwrap().medium_model(), MediumModel::SingleScatter);
    let scattered_hash = workbench
        .preview(&profile)
        .unwrap()
        .report
        .topology_hash
        .expect("admitted scatter stack");
    assert_ne!(scattered_hash, baseline_hash);

    // The edit lives in the document, so a full export/import keeps it.
    let exported = workbench.export();
    assert!(exported.contains("medium_scattering"), "{exported}");
    let restored = LayerStackWorkbench::from_document(parse_materialx(&exported).unwrap())
        .expect("reimported workbench");
    assert_eq!(restored.layer_stack().unwrap().medium_model(), MediumModel::SingleScatter);
    assert_eq!(
        restored
            .layer_stack()
            .unwrap()
            .layer("coat")
            .unwrap()
            .medium_scattering()
            .unwrap()
            .sigma_s(),
        0.5
    );
    assert_eq!(
        restored
            .preview(&profile)
            .unwrap()
            .report
            .topology_hash
            .expect("admitted reimported stack"),
        scattered_hash
    );

    // Undo removes the authored scattering and restores the program.
    assert!(workbench.undo().unwrap());
    assert!(workbench
        .layer_stack()
        .unwrap()
        .layer("coat")
        .unwrap()
        .medium_scattering()
        .is_none());
    assert_eq!(workbench.layer_stack().unwrap().medium_model(), MediumModel::AbsorptionOnly);
    assert_eq!(
        workbench
            .preview(&profile)
            .unwrap()
            .report
            .topology_hash
            .expect("admitted undo stack"),
        baseline_hash
    );
}

#[test]
fn sheen_parameters_round_trip_and_reject_out_of_range_values() {
    let mut stack = two_layer_stack();
    // Defaults: the sheen-free interface, i.e. a zero weight at a mid
    // roughness.
    assert_eq!(stack.layers()[0].sheen_weight(), 0.0);
    assert_eq!(stack.layers()[0].sheen_roughness(), 0.5);
    assert_eq!(stack.layers()[0].sheen(), None);
    assert_eq!(
        stack.layers()[0]
            .parameter(LayerParameter::SheenWeight)
            .unwrap(),
        LayerParameterValue::Scalar(0.0)
    );
    assert_eq!(
        stack.layers()[0]
            .parameter(LayerParameter::SheenRoughness)
            .unwrap(),
        LayerParameterValue::Scalar(0.5)
    );

    stack
        .set_parameter(
            "coat",
            LayerParameter::SheenWeight,
            LayerParameterValue::Scalar(0.4),
        )
        .expect("valid fibre weight");
    stack
        .set_parameter(
            "coat",
            LayerParameter::SheenRoughness,
            LayerParameterValue::Scalar(0.3),
        )
        .expect("valid fibre roughness");
    let coat = &stack.layers()[0];
    assert_eq!(coat.sheen_weight(), 0.4);
    assert_eq!(coat.sheen_roughness(), 0.3);
    assert_eq!(
        coat.sheen(),
        Some(prism_render_material::optical::InterfaceSheen::new(0.3, 0.4).unwrap())
    );

    // Untrusted range rejection goes through the same descriptor ranges the
    // runtime override API uses. `sheen_roughness` is the open lower bound of
    // `InterfaceSheen`, so a zero Charlie width is rejected rather than
    // silently dropped by `sheen()`.
    for (parameter, value) in [
        (LayerParameter::SheenWeight, 1.5f32),
        (LayerParameter::SheenWeight, -0.1),
        (LayerParameter::SheenWeight, f32::NAN),
        (LayerParameter::SheenRoughness, 0.0),
        (LayerParameter::SheenRoughness, -0.5),
        (LayerParameter::SheenRoughness, 1.05),
        (LayerParameter::SheenRoughness, f32::INFINITY),
    ] {
        let mut candidate = stack.clone();
        let error = candidate
            .set_parameter("coat", parameter, LayerParameterValue::Scalar(value))
            .expect_err("out-of-range fibre value must be rejected");
        match error {
            LayerStackError::InvalidValue {
                parameter: reported,
                ..
            } => assert_eq!(reported, parameter),
            other => panic!("unexpected error for {parameter:?}: {other:?}"),
        }
        assert_eq!(candidate.layers()[0].sheen_weight(), 0.4);
        assert_eq!(candidate.layers()[0].sheen_roughness(), 0.3);
    }
    // Range boundaries are accepted; the weight is the on/off switch, so a
    // zero weight is the identity while any roughness stays legal.
    let mut edge = stack.clone();
    for (parameter, value) in [
        (LayerParameter::SheenWeight, 0.0f32),
        (LayerParameter::SheenWeight, 1.0),
        (LayerParameter::SheenRoughness, f32::MIN_POSITIVE),
        (LayerParameter::SheenRoughness, 1.0),
    ] {
        edge.set_parameter("coat", parameter, LayerParameterValue::Scalar(value))
            .expect("boundary value is inside the closed range");
    }

    // The XML extension always writes both inputs and reads them back.
    let xml = stack.to_xml().expect("serialised stack");
    assert!(
        xml.contains("name=\"sheen_weight\""),
        "fibre weight must be written: {xml}"
    );
    assert!(
        xml.contains("name=\"sheen_roughness\""),
        "fibre roughness must be written: {xml}"
    );
    let parsed = LayerStack::from_xml(&xml).expect("round-trip");
    assert_eq!(parsed, stack);
    assert_eq!(parsed.layers()[0].sheen_weight(), 0.4);
    assert_eq!(parsed.layers()[0].sheen_roughness(), 0.3);

    // A document written before the fibre lobe existed has neither input and
    // keeps the sheen-free default.
    let legacy = xml
        .lines()
        .filter(|line| {
            !line.contains("name=\"sheen_weight\"") && !line.contains("name=\"sheen_roughness\"")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let legacy_stack = LayerStack::from_xml(&legacy).expect("legacy document still parses");
    assert_eq!(legacy_stack.layers()[0].sheen_weight(), 0.0);
    assert_eq!(legacy_stack.layers()[0].sheen_roughness(), 0.5);
    assert_eq!(legacy_stack, two_layer_stack());

    // A non-finite literal is rejected with the parameter-specific error
    // instead of a generic parse failure.
    let non_finite = xml
        .lines()
        .map(|line| {
            if line.contains("name=\"sheen_weight\"") {
                line.replace("value=\"0.4\"", "value=\"NaN\"")
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let error = LayerStack::from_xml(&non_finite).expect_err("NaN fibre weight is rejected");
    match error {
        LayerStackError::InvalidValue { parameter, .. } => {
            assert_eq!(parameter, LayerParameter::SheenWeight);
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn lowered_sheen_parameters_reach_the_interface_and_identity_keeps_the_program() {
    let base = two_layer_stack();
    let profile = capable_profile(&[4]);
    let sheen_free = base.preview(&profile);
    let sheen_free_hash = sheen_free.report.topology_hash.expect("admitted stack");
    let sheen_free_program = sheen_free.program.expect("lowered stack");
    assert!(
        sheen_free_program
            .nodes()
            .iter()
            .all(|node| sheen_free_program.interface_sheen(node.id).is_none()),
        "a stack without an authored fibre lobe must not carry sheen metadata"
    );

    // Authoring the roughness alone keeps the identity: the weight is the
    // on/off switch, so the previous program hash is preserved.
    let mut stack = base.clone();
    stack
        .set_parameter(
            "coat",
            LayerParameter::SheenRoughness,
            LayerParameterValue::Scalar(0.2),
        )
        .unwrap();
    let roughness_only = stack.preview(&profile);
    assert_eq!(
        roughness_only.report.topology_hash.expect("admitted stack"),
        sheen_free_hash,
        "the fibre roughness alone must not change the program"
    );

    // A non-zero weight lowers a genuine fibre lobe into the interface.
    stack
        .set_parameter(
            "coat",
            LayerParameter::SheenWeight,
            LayerParameterValue::Scalar(0.5),
        )
        .unwrap();
    let sheened = stack.preview(&profile);
    let sheened_hash = sheened.report.topology_hash.expect("admitted sheened stack");
    assert_ne!(
        sheened_hash, sheen_free_hash,
        "an authored fibre lobe must change the program hash"
    );
    let program = sheened.program.expect("lowered sheened stack");
    let with_sheen = program
        .nodes()
        .iter()
        .filter_map(|node| {
            program
                .interface_sheen(node.id)
                .map(|sheen| (node.id, sheen))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        with_sheen.len(),
        1,
        "exactly the coat interface carries a fibre lobe"
    );
    assert_eq!(
        with_sheen[0].1,
        prism_render_material::optical::InterfaceSheen::new(0.2, 0.5).unwrap()
    );

    // The lowered body carries exactly one additive fibre register per layer
    // and the shared helper call, baked with the authored constants.
    let sheened_body = sheened.response_source.as_deref().unwrap_or_default();
    let sheen_free_body = sheen_free.response_source.as_deref().unwrap_or_default();
    assert!(
        sheened_body.contains("prism_layer_sheen_lobe("),
        "the fibre lobe must be emitted"
    );
    assert!(
        sheened_body.contains("0.2,0.5"),
        "the authored roughness and weight must be baked as literals"
    );
    assert!(
        !sheen_free_body.contains("prism_layer_sheen_lobe("),
        "a sheen-free stack must not emit the fibre helper"
    );
    assert_eq!(
        sheened_body.matches("let layer_fibre").count(),
        sheen_free_body.matches("let layer_fibre").count() + 1,
        "the fibre register is emitted once per sheened layer"
    );
}
