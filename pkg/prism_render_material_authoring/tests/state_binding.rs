//! State-driven layer parameter binding: mapping, purity, XML contract and
//! hostile-input behaviour.

#![allow(missing_docs, reason = "integration tests are self-describing")]

use std::panic::{catch_unwind, AssertUnwindSafe};

use prism_render_material::state_graph::{
    MaterialStateGraph, MaterialStateKey, MaterialStateKind, MaterialStateValue, MaterialStateValues,
};
use prism_render_material::ClosureSchemaId;
use prism_render_material_authoring::*;

// -------------------------------------------------------------------------
// Fixtures
// -------------------------------------------------------------------------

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

/// `coat` is layer `0`, `base` is layer `1`.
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

fn wetness(value: f32) -> MaterialStateValues {
    MaterialStateValues::from_sparse(&[MaterialStateValue::new(
        MaterialStateKind::Wetness,
        value,
    )])
    .expect("valid wetness block")
}

/// Identity of the fixture's bottom layer (`base`), which occupies index `1`.
fn base() -> LayerIdentity {
    LayerIdentity::new(1).expect("identity 1")
}

/// Identity of the fixture's top layer (`coat`), which occupies index `0`.
fn coat() -> LayerIdentity {
    LayerIdentity::new(2).expect("identity 2")
}

/// An identity no fixture stack ever allocates, standing in for a removed
/// layer: bindings must fail loudly rather than slide onto a neighbour.
fn retired() -> LayerIdentity {
    LayerIdentity::new(7).expect("identity 7")
}

fn binding(
    kind: MaterialStateKind,
    layer: LayerIdentity,
    parameter: LayerParameter,
    min: f32,
    max: f32,
) -> StateBinding {
    StateBinding::new(kind, layer, parameter, (min, max)).expect("valid binding")
}

fn set_of(bindings: &[StateBinding]) -> StateBindingSet {
    let mut set = StateBindingSet::new();
    for binding in bindings {
        set.push(*binding).expect("unique binding");
    }
    set
}

fn scalar(stack: &LayerStack, layer: usize, parameter: LayerParameter) -> f32 {
    let id = stack.layers()[layer].id().to_owned();
    match stack.parameter(&id, parameter).expect("readable parameter") {
        LayerParameterValue::Scalar(value) => value,
        other => panic!("expected scalar, got {other:?}"),
    }
}

/// Every `(layer, parameter)` whose value differs between the two stacks.
fn differing_parameters(
    before: &LayerStack,
    after: &LayerStack,
) -> Vec<(usize, LayerParameter)> {
    let mut differing = Vec::new();
    for (index, (old, new)) in before.layers().iter().zip(after.layers()).enumerate() {
        for parameter in LayerParameter::ALL {
            if old.parameter(parameter).expect("old value") != new.parameter(parameter).expect("new value")
            {
                differing.push((index, parameter));
            }
        }
    }
    differing
}

// -------------------------------------------------------------------------
// Mapping
// -------------------------------------------------------------------------

#[test]
fn wetness_maps_onto_anisotropy_range() {
    let mut set = set_of(&[binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::InterfaceAnisotropy,
        0.0,
        1.0,
    )]);
    let stack = two_layer_stack();

    for (state, expected) in [(0.0_f32, 0.0_f32), (0.5, 0.5), (1.0, 1.0)] {
        let driven = set.apply(&stack, &wetness(state)).expect("apply");
        assert_eq!(scalar(&driven, 0, LayerParameter::InterfaceAnisotropy), expected);
        assert_eq!(set.values_for(&wetness(state))[0].1, expected);
    }

    // A saturated state cannot exceed the declared range.
    assert_eq!(
        set.iter().next().expect("one binding").resolve(2.0),
        1.0,
        "wetness above its kind range saturates"
    );

    set.remove(coat(), LayerParameter::InterfaceAnisotropy)
        .expect("binding present");
    assert!(set.is_empty());
}

#[test]
fn wetness_maps_onto_film_thickness_range() {
    let set = set_of(&[
        binding(
            MaterialStateKind::Wetness,
            base(),
            LayerParameter::FilmIor,
            1.0,
            2.0,
        ),
        binding(
            MaterialStateKind::Wetness,
            coat(),
            LayerParameter::FilmThickness,
            0.0,
            200.0,
        ),
        binding(
            MaterialStateKind::Wetness,
            coat(),
            LayerParameter::InterfaceRotation,
            -1.0,
            1.0,
        ),
    ]);
    let stack = two_layer_stack();

    // `values_for` is sorted by `(layer, parameter)` regardless of push order.
    let resolved = set.values_for(&wetness(0.5));
    assert_eq!(
        resolved
            .iter()
            .map(|(target, _)| *target)
            .collect::<Vec<_>>(),
        vec![
            (base(), LayerParameter::FilmIor),
            (coat(), LayerParameter::InterfaceRotation),
            (coat(), LayerParameter::FilmThickness),
        ]
    );
    assert_eq!(
        resolved.iter().map(|(_, value)| *value).collect::<Vec<_>>(),
        vec![1.5, 0.0, 100.0]
    );

    let driven = set.apply(&stack, &wetness(0.25)).expect("apply");
    assert_eq!(scalar(&driven, 0, LayerParameter::FilmThickness), 50.0);
    assert_eq!(scalar(&driven, 0, LayerParameter::InterfaceRotation), -0.5);
    assert_eq!(scalar(&driven, 1, LayerParameter::FilmIor), 1.25);
}

#[test]
fn bound_state_saturates_at_kind_endpoints() {
    let anisotropy = binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::InterfaceAnisotropy,
        0.0,
        1.0,
    );
    assert_eq!(anisotropy.resolve(-1.0), 0.0);
    assert_eq!(anisotropy.resolve(-0.001), 0.0);
    assert_eq!(anisotropy.resolve(1.001), 1.0);
    assert_eq!(anisotropy.resolve(f32::INFINITY), 0.0);
    assert_eq!(anisotropy.resolve(f32::NEG_INFINITY), 0.0);
    assert_eq!(anisotropy.resolve(f32::NAN), 0.0);

    // The state block itself rejects out-of-range values, so the clamp above is
    // the only defensive path; a saturated value can never enter through it.
    assert!(MaterialStateValues::from_sparse(&[MaterialStateValue::new(
        MaterialStateKind::Wetness,
        1.5
    )])
    .is_err());
}

#[test]
fn temperature_uses_declared_kind_range() {
    let (kind_min, kind_max) = MaterialStateKind::Temperature.range();
    assert_eq!((kind_min, kind_max), (-273.15, 10_000.0));

    let binding = binding(
        MaterialStateKind::Temperature,
        coat(),
        LayerParameter::FilmThickness,
        0.0,
        1500.0,
    );
    assert_eq!(binding.resolve(kind_min), 0.0);
    assert_eq!(binding.resolve(kind_max), 1500.0);
    // 0 °C sits 273.15 K above the kind minimum.
    let freezing = binding.resolve(0.0);
    let expected_freezing = 1500.0 * 273.15 / 10_273.15;
    assert!(
        (freezing - expected_freezing).abs() < 1.0e-3,
        "expected ~{expected_freezing}, got {freezing}"
    );

    // Below absolute-zero and above the declared maximum both saturate.
    assert_eq!(binding.resolve(-400.0), 0.0);
    assert_eq!(binding.resolve(20_000.0), 1500.0);

    let middle = binding.resolve(5000.0);
    let expected = 1500.0 * (5000.0 + 273.15) / (10_000.0 + 273.15);
    assert!(
        (middle - expected).abs() < 1.0e-2,
        "expected ~{expected}, got {middle}"
    );
}

#[test]
fn equal_bounds_produce_a_constant() {
    let binding = binding(
        MaterialStateKind::Snow,
        coat(),
        LayerParameter::FilmIor,
        1.5,
        1.5,
    );
    for state in [0.0_f32, 0.25, 0.5, 1.0] {
        assert_eq!(binding.resolve(state), 1.5);
    }

    let stack = two_layer_stack();
    let mut values = MaterialStateValues::default();
    values.set(MaterialStateKind::Snow, 0.9).expect("valid snow");
    let driven = set_of(&[binding])
        .apply(&stack, &values)
        .expect("apply constant binding");
    assert_eq!(scalar(&driven, 0, LayerParameter::FilmIor), 1.5);
}

// -------------------------------------------------------------------------
// XML
// -------------------------------------------------------------------------

#[test]
fn every_kind_round_trips_through_xml_by_name() {
    let mut names = Vec::new();
    for kind in MaterialStateKind::ALL {
        let name = kind.name();
        assert!(!names.contains(&name), "duplicate kind name {name}");
        names.push(name);

        let set = set_of(&[binding(
            kind,
            coat(),
            LayerParameter::FilmThickness,
            0.0,
            1_000.0,
        )]);
        let xml = set.to_xml().expect("serializable");
        assert!(
            xml.contains(&format!("kind=\"{name}\"")),
            "missing {name} in {xml}"
        );

        let parsed = StateBindingSet::from_xml(&xml).expect("reparsable");
        assert_eq!(parsed, set);
        let parsed_binding = parsed.iter().next().expect("one binding");
        assert_eq!(parsed_binding.kind(), kind);
        assert_eq!(parsed_binding.kind().name(), name);
        assert_eq!(parsed.content_hash(), set.content_hash());
    }
    assert_eq!(names.len(), MaterialStateKind::ALL.len());
    assert_eq!(names.len(), 9);
}

#[test]
fn xml_shape_matches_the_documented_form() {
    let set = set_of(&[binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmThickness,
        0.0,
        200.0,
    )]);
    let xml = set.to_xml().expect("serializable");
    assert!(
        xml.contains("<prism_state_bindings version=\"2\">"),
        "unexpected set element in {xml}"
    );
    assert!(
        xml.contains(
            "<prism_state_binding kind=\"wetness\" layer=\"2\" max=\"200\" min=\"0\" \
             parameter=\"film_thickness\" />"
        ),
        "unexpected binding element in {xml}"
    );
    assert_eq!(STATE_BINDINGS_VERSION, 2);
    assert_eq!(STATE_BINDINGS_LEGACY_INDEX_VERSION, 1);
    assert_eq!(STATE_BINDINGS_CATEGORY, "prism_state_bindings");
    assert_eq!(STATE_BINDING_CATEGORY, "prism_state_binding");
    assert_eq!(MAX_STATE_BINDINGS_XML_BYTES, 1_048_576);
}

#[test]
fn bindings_embed_in_a_material_document() {
    let set = set_of(&[
        binding(
            MaterialStateKind::Wetness,
            coat(),
            LayerParameter::FilmThickness,
            0.0,
            200.0,
        ),
        binding(
            MaterialStateKind::Wear,
            base(),
            LayerParameter::FilmIor,
            1.0,
            2.0,
        ),
    ]);

    let element = set.to_document_element().expect("element");
    let mut document = Document::default();
    document.elements.push(element.clone());

    // The standalone document and the embedded element are the same payload.
    assert_eq!(
        export_materialx(&document),
        set.to_xml().expect("serializable")
    );
    assert_eq!(
        StateBindingSet::from_document(&document).expect("embedded set"),
        set
    );
    assert_eq!(
        StateBindingSet::from_document_element(&element).expect("element"),
        set
    );

    // An unrelated document has no bindings, and two payloads is ambiguous.
    assert_eq!(
        StateBindingSet::from_document(&Document::default()).expect_err("empty"),
        StateBindingError::MissingBindings
    );
    document.elements.push(element);
    assert_eq!(
        StateBindingSet::from_document(&document).expect_err("ambiguous"),
        StateBindingError::MultipleBindings { count: 2 }
    );
}

#[test]
fn xml_rejects_unknown_names_and_malformed_shape() {
    let unknown_parameter = document("2", &binding_xml("wetness", "2", "roughness", "0", "1"));
    let error = StateBindingSet::from_xml(&unknown_parameter).expect_err("unknown parameter");
    assert_eq!(
        error,
        StateBindingError::UnknownParameter("roughness".to_owned())
    );
    assert_eq!(error.code(), "unknown_parameter");

    let unknown_kind = document("2", &binding_xml("soot", "2", "film_thickness", "0", "200"));
    let error = StateBindingSet::from_xml(&unknown_kind).expect_err("unknown kind");
    assert_eq!(error, StateBindingError::UnknownKind("soot".to_owned()));
    assert_eq!(error.code(), "unknown_kind");

    // Missing and unsupported versions.
    let missing =
        "<?xml version=\"1.0\"?>\n<materialx>\n<prism_state_bindings>\n</prism_state_bindings>\n</materialx>\n";
    assert_eq!(
        StateBindingSet::from_xml(missing)
            .expect_err("version required")
            .code(),
        "malformed_document"
    );
    assert_eq!(
        StateBindingSet::from_xml(&document("3", ""))
            .expect_err("version bounded")
            .code(),
        "malformed_document"
    );

    // Version 1 is the index-addressed schema: it is refused here with a
    // pointer to the migration entry rather than silently bound by position.
    let legacy = document(
        "1",
        "    <prism_state_binding kind=\"wetness\" layer=\"0\" \
         parameter=\"film_thickness\" min=\"0\" max=\"200\" />\n",
    );
    let error = StateBindingSet::from_xml(&legacy).expect_err("legacy addressing");
    assert_eq!(error.code(), "malformed_document");
    assert!(
        error.to_string().contains("from_xml_with_legacy_indices"),
        "the diagnostic points at the migration entry, got {error}"
    );

    // Unknown attributes, missing attributes and non-numeric values.
    let unknown_attribute = document("2", &binding_xml("wetness", "2", "film_thickness", "0", "200"))
        .replace("version=\"2\"", "version=\"2\" count=\"1\"");
    assert_eq!(
        StateBindingSet::from_xml(&unknown_attribute)
            .expect_err("unknown attribute")
            .code(),
        "malformed_document"
    );
    let missing_layer = document("2", "<prism_state_binding kind=\"wetness\" parameter=\"film_ior\" min=\"1\" max=\"2\" />");
    assert_eq!(
        StateBindingSet::from_xml(&missing_layer)
            .expect_err("layer required")
            .code(),
        "malformed_document"
    );
    let bad_layer = document("2", &binding_xml("wetness", "top", "film_thickness", "0", "200"));
    assert_eq!(
        StateBindingSet::from_xml(&bad_layer)
            .expect_err("layer numeric")
            .code(),
        "malformed_document"
    );
    let bad_bound = document("2", &binding_xml("wetness", "2", "film_thickness", "low", "200"));
    assert_eq!(
        StateBindingSet::from_xml(&bad_bound)
            .expect_err("bound numeric")
            .code(),
        "malformed_document"
    );

    // Wrong child category.
    let wrong_child = document("2", "<prism_layer version=\"1\" />");
    assert_eq!(
        StateBindingSet::from_xml(&wrong_child)
            .expect_err("child category")
            .code(),
        "malformed_document"
    );

    // The set element must not carry a name.
    let named_set = document("2", "").replace("<prism_state_bindings ", "<prism_state_bindings name=\"x\" ");
    assert_eq!(
        StateBindingSet::from_xml(&named_set)
            .expect_err("set name rejected")
            .code(),
        "malformed_document"
    );
}

#[test]
fn xml_round_trips_ranges_and_rejects_invalid_targets() {
    // Reversed range.
    let reversed = document("2", &binding_xml("wetness", "2", "film_thickness", "200", "0"));
    assert_eq!(
        StateBindingSet::from_xml(&reversed)
            .expect_err("reversed range")
            .code(),
        "invalid_range"
    );

    // Range outside the descriptor range.
    let outside = document("2", &binding_xml("wetness", "2", "film_ior", "0.5", "2"));
    assert_eq!(
        StateBindingSet::from_xml(&outside)
            .expect_err("outside descriptor")
            .code(),
        "range_outside_descriptor"
    );

    // A dynamic parameter cannot be baked.
    let dynamic = document("2", &binding_xml("wetness", "2", "interface_roughness", "0", "1"));
    assert_eq!(
        StateBindingSet::from_xml(&dynamic)
            .expect_err("dynamic parameter")
            .code(),
        "dynamic_parameter"
    );

    // A non-scalar parameter cannot be baked.
    let non_scalar = document("2", &binding_xml("wetness", "2", "medium_absorption", "0", "1"));
    assert_eq!(
        StateBindingSet::from_xml(&non_scalar)
            .expect_err("non-scalar parameter")
            .code(),
        "non_scalar_parameter"
    );

    // Duplicate targets are rejected while decoding children.
    let duplicate = document(
        "2",
        &format!(
            "{}{}",
            binding_xml("wetness", "2", "film_thickness", "0", "200"),
            binding_xml("snow", "2", "film_thickness", "0", "300")
        ),
    );
    assert_eq!(
        StateBindingSet::from_xml(&duplicate)
            .expect_err("duplicate target")
            .code(),
        "duplicate_binding"
    );
}

#[test]
fn xml_rejects_missing_multiple_and_duplicate_elements() {
    let empty = "<?xml version=\"1.0\"?>\n<materialx>\n</materialx>\n";
    assert_eq!(
        StateBindingSet::from_xml(empty).expect_err("missing set"),
        StateBindingError::MissingBindings
    );
    assert_eq!(
        StateBindingSet::from_xml(empty).expect_err("missing set").code(),
        "missing_bindings"
    );

    let multiple = document("2", "").replace(
        "</materialx>",
        "<prism_state_bindings version=\"2\"></prism_state_bindings></materialx>",
    );
    let error = StateBindingSet::from_xml(&multiple).expect_err("multiple sets");
    assert_eq!(error, StateBindingError::MultipleBindings { count: 2 });
    assert_eq!(error.code(), "multiple_bindings");

    let duplicate_element = document(
        "2",
        &format!(
            "{}{}",
            binding_xml("wetness", "2", "film_thickness", "0", "200"),
            binding_xml("wetness", "2", "film_thickness", "0", "200")
        ),
    );
    assert_eq!(
        StateBindingSet::from_xml(&duplicate_element)
            .expect_err("duplicate element")
            .code(),
        "duplicate_binding"
    );
}

#[test]
fn xml_byte_limit_and_binding_limit_are_enforced() {
    let set = set_of(&[binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmThickness,
        0.0,
        200.0,
    )]);
    let xml = set.to_xml().expect("serializable");

    let exact = pad_inside(&xml, MAX_STATE_BINDINGS_XML_BYTES);
    assert_eq!(exact.len(), MAX_STATE_BINDINGS_XML_BYTES);
    assert_eq!(
        StateBindingSet::from_xml(&exact).expect("exactly at the byte limit"),
        set
    );

    let over = pad_inside(&xml, MAX_STATE_BINDINGS_XML_BYTES + 1);
    let error = StateBindingSet::from_xml(&over).expect_err("over the byte limit");
    assert_eq!(
        error,
        StateBindingError::ByteLimit {
            observed: MAX_STATE_BINDINGS_XML_BYTES + 1,
            maximum: MAX_STATE_BINDINGS_XML_BYTES,
        }
    );
    assert_eq!(error.code(), "byte_limit");

    // Too many children is rejected before any child is decoded.
    let children: String = (0..=MAX_STATE_BINDINGS)
        .map(|index| binding_xml("wetness", &(index + 1).to_string(), "film_thickness", "0", "200"))
        .collect();
    let error = StateBindingSet::from_xml(&document("2", &children)).expect_err("too many children");
    assert_eq!(
        error,
        StateBindingError::TooManyBindings {
            count: MAX_STATE_BINDINGS + 1,
            max: MAX_STATE_BINDINGS,
        }
    );

    // The in-memory set enforces the same bound, and exactly the limit is legal.
    let mut set = StateBindingSet::new();
    for index in 0..MAX_STATE_BINDINGS {
        set.push(binding(
            MaterialStateKind::Wetness,
            LayerIdentity::new(u64::try_from(index).expect("small index") + 1)
                .expect("nonzero identity"),
            LayerParameter::FilmThickness,
            0.0,
            200.0,
        ))
        .expect("within the limit");
    }
    assert_eq!(set.len(), MAX_STATE_BINDINGS);
    let error = set
        .push(binding(
            MaterialStateKind::Wetness,
            LayerIdentity::new(u64::try_from(MAX_STATE_BINDINGS).expect("small limit") + 1)
                .expect("nonzero identity"),
            LayerParameter::FilmThickness,
            0.0,
            200.0,
        ))
        .expect_err("over the limit");
    assert_eq!(
        error,
        StateBindingError::TooManyBindings {
            count: MAX_STATE_BINDINGS + 1,
            max: MAX_STATE_BINDINGS,
        }
    );
    assert_eq!(set.len(), MAX_STATE_BINDINGS);
    // The largest legal set still serializes and reparses.
    let xml = set.to_xml().expect("serializable");
    assert_eq!(StateBindingSet::from_xml(&xml).expect("reparsable"), set);
}

// -------------------------------------------------------------------------
// Hashing and set behaviour
// -------------------------------------------------------------------------

#[test]
fn content_hash_is_order_independent() {
    let coarse = binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmThickness,
        0.0,
        200.0,
    );
    let fine = binding(
        MaterialStateKind::Snow,
        base(),
        LayerParameter::FilmIor,
        1.1,
        1.9,
    );
    let forward = set_of(&[coarse, fine]);
    let backward = set_of(&[fine, coarse]);

    assert_eq!(forward.content_hash(), backward.content_hash());
    assert_eq!(forward, backward, "set equality ignores insertion order");

    let mut removed = forward.clone();
    removed
        .remove(coat(), LayerParameter::FilmThickness)
        .expect("present");
    assert_ne!(removed.content_hash(), forward.content_hash());
    assert_ne!(removed, forward);

    // Re-adding the same binding restores the identity.
    removed.push(coarse).expect("unique");
    assert_eq!(removed.content_hash(), forward.content_hash());
    assert_eq!(removed, forward);

    assert_ne!(
        StateBindingSet::new().content_hash(),
        forward.content_hash(),
        "the empty set has its own identity"
    );
    assert_eq!(
        StateBindingSet::new().content_hash(),
        StateBindingSet::new().content_hash()
    );
}

#[test]
fn content_hash_is_sensitive_to_every_field() {
    let baseline = set_of(&[binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmThickness,
        0.0,
        1.0,
    )]);
    let hash = baseline.content_hash();

    let variants = [
        // Different kind.
        set_of(&[binding(
            MaterialStateKind::Snow,
            coat(),
            LayerParameter::FilmThickness,
            0.0,
            1.0,
        )]),
        // Different layer.
        set_of(&[binding(
            MaterialStateKind::Wetness,
            base(),
            LayerParameter::FilmThickness,
            0.0,
            1.0,
        )]),
        // Different parameter.
        set_of(&[binding(
            MaterialStateKind::Wetness,
            coat(),
            LayerParameter::InterfaceAnisotropy,
            0.0,
            1.0,
        )]),
        // Different high bound.
        set_of(&[binding(
            MaterialStateKind::Wetness,
            coat(),
            LayerParameter::FilmThickness,
            0.0,
            1.5,
        )]),
        // Different low bound.
        set_of(&[binding(
            MaterialStateKind::Wetness,
            coat(),
            LayerParameter::FilmThickness,
            0.5,
            1.0,
        )]),
        // One more binding.
        set_of(&[
            binding(
                MaterialStateKind::Wetness,
                coat(),
                LayerParameter::FilmThickness,
                0.0,
                1.0,
            ),
            binding(
                MaterialStateKind::Wetness,
                coat(),
                LayerParameter::InterfaceAnisotropy,
                0.0,
                1.0,
            ),
        ]),
    ];
    for (index, variant) in variants.iter().enumerate() {
        assert_ne!(variant.content_hash(), hash, "variant {index} collided");
    }

    // Bit-pattern sensitivity: the smallest representable difference matters.
    let nudged = set_of(&[binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmThickness,
        0.0,
        1.0 + f32::EPSILON,
    )]);
    assert_ne!(nudged.content_hash(), hash);

    // The hash is stable across a serialization round-trip.
    let xml = baseline.to_xml().expect("serializable");
    assert_eq!(
        StateBindingSet::from_xml(&xml).expect("reparsable").content_hash(),
        hash
    );
}

#[test]
fn duplicate_target_is_rejected() {
    let mut set = StateBindingSet::new();
    let first = binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmThickness,
        0.0,
        200.0,
    );
    set.push(first).expect("first binding");

    let error = set
        .push(binding(
            MaterialStateKind::Snow,
            coat(),
            LayerParameter::FilmThickness,
            0.0,
            300.0,
        ))
        .expect_err("duplicate target");
    assert_eq!(
        error,
        StateBindingError::DuplicateBinding {
            layer: coat(),
            parameter: LayerParameter::FilmThickness,
        }
    );
    assert_eq!(error.code(), "duplicate_binding");
    assert_eq!(set.len(), 1);

    // A different parameter of the same layer and the same parameter of a
    // different layer are both distinct targets.
    set.push(binding(
        MaterialStateKind::Snow,
        coat(),
        LayerParameter::FilmIor,
        1.0,
        2.0,
    ))
    .expect("different parameter");
    set.push(binding(
        MaterialStateKind::Snow,
        base(),
        LayerParameter::FilmThickness,
        0.0,
        300.0,
    ))
    .expect("different layer");
    assert_eq!(set.len(), 3);
}

#[test]
fn dynamic_parameters_are_rejected() {
    let dynamic = [
        LayerParameter::InterfaceEtaA,
        LayerParameter::InterfaceEtaB,
        LayerParameter::InterfaceRoughness,
        LayerParameter::NormalVariance,
        LayerParameter::MediumAbsorption,
        LayerParameter::MediumThickness,
    ];
    for parameter in dynamic {
        assert!(parameter.is_dynamic(), "{parameter:?} should be dynamic");
        let error = StateBinding::new(
            MaterialStateKind::Wetness,
            coat(),
            parameter,
            (0.0, 1.0),
        )
        .expect_err("dynamic parameter");
        // `MediumAbsorption` is also non-scalar; the class check is the more
        // fundamental defect and wins.
        if parameter == LayerParameter::MediumAbsorption {
            assert_eq!(error.code(), "non_scalar_parameter");
        } else {
            assert_eq!(
                error,
                StateBindingError::DynamicParameter { parameter },
                "{parameter:?}"
            );
            assert_eq!(error.code(), "dynamic_parameter");
        }
    }

    // The static scalars are exactly the bindable set.
    let bindable: Vec<LayerParameter> = LayerParameter::ALL
        .into_iter()
        .filter(|parameter| {
            !parameter.is_dynamic() && parameter.descriptor().materialx_type == "float"
        })
        .collect();
    assert_eq!(
        bindable,
        vec![
            LayerParameter::InterfaceAnisotropy,
            LayerParameter::InterfaceRotation,
            LayerParameter::FilmIor,
            LayerParameter::FilmThickness,
            LayerParameter::GlintDensity,
            LayerParameter::GlintScale,
            // The fibre ("cloth sheen") pair is baked into the emitted lobe,
            // exactly like the glint pair, so it is static and scalar and can
            // therefore be bound to a material state.
            LayerParameter::SheenWeight,
            LayerParameter::SheenRoughness,
            // Anisotropy is a static scalar too, and it is deliberately last
            // because it lives inside the optional scattering record rather
            // than in its own field.
            LayerParameter::MediumAnisotropy,
        ]
    );
}

#[test]
fn non_scalar_parameters_are_rejected() {
    for parameter in [
        LayerParameter::SurfaceSchema,
        LayerParameter::SurfaceContentHash,
        LayerParameter::MediumAbsorption,
    ] {
        assert_ne!(parameter.descriptor().materialx_type, "float");
        let error =
            StateBinding::new(MaterialStateKind::Wetness, coat(), parameter, (0.0, 1.0))
                .expect_err("non-scalar parameter");
        assert_eq!(
            error,
            StateBindingError::NonScalarParameter { parameter },
            "{parameter:?}"
        );
        assert_eq!(error.code(), "non_scalar_parameter");
    }
}

#[test]
fn non_finite_and_reversed_ranges_are_rejected() {
    for range in [
        (1.0_f32, 0.0),
        (f32::NAN, 1.0),
        (0.0, f32::NAN),
        (f32::NEG_INFINITY, 1.0),
        (0.0, f32::INFINITY),
    ] {
        let error = StateBinding::new(
            MaterialStateKind::Wetness,
            coat(),
            LayerParameter::InterfaceAnisotropy,
            range,
        )
        .expect_err("invalid range");
        assert_eq!(error.code(), "invalid_range", "range {range:?}");
        assert!(matches!(error, StateBindingError::InvalidRange { .. }));
    }

    // Equal bounds are legal.
    StateBinding::new(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::InterfaceAnisotropy,
        (0.5, 0.5),
    )
    .expect("equal bounds are a constant");
}

#[test]
fn ranges_outside_the_descriptor_are_rejected() {
    // `film_ior` is declared over 1.0..=4.0.
    let error = StateBinding::new(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmIor,
        (0.5, 2.0),
    )
    .expect_err("below the descriptor range");
    assert_eq!(error.code(), "range_outside_descriptor");
    assert!(matches!(
        error,
        StateBindingError::RangeOutsideDescriptor { .. }
    ));

    // `film_thickness` is declared over 0..=2000.
    let error = StateBinding::new(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmThickness,
        (0.0, 2_001.0),
    )
    .expect_err("above the descriptor range");
    assert_eq!(error.code(), "range_outside_descriptor");

    // The full descriptor range is legal.
    StateBinding::new(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmThickness,
        (0.0, 2_000.0),
    )
    .expect("descriptor range is bindable");
}

// -------------------------------------------------------------------------
// Application
// -------------------------------------------------------------------------

#[test]
fn apply_is_pure_and_touches_only_bound_parameters() {
    let stack = two_layer_stack();
    let before_xml = stack.to_xml().expect("serializable");
    let set = set_of(&[
        binding(
            MaterialStateKind::Wetness,
            coat(),
            LayerParameter::FilmThickness,
            50.0,
            150.0,
        ),
        binding(
            MaterialStateKind::Wetness,
            base(),
            LayerParameter::InterfaceRotation,
            0.5,
            1.5,
        ),
    ]);

    let driven = set.apply(&stack, &wetness(0.5)).expect("apply");

    // The input stack is untouched.
    assert_eq!(stack.to_xml().expect("serializable"), before_xml);
    assert_ne!(driven.to_xml().expect("serializable"), before_xml);

    // Only the bound parameters changed, and they changed to the mapped values.
    assert_eq!(
        differing_parameters(&stack, &driven),
        vec![
            (0, LayerParameter::FilmThickness),
            (1, LayerParameter::InterfaceRotation)
        ]
    );
    assert_eq!(scalar(&driven, 0, LayerParameter::FilmThickness), 100.0);
    assert_eq!(scalar(&driven, 1, LayerParameter::InterfaceRotation), 1.0);

    // The driven stack is still a valid authoring document.
    let reparsed = LayerStack::from_xml(&driven.to_xml().expect("serializable")).expect("reparsable");
    assert_eq!(reparsed, driven);

    // Re-applying is idempotent.
    let twice = set.apply(&driven, &wetness(0.5)).expect("apply twice");
    assert_eq!(twice, driven);

    // An empty binding set is a pure copy.
    assert_eq!(
        StateBindingSet::new()
            .apply(&stack, &wetness(0.5))
            .expect("empty set"),
        stack
    );
}

#[test]
fn removed_layer_identity_is_rejected_instead_of_rebound() {
    let stack = two_layer_stack();
    let coat_identity = stack.layer("coat").expect("coat layer").identity();
    let set = set_of(&[binding(
        MaterialStateKind::Wetness,
        coat_identity,
        LayerParameter::FilmIor,
        1.0,
        2.0,
    )]);
    let driven = set
        .apply(&stack, &wetness(0.5))
        .expect("the bound layer still exists");
    assert_eq!(scalar(&driven, 0, LayerParameter::FilmIor), 1.5);

    // Removing the bound layer must fail: `base` slides into index 0, but the
    // binding names an identity, so it cannot drift onto the neighbour.
    let mut trimmed = stack.clone();
    trimmed.remove_layer("coat").expect("remove coat");
    assert_eq!(trimmed.layers().len(), 1);
    assert_eq!(trimmed.layers()[0].id(), "base");
    let error = set
        .apply(&trimmed, &wetness(0.5))
        .expect_err("removed identity");
    assert_eq!(
        error,
        StateBindingError::MissingLayer {
            layer: coat_identity,
            count: 1,
        }
    );
    assert_eq!(error.code(), "missing_layer");
    assert!(
        error.to_string().contains("L2"),
        "the error names the identity, got {error}"
    );

    // A layer inserted afterwards receives a fresh identity; the binding stays
    // dead rather than inheriting the slot or the identity.
    let mut refilled = trimmed.clone();
    refilled
        .add_top_layer(layer("glaze", 4, 14, 1.0, 1.5, [0.2; 3], 0.1))
        .expect("add glaze");
    let glaze_identity = refilled.layer("glaze").expect("glaze layer").identity();
    assert_ne!(glaze_identity, coat_identity, "identities are never reused");
    assert_eq!(
        set.apply(&refilled, &wetness(0.5))
            .expect_err("still the same dead identity"),
        StateBindingError::MissingLayer {
            layer: coat_identity,
            count: 2,
        }
    );

    // An identity no stack ever held fails the same way, and a rejected apply
    // leaves its input untouched.
    let before = refilled.to_xml().expect("serializable");
    let mut stale = StateBindingSet::new();
    stale
        .push(binding(
            MaterialStateKind::Snow,
            LayerIdentity::new(9).expect("identity 9"),
            LayerParameter::FilmIor,
            1.0,
            2.0,
        ))
        .expect("unique target");
    assert_eq!(
        stale
            .apply(&refilled, &wetness(0.5))
            .expect_err("unknown identity"),
        StateBindingError::MissingLayer {
            layer: LayerIdentity::new(9).expect("identity 9"),
            count: 2,
        }
    );
    assert_eq!(refilled.to_xml().expect("serializable"), before);
}

#[test]
fn sample_and_apply_follows_graph_sampling() {
    let mut graph = MaterialStateGraph::new("state").expect("valid graph");
    graph
        .set_base(wetness(0.0))
        .expect("base at dryness");
    graph
        .push_key(
            MaterialStateKey::from_sparse(
                0,
                &[MaterialStateValue::new(MaterialStateKind::Wetness, 0.0)],
            )
            .expect("valid key"),
        )
        .expect("key at dryness");
    graph
        .push_key(
            MaterialStateKey::from_sparse(
                1_000,
                &[MaterialStateValue::new(MaterialStateKind::Wetness, 1.0)],
            )
            .expect("valid key"),
        )
        .expect("key at full wetness");

    let stack = two_layer_stack();
    let set = set_of(&[binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmThickness,
        0.0,
        200.0,
    )]);

    for (time, expected) in [(0_u64, 0.0_f32), (500, 100.0), (1_000, 200.0), (5_000, 200.0)] {
        let sampled = graph.sample_at(time);
        assert_eq!(sampled.get(MaterialStateKind::Wetness), expected / 200.0);

        let driven = sample_and_apply(&stack, &graph, &set, time).expect("sample and apply");
        assert_eq!(scalar(&driven, 0, LayerParameter::FilmThickness), expected);

        let manual = set.apply(&stack, &sampled).expect("manual apply");
        assert_eq!(driven, manual);
    }

    // A second graph with no keys reports its base pose at every time.
    let mut flat = MaterialStateGraph::new("flat").expect("valid graph");
    flat.set_base(wetness(0.0)).expect("base at dryness");
    for time in [0_u64, 500, 1_000] {
        assert_eq!(flat.sample_at(time).get(MaterialStateKind::Wetness), 0.0);
        assert_eq!(
            scalar(
                &sample_and_apply(&stack, &flat, &set, time).expect("sample and apply"),
                0,
                LayerParameter::FilmThickness
            ),
            0.0
        );
    }
}

#[test]
fn insertion_remove_and_accessors() {
    let mut set = StateBindingSet::new();
    assert!(set.is_empty());
    assert_eq!(set.len(), 0);
    assert_eq!(set.iter().count(), 0);

    let first = binding(
        MaterialStateKind::Wetness,
        base(),
        LayerParameter::FilmThickness,
        0.0,
        100.0,
    );
    let second = binding(
        MaterialStateKind::Temperature,
        coat(),
        LayerParameter::InterfaceRotation,
        -1.0,
        1.0,
    );
    set.push(first).expect("first");
    set.push(second).expect("second");

    assert_eq!(set.len(), 2);
    assert!(!set.is_empty());
    assert_eq!(set.iter().copied().collect::<Vec<_>>(), vec![first, second]);

    assert_eq!(
        set.remove(base(), LayerParameter::FilmThickness),
        Some(first)
    );
    assert_eq!(set.remove(base(), LayerParameter::FilmThickness), None);
    assert_eq!(set.len(), 1);

    let stored = set.iter().next().expect("remaining binding");
    assert_eq!(stored.kind(), MaterialStateKind::Temperature);
    assert_eq!(stored.layer(), coat());
    assert_eq!(stored.parameter(), LayerParameter::InterfaceRotation);
    assert_eq!(stored.range(), (-1.0, 1.0));

    set.remove(coat(), LayerParameter::InterfaceRotation)
        .expect("remaining binding");
    assert!(set.is_empty());
    assert_eq!(set, StateBindingSet::new());
}

#[test]
fn values_for_reports_one_entry_per_binding() {
    let set = set_of(&[
        binding(
            MaterialStateKind::Wetness,
            coat(),
            LayerParameter::FilmThickness,
            0.0,
            100.0,
        ),
        binding(
            MaterialStateKind::Temperature,
            coat(),
            LayerParameter::InterfaceAnisotropy,
            0.0,
            1.0,
        ),
    ]);
    let mut values = wetness(0.5);
    values
        .set(MaterialStateKind::Temperature, 0.0)
        .expect("valid temperature");

    let resolved = set.values_for(&values);
    assert_eq!(resolved.len(), set.len());
    let mut targets: Vec<_> = resolved.iter().map(|(target, _)| *target).collect();
    targets.sort_unstable();
    targets.dedup();
    assert_eq!(targets.len(), resolved.len(), "targets are unique");
}

// -------------------------------------------------------------------------
// Precedence against runtime overrides
// -------------------------------------------------------------------------

/// `RuntimeOverrideWins` accepts a dynamic parameter and still bakes it: the
/// value travels over the declared range, so the binding is honoured even
/// though an override may later shadow it at draw time.
#[test]
fn runtime_override_wins_accepts_dynamic_roughness() {
    let shadowed = StateBinding::new_with_precedence(
        MaterialStateKind::Wetness,
        base(),
        LayerParameter::InterfaceRoughness,
        (0.0, 1.0),
        StateBindingPrecedence::RuntimeOverrideWins,
    )
    .expect("a runtime override may win");

    assert_eq!(
        shadowed.precedence(),
        StateBindingPrecedence::RuntimeOverrideWins
    );
    // The declaration is not vacuous: roughness really is runtime-overridden.
    assert!(LayerParameter::InterfaceRoughness.is_dynamic());
    assert!(shadowed.is_shadowable());

    let stack = two_layer_stack();
    let set = set_of(&[shadowed]);
    assert_eq!(set.len(), 1);
    for (value, expected) in [(0.0_f32, 0.0_f32), (0.25, 0.25), (1.0, 1.0)] {
        let driven = set.apply(&stack, &wetness(value)).expect("apply");
        assert_eq!(
            scalar(&driven, 1, LayerParameter::InterfaceRoughness),
            expected
        );
    }
}

/// `BakeOnly` keeps the original rule, and `new` is exactly that constructor.
#[test]
fn bake_only_still_rejects_dynamic_roughness() {
    let error = StateBinding::new_with_precedence(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::InterfaceRoughness,
        (0.0, 1.0),
        StateBindingPrecedence::BakeOnly,
    )
    .expect_err("a baked binding cannot be honoured");
    assert_eq!(
        error,
        StateBindingError::DynamicParameter {
            parameter: LayerParameter::InterfaceRoughness
        }
    );
    assert_eq!(error.code(), "dynamic_parameter");
    assert_eq!(
        StateBinding::new(
            MaterialStateKind::Wetness,
            coat(),
            LayerParameter::InterfaceRoughness,
            (0.0, 1.0),
        )
        .expect_err("same rejection"),
        error
    );

    // A static parameter is bindable under either precedence, and defaults are
    // `BakeOnly`.
    let static_binding = binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmIor,
        1.0,
        2.0,
    );
    assert_eq!(
        static_binding.precedence(),
        StateBindingPrecedence::BakeOnly
    );
    assert!(!static_binding.is_shadowable());
}

/// Only bindings a runtime override can actually shadow are reported, sorted by
/// target, and independent of `push` order.
#[test]
fn runtime_override_targets_reports_only_shadowable_sorted() {
    let mut set = StateBindingSet::new();
    set.push(
        StateBinding::new_with_precedence(
            MaterialStateKind::Wetness,
            retired(),
            LayerParameter::InterfaceRoughness,
            (0.0, 1.0),
            StateBindingPrecedence::RuntimeOverrideWins,
        )
        .expect("shadowable"),
    )
    .expect("unique target");
    // `RuntimeOverrideWins` on a static parameter has no override slot to
    // contend with, so it is not reported.
    set.push(
        StateBinding::new_with_precedence(
            MaterialStateKind::Wetness,
            base(),
            LayerParameter::FilmIor,
            (1.0, 2.0),
            StateBindingPrecedence::RuntimeOverrideWins,
        )
        .expect("static parameter is bindable"),
    )
    .expect("unique target");
    set.push(binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmThickness,
        0.0,
        200.0,
    ))
    .expect("unique target");

    assert_eq!(
        set.runtime_override_targets(),
        vec![(retired(), LayerParameter::InterfaceRoughness)]
    );

    // A second shadowable target sorts before the first, whatever the push
    // order was.
    let mut sorted = StateBindingSet::new();
    for layer in [retired(), base()] {
        sorted
            .push(
                StateBinding::new_with_precedence(
                    MaterialStateKind::Wetness,
                    layer,
                    LayerParameter::InterfaceRoughness,
                    (0.0, 1.0),
                    StateBindingPrecedence::RuntimeOverrideWins,
                )
                .expect("shadowable"),
            )
            .expect("unique target");
    }
    assert_eq!(
        sorted.runtime_override_targets(),
        vec![
            (base(), LayerParameter::InterfaceRoughness),
            (retired(), LayerParameter::InterfaceRoughness)
        ]
    );

    // An empty set reports nothing.
    assert!(StateBindingSet::new().runtime_override_targets().is_empty());
}

/// Precedence survives XML, and `BakeOnly` keeps the pre-precedence spelling.
#[test]
fn precedence_round_trips_through_xml() {
    let baked = set_of(&[binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmThickness,
        0.0,
        200.0,
    )]);
    let xml = baked.to_xml().expect("serializable");
    assert!(
        !xml.contains("precedence"),
        "a bake-only binding must not spell out the default: {xml}"
    );
    assert_eq!(StateBindingSet::from_xml(&xml).expect("round trip"), baked);

    let shadowed = set_of(&[StateBinding::new_with_precedence(
        MaterialStateKind::Wetness,
        base(),
        LayerParameter::InterfaceRoughness,
        (0.0, 1.0),
        StateBindingPrecedence::RuntimeOverrideWins,
    )
    .expect("shadowable")]);
    let xml = shadowed.to_xml().expect("serializable");
    assert!(
        xml.contains("precedence=\"runtime_override_wins\""),
        "the non-default precedence must be persisted: {xml}"
    );
    assert_eq!(
        StateBindingSet::from_xml(&xml).expect("round trip"),
        shadowed
    );

    // Spelling the default out is accepted and canonicalised away.
    let explicit = document(
        "2",
        "    <prism_state_binding kind=\"wetness\" layer=\"2\" \
         parameter=\"film_thickness\" min=\"0\" max=\"200\" precedence=\"bake_only\" />\n",
    );
    let decoded = StateBindingSet::from_xml(&explicit).expect("explicit default decodes");
    assert_eq!(decoded, baked);
    assert!(
        !decoded
            .to_xml()
            .expect("serializable")
            .contains("precedence"),
        "canonical export drops the default attribute"
    );
}

/// Precedence is part of the content identity.
#[test]
fn content_hash_is_sensitive_to_precedence() {
    let baked = binding(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmIor,
        1.0,
        2.0,
    );
    let shadowed = StateBinding::new_with_precedence(
        MaterialStateKind::Wetness,
        coat(),
        LayerParameter::FilmIor,
        (1.0, 2.0),
        StateBindingPrecedence::RuntimeOverrideWins,
    )
    .expect("static parameter is bindable");

    // Same kind, target and range; only the precedence differs.
    assert_eq!(baked.kind(), shadowed.kind());
    assert_eq!(baked.layer(), shadowed.layer());
    assert_eq!(baked.parameter(), shadowed.parameter());
    assert_eq!(baked.range(), shadowed.range());
    assert_ne!(baked.precedence(), shadowed.precedence());
    assert_ne!(
        set_of(&[baked]).content_hash(),
        set_of(&[shadowed]).content_hash()
    );

    // Equal precedence and target still hash equally.
    assert_eq!(
        set_of(&[shadowed]).content_hash(),
        set_of(&[shadowed]).content_hash()
    );
}

/// An unrecognised precedence is a malformed document, not a silent fallback.
#[test]
fn unknown_precedence_value_is_a_malformed_document() {
    for value in ["runtime_wins_maybe", "", "RuntimeOverrideWins", "bake-only"] {
        let xml = document(
            "2",
            &format!(
                "    <prism_state_binding kind=\"wetness\" layer=\"2\" \
                 parameter=\"film_thickness\" min=\"0\" max=\"200\" \
                 precedence=\"{value}\" />\n"
            ),
        );
        let error = StateBindingSet::from_xml(&xml).expect_err("unknown precedence");
        assert!(
            matches!(error, StateBindingError::MalformedDocument { .. }),
            "expected a malformed document for '{value}', got {error:?}"
        );
        assert_eq!(error.code(), "malformed_document");
    }

    // Omitting the attribute is not malformed: it means `BakeOnly`.
    let absent = document(
        "2",
        "    <prism_state_binding kind=\"wetness\" layer=\"2\" \
         parameter=\"film_thickness\" min=\"0\" max=\"200\" />\n",
    );
    let decoded = StateBindingSet::from_xml(&absent).expect("absent precedence decodes");
    assert_eq!(decoded.len(), 1);
    assert_eq!(
        decoded.iter().next().expect("one binding").precedence(),
        StateBindingPrecedence::BakeOnly
    );
}

// -------------------------------------------------------------------------
// Hostile documents
// -------------------------------------------------------------------------

/// A minimal well-formed wrapper around a binding-set element.
fn document(version: &str, children: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<materialx>\n  <prism_state_bindings \
         version=\"{version}\">\n{children}  </prism_state_bindings>\n</materialx>\n"
    )
}

fn binding_xml(kind: &str, layer: &str, parameter: &str, min: &str, max: &str) -> String {
    format!(
        "<prism_state_binding kind=\"{kind}\" layer=\"{layer}\" parameter=\"{parameter}\" \
         min=\"{min}\" max=\"{max}\" />"
    )
}

/// Pads a document with whitespace so its byte length is exactly `total`.
fn pad_inside(xml: &str, total: usize) -> String {
    let marker = "</materialx>";
    let at = xml.rfind(marker).expect("document has a root close tag");
    let padding = total.saturating_sub(xml.len());
    let mut padded = String::with_capacity(xml.len() + padding);
    padded.push_str(&xml[..at]);
    padded.push_str(&" ".repeat(padding));
    padded.push_str(&xml[at..]);
    padded
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut state = self.0;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        self.0 = state;
        state
    }

    fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next() % bound as u64) as usize
        }
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

fn boundary(text: &str, index: usize) -> usize {
    let mut index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

const HOSTILE_TOKENS: &[&str] = &[
    "<",
    ">",
    "&",
    "\"",
    "'",
    "/>",
    "</prism_state_bindings>",
    "<prism_state_binding/>",
    "version=\"2\"",
    "kind=\"soot\"",
    "min=\"NaN\"",
    "layer=\"999999999999999999999999\"",
    "\0",
    "<!--",
    "]]>",
];

const KIND_NAMES: &[&str] = &[
    "wetness",
    "snow",
    "ice",
    "oxidation",
    "contamination",
    "temperature",
    "scratches",
    "wear",
    "damage",
    "soot",
    "",
];

const PARAMETER_NAMES: &[&str] = &[
    "film_thickness",
    "film_ior",
    "interface_anisotropy",
    "interface_rotation",
    "interface_roughness",
    "medium_absorption",
    "surface_schema",
    "",
];

const BOUNDS: &[&str] = &[
    "0", "1", "-1", "200", "2000", "3000", "NaN", "inf", "-inf", "", "0.5", "1e40",
];

#[test]
fn mutated_documents_never_panic() {
    let canonical = set_of(&[
        binding(
            MaterialStateKind::Wetness,
            coat(),
            LayerParameter::FilmThickness,
            0.0,
            200.0,
        ),
        binding(
            MaterialStateKind::Temperature,
            base(),
            LayerParameter::InterfaceRotation,
            -1.0,
            1.0,
        ),
    ])
    .to_xml()
    .expect("serializable");

    let mut rng = Rng::new(0x5eed_1234_9abc_def1);
    for case in 0..1_200 {
        let text = match case % 4 {
            0 => {
                // Structural mutation of a valid document.
                let mut text = canonical.clone();
                for _ in 0..=rng.below(3) {
                    let at = boundary(&text, rng.below(text.len() + 1));
                    match rng.below(4) {
                        0 => text.truncate(at),
                        1 => {
                            let token = rng.pick(HOSTILE_TOKENS);
                            text.insert_str(at, token);
                        }
                        2 => {
                            let end = boundary(&text, at + rng.below(48));
                            if at < end {
                                let span = text[at..end].to_owned();
                                text.insert_str(end, &span);
                            }
                        }
                        _ => {
                            let end = boundary(&text, at + rng.below(48));
                            if at < end {
                                text.replace_range(at..end, "");
                            }
                        }
                    }
                }
                text
            }
            1 => {
                // Random attribute soup.
                let mut children = String::new();
                for _ in 0..=rng.below(4) {
                    children.push_str(&format!(
                        "<prism_state_binding kind=\"{}\" layer=\"{}\" parameter=\"{}\" \
                         min=\"{}\" max=\"{}\" />",
                        rng.pick(KIND_NAMES),
                        rng.below(1_000),
                        rng.pick(PARAMETER_NAMES),
                        rng.pick(BOUNDS),
                        rng.pick(BOUNDS),
                    ));
                }
                document(rng.pick(&["1", "1", "2", "", "x"]), &children)
            }
            2 => {
                // Duplicate a fragment of a valid document.
                let at = boundary(&canonical, rng.below(canonical.len()));
                let end = boundary(&canonical, at + rng.below(96));
                let mut text = canonical.clone();
                if at < end {
                    let span = canonical[at..end].to_owned();
                    text.insert_str(end, &span);
                }
                text
            }
            _ => {
                // Oversized child list.
                let children: String = (0..=MAX_STATE_BINDINGS)
                    .map(|index| {
                        binding_xml("wetness", &(index + 1).to_string(), "film_thickness", "0", "200")
                    })
                    .collect();
                document("2", &children)
            }
        };

        let outcome = catch_unwind(AssertUnwindSafe(|| StateBindingSet::from_xml(&text)));
        assert!(outcome.is_ok(), "panicked on case {case}: {text:?}");

        if let Ok(set) = outcome.expect("no panic") {
            assert!(set.len() <= MAX_STATE_BINDINGS, "case {case}: {text:?}");
            let serialized = set.to_xml().expect("a parsed set always serializes");
            let reparsed = StateBindingSet::from_xml(&serialized)
                .unwrap_or_else(|error| panic!("case {case}: own output failed: {error}\n{serialized}"));
            assert_eq!(reparsed, set, "case {case}: round-trip lost bindings");
            assert_eq!(reparsed.content_hash(), set.content_hash(), "case {case}");

            let resolved = set.values_for(&MaterialStateValues::default());
            assert_eq!(resolved.len(), set.len(), "case {case}");
            let mut targets: Vec<_> = resolved.iter().map(|(target, _)| *target).collect();
            targets.sort_unstable();
            targets.dedup();
            assert_eq!(targets.len(), resolved.len(), "case {case}: duplicate target");

            // Applying a parsed set can only fail on a stale layer index.
            let stack = two_layer_stack();
            if let Ok(driven) = set.apply(&stack, &MaterialStateValues::default()) {
                assert_eq!(driven.layers().len(), stack.layers().len(), "case {case}");
            }
        }
    }
}

// -------------------------------------------------------------------------
// Layer identity
// -------------------------------------------------------------------------

/// Reordering layers keeps every binding on the layer it named, so the driven
/// value travels with the layer instead of staying at a position.
#[test]
fn reorder_keeps_bindings_on_their_layers() {
    let stack = two_layer_stack();
    let coat_identity = stack.layer("coat").expect("coat layer").identity();
    let base_identity = stack.layer("base").expect("base layer").identity();
    let set = set_of(&[binding(
        MaterialStateKind::Wetness,
        coat_identity,
        LayerParameter::FilmThickness,
        0.0,
        200.0,
    )]);
    let before = set.apply(&stack, &wetness(0.75)).expect("apply");
    assert_eq!(scalar(&before, 0, LayerParameter::FilmThickness), 150.0);
    assert_eq!(scalar(&before, 1, LayerParameter::FilmThickness), 0.0);

    let mut swapped = stack.clone();
    swapped.swap_layers(0, 1).expect("swap");
    assert_eq!(swapped.layers()[0].identity(), base_identity);
    assert_eq!(swapped.layers()[1].identity(), coat_identity);

    let after = set.apply(&swapped, &wetness(0.75)).expect("apply after swap");
    assert_eq!(
        scalar(&after, 1, LayerParameter::FilmThickness),
        150.0,
        "the bound layer now sits at index 1 and still receives the state"
    );
    assert_eq!(
        scalar(&after, 0, LayerParameter::FilmThickness),
        0.0,
        "the layer that moved into index 0 must stay untouched"
    );

    // Moving the layer back produces the original stack again.
    let mut restored = swapped.clone();
    restored.move_layer(1, 0).expect("move back");
    assert_eq!(restored, stack);
    assert_eq!(
        set.apply(&restored, &wetness(0.75)).expect("apply"),
        before
    );
}

/// Inserting a layer allocates a fresh identity and leaves existing bindings
/// where they were.
#[test]
fn insertion_does_not_move_existing_bindings() {
    let stack = two_layer_stack();
    let coat_identity = stack.layer("coat").expect("coat layer").identity();
    let set = set_of(&[binding(
        MaterialStateKind::Wetness,
        coat_identity,
        LayerParameter::FilmThickness,
        0.0,
        200.0,
    )]);
    let before = set.apply(&stack, &wetness(0.5)).expect("apply");
    assert_eq!(scalar(&before, 0, LayerParameter::FilmThickness), 100.0);

    let mut taller = stack.clone();
    taller
        .add_top_layer(layer("glaze", 4, 14, 1.0, 1.5, [0.2; 3], 0.1))
        .expect("add glaze");
    let glaze_identity = taller.layer("glaze").expect("glaze layer").identity();
    assert!(
        !matches!(glaze_identity, id if id == coat_identity),
        "a new layer must not reuse an existing identity"
    );

    let binding = set.iter().next().expect("one binding");
    assert_eq!(binding.layer(), coat_identity);
    assert_eq!(binding.layer_index(&stack), Some(0));
    assert_eq!(
        binding.layer_index(&taller),
        Some(1),
        "the identity now resolves one position lower"
    );

    let after = set.apply(&taller, &wetness(0.5)).expect("apply");
    assert_eq!(scalar(&after, 1, LayerParameter::FilmThickness), 100.0);
    assert_eq!(
        scalar(&after, 0, LayerParameter::FilmThickness),
        0.0,
        "the inserted layer keeps its own value"
    );
}

/// The hash encodes the identity, not the position the binding happened to
/// resolve to when it was written.
#[test]
fn content_hash_follows_identity_not_position() {
    let stack = two_layer_stack();
    let coat_identity = stack.layer("coat").expect("coat layer").identity();
    let written = set_of(&[binding(
        MaterialStateKind::Wetness,
        coat_identity,
        LayerParameter::FilmIor,
        1.0,
        2.0,
    )]);

    // Reordering the stack cannot change a set that names identities, and the
    // same set is still resolvable against the reordered stack.
    let mut swapped = stack.clone();
    swapped.swap_layers(0, 1).expect("swap");
    let after_swap = set_of(&[binding(
        MaterialStateKind::Wetness,
        swapped
            .layer("coat")
            .expect("coat layer")
            .identity(),
        LayerParameter::FilmIor,
        1.0,
        2.0,
    )]);
    assert_eq!(after_swap.content_hash(), written.content_hash());
    assert_eq!(after_swap, written);

    // A different identity naming the same parameter is a different set.
    let on_base = set_of(&[binding(
        MaterialStateKind::Wetness,
        base(),
        LayerParameter::FilmIor,
        1.0,
        2.0,
    )]);
    assert_ne!(on_base.content_hash(), written.content_hash());
    assert_ne!(on_base, written);
}

/// Identities survive XML and resolve against the stack they are applied to.
#[test]
fn xml_round_trips_layer_identities() {
    let stack = two_layer_stack();
    let set = set_of(&[
        binding(
            MaterialStateKind::Wetness,
            coat(),
            LayerParameter::FilmThickness,
            0.0,
            200.0,
        ),
        binding(
            MaterialStateKind::Temperature,
            base(),
            LayerParameter::FilmIor,
            1.0,
            2.0,
        ),
    ]);
    let xml = set.to_xml().expect("serializable");
    assert!(xml.contains("layer=\"2\""));
    assert!(xml.contains("layer=\"1\""));

    let parsed = StateBindingSet::from_xml(&xml).expect("reparsable");
    assert_eq!(parsed, set);
    assert_eq!(parsed.content_hash(), set.content_hash());
    assert_eq!(
        parsed
            .iter()
            .find(|binding| binding.parameter() == LayerParameter::FilmThickness)
            .expect("film thickness binding")
            .layer_index(&stack),
        Some(0)
    );
    assert_eq!(
        parsed
            .iter()
            .find(|binding| binding.parameter() == LayerParameter::FilmIor)
            .expect("film ior binding")
            .layer_index(&stack),
        Some(1)
    );
}

/// Version `1` documents address layers by index; converting them needs the
/// stack, and the result is an identity-addressed set.
#[test]
fn legacy_index_documents_migrate_through_the_stack() {
    let stack = two_layer_stack();
    let legacy = document(
        "1",
        &format!(
            "{}{}",
            binding_xml("wetness", "0", "film_thickness", "0", "200"),
            binding_xml("temperature", "1", "film_ior", "1", "2"),
        ),
    );

    // The default entry refuses index addressing instead of reading `0` as an
    // identity.
    let error = StateBindingSet::from_xml(&legacy).expect_err("legacy addressing");
    assert_eq!(error.code(), "malformed_document");

    let migrated =
        StateBindingSet::from_xml_with_legacy_indices(&stack, &legacy).expect("migrated");
    assert_eq!(migrated.len(), 2);
    assert_eq!(
        migrated
            .iter()
            .find(|binding| binding.parameter() == LayerParameter::FilmThickness)
            .expect("film thickness binding")
            .layer(),
        stack.layer("coat").expect("coat layer").identity()
    );
    assert_eq!(
        migrated
            .iter()
            .find(|binding| binding.parameter() == LayerParameter::FilmIor)
            .expect("film ior binding")
            .layer(),
        stack.layer("base").expect("base layer").identity()
    );

    // Migration writes the identity schema, and that document is readable by
    // the default entry.
    let xml = migrated.to_xml().expect("serializable");
    assert!(xml.contains("version=\"2\""));
    assert_eq!(StateBindingSet::from_xml(&xml).expect("reparsable"), migrated);

    // An index outside the stack cannot be migrated silently.
    let beyond = document("1", &binding_xml("wetness", "2", "film_thickness", "0", "200"));
    let error = StateBindingSet::from_xml_with_legacy_indices(&stack, &beyond)
        .expect_err("index outside the stack");
    assert_eq!(
        error,
        StateBindingError::LegacyIndexOutsideStack { index: 2, count: 2 }
    );
    assert_eq!(error.code(), "legacy_index_outside_stack");
}

/// The `layer` attribute is an identity: zero and non-numeric values are
/// malformed, never silently reinterpreted.
#[test]
fn binding_layer_attribute_is_strict() {
    for raw in ["0", "-1", "L2", "2.0", ""] {
        let xml = document("2", &binding_xml("wetness", raw, "film_thickness", "0", "200"));
        let error = match StateBindingSet::from_xml(&xml) {
            Ok(_) => panic!("'{raw}' must be rejected"),
            Err(error) => error,
        };
        assert_eq!(error.code(), "malformed_document", "raw='{raw}'");
    }
}
