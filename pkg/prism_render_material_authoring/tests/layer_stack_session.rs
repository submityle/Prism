#![allow(missing_docs, reason = "integration tests are self-describing")]

use prism_render_material::ClosureSchemaId;
use prism_render_material_authoring::{
    export_materialx, parse_materialx, AuthoringEdit, AuthoringEditError, AuthoringSession,
    Document, LayerParameter, LayerParameterValue, LayerSpec, LayerStack, LayerStackEdit,
    LayerStackError, SurfaceIdentity,
};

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

fn session_with(stack: &LayerStack) -> AuthoringSession {
    AuthoringSession::open(&stack.to_xml().unwrap()).expect("valid layer-stack document")
}

fn stack_of(session: &AuthoringSession) -> LayerStack {
    LayerStack::from_document(session.document()).expect("single stack element")
}

/// Every view of the session's layer stack must agree with the exported XML.
fn assert_consistent(session: &AuthoringSession, expected: &LayerStack) {
    assert_eq!(&stack_of(session), expected);
    let exported = session.export();
    assert_eq!(&LayerStack::from_xml(&exported).unwrap(), expected);
    let reparsed = parse_materialx(&exported).unwrap();
    assert_eq!(&LayerStack::from_document(&reparsed).unwrap(), expected);
}

const NODE_SOURCE: &str = r#"<?xml version="1.0"?>
<materialx version="1.38">
  <nodedef name="ND_open_pbr_surface" node="open_pbr_surface">
    <input name="base_color" type="color3" value="0.8, 0.8, 0.8"/>
    <input name="specular_ior" type="float" value="1.5"/>
    <output name="out" type="surfaceshader"/>
  </nodedef>
  <nodegraph name="Graph">
    <constant name="base" type="color3" value="0.2 0.4 0.8"/>
    <open_pbr_surface name="surface">
      <input name="base_color" type="color3" nodename="base"/>
      <input name="specular_ior" type="float" value="1.45"/>
    </open_pbr_surface>
    <output name="out" type="surfaceshader" nodename="surface"/>
  </nodegraph>
</materialx>
"#;

#[test]
fn insert_remove_swap_move_and_substrate_edits_roundtrip_through_export() {
    let stack = two_layer_stack();
    let mut session = session_with(&stack);
    assert_eq!(session.revision(), 0);
    assert_eq!(stack_of(&session), stack);

    // Insert at index 0 through the convenience constructor (new topmost layer).
    let revision = session
        .apply(AuthoringEdit::layer_stack(LayerStackEdit::insert_top(
            layer("film", 4, 13, 1.2, 1.1, [0.0, 0.05, 0.0], 0.05),
        )))
        .expect("insert top layer");
    assert_eq!(revision, 1);
    let mut expected = stack.clone();
    expected
        .add_top_layer(layer("film", 4, 13, 1.2, 1.1, [0.0, 0.05, 0.0], 0.05))
        .unwrap();
    assert_consistent(&session, &expected);
    assert_eq!(ids(&stack_of(&session)), ["film", "coat", "base"]);

    // Insert at index == layer_count appends a new bottommost layer.
    let revision = session
        .apply_layer_stack(LayerStackEdit::InsertLayer {
            index: 3,
            layer: layer("primer", 4, 14, 1.4, 1.6, [0.0, 0.0, 0.02], 0.1),
        })
        .expect("insert bottom layer");
    assert_eq!(revision, 2);
    expected
        .add_bottom_layer(layer("primer", 4, 14, 1.4, 1.6, [0.0, 0.0, 0.02], 0.1))
        .unwrap();
    assert_consistent(&session, &expected);
    assert_eq!(ids(&stack_of(&session)), ["film", "coat", "base", "primer"]);

    // Insert at an interior index keeps the surrounding relative order.
    let revision = session
        .apply_layer_stack(LayerStackEdit::InsertLayer {
            index: 2,
            layer: layer("mid", 4, 15, 1.3, 1.3, [0.02, 0.0, 0.0], 0.2),
        })
        .expect("insert interior layer");
    assert_eq!(revision, 3);
    expected
        .insert_layer(2, layer("mid", 4, 15, 1.3, 1.3, [0.02, 0.0, 0.0], 0.2))
        .unwrap();
    assert_consistent(&session, &expected);
    assert_eq!(
        ids(&stack_of(&session)),
        ["film", "coat", "mid", "base", "primer"]
    );

    // Remove by stable id.
    let revision = session
        .apply_layer_stack(LayerStackEdit::remove("coat"))
        .expect("remove coat");
    assert_eq!(revision, 4);
    expected.remove_layer("coat").unwrap();
    assert_consistent(&session, &expected);
    assert_eq!(ids(&stack_of(&session)), ["film", "mid", "base", "primer"]);

    // Swap two positions.
    let revision = session
        .apply_layer_stack(LayerStackEdit::SwapLayers {
            first: 0,
            second: 3,
        })
        .expect("swap layers");
    assert_eq!(revision, 5);
    expected.swap_layers(0, 3).unwrap();
    assert_consistent(&session, &expected);
    assert_eq!(ids(&stack_of(&session)), ["primer", "mid", "base", "film"]);

    // Move a layer to a new index.
    let revision = session
        .apply_layer_stack(LayerStackEdit::MoveLayer { from: 3, to: 0 })
        .expect("move layer");
    assert_eq!(revision, 6);
    expected.move_layer(3, 0).unwrap();
    assert_consistent(&session, &expected);
    assert_eq!(ids(&stack_of(&session)), ["film", "primer", "mid", "base"]);

    // No-op move still succeeds without bumping the revision.
    let revision = session
        .apply_layer_stack(LayerStackEdit::MoveLayer { from: 1, to: 1 })
        .expect("no-op move");
    assert_eq!(revision, 6);
    assert_consistent(&session, &expected);

    // Replace the substrate surface identity.
    let revision = session
        .apply_layer_stack(LayerStackEdit::SetSubstrate {
            substrate: surface(5, 99),
        })
        .expect("set substrate");
    assert_eq!(revision, 7);
    expected.set_substrate(surface(5, 99)).unwrap();
    assert_consistent(&session, &expected);
    assert_eq!(stack_of(&session).substrate(), surface(5, 99));
    assert_eq!(stack_of(&session).substrate().schema().get(), 5);
    assert_eq!(stack_of(&session).substrate().content_hash(), 99);
    assert!(session.export().contains("substrate_schema"));
    assert!(session.export().contains("value=\"99\""));
}

#[test]
fn set_parameter_covers_every_parameter_category() {
    let stack = two_layer_stack();
    let mut session = session_with(&stack);
    let mut expected = stack.clone();
    let mut revision = 0u64;

    let edits = [
        (
            LayerParameter::SurfaceSchema,
            LayerParameterValue::Schema(ClosureSchemaId::new(5)),
        ),
        (
            LayerParameter::SurfaceContentHash,
            LayerParameterValue::ContentHash(777),
        ),
        (
            LayerParameter::InterfaceEtaA,
            LayerParameterValue::Scalar(1.33),
        ),
        (
            LayerParameter::InterfaceEtaB,
            LayerParameterValue::Scalar(1.55),
        ),
        (
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(0.25),
        ),
        (
            LayerParameter::MediumAbsorption,
            LayerParameterValue::Color([0.05, 0.1, 0.15]),
        ),
        (
            LayerParameter::MediumThickness,
            LayerParameterValue::Scalar(0.5),
        ),
    ];

    for (parameter, value) in edits {
        revision += 1;
        let actual = session
            .apply_layer_stack(LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter,
                value,
            })
            .unwrap_or_else(|error| panic!("set {parameter:?}: {error}"));
        assert_eq!(actual, revision, "revision for {parameter:?}");
        expected.set_parameter("coat", parameter, value).unwrap();
        assert_consistent(&session, &expected);
        // Reading through the session accessor observes the exact typed value.
        assert_eq!(
            session.layer_stack().unwrap().parameter("coat", parameter),
            Ok(value),
            "readback for {parameter:?}"
        );
    }

    // The sibling parameter and lower layer were not disturbed by any edit above.
    let coat = session
        .layer_stack()
        .unwrap()
        .layer("coat")
        .unwrap()
        .clone();
    assert_eq!(coat.surface(), surface(5, 777));
    assert_eq!(coat.interface(), (1.33, 1.55));
    assert_eq!(coat.interface_roughness(), 0.25);
    assert_eq!(coat.medium(), ([0.05, 0.1, 0.15], 0.5));
    let base = session
        .layer_stack()
        .unwrap()
        .layer("base")
        .unwrap()
        .clone();
    assert_eq!(base.surface(), surface(4, 12));
    assert_eq!(base.interface(), (1.5, 1.0));
    assert_eq!(base.medium(), ([0.0; 3], 0.0));

    // Editing a parameter on the other layer also works and keeps order.
    revision += 1;
    let actual = session
        .apply_layer_stack(LayerStackEdit::SetParameter {
            layer: "base".to_owned(),
            parameter: LayerParameter::InterfaceEtaB,
            value: LayerParameterValue::Scalar(1.75),
        })
        .unwrap();
    assert_eq!(actual, revision);
    expected
        .set_parameter(
            "base",
            LayerParameter::InterfaceEtaB,
            LayerParameterValue::Scalar(1.75),
        )
        .unwrap();
    assert_consistent(&session, &expected);
    assert_eq!(ids(&stack_of(&session)), ["coat", "base"]);
}

#[test]
fn undo_and_redo_restore_every_step_and_revision_increases() {
    let stack = two_layer_stack();
    let mut session = session_with(&stack);
    let mut snapshots = vec![session.export()];
    assert_eq!(
        LayerStack::from_xml(&snapshots[0]).unwrap(),
        stack,
        "opened document round-trips to the authored stack"
    );

    let edits = vec![
        LayerStackEdit::insert_top(layer("film", 4, 13, 1.2, 1.1, [0.0; 3], 0.05)),
        LayerStackEdit::SetParameter {
            layer: "coat".to_owned(),
            parameter: LayerParameter::InterfaceEtaA,
            value: LayerParameterValue::Scalar(1.33),
        },
        LayerStackEdit::SwapLayers {
            first: 0,
            second: 2,
        },
        LayerStackEdit::MoveLayer { from: 0, to: 2 },
        LayerStackEdit::remove("base"),
        LayerStackEdit::SetSubstrate {
            substrate: surface(5, 99),
        },
    ];

    let mut revision = 0u64;
    for edit in &edits {
        revision += 1;
        let actual = session
            .apply(AuthoringEdit::LayerStack { edit: edit.clone() })
            .unwrap_or_else(|error| panic!("apply {edit:?}: {error}"));
        assert_eq!(actual, revision);
        snapshots.push(session.export());
    }
    assert_eq!(snapshots.len(), 7);
    assert_eq!(session.revision(), 6);

    // Undo walks the exact same snapshots backwards, one revision per step.
    for step in (0..edits.len()).rev() {
        revision += 1;
        assert!(session.undo().unwrap());
        assert_eq!(session.revision(), revision);
        assert_eq!(session.export(), snapshots[step], "undo to step {step}");
        let expected = LayerStack::from_xml(&snapshots[step]).unwrap();
        assert_consistent(&session, &expected);
    }
    assert_eq!(snapshots[0], session.export());
    assert_eq!(session.revision(), 12);

    // Undo on an empty history is a no-op with no revision change.
    assert!(!session.undo().unwrap());
    assert_eq!(session.revision(), 12);
    assert_eq!(session.export(), snapshots[0]);

    // Redo walks forward through the same snapshots.
    for step in 1..snapshots.len() {
        revision += 1;
        assert!(session.redo().unwrap());
        assert_eq!(session.revision(), revision);
        assert_eq!(session.export(), snapshots[step], "redo to step {step}");
        let expected = LayerStack::from_xml(&snapshots[step]).unwrap();
        assert_consistent(&session, &expected);
    }
    assert_eq!(session.revision(), 18);

    // Redo on an empty future is a no-op.
    assert!(!session.redo().unwrap());
    assert_eq!(session.revision(), 18);
    assert_eq!(session.export(), snapshots[6]);

    // A new edit after undo discards the redo branch.
    assert!(session.undo().unwrap());
    let revision_before = session.revision() + 1;
    let actual = session
        .apply_layer_stack(LayerStackEdit::SetSubstrate {
            substrate: surface(6, 123),
        })
        .unwrap();
    assert_eq!(actual, revision_before);
    assert!(!session.redo().unwrap());
    assert_eq!(session.revision(), revision_before);
    let expected = {
        let mut stack = LayerStack::from_xml(&snapshots[5]).unwrap();
        stack.set_substrate(surface(6, 123)).unwrap();
        stack
    };
    assert_consistent(&session, &expected);
}

#[test]
fn failed_layer_stack_edits_leave_document_revision_and_history_unchanged() {
    // Opening a document without a stack is valid, but every stack edit fails.
    let mut empty = AuthoringSession::from_document(
        parse_materialx("<materialx version=\"1.39\"></materialx>").unwrap(),
    )
    .unwrap();
    assert!(matches!(
        empty.layer_stack(),
        Err(LayerStackError::MissingStack)
    ));
    let before = empty.export();
    let error = empty
        .apply_layer_stack(LayerStackEdit::SetSubstrate {
            substrate: surface(4, 10),
        })
        .unwrap_err();
    assert!(matches!(
        error,
        AuthoringEditError::LayerStack(LayerStackError::MissingStack)
    ));
    assert_eq!(empty.export(), before);
    assert_eq!(empty.revision(), 0);
    assert!(!empty.undo().unwrap());
    assert!(matches!(
        empty.apply(AuthoringEdit::SetNodeAttribute {
            graph: "g".to_owned(),
            node: "n".to_owned(),
            key: "k".to_owned(),
            value: "v".to_owned(),
        }),
        Err(AuthoringEditError::InvalidTarget(_))
    ));

    // A document with two stack elements cannot be edited or extracted.
    let stack = two_layer_stack();
    let other = LayerStack::new("other", "material", surface(4, 10)).unwrap();
    let doubled_xml = format!(
        "<materialx version=\"1.39\">{}{}</materialx>",
        strip_root(&stack.to_xml().unwrap()),
        strip_root(&other.to_xml().unwrap()),
    );
    let mut doubled = AuthoringSession::from_document(parse_materialx(&doubled_xml).unwrap())
        .expect("parseable document still opens");
    assert!(matches!(
        doubled.layer_stack(),
        Err(LayerStackError::MultipleStacks { count: 2 })
    ));
    let before = doubled.export();
    let error = doubled
        .apply_layer_stack(LayerStackEdit::MoveLayer { from: 0, to: 1 })
        .unwrap_err();
    assert!(matches!(
        error,
        AuthoringEditError::LayerStack(LayerStackError::MultipleStacks { count: 2 })
    ));
    assert_eq!(doubled.export(), before);
    assert_eq!(doubled.revision(), 0);
    assert!(!doubled.undo().unwrap());

    // A valid session with one prior edit: every rejected edit must be inert.
    let mut session = session_with(&stack);
    let initial_export = session.export();
    let first = session
        .apply_layer_stack(LayerStackEdit::SetParameter {
            layer: "coat".to_owned(),
            parameter: LayerParameter::InterfaceEtaB,
            value: LayerParameterValue::Scalar(1.7),
        })
        .expect("baseline edit");
    assert_eq!(first, 1);
    let baseline_export = session.export();
    let baseline_revision = session.revision();
    let baseline_stack = stack_of(&session);

    let rejected: Vec<(LayerStackEdit, fn(&LayerStackError) -> bool)> = vec![
        (
            LayerStackEdit::remove("missing"),
            |error| matches!(error, LayerStackError::UnknownLayer(id) if id == "missing"),
        ),
        (
            LayerStackEdit::SetParameter {
                layer: "missing".to_owned(),
                parameter: LayerParameter::InterfaceEtaA,
                value: LayerParameterValue::Scalar(1.3),
            },
            |error| matches!(error, LayerStackError::UnknownLayer(id) if id == "missing"),
        ),
        (
            LayerStackEdit::InsertLayer {
                index: 3,
                layer: layer("extra", 4, 20, 1.0, 1.5, [0.0; 3], 0.1),
            },
            |error| matches!(error, LayerStackError::InvalidIndex { index: 3, len: 2 }),
        ),
        (
            LayerStackEdit::SwapLayers {
                first: 0,
                second: 5,
            },
            |error| matches!(error, LayerStackError::InvalidIndex { index: 5, len: 2 }),
        ),
        (LayerStackEdit::MoveLayer { from: 2, to: 0 }, |error| {
            matches!(error, LayerStackError::InvalidIndex { index: 2, len: 2 })
        }),
        (LayerStackEdit::MoveLayer { from: 0, to: 2 }, |error| {
            matches!(error, LayerStackError::InvalidIndex { index: 2, len: 2 })
        }),
        // Zero / negative / non-finite interface IOR values are out of range.
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::InterfaceEtaA,
                value: LayerParameterValue::Scalar(0.0),
            },
            |error| {
                matches!(
                    error,
                    LayerStackError::InvalidValue {
                        parameter: LayerParameter::InterfaceEtaA,
                        ..
                    }
                )
            },
        ),
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::InterfaceEtaA,
                value: LayerParameterValue::Scalar(-1.0),
            },
            |error| {
                matches!(
                    error,
                    LayerStackError::InvalidValue {
                        parameter: LayerParameter::InterfaceEtaA,
                        ..
                    }
                )
            },
        ),
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::InterfaceEtaA,
                value: LayerParameterValue::Scalar(f32::NAN),
            },
            |error| {
                matches!(
                    error,
                    LayerStackError::InvalidValue {
                        parameter: LayerParameter::InterfaceEtaA,
                        ..
                    }
                )
            },
        ),
        // Roughness is confined to [0, 1].
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::InterfaceRoughness,
                value: LayerParameterValue::Scalar(1.5),
            },
            |error| {
                matches!(
                    error,
                    LayerStackError::InvalidValue {
                        parameter: LayerParameter::InterfaceRoughness,
                        ..
                    }
                )
            },
        ),
        // Negative thickness and absorption components are out of range.
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::MediumThickness,
                value: LayerParameterValue::Scalar(-0.5),
            },
            |error| {
                matches!(
                    error,
                    LayerStackError::InvalidValue {
                        parameter: LayerParameter::MediumThickness,
                        ..
                    }
                )
            },
        ),
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::MediumAbsorption,
                value: LayerParameterValue::Color([-0.1, 0.0, 0.0]),
            },
            |error| {
                matches!(
                    error,
                    LayerStackError::InvalidValue {
                        parameter: LayerParameter::MediumAbsorption,
                        ..
                    }
                )
            },
        ),
        // Schema identity zero is reserved.
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::SurfaceSchema,
                value: LayerParameterValue::Schema(ClosureSchemaId::new(0)),
            },
            |error| {
                matches!(
                    error,
                    LayerStackError::InvalidValue {
                        parameter: LayerParameter::SurfaceSchema,
                        ..
                    }
                )
            },
        ),
        // Value kinds must match the declared MaterialX type even when the
        // numeric magnitude would otherwise be in range.
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::MediumAbsorption,
                value: LayerParameterValue::Scalar(0.5),
            },
            |error| {
                matches!(
                    error,
                    LayerStackError::MismatchedValue {
                        parameter: LayerParameter::MediumAbsorption,
                        expected: "color",
                        actual: "scalar",
                    }
                )
            },
        ),
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::InterfaceEtaA,
                value: LayerParameterValue::Color([1.0, 1.0, 1.0]),
            },
            |error| {
                matches!(
                    error,
                    LayerStackError::MismatchedValue {
                        parameter: LayerParameter::InterfaceEtaA,
                        expected: "scalar",
                        actual: "color",
                    }
                )
            },
        ),
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::SurfaceSchema,
                value: LayerParameterValue::ContentHash(1),
            },
            |error| {
                matches!(
                    error,
                    LayerStackError::MismatchedValue {
                        parameter: LayerParameter::SurfaceSchema,
                        expected: "schema",
                        actual: "content hash",
                    }
                )
            },
        ),
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::SurfaceContentHash,
                value: LayerParameterValue::Scalar(1.0),
            },
            |error| {
                matches!(
                    error,
                    LayerStackError::MismatchedValue {
                        parameter: LayerParameter::SurfaceContentHash,
                        expected: "content hash",
                        actual: "scalar",
                    }
                )
            },
        ),
        // Duplicate layer identities are rejected without reordering.
        (
            LayerStackEdit::InsertLayer {
                index: 0,
                layer: layer("coat", 4, 21, 1.0, 1.5, [0.0; 3], 0.1),
            },
            |error| matches!(error, LayerStackError::DuplicateLayer(id) if id == "coat"),
        ),
    ];

    for (edit, matches_error) in rejected {
        let label = format!("{edit:?}");
        let error = session
            .apply_layer_stack(edit.clone())
            .expect_err(&format!("expected rejection for {label}"));
        let layer_error = match error {
            AuthoringEditError::LayerStack(inner) => inner,
            other => panic!("unexpected error variant for {label}: {other:?}"),
        };
        assert!(
            matches_error(&layer_error),
            "unexpected error for {label}: {layer_error:?}"
        );
        assert_eq!(
            session.export(),
            baseline_export,
            "document changed after rejected edit {label}"
        );
        assert_eq!(
            session.revision(),
            baseline_revision,
            "revision changed after rejected edit {label}"
        );
        assert_eq!(stack_of(&session), baseline_stack);
    }

    // The history from the successful baseline edit is still intact: undo
    // returns exactly to the initial stack.
    assert!(session.undo().unwrap());
    assert_eq!(session.revision(), 2);
    assert_eq!(session.export(), initial_export);
    assert!(!session.undo().unwrap());
    assert!(session.redo().unwrap());
    assert_eq!(session.export(), baseline_export);
    assert_eq!(session.revision(), 3);
}

/// Extracts the inner body of a single-root `<materialx>` wrapper.
fn strip_root(xml: &str) -> String {
    let root = xml.find("<materialx").expect("root open tag");
    let start = xml[root..].find('>').expect("root open tag end") + root + 1;
    let end = xml.rfind("</materialx>").expect("root close tag");
    xml[start..end].to_owned()
}

#[test]
fn ordinary_document_edits_still_work_and_coexist_with_the_layer_stack() {
    // A document with a node graph plus one layer stack element.
    let stack = two_layer_stack();
    let mut document = parse_materialx(NODE_SOURCE).expect("valid source document");
    stack.apply_to_document(&mut document).unwrap();
    let mut session = AuthoringSession::from_document(document).expect("valid mixed document");
    assert_eq!(stack_of(&session), stack);

    // Ordinary node edits keep working and leave the stack untouched.
    let revision = session
        .apply(AuthoringEdit::SetNodeAttribute {
            graph: "Graph".to_owned(),
            node: "surface".to_owned(),
            key: "description".to_owned(),
            value: "layered coat".to_owned(),
        })
        .expect("set node attribute");
    assert_eq!(revision, 1);
    assert_eq!(stack_of(&session), stack);
    assert!(session.export().contains("description=\"layered coat\""));
    assert!(session.export().contains("prism_layer_stack"));

    let revision = session
        .apply(AuthoringEdit::SetInputValue {
            graph: "Graph".to_owned(),
            node: "surface".to_owned(),
            input: "specular_ior".to_owned(),
            value: prism_render_material_authoring::TypedValue::from_lexical("float", "1.6")
                .unwrap(),
        })
        .expect("set input value");
    assert_eq!(revision, 2);
    assert_eq!(stack_of(&session), stack);
    assert!(session.export().contains("value=\"1.6\""));

    // Layer-stack edits interleave with ordinary edits and share one history.
    let mut expected = stack.clone();
    expected.swap_layers(0, 1).unwrap();
    let revision = session
        .apply_layer_stack(LayerStackEdit::SwapLayers {
            first: 0,
            second: 1,
        })
        .expect("swap layers");
    assert_eq!(revision, 3);
    assert_consistent(&session, &expected);
    assert_eq!(ids(&stack_of(&session)), ["base", "coat"]);
    assert!(session.export().contains("description=\"layered coat\""));
    assert!(session.export().contains("value=\"1.6\""));

    // Undo/redo walks both kinds of edits in order.
    assert!(session.undo().unwrap());
    assert_eq!(session.revision(), 4);
    assert_consistent(&session, &stack);
    assert!(session.export().contains("value=\"1.6\""));
    assert!(session.undo().unwrap());
    assert_eq!(session.revision(), 5);
    assert_eq!(stack_of(&session), stack);
    assert!(!session.export().contains("value=\"1.6\""));
    assert!(session.export().contains("description=\"layered coat\""));
    assert!(session.undo().unwrap());
    assert_eq!(session.revision(), 6);
    assert!(!session.export().contains("description=\"layered coat\""));
    assert_eq!(stack_of(&session), stack);
    assert!(session.redo().unwrap());
    assert!(session.export().contains("description=\"layered coat\""));
    assert!(session.redo().unwrap());
    assert!(session.redo().unwrap());
    assert_eq!(session.revision(), 9);
    assert_consistent(&session, &expected);
    assert!(session.export().contains("value=\"1.6\""));
    assert!(session.export().contains("description=\"layered coat\""));

    // Export remains deterministic and fully parseable.
    let exported = session.export();
    let reparsed: Document = parse_materialx(&exported).expect("exported mixed document parses");
    assert_eq!(export_materialx(&reparsed), exported);
    assert_eq!(LayerStack::from_document(&reparsed).unwrap(), expected);
}
