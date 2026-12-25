#![allow(missing_docs, reason = "integration tests are self-describing")]

use prism_render_material::instance::InstanceInvalidation;
use prism_render_material::{ClosureSchemaId, OpticalBudget};
use prism_render_material_authoring::compile_report::{
    CompileBudgetStatus, CompileCapability, CompileDecision, CompileFallback, CompileObservation,
    CompileReportDiagnosticCode, CompileReportProfile, CompileResource, CompileUnknown,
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

fn workbench_with_two_layers() -> LayerStackWorkbench {
    LayerStackWorkbench::from_layer_stack(two_layer_stack()).expect("valid two-layer workbench")
}

#[test]
fn view_exposes_ordered_layers_parameters_metadata_and_override_names() {
    let workbench = workbench_with_two_layers();
    let target = capable_profile(&[4]);
    let view = workbench.view(&target).expect("workbench view");

    assert_eq!(view.version, LAYER_STACK_WORKBENCH_VIEW_VERSION);
    assert_eq!(view.version, 1);
    assert_eq!(view.name, "stack");
    assert_eq!(view.graph, "material");
    assert_eq!(view.revision, 0);
    assert!(!view.dirty);
    assert_eq!(view.selected_layer, None);
    assert_eq!(view.substrate, surface(4, 10));
    assert_eq!(view.layer_count, 2);
    assert_eq!(
        view.layers
            .iter()
            .map(|row| row.id.as_str())
            .collect::<Vec<_>>(),
        ["coat", "base"]
    );
    assert_eq!(view.layers[0].index, 0);
    assert_eq!(view.layers[1].index, 1);

    let coat = view.layer("coat").expect("coat row");
    assert_eq!(coat.surface, surface(4, 11));
    assert_eq!(coat.interface_eta_a, 1.0);
    assert_eq!(coat.interface_eta_b, 1.5);
    assert_eq!(coat.interface_roughness, 0.0);
    assert_eq!(coat.medium_absorption, [0.1, 0.2, 0.3]);
    assert_eq!(coat.medium_thickness, 0.25);
    let base = view.layer("base").expect("base row");
    assert_eq!(base.surface, surface(4, 12));
    assert_eq!((base.interface_eta_a, base.interface_eta_b), (1.5, 1.0));
    assert_eq!(base.medium_absorption, [0.0; 3]);
    assert_eq!(base.medium_thickness, 0.0);
    assert!(view.layer("missing").is_none());

    // All seven parameters are present in declaration order with exact values
    // and live descriptors.
    assert_eq!(coat.parameters.len(), LayerParameter::ALL.len());
    for (record, parameter) in coat.parameters.iter().zip(LayerParameter::ALL) {
        assert_eq!(record.descriptor, parameter.descriptor());
        assert_eq!(record.descriptor.parameter, parameter);
    }
    assert_eq!(
        coat.parameter(LayerParameter::SurfaceSchema)
            .map(|record| record.value),
        Some(LayerParameterValue::Schema(ClosureSchemaId::new(4)))
    );
    assert_eq!(
        coat.parameter(LayerParameter::SurfaceContentHash)
            .map(|record| record.value),
        Some(LayerParameterValue::ContentHash(11))
    );
    assert_eq!(
        coat.parameter(LayerParameter::InterfaceEtaA)
            .map(|record| record.value),
        Some(LayerParameterValue::Scalar(1.0))
    );
    assert_eq!(
        coat.parameter(LayerParameter::InterfaceEtaB)
            .map(|record| record.value),
        Some(LayerParameterValue::Scalar(1.5))
    );
    assert_eq!(
        coat.parameter(LayerParameter::InterfaceRoughness)
            .map(|record| record.value),
        Some(LayerParameterValue::Scalar(0.0))
    );
    assert_eq!(
        coat.parameter(LayerParameter::MediumAbsorption)
            .map(|record| record.value),
        Some(LayerParameterValue::Color([0.1, 0.2, 0.3]))
    );
    assert_eq!(
        coat.parameter(LayerParameter::MediumThickness)
            .map(|record| record.value),
        Some(LayerParameterValue::Scalar(0.25))
    );

    // Static surface identity parameters are permutation-affecting and never
    // receive runtime override names.
    for parameter in [
        LayerParameter::SurfaceSchema,
        LayerParameter::SurfaceContentHash,
    ] {
        let record = coat.parameter(parameter).expect("static parameter");
        assert!(!record.descriptor.dynamic);
        assert!(record.descriptor.affects_permutation);
        assert!(record
            .descriptor
            .invalidation
            .contains(InstanceInvalidation::RESOURCES));
        assert!(record
            .descriptor
            .invalidation
            .contains(InstanceInvalidation::PARAMETERS));
        assert_eq!(record.override_name, None);
    }

    // Dynamic parameters are not permutation-affecting, do not invalidate GPU
    // resources, and expose runtime override names from the lowered layer map.
    let stack_preview = workbench.layer_stack().expect("stack").preview(&target);
    let coat_names = stack_preview
        .layer_nodes
        .iter()
        .find(|map| map.layer == "coat")
        .expect("coat layer map")
        .dynamic_override_names();
    for (parameter, name) in [
        (LayerParameter::InterfaceEtaA, coat_names.eta_a.clone()),
        (LayerParameter::InterfaceEtaB, coat_names.eta_b.clone()),
        (
            LayerParameter::InterfaceRoughness,
            coat_names.roughness.clone(),
        ),
        (
            LayerParameter::MediumAbsorption,
            coat_names.absorption.clone(),
        ),
        (
            LayerParameter::MediumThickness,
            coat_names.thickness.clone(),
        ),
    ] {
        let record = coat.parameter(parameter).expect("dynamic parameter");
        assert!(record.descriptor.dynamic, "{parameter:?}");
        assert!(!record.descriptor.affects_permutation, "{parameter:?}");
        assert!(!record
            .descriptor
            .invalidation
            .contains(InstanceInvalidation::RESOURCES));
        assert!(record
            .descriptor
            .invalidation
            .contains(InstanceInvalidation::PARAMETERS));
        assert_eq!(record.override_name.as_deref(), Some(name.as_str()));
        assert!(name.starts_with("optical:"));
    }
    let layer_names = coat
        .dynamic_override_names
        .as_ref()
        .expect("dynamic override names present");
    assert_eq!(layer_names, &coat_names);
    assert_eq!(
        layer_names,
        &LayerOverrideNames {
            eta_a: coat_names.eta_a.clone(),
            eta_b: coat_names.eta_b.clone(),
            roughness: coat_names.roughness.clone(),
            absorption: coat_names.absorption.clone(),
            thickness: coat_names.thickness.clone(),
        }
    );

    // Admitted preview diagnostics and costs mirror the compile report contract.
    assert_eq!(view.preview.version, LAYER_STACK_WORKBENCH_VIEW_VERSION);
    assert_eq!(view.preview.decision, CompileDecision::Admitted);
    assert_eq!(view.preview.strategy, LayerStackStrategy::KeepAuthored);
    assert!(view.preview.admitted);
    assert!(!view.preview.is_blocked());
    assert!(view.preview.blocking.is_empty());
    assert!(view.preview.incomplete.is_empty());
    assert!(view.preview.admitted_diagnostics.is_empty());
    assert_eq!(view.preview.blocking_reason, None);
    assert_eq!(view.preview.source_blocker, None);
    assert_eq!(view.preview.costs, stack_preview.report.costs);
    assert_eq!(view.preview.budgets, stack_preview.report.budgets);
    assert!(matches!(
        view.preview.costs.get(&CompileResource::OpticalSourceBytes),
        Some(CompileObservation::Known(length)) if *length > 0
    ));
    assert!(view
        .preview
        .costs
        .get(&CompileResource::RuntimeOpticalParameterWords)
        .is_some_and(|cost| matches!(cost, CompileObservation::Known(_))));
}

#[test]
fn selection_is_cursor_state_and_edits_commit_through_the_session() {
    let target = capable_profile(&[4]);
    let mut workbench = workbench_with_two_layers();
    let initial_export = workbench.export();
    let initial_xml = workbench.xml().expect("initial xml");

    workbench.select_layer("coat").expect("select coat");
    assert_eq!(workbench.selected_layer(), Some("coat"));
    assert_eq!(workbench.revision(), 0);
    assert!(!workbench.is_dirty());
    assert_eq!(workbench.export(), initial_export);
    assert_eq!(
        workbench.view(&target).unwrap().selected_layer.as_deref(),
        Some("coat")
    );
    assert!(matches!(
        workbench.select_layer("missing"),
        Err(LayerStackError::UnknownLayer(id)) if id == "missing"
    ));
    assert_eq!(workbench.selected_layer(), Some("coat"));
    assert_eq!(workbench.revision(), 0);

    // Successful parameter edit bumps the revision and dirty flag.
    let revision = workbench
        .set_parameter(
            "coat",
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(0.4),
        )
        .expect("set roughness");
    assert_eq!(revision, 1);
    assert_eq!(workbench.revision(), 1);
    assert!(workbench.is_dirty());
    assert_eq!(workbench.selected_layer(), Some("coat"));
    let edited_view = workbench.view(&target).expect("edited view");
    let coat = edited_view.layer("coat").expect("coat row");
    assert_eq!(coat.interface_roughness, 0.4);
    assert_eq!(
        coat.parameter(LayerParameter::InterfaceRoughness)
            .map(|record| record.value),
        Some(LayerParameterValue::Scalar(0.4))
    );

    // Failed edits leave document, revision, dirty state, history and selection
    // untouched.
    let edited_export = workbench.export();
    let rejected: Vec<(LayerStackEdit, fn(&AuthoringEditError) -> bool)> = vec![
        (
            LayerStackEdit::remove("missing"),
            |error| matches!(error, AuthoringEditError::LayerStack(LayerStackError::UnknownLayer(id)) if id == "missing"),
        ),
        (LayerStackEdit::MoveLayer { from: 2, to: 0 }, |error| {
            matches!(
                error,
                AuthoringEditError::LayerStack(LayerStackError::InvalidIndex { index: 2, len: 2 })
            )
        }),
        (
            LayerStackEdit::InsertLayer {
                index: 0,
                layer: layer("coat", 4, 11, 1.0, 1.5, [0.0; 3], 0.0),
            },
            |error| matches!(error, AuthoringEditError::LayerStack(LayerStackError::DuplicateLayer(id)) if id == "coat"),
        ),
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::InterfaceRoughness,
                value: LayerParameterValue::Scalar(1.5),
            },
            |error| {
                matches!(
                    error,
                    AuthoringEditError::LayerStack(LayerStackError::InvalidValue {
                        parameter: LayerParameter::InterfaceRoughness,
                        ..
                    })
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
                    AuthoringEditError::LayerStack(LayerStackError::InvalidValue {
                        parameter: LayerParameter::InterfaceEtaA,
                        ..
                    })
                )
            },
        ),
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::MediumAbsorption,
                value: LayerParameterValue::Color([0.1, f32::INFINITY, 0.3]),
            },
            |error| {
                matches!(
                    error,
                    AuthoringEditError::LayerStack(LayerStackError::InvalidValue {
                        parameter: LayerParameter::MediumAbsorption,
                        ..
                    })
                )
            },
        ),
        (
            LayerStackEdit::SetParameter {
                layer: "coat".to_owned(),
                parameter: LayerParameter::InterfaceEtaB,
                value: LayerParameterValue::Color([1.0, 1.0, 1.0]),
            },
            |error| {
                matches!(
                    error,
                    AuthoringEditError::LayerStack(LayerStackError::MismatchedValue {
                        parameter: LayerParameter::InterfaceEtaB,
                        ..
                    })
                )
            },
        ),
    ];
    for (edit, matches_error) in rejected {
        let error = workbench.apply_edit(edit).expect_err("edit must fail");
        assert!(matches_error(&error), "unexpected error: {error}");
        assert_eq!(workbench.revision(), 1);
        assert_eq!(workbench.export(), edited_export);
        assert!(workbench.is_dirty());
        assert_eq!(workbench.selected_layer(), Some("coat"));
    }

    // The baseline success is still the only history entry, so undo and redo
    // walk exactly one step.
    workbench.mark_clean();
    assert!(!workbench.is_dirty());
    assert!(workbench.undo().expect("undo baseline edit"));
    assert_eq!(workbench.revision(), 2);
    assert!(workbench.is_dirty());
    assert_eq!(
        workbench
            .view(&target)
            .unwrap()
            .layer("coat")
            .unwrap()
            .interface_roughness,
        0.0
    );
    assert_eq!(workbench.selected_layer(), Some("coat"));
    assert!(workbench.redo().expect("redo baseline edit"));
    assert_eq!(workbench.revision(), 3);
    assert_eq!(
        workbench
            .view(&target)
            .unwrap()
            .layer("coat")
            .unwrap()
            .interface_roughness,
        0.4
    );

    // Insert top, insert bottom and insert at an interior index.
    assert_eq!(
        workbench
            .insert_top(layer("film", 4, 13, 1.2, 1.1, [0.0, 0.05, 0.0], 0.05))
            .expect("insert top"),
        4
    );
    assert_eq!(
        ids(&workbench.layer_stack().unwrap()),
        ["film", "coat", "base"]
    );
    assert_eq!(
        workbench
            .insert_bottom(layer("primer", 4, 14, 1.4, 1.6, [0.0, 0.0, 0.02], 0.1))
            .expect("insert bottom"),
        5
    );
    assert_eq!(
        workbench
            .insert_layer(2, layer("mid", 4, 15, 1.3, 1.3, [0.02, 0.0, 0.0], 0.2),)
            .expect("insert interior"),
        6
    );
    assert_eq!(
        ids(&workbench.layer_stack().unwrap()),
        ["film", "coat", "mid", "base", "primer"]
    );
    let view = workbench.view(&target).unwrap();
    assert_eq!(view.layer_count, 5);
    assert!(view
        .layers
        .iter()
        .enumerate()
        .all(|(index, row)| row.index == index));

    // Swap and move positions.
    assert_eq!(workbench.swap_layers(0, 3).expect("swap"), 7);
    assert_eq!(
        ids(&workbench.layer_stack().unwrap()),
        ["base", "coat", "mid", "film", "primer"]
    );
    assert_eq!(workbench.move_layer(3, 0).expect("move"), 8);
    assert_eq!(
        ids(&workbench.layer_stack().unwrap()),
        ["film", "base", "coat", "mid", "primer"]
    );
    // A no-op move succeeds without changing the revision or history.
    let before_noop = workbench.export();
    assert_eq!(workbench.move_layer(2, 2).expect("no-op move"), 8);
    assert_eq!(workbench.revision(), 8);
    assert_eq!(workbench.export(), before_noop);

    // Removing the selected layer clears selection; undo restores the layer but
    // does not resurrect stale selection.
    assert_eq!(workbench.selected_layer(), Some("coat"));
    assert_eq!(workbench.remove_layer("coat").expect("remove coat"), 9);
    assert_eq!(workbench.selected_layer(), None);
    assert_eq!(
        ids(&workbench.layer_stack().unwrap()),
        ["film", "base", "mid", "primer"]
    );
    assert!(workbench.undo().expect("undo removal"));
    assert_eq!(workbench.revision(), 10);
    assert_eq!(workbench.selected_layer(), None);
    assert!(workbench.layer_stack().unwrap().layer("coat").is_ok());

    // Selecting a still-present layer survives unrelated undo/redo.
    workbench.select_layer("base").expect("select base");
    assert!(workbench.redo().expect("redo removal"));
    assert_eq!(workbench.selected_layer(), Some("base"));
    assert!(workbench.layer_stack().unwrap().layer("base").is_ok());

    // Substrate replacement is validated and reflected in view and export.
    assert_eq!(
        workbench
            .set_substrate(surface(5, 99))
            .expect("set substrate"),
        12
    );
    let view = workbench.view(&target).unwrap();
    assert_eq!(view.substrate, surface(5, 99));
    assert_eq!(view.substrate.schema().get(), 5);
    assert_eq!(view.substrate.content_hash(), 99);
    assert_eq!(workbench.layer_stack().unwrap().substrate(), surface(5, 99));
    assert!(workbench.export().contains("substrate_schema"));
    assert!(workbench.xml().unwrap().contains("substrate_schema"));
    assert_ne!(initial_xml, workbench.xml().unwrap());

    // Undo/redo through every remaining step terminates at the initial state;
    // exhausted history operations are no-ops without revision changes.
    assert_eq!(
        workbench
            .apply_edit(LayerStackEdit::SetSubstrate {
                substrate: surface(4, 10),
            })
            .expect("apply raw edit"),
        13
    );
    while workbench.undo().expect("undo") {}
    let exhausted = workbench.revision();
    assert_eq!(workbench.layer_stack().unwrap(), two_layer_stack());
    assert_eq!(workbench.export(), initial_export);
    assert!(!workbench.undo().expect("empty undo"));
    assert_eq!(workbench.revision(), exhausted);
    let mut redo_steps = 0_u64;
    while workbench.redo().expect("redo") {
        redo_steps += 1;
    }
    assert!(redo_steps > 0);
    assert_eq!(workbench.revision(), exhausted + redo_steps);
    assert!(!workbench.redo().expect("empty redo"));
    assert_eq!(workbench.revision(), exhausted + redo_steps);
}

#[test]
fn every_parameter_category_roundtrips_through_workbench_edit_and_view() {
    let target = capable_profile(&[4]);
    let mut workbench = workbench_with_two_layers();
    let mut expected = two_layer_stack();
    let mut revision = 0_u64;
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
        let actual = workbench
            .set_parameter("coat", parameter, value)
            .unwrap_or_else(|error| panic!("set {parameter:?}: {error}"));
        assert_eq!(actual, revision);
        expected.set_parameter("coat", parameter, value).unwrap();
        assert_eq!(workbench.layer_stack().unwrap(), expected);
        let view = workbench.view(&target).unwrap();
        let coat = view.layer("coat").unwrap();
        assert_eq!(
            coat.parameter(parameter).map(|record| record.value),
            Some(value),
            "view readback for {parameter:?}"
        );
        assert_eq!(
            workbench
                .layer_stack()
                .unwrap()
                .parameter("coat", parameter),
            Ok(value)
        );
    }
    // The lower layer is untouched.
    assert_eq!(
        workbench
            .layer_stack()
            .unwrap()
            .layer("base")
            .unwrap()
            .surface(),
        surface(4, 12)
    );
    let view = workbench.view(&target).unwrap();
    assert_eq!(view.layer("coat").unwrap().surface, surface(5, 777));
    assert_eq!(view.layer("coat").unwrap().interface_roughness, 0.25);
    assert_eq!(
        view.layer("coat").unwrap().medium_absorption,
        [0.05, 0.1, 0.15]
    );
    assert_eq!(view.layer("coat").unwrap().medium_thickness, 0.5);
}

#[test]
fn preview_blockers_and_incomplete_diagnostics_are_exposed_with_cost_evidence() {
    let workbench = workbench_with_two_layers();
    let target = capable_profile(&[4]);

    // Missing RuntimeOpticalParameters capability rejects with a blocking
    // diagnostic and no source blocker.
    let no_runtime = profile(
        &[
            CompileCapability::StaticOpticalProgram,
            CompileCapability::OrderedLayer,
        ],
        &[4],
        OpticalBudget::default(),
    );
    let rejected = workbench.view(&no_runtime).expect("rejected view");
    assert_eq!(rejected.preview.decision, CompileDecision::Rejected);
    assert!(!rejected.preview.admitted);
    assert!(rejected.preview.is_blocked());
    assert!(matches!(
        rejected.preview.strategy,
        LayerStackStrategy::RetainAndReject { .. }
    ));
    assert!(rejected.preview.blocking.iter().any(|diagnostic| {
        diagnostic.code == CompileReportDiagnosticCode::MissingCapability
            && diagnostic.decision == CompileDecision::Rejected
            && diagnostic.reason.contains("RuntimeOpticalParameters")
    }));
    assert!(rejected.preview.incomplete.is_empty());
    let reason = rejected
        .preview
        .blocking_reason
        .as_deref()
        .expect("blocking reason");
    assert!(reason.contains("MissingCapability"), "{reason}");
    assert!(reason.contains("RuntimeOpticalParameters"), "{reason}");
    assert_eq!(rejected.preview.source_blocker, None);
    assert!(rejected
        .preview
        .costs
        .contains_key(&CompileResource::RuntimeOpticalParameterWords));

    // A replacement is offered explicitly without hiding blockers or costs.
    let fallback = CompileFallback {
        asset: "materials/fallback.mtlx@rev3".to_owned(),
        reason: "target cannot run the authored stack".to_owned(),
    };
    let offered = workbench
        .view_with_replacement(&no_runtime, Some(fallback.clone()))
        .expect("offered view");
    assert_eq!(
        offered.preview.strategy,
        LayerStackStrategy::OfferReplacement(fallback)
    );
    assert_eq!(offered.preview.decision, CompileDecision::Rejected);
    assert!(!offered.preview.admitted);
    assert_eq!(offered.preview.blocking, rejected.preview.blocking);
    assert_eq!(offered.preview.source_blocker, None);
    assert_eq!(offered.layers, rejected.layers);

    // An unverified resource limit yields an explicit Incomplete decision that
    // is still blocking, alongside complete cost evidence.
    let mut unverified_profile = target.clone();
    unverified_profile
        .limits
        .insert(CompileResource::PersistentGpuBytes, 1024);
    let incomplete = workbench
        .view(&unverified_profile)
        .expect("incomplete view");
    assert_eq!(incomplete.preview.decision, CompileDecision::Incomplete);
    assert!(!incomplete.preview.admitted);
    assert!(incomplete.preview.is_blocked());
    assert_eq!(incomplete.preview.incomplete.len(), 1);
    assert_eq!(
        incomplete.preview.incomplete[0].code,
        CompileReportDiagnosticCode::BudgetUnverified
    );
    assert_eq!(
        incomplete.preview.incomplete[0].decision,
        CompileDecision::Incomplete
    );
    assert!(incomplete
        .preview
        .blocking
        .iter()
        .any(|diagnostic| { diagnostic.code == CompileReportDiagnosticCode::BudgetUnverified }));
    let reason = incomplete
        .preview
        .blocking_reason
        .as_deref()
        .expect("incomplete blocking reason");
    assert!(reason.contains("BudgetUnverified"), "{reason}");
    assert_eq!(
        incomplete.preview.strategy,
        LayerStackStrategy::RetainAndReject {
            reason: reason.to_owned(),
        }
    );
    assert_eq!(incomplete.preview.source_blocker, None);
    assert!(incomplete.preview.budgets.iter().any(|budget| {
        budget.resource == CompileResource::PersistentGpuBytes
            && budget.status == CompileBudgetStatus::Unverified
    }));
    assert_eq!(
        incomplete
            .preview
            .costs
            .get(&CompileResource::PersistentGpuBytes),
        Some(&CompileObservation::Unknown(CompileUnknown::NotMeasured))
    );

    // The admitted target carries no blockers and keeps the authored stack.
    let admitted = workbench.view(&target).expect("admitted view");
    assert_eq!(admitted.preview.decision, CompileDecision::Admitted);
    assert!(admitted.preview.admitted);
    assert!(!admitted.preview.is_blocked());
    assert_eq!(admitted.preview.strategy, LayerStackStrategy::KeepAuthored);
    // Deterministic: repeated views are identical.
    assert_eq!(
        workbench.view(&target).unwrap(),
        workbench.view(&target).unwrap()
    );
}

#[test]
fn source_budget_blocker_is_structured_and_offers_replacement_without_mutation() {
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
    let target = capable_profile(&[4]);
    let workbench = LayerStackWorkbench::from_layer_stack(stack.clone()).expect("workbench");
    let before = workbench.layer_stack().unwrap();
    let view = workbench.view(&target).expect("blocked view");
    assert_eq!(view.layer_count, 16);
    assert_eq!(view.layers.len(), 16);
    assert_eq!(view.preview.version, LAYER_STACK_WORKBENCH_VIEW_VERSION);
    assert_eq!(view.preview.decision, CompileDecision::Rejected);
    assert!(!view.preview.admitted);
    assert!(view.preview.is_blocked());
    assert!(matches!(
        view.preview.strategy,
        LayerStackStrategy::RetainAndReject { .. }
    ));
    let blocker = view
        .preview
        .source_blocker
        .as_ref()
        .expect("structured source blocker");
    assert_eq!(blocker.version, LAYER_STACK_SOURCE_DIAGNOSTIC_VERSION);
    assert_eq!(blocker.stage, LayerStackSourceStage::ResponseBody);
    assert_eq!(blocker.code, LayerStackSourceDiagnosticCode::SourceTooLarge);
    assert_eq!(
        blocker.reason,
        "generated optical response source is too large"
    );
    assert_eq!(blocker.limit_bytes, Some(64 * 1024));
    assert_eq!(blocker.observed_bytes, None);
    assert!(view.preview.blocking.iter().any(|diagnostic| {
        diagnostic.code == CompileReportDiagnosticCode::CodegenRejected
            && diagnostic.decision == CompileDecision::Rejected
            && diagnostic.reason == blocker.reason
    }));
    assert!(view
        .preview
        .costs
        .get(&CompileResource::RuntimeOpticalParameterWords)
        .is_some_and(|cost| matches!(cost, CompileObservation::Known(_))));
    assert!(matches!(
        view.preview.costs.get(&CompileResource::OpticalSourceBytes),
        Some(CompileObservation::Unknown(
            CompileUnknown::CompilationFailed
        ))
    ));
    let reason = view
        .preview
        .blocking_reason
        .as_deref()
        .expect("blocking reason");
    assert!(reason.contains("CodegenRejected"), "{reason}");
    assert!(reason.contains(blocker.reason.as_str()), "{reason}");

    // Explicit replacement keeps the source blocker visible and leaves the
    // authored document untouched.
    let fallback = CompileFallback {
        asset: "materials/fallback_layer_stack.mtlx@rev7".to_owned(),
        reason: "bound directional response exceeds the source budget".to_owned(),
    };
    let offered = workbench
        .view_with_replacement(&target, Some(fallback.clone()))
        .expect("offered view");
    assert_eq!(
        offered.preview.strategy,
        LayerStackStrategy::OfferReplacement(fallback)
    );
    assert_eq!(offered.preview.decision, CompileDecision::Rejected);
    assert!(!offered.preview.admitted);
    assert_eq!(offered.preview.source_blocker, view.preview.source_blocker);
    assert_eq!(offered.preview.blocking, view.preview.blocking);
    assert_eq!(offered.layers, view.layers);
    assert_eq!(workbench.layer_stack().unwrap(), before);
    assert_eq!(before, stack);
    assert_eq!(workbench.revision(), 0);
    assert!(!workbench.is_dirty());
}

#[test]
fn export_xml_document_and_session_roundtrip_deterministically() {
    let target = capable_profile(&[4]);
    let mut workbench = workbench_with_two_layers();
    let initial_stack = two_layer_stack();
    let initial_xml = workbench.xml().expect("stack xml");
    assert_eq!(LayerStack::from_xml(&initial_xml).unwrap(), initial_stack);
    assert_eq!(workbench.xml().unwrap(), initial_xml);
    assert_eq!(
        LayerStack::from_xml(&workbench.export()).unwrap(),
        initial_stack
    );
    let parsed = parse_materialx(&workbench.export()).expect("export parses");
    assert_eq!(LayerStack::from_document(&parsed).unwrap(), initial_stack);

    // Every constructor opens the same stack and deterministic clean view.
    let from_xml = LayerStackWorkbench::open_materialx(&workbench.export()).unwrap();
    let from_doc =
        LayerStackWorkbench::from_document(parse_materialx(&workbench.export()).unwrap()).unwrap();
    let from_session = LayerStackWorkbench::from_session(workbench.session().clone()).unwrap();
    let from_stack = LayerStackWorkbench::from_layer_stack(initial_stack.clone()).unwrap();
    let base_view = workbench.view(&target).unwrap();
    for reopened in [&from_xml, &from_doc, &from_session, &from_stack] {
        assert_eq!(reopened.revision(), 0);
        assert!(!reopened.is_dirty());
        assert_eq!(reopened.selected_layer(), None);
        assert_eq!(reopened.layer_stack().unwrap(), initial_stack);
        assert_eq!(reopened.xml().unwrap(), initial_xml);
        assert_eq!(reopened.view(&target).unwrap(), base_view);
    }
    assert_eq!(from_session.export(), workbench.export());

    // Edit, persist and reopen: document content and view rows survive, while
    // the reopened workbench is a clean revision-zero session.
    let edited_revision = workbench
        .set_parameter(
            "coat",
            LayerParameter::InterfaceEtaA,
            LayerParameterValue::Scalar(1.33),
        )
        .expect("edit eta_a");
    workbench
        .set_parameter(
            "coat",
            LayerParameter::MediumAbsorption,
            LayerParameterValue::Color([0.01, 0.02, 0.03]),
        )
        .expect("edit absorption");
    workbench
        .insert_bottom(layer("primer", 4, 14, 1.4, 1.6, [0.0, 0.0, 0.02], 0.1))
        .expect("insert primer");
    assert_eq!(edited_revision, 1);
    assert_eq!(workbench.revision(), 3);
    assert!(workbench.is_dirty());
    workbench.mark_clean();
    assert!(!workbench.is_dirty());
    let edited_export = workbench.export();
    let edited_xml = workbench.xml().unwrap();
    let edited_stack = workbench.layer_stack().unwrap();
    assert_eq!(LayerStack::from_xml(&edited_xml).unwrap(), edited_stack);
    assert_eq!(LayerStack::from_xml(&edited_export).unwrap(), edited_stack);
    assert_eq!(
        LayerStack::from_document(&parse_materialx(&edited_export).unwrap()).unwrap(),
        edited_stack
    );
    let reopened = LayerStackWorkbench::open_materialx(&edited_export).unwrap();
    assert_eq!(reopened.revision(), 0);
    assert!(!reopened.is_dirty());
    assert_eq!(reopened.layer_stack().unwrap(), edited_stack);
    assert_eq!(reopened.xml().unwrap(), edited_xml);
    let reopened_view = reopened.view(&target).unwrap();
    let edited_view = workbench.view(&target).unwrap();
    assert_eq!(reopened_view.layers, edited_view.layers);
    assert_eq!(reopened_view.preview, edited_view.preview);
    assert_eq!(reopened_view.substrate, edited_view.substrate);
    assert_eq!(reopened_view.layer_count, 3);
    assert_eq!(
        reopened_view
            .layer("coat")
            .unwrap()
            .parameter(LayerParameter::InterfaceEtaA)
            .unwrap()
            .value,
        LayerParameterValue::Scalar(1.33)
    );
    assert_eq!(
        reopened_view
            .layer("coat")
            .unwrap()
            .parameter(LayerParameter::MediumAbsorption)
            .unwrap()
            .value,
        LayerParameterValue::Color([0.01, 0.02, 0.03])
    );

    // Documents without exactly one stack are rejected at open/construction.
    let empty = parse_materialx("<materialx version=\"1.39\"></materialx>").unwrap();
    assert!(matches!(
        LayerStackWorkbench::from_document(empty.clone()),
        Err(LayerStackError::MissingStack)
    ));
    let empty_session = AuthoringSession::from_document(empty).unwrap();
    assert!(matches!(
        LayerStackWorkbench::from_session(empty_session),
        Err(LayerStackError::MissingStack)
    ));
    assert!(matches!(
        LayerStackWorkbench::open_materialx("<materialx"),
        Err(LayerStackError::InvalidXml(_))
    ));
}
