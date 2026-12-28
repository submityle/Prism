//! Exterior medium integration: MaterialX round-trip, lowering, validation and
//! the authoring workbench.

#![allow(missing_docs, reason = "integration tests are self-describing")]

use prism_render_material::{
    directional_parameters::DirectionalParameterBlock, ClosureSchemaId, ExteriorMedium,
    OpticalNodeId, OpticalProgram,
};
use prism_render_material_authoring::compile_report::{
    CompileCapability, CompileReportProfile,
};
use prism_render_material_authoring::*;
use prism_render_shading::{
    layered::{LayeredShadingContext, LayeredSurfaceProvider, LayeredTerminal},
    SurfaceSample,
};

fn surface(schema: u64, hash: u64) -> SurfaceIdentity {
    SurfaceIdentity::new(ClosureSchemaId::new(schema), hash).expect("valid surface identity")
}

fn layer(id: &str, eta_a: f32, eta_b: f32) -> LayerSpec {
    LayerSpec::new(id, surface(4, 1), eta_a, eta_b, [0.0; 3], 0.0).expect("valid layer spec")
}

/// Two consistent layers: `coat` sees the exterior, `body` sees `coat`.
fn stacked(exterior: Option<ExteriorMedium>) -> LayerStack {
    let mut stack = LayerStack::new("stack", "material", surface(4, 2)).expect("valid stack");
    for spec in [layer("coat", 1.33, 1.5), layer("body", 1.5, 1.2)] {
        stack.add_bottom_layer(spec).expect("valid insertion");
    }
    if let Some(exterior) = exterior {
        stack
            .set_exterior_medium(exterior)
            .expect("valid exterior medium");
    }
    stack
}

fn profile() -> CompileReportProfile {
    let mut profile = CompileReportProfile::new("exterior/test", Default::default());
    for capability in [
        CompileCapability::StaticOpticalProgram,
        CompileCapability::OrderedLayer,
        CompileCapability::RuntimeOpticalParameters,
    ] {
        profile.capabilities.insert(capability);
    }
    profile.schemas.insert(ClosureSchemaId::new(4));
    profile
}

struct Provider {
    top: LayeredTerminal,
    bottom: LayeredTerminal,
}

impl LayeredSurfaceProvider for Provider {
    fn terminal(
        &self,
        _: ClosureSchemaId,
        hash: u64,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        match hash {
            1 => Some(self.top),
            2 => Some(self.bottom),
            _ => None,
        }
    }

    fn parameter_blend(
        &self,
        _: &OpticalProgram,
        _: OpticalNodeId,
        _: Option<&DirectionalParameterBlock>,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        None
    }
}

fn provider() -> Provider {
    Provider {
        top: LayeredTerminal {
            surface: SurfaceSample {
                base_weight: 0.0,
                specular_weight: 0.0,
                ..SurfaceSample::default()
            },
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            beam_transmittance: [1.0; 3],
        },
        bottom: LayeredTerminal {
            surface: SurfaceSample {
                base_color: [0.6; 3],
                base_weight: 1.0,
                specular_weight: 0.0,
                ..SurfaceSample::default()
            },
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            beam_transmittance: [1.0; 3],
        },
    }
}

fn absorbing_exterior() -> ExteriorMedium {
    ExteriorMedium::new(1.33, [0.1, 0.2, 0.3], 0.5).expect("valid exterior medium")
}

#[test]
fn exterior_round_trips_through_materialx_and_lowering() {
    let exterior = absorbing_exterior();
    let stack = stacked(Some(exterior));
    let xml = stack.to_xml().expect("xml round-trip");
    for attribute in [
        r#"name="exterior_ior""#,
        r#"name="exterior_absorption""#,
        r#"name="exterior_thickness""#,
    ] {
        assert!(xml.contains(attribute), "xml is missing {attribute}:\n{xml}");
    }
    let parsed = LayerStack::from_xml(&xml).expect("parsed exterior stack");
    assert_eq!(parsed, stack, "round-trip preserves every authored value");
    assert_eq!(parsed.exterior_medium(), Some(exterior));
    assert_eq!(parsed.exterior_ior(), 1.33);

    let preview = stack.preview(&profile());
    let program = preview.program.expect("admitted program");
    assert_eq!(program.exterior_medium(), Some(exterior));
    assert!(
        program
            .nodes()
            .iter()
            .any(|node| matches!(node.op, prism_render_material::OpticalOp::Layer { .. })),
        "the exterior stack still lowers to physical layers"
    );
}

#[test]
fn undeclared_exterior_keeps_the_legacy_contract() {
    let stack = stacked(None);
    assert_eq!(stack.exterior_medium(), None);
    assert_eq!(stack.exterior_ior(), 1.0);
    let xml = stack.to_xml().expect("xml round-trip");
    assert!(
        !xml.contains("exterior_"),
        "a legacy stack must not gain exterior inputs:\n{xml}"
    );
    let parsed = LayerStack::from_xml(&xml).expect("legacy stack parses");
    assert_eq!(parsed, stack);
    assert_eq!(parsed.exterior_medium(), None);
    let program = stack.preview(&profile()).program.expect("admitted program");
    assert_eq!(program.exterior_medium(), None);

    // Hand-written legacy XML (no exterior inputs at all) still loads.
    let legacy = xml.replacen(r#"version="1""#, r#"version="1""#, 1);
    assert_eq!(
        LayerStack::from_xml(&legacy)
            .expect("legacy xml")
            .exterior_medium(),
        None
    );
}

#[test]
fn invalid_exterior_values_are_rejected() {
    let mut stack = stacked(None);
    for (ior, absorption, thickness) in [
        (f32::NAN, [0.0; 3], 0.0),
        (0.0, [0.0; 3], 0.0),
        (-1.0, [0.0; 3], 0.0),
        (1.33, [-0.1, 0.0, 0.0], 0.0),
        (1.33, [0.0, 0.0, 0.0], -0.5),
    ] {
        let error = stack
            .set_exterior(ior, absorption, thickness)
            .expect_err("invalid exterior medium must be rejected");
        assert!(
            matches!(error, LayerStackError::InvalidExteriorMedium { .. }),
            "unexpected error: {error:?}"
        );
        assert_eq!(stack.exterior_medium(), None, "a rejected edit leaves no trace");
    }

    let missing_ior = r#"<materialx version="1.39"><prism_layer_stack name="stack" version="1" graph="material">
  <input name="substrate_schema" type="string" value="4" />
  <input name="substrate_content_hash" type="string" value="2" />
  <input name="exterior_absorption" type="color3" value="0.1, 0.2, 0.3" />
</prism_layer_stack></materialx>"#;
    assert!(matches!(
        LayerStack::from_xml(missing_ior),
        Err(LayerStackError::MalformedDocument { .. })
    ));

    let zero_ior = r#"<materialx version="1.39"><prism_layer_stack name="stack" version="1" graph="material">
  <input name="substrate_schema" type="string" value="4" />
  <input name="substrate_content_hash" type="string" value="2" />
  <input name="exterior_ior" type="float" value="0" />
</prism_layer_stack></materialx>"#;
    assert!(matches!(
        LayerStack::from_xml(zero_ior),
        Err(LayerStackError::InvalidExteriorMedium { .. })
    ));
}

#[test]
fn validation_reads_the_authored_exterior_ior() {
    let stack = stacked(Some(ExteriorMedium::new(1.33, [0.0; 3], 0.0).unwrap()));
    let provider = provider();
    let mut options = LayerStackValidationOptions::default();
    options.exterior_ior = 1.0;
    let report = validate_layer_stack(&stack, &profile(), Some(&provider), &options)
        .expect("validation succeeds");
    assert_eq!(
        report.exterior_ior, 1.33,
        "the authored exterior replaces the option fallback"
    );
    assert_eq!(
        report.check("ior_chain").expect("ior check").status,
        LayerStackCheckStatus::Pass
    );
    let exterior_check = report.check("exterior_medium").expect("exterior check");
    assert_eq!(exterior_check.status, LayerStackCheckStatus::Pass);
    assert!(!exterior_check.required);
    let measured_ior = exterior_check
        .measurements
        .iter()
        .find(|measurement| measurement.name == "exterior_ior")
        .expect("exterior ior measurement");
    assert!((measured_ior.value - 1.33).abs() < 1.0e-6);

    // The same stack with a first layer that still assumes vacuum is a
    // diagnosed inconsistency, not a silently different ratio.
    let mut inconsistent = stacked(None);
    inconsistent
        .set_exterior_medium(ExteriorMedium::new(1.33, [0.0; 3], 0.0).unwrap())
        .unwrap();
    inconsistent
        .set_parameter(
            "coat",
            LayerParameter::InterfaceEtaA,
            LayerParameterValue::Scalar(1.0),
        )
        .expect("eta_a edit");
    let report = validate_layer_stack(&inconsistent, &profile(), Some(&provider), &options)
        .expect("validation succeeds");
    assert_eq!(report.exterior_ior, 1.33);
    assert_ne!(
        report.check("ior_chain").expect("ior check").status,
        LayerStackCheckStatus::Pass
    );
}

#[test]
fn absorbing_exterior_skips_the_white_furnace_and_reports_its_beam() {
    let stack = stacked(Some(
        ExteriorMedium::new(1.33, [0.2, 0.2, 0.2], 0.5).unwrap(),
    ));
    let provider = provider();
    let options = LayerStackValidationOptions::default();
    let report = validate_layer_stack(&stack, &profile(), Some(&provider), &options)
        .expect("validation succeeds");
    let exterior_check = report.check("exterior_medium").expect("exterior check");
    assert_eq!(exterior_check.status, LayerStackCheckStatus::Pass);
    let beam = exterior_check
        .measurements
        .iter()
        .find(|measurement| measurement.name == "exterior_transmittance_min")
        .expect("beam measurement");
    assert!((beam.value - (-0.1f64).exp()).abs() < 1.0e-6);
    assert!(
        exterior_check
            .details
            .iter()
            .any(|detail| detail.contains("cannot model exterior absorption")),
        "the report must state the reference-path limitation"
    );
    let white = report.check("white_furnace").expect("white furnace check");
    assert_eq!(
        white.status,
        LayerStackCheckStatus::Skipped,
        "an absorbing exterior is not a lossless white furnace"
    );
}

#[test]
fn workbench_exposes_and_edits_the_exterior_medium() {
    let mut workbench =
        LayerStackWorkbench::from_layer_stack(stacked(None)).expect("valid workbench");
    let view = workbench.view(&profile()).expect("view");
    assert_eq!(view.version, LAYER_STACK_WORKBENCH_VIEW_VERSION);
    assert_eq!(view.exterior, None);

    let exterior = absorbing_exterior();
    let revision = workbench
        .set_external_medium(Some(exterior))
        .expect("valid exterior edit");
    assert_eq!(workbench.revision(), revision);
    assert!(workbench.is_dirty());
    let view = workbench.view(&profile()).expect("view");
    assert_eq!(view.exterior, Some(exterior));
    assert!(workbench.xml().expect("xml").contains("exterior_ior"));

    assert!(workbench.undo().expect("undo"));
    assert_eq!(workbench.view(&profile()).expect("view").exterior, None);
    assert!(workbench.redo().expect("redo"));
    assert_eq!(
        workbench.view(&profile()).expect("view").exterior,
        Some(exterior)
    );

    workbench
        .set_external_medium(None)
        .expect("clearing the exterior");
    let view = workbench.view(&profile()).expect("view");
    assert_eq!(view.exterior, None);
    assert!(!workbench.xml().expect("xml").contains("exterior_"));
}

#[test]
fn inconsistent_layer_eta_a_fails_the_source_stage() {
    let mut stack = stacked(None);
    stack
        .set_exterior_medium(ExteriorMedium::new(1.33, [0.0; 3], 0.0).unwrap())
        .unwrap();
    // Author `coat.eta_a` back to the vacuum value: lowering itself still
    // succeeds (the authored numbers are individually valid), but the bound
    // source cannot derive a consistent exterior ratio.
    stack
        .set_parameter(
            "coat",
            LayerParameter::InterfaceEtaA,
            LayerParameterValue::Scalar(1.0),
        )
        .expect("eta_a edit");
    assert_eq!(stack.layer("coat").expect("coat").interface().0, 1.0);
    let preview = stack.preview(&profile());
    eprintln!("DEBUG coat={:?}", stack.layer("coat").map(|l| (l.interface(), l.interface_roughness())));
    let diagnostic = preview
        .source_diagnostic
        .clone()
        .expect("the exterior mismatch blocks source generation");
    assert_eq!(
        diagnostic.code,
        LayerStackSourceDiagnosticCode::ExteriorMediumMismatch
    );
    assert!(diagnostic.reason.contains("exterior"));
    assert!(!preview.target_admitted());
}

#[test]
fn exterior_participates_in_the_program_hash() {
    let undeclared = stacked(None).preview(&profile()).program.unwrap();
    let vacuum = stacked(Some(ExteriorMedium::VACUUM))
        .preview(&profile())
        .program
        .unwrap();
    let glass = ExteriorMedium::new(1.33, [0.1, 0.2, 0.3], 0.5).unwrap();
    let absorbing = stacked(Some(glass)).preview(&profile()).program.unwrap();
    let repeat = stacked(Some(glass)).preview(&profile()).program.unwrap();
    let other_ior = ExteriorMedium::new(1.5, [0.1, 0.2, 0.3], 0.5).unwrap();
    let denser = stacked(Some(other_ior)).preview(&profile()).program.unwrap();
    assert_eq!(
        absorbing.hash(),
        repeat.hash(),
        "identical exteriors select the same pipeline"
    );
    assert_ne!(
        undeclared.hash(),
        absorbing.hash(),
        "the authored exterior must select a distinct pipeline"
    );
    assert_ne!(
        undeclared.hash(),
        vacuum.hash(),
        "an explicit vacuum declares a different program than the legacy implicit one"
    );
    assert_ne!(
        absorbing.hash(),
        denser.hash(),
        "the exterior IOR is part of the program identity"
    );
}

#[test]
fn exterior_medium_changes_the_bound_response_source_only_through_the_exterior() {
    let undeclared = stacked(None).preview(&profile());
    let glass = stacked(Some(ExteriorMedium::new(1.33, [0.1, 0.2, 0.3], 0.5).unwrap()))
        .preview(&profile());
    let source = glass.response_source.as_deref().expect("bound source");
    let plain = undeclared.response_source.as_deref().expect("bound source");
    assert!(source.contains("layer_ext_ior"));
    assert!(source.contains("prism_layer_exterior_beam"));
    assert!(!plain.contains("layer_ext_ior"));
    let flat = |text: &str| text.replace([' ', '\n'], "");
    let flat_source = flat(source);
    assert_eq!(
        flat_source.matches("*layer_ext_beam").count(),
        3,
        "every exiting channel is attenuated once"
    );
    assert!(
        flat_source.len() <= prism_render_material::response_source::MAX_RESPONSE_BODY_BYTES,
        "the exterior must not push the body past the fixed budget"
    );
}
