//! Headless behavior of the native material layer-stack panel.
use super::*;
use crate::desktop_ui::material_panel::{
    MaterialPanelView, MEDIUM_ABSORPTION_MAX, MEDIUM_EDIT_HINT, MEDIUM_SCATTERING_MAX, MEDIUM_STEP,
    MEDIUM_THICKNESS_MAX, PUBLISH_MANIFEST_FILE, PUBLISH_XML_FILE, STATE_BINDING_ROUGHNESS_RANGE,
    STATE_TIME_MAX_MS,
};
use prism_render_material::state_graph::MaterialStateKind;
use prism_render_material::{ClosureSchemaId, OpticalBudget, OpticalOp};
use prism_render_material_authoring::compile_report::{CompileCapability, CompileReportProfile};
use prism_render_material_authoring::{
    sample_and_apply, LayerParameter, LayerParameterValue, LayerSpec, LayerStack,
    LayerStackWorkbench, StateBindingPrecedence, SurfaceIdentity, PRESET_MANIFEST_VERSION,
};
use prism_ui::{Element, Key};
use std::collections::BTreeSet;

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

fn one_layer_stack() -> LayerStack {
    let mut stack = two_layer_stack();
    stack.remove_layer("base").unwrap();
    stack
}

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

fn template() -> LayerSpec {
    layer("template", 4, 20, 1.5, 1.0, [0.0; 3], 0.0)
}

fn rough_template() -> LayerSpec {
    let mut stack =
        LayerStack::new("template", "material", surface(4, 10)).expect("valid template stack");
    stack
        .add_top_layer(layer("template", 4, 20, 1.5, 1.0, [0.0; 3], 0.0))
        .expect("add template layer");
    stack
        .set_parameter(
            "template",
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(0.25),
        )
        .expect("set template roughness");
    stack.layer("template").expect("template layer").clone()
}

fn profile(capabilities: &[CompileCapability]) -> CompileReportProfile {
    let mut profile = CompileReportProfile::new("target/test", OpticalBudget::default());
    profile.capabilities = capabilities.iter().copied().collect();
    profile.schemas = [ClosureSchemaId::new(4)].into_iter().collect();
    profile
}

fn capable_profile() -> CompileReportProfile {
    profile(&[
        CompileCapability::StaticOpticalProgram,
        CompileCapability::OrderedLayer,
        CompileCapability::RuntimeOpticalParameters,
    ])
}

fn panel() -> MaterialLayerStackPanel {
    MaterialLayerStackPanel::new(
        LayerStackWorkbench::from_layer_stack(two_layer_stack()).expect("workbench"),
        capable_profile(),
        template(),
    )
}

fn ui() -> EditorDesktopUi {
    let mut ui = EditorDesktopUi::new(EditorController::new()).unwrap();
    ui.resize(1400., 900.).unwrap();
    ui
}

fn click(ui: &mut EditorDesktopUi, key: &str) {
    let rect = ui
        .hits
        .iter()
        .find(|hit| hit.target == key && hit.rect.size.width > 0. && hit.rect.size.height > 0.)
        .unwrap_or_else(|| panic!("not visible: {key}"))
        .rect;
    ui.click(
        rect.left() + rect.size.width / 2.,
        rect.top() + rect.size.height / 2.,
        SelectionMode::Replace,
    )
    .unwrap();
}

fn collect_text(element: &Element, output: &mut String) {
    if let Some(text) = element.text_content() {
        output.push_str(text);
        output.push('\n');
    }
    for child in element.child_elements() {
        collect_text(child, output);
    }
}

fn view_text(view: &DesktopPanelView) -> String {
    let mut output = String::new();
    collect_text(&view.element, &mut output);
    output
}

fn collect_keys(element: &Element, keys: &mut BTreeSet<String>) {
    if let Some(Key::Str(key)) = element.explicit_key() {
        keys.insert(key.clone());
    }
    for child in element.child_elements() {
        collect_keys(child, keys);
    }
}

#[test]
fn material_panel_view_shows_order_parameters_overrides_and_preview() {
    let mut ui = ui();
    ui.mount_native_panel("material", "Material", Box::new(panel()))
        .unwrap();
    let panel = ui
        .native_panel_mut::<MaterialLayerStackPanel>("material")
        .unwrap();
    let view = panel.build().unwrap();
    let text = view_text(&view);

    assert!(
        text.contains("stack: stack graph=material layers=2 revision=0 dirty=false selected=none")
    );
    assert!(text.contains("substrate: schema=4 hash=10"));
    assert!(text.contains(
        "layer 0: id=coat surface schema=4 hash=11 interface eta_a=1.000 eta_b=1.500 roughness=0.000 medium absorption=[0.100,0.200,0.300] thickness=0.250"
    ));
    assert!(text.contains(
        "layer 1: id=base surface schema=4 hash=12 interface eta_a=1.500 eta_b=1.000 roughness=0.000 medium absorption=[0.000,0.000,0.000] thickness=0.000"
    ));
    assert!(text.find("id=coat").unwrap() < text.find("id=base").unwrap());
    assert!(text.contains("overrides: eta_a=optical:"));
    assert!(text.contains("roughness=optical:"));
    assert!(text.contains(
        "parameter interface_eta_a: scalar=1.000 type=float [dynamic] override=optical:"
    ));
    assert!(text.contains("parameter surface_schema: schema=4 type="));
    assert!(text.contains("[static] override=none"));
    // The preview quotes the workbench view contract version; assert against
    // the authoring crate constant so a version bump does not silently rot.
    assert!(text.contains(&format!(
        "preview: version={} decision=Admitted strategy=KeepAuthored admitted=true blocked=false",
        prism_render_material_authoring::LAYER_STACK_WORKBENCH_VIEW_VERSION
    )));
    assert!(text.contains("blocking: none"));
    assert!(text.contains("incomplete: none"));
    assert!(text.contains("source blocker: none"));
}

#[test]
fn material_panel_passes_through_blocking_and_source_blocker_diagnostics() {
    let mut ui = ui();
    let blocked = MaterialLayerStackPanel::new(
        LayerStackWorkbench::from_layer_stack(two_layer_stack()).expect("workbench"),
        profile(&[]),
        template(),
    );
    ui.mount_native_panel("blocked", "Blocked", Box::new(blocked))
        .unwrap();
    let view = ui
        .native_panel_mut::<MaterialLayerStackPanel>("blocked")
        .unwrap()
        .build()
        .unwrap();
    let text = view_text(&view);
    assert!(text.contains("admitted=false"));
    assert!(text.contains("decision=Rejected"));
    assert!(text.contains("blocking: MissingCapability"));
    assert!(text.contains("blocking reason:"));

    let mut wide = LayerStack::new("wide", "material", surface(4, 99)).expect("valid stack");
    for index in 0..16 {
        wide.add_bottom_layer(layer(
            &format!("layer{index}"),
            4,
            100 + index as u64,
            1.5,
            1.0,
            [0.0; 3],
            0.0,
        ))
        .expect("add wide layer");
    }
    let source_blocked = MaterialLayerStackPanel::new(
        LayerStackWorkbench::from_layer_stack(wide).expect("workbench"),
        capable_profile(),
        template(),
    );
    ui.mount_native_panel("source", "Source", Box::new(source_blocked))
        .unwrap();
    let view = ui
        .native_panel_mut::<MaterialLayerStackPanel>("source")
        .unwrap()
        .build()
        .unwrap();
    let text = view_text(&view);
    assert!(text.contains("source blocker: version=1 stage=ResponseBody code=SourceTooLarge"));
    assert!(text.contains("blocking: CodegenRejected"));
    assert!(text.contains("admitted=false"));
}

#[test]
fn material_panel_selects_moves_removes_inserts_and_undoes() {
    let mut ui = ui();
    ui.mount_native_panel("material", "Material", Box::new(panel()))
        .unwrap();

    click(&mut ui, "material:layer:coat");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert_eq!(panel.workbench().selected_layer(), Some("coat"));
        assert_eq!(panel.workbench().revision(), 0);
    }

    click(&mut ui, "material:layer:coat:down");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["base", "coat"]);
        assert_eq!(panel.workbench().revision(), 1);
    }

    click(&mut ui, "material:layer:coat:up");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["coat", "base"]);
        assert_eq!(panel.workbench().revision(), 2);
    }

    click(&mut ui, "material:layer:base:remove");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["coat"]);
        assert_eq!(panel.workbench().revision(), 3);
    }

    click(&mut ui, "material:undo");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["coat", "base"]);
        assert_eq!(panel.workbench().revision(), 4);
    }

    click(&mut ui, "material:redo");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["coat"]);
        assert_eq!(panel.workbench().revision(), 5);
    }

    click(&mut ui, "material:insert-top");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["template", "coat"]);
        assert_eq!(panel.workbench().selected_layer(), Some("template"));
        assert_eq!(panel.workbench().revision(), 6);
    }

    click(&mut ui, "material:insert-bottom");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["template", "coat", "template-2"]);
        assert_eq!(panel.workbench().selected_layer(), Some("template-2"));
        assert_eq!(panel.workbench().revision(), 7);
    }

    ui.key(DesktopKey::Undo).unwrap();
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["template", "coat"]);
        assert_eq!(panel.workbench().revision(), 8);
    }
    ui.key(DesktopKey::Redo).unwrap();
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["template", "coat", "template-2"]);
        assert_eq!(panel.workbench().revision(), 9);
    }
}

#[test]
fn material_panel_roughness_template_and_failed_edits_preserve_state() {
    let mut ui = ui();
    let panel = MaterialLayerStackPanel::new(
        LayerStackWorkbench::from_layer_stack(two_layer_stack()).expect("workbench"),
        capable_profile(),
        rough_template(),
    );
    ui.mount_native_panel("material", "Material", Box::new(panel))
        .unwrap();

    click(&mut ui, "material:layer:coat");
    let before_revision = ui
        .native_panel::<MaterialLayerStackPanel>("material")
        .unwrap()
        .workbench()
        .revision();
    click(&mut ui, "material:layer:coat:roughness-down");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert_eq!(panel.workbench().revision(), before_revision);
        assert_eq!(
            panel
                .layer_stack()
                .unwrap()
                .layer("coat")
                .unwrap()
                .interface_roughness(),
            0.0
        );
        assert!(panel.status().contains("error:"));
    }

    click(&mut ui, "material:layer:coat:roughness-up");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert_eq!(panel.workbench().revision(), before_revision + 1);
        assert_eq!(
            panel
                .layer_stack()
                .unwrap()
                .layer("coat")
                .unwrap()
                .interface_roughness(),
            0.1
        );
    }

    click(&mut ui, "material:layer:coat:roughness-down");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert_eq!(panel.workbench().revision(), before_revision + 2);
        assert_eq!(
            panel
                .layer_stack()
                .unwrap()
                .layer("coat")
                .unwrap()
                .interface_roughness(),
            0.0
        );
    }

    let before_failure = ui
        .native_panel::<MaterialLayerStackPanel>("material")
        .unwrap()
        .workbench()
        .revision();
    let result = ui
        .native_panel_mut::<MaterialLayerStackPanel>("material")
        .unwrap()
        .event("material:layer:missing:remove", &UiEvent::Activate);
    assert!(result.is_ok());
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert_eq!(panel.workbench().revision(), before_failure);
        assert!(panel.status().contains("error:"));
        assert_eq!(panel.layer_stack().unwrap().layer_count(), 2);
    }
    assert!(ui
        .native_panel_mut::<MaterialLayerStackPanel>("material")
        .unwrap()
        .event("material:unknown-target", &UiEvent::Activate)
        .is_err());
    ui.refresh().unwrap();

    click(&mut ui, "material:insert-top");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let inserted = stack.layer("template").unwrap();
        assert_eq!(inserted.interface_roughness(), 0.25);
        assert_eq!(inserted.interface(), (1.5, 1.0));
    }
}

#[test]
fn material_panel_is_deterministic_binding_safe_and_fenced() {
    let mut panel = panel();
    let first = panel.build().unwrap();
    let second = panel.build().unwrap();
    assert_eq!(first.element, second.element);
    assert_eq!(first.bindings, second.bindings);

    let mut keys = BTreeSet::new();
    collect_keys(&first.element, &mut keys);
    assert!(first.bindings.len() <= 4096);
    let mut binding_keys = BTreeSet::new();
    for (key, _) in &first.bindings {
        assert!(binding_keys.insert(key.clone()), "duplicate binding {key}");
        assert!(keys.contains(key), "binding key absent from tree: {key}");
        assert!(!key.starts_with("editor."));
        assert!(!key.starts_with("content:"));
        assert!(!key.starts_with("native:"));
        assert!(key.len() <= MAX_ACTION_TEXT_BYTES);
    }
    assert!(first.bindings.iter().any(|(key, _)| key == "material:undo"));
    assert!(first
        .bindings
        .iter()
        .any(|(key, _)| key == "material:layer:coat:remove"));

    assert!(!panel.fenced());
    assert_eq!(panel.draft_revision(), 0);
    panel.mark_clean();
    assert!(!panel.fenced());

    let mut ui = ui();
    ui.mount_native_panel("material", "Material", Box::new(panel))
        .unwrap();
    click(&mut ui, "material:layer:coat:roughness-up");
    assert!(ui
        .native_panel::<MaterialLayerStackPanel>("material")
        .unwrap()
        .fenced());
    assert_eq!(
        ui.native_panel::<MaterialLayerStackPanel>("material")
            .unwrap()
            .draft_revision(),
        1
    );
    assert!(ui.has_uncommitted_edit());
    assert!(ui.unmount_native_panel("material").is_err());
    ui.native_panel_mut::<MaterialLayerStackPanel>("material")
        .unwrap()
        .mark_clean();
    assert!(ui.unmount_native_panel("material").is_ok());
}

// ---------------------------------------------------------------------------
// Full authoring closure: parameter/substrate commits, save/export and
// explicit validation integration.
// ---------------------------------------------------------------------------

use prism_render_architecture::reference_pt::{bsdf::Bsdf, Vec3};
use prism_render_material::{
    directional_parameters::DirectionalParameterBlock, OpticalNodeId, OpticalProgram,
};
use prism_render_material_authoring::{
    LayerStackCheckStatus, LayerStackValidationOptions, LayerStackValidationStatus,
};
use prism_render_shading::{
    layered::{LayeredShadingContext, LayeredSurfaceProvider, LayeredTerminal},
    SurfaceSample,
};

fn smooth_stack() -> LayerStack {
    let mut stack = LayerStack::new("smooth", "material", surface(4, 2)).expect("valid stack");
    stack
        .add_bottom_layer(layer("coat", 4, 1, 1.0, 1.5, [0.0; 3], 0.05))
        .expect("add coat");
    stack
}

fn transparent_terminal() -> LayeredTerminal {
    LayeredTerminal {
        surface: SurfaceSample {
            base_weight: 0.0,
            specular_weight: 0.0,
            metallic: 0.0,
            ..SurfaceSample::default()
        },
        normal: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0],
        beam_transmittance: [1.0; 3],
    }
}

fn lambert_terminal(albedo: [f32; 3]) -> LayeredTerminal {
    LayeredTerminal {
        surface: SurfaceSample {
            base_color: albedo,
            base_weight: 1.0,
            metallic: 0.0,
            specular_weight: 0.0,
            diffuse_roughness: 0.0,
            ..SurfaceSample::default()
        },
        normal: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0],
        beam_transmittance: [1.0; 3],
    }
}

struct WhiteProvider {
    top: LayeredTerminal,
    bottom: LayeredTerminal,
}

impl WhiteProvider {
    fn white() -> Self {
        Self {
            top: transparent_terminal(),
            bottom: lambert_terminal([1.0; 3]),
        }
    }
}

impl LayeredSurfaceProvider for WhiteProvider {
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

fn white_bounded_options() -> LayerStackValidationOptions {
    let mut options = LayerStackValidationOptions::bounded();
    options.reference_substrate = Bsdf::Lambert { albedo: Vec3::ONE };
    options
}

fn smooth_panel_with_white_provider() -> MaterialLayerStackPanel {
    let mut panel = MaterialLayerStackPanel::new(
        LayerStackWorkbench::from_layer_stack(smooth_stack()).expect("workbench"),
        capable_profile(),
        template(),
    );
    panel.set_provider(Some(Box::new(WhiteProvider::white())));
    panel.set_validation_options(white_bounded_options());
    panel
}

fn commit(panel: &mut MaterialLayerStackPanel, target: &str, value: ActionValue) {
    panel
        .event(target, &UiEvent::Commit { value })
        .unwrap_or_else(|error| panic!("commit {target}: {error}"));
}

#[test]
fn material_panel_commits_every_layer_parameter_and_substrate() {
    let mut panel = panel();
    assert_eq!(panel.workbench().revision(), 0);
    assert!(!panel.fenced());
    let initial_export = panel.export_document();

    commit(
        &mut panel,
        "material:layer:coat:param:surface_schema",
        ActionValue::unsigned(5),
    );
    commit(
        &mut panel,
        "material:layer:coat:param:surface_content_hash",
        ActionValue::unsigned(21),
    );
    commit(
        &mut panel,
        "material:layer:coat:param:interface_eta_a",
        ActionValue::float(1.08),
    );
    commit(
        &mut panel,
        "material:layer:coat:param:interface_eta_b",
        ActionValue::text("1.6").unwrap(),
    );
    commit(
        &mut panel,
        "material:layer:coat:param:interface_roughness",
        ActionValue::text("0.35").unwrap(),
    );
    commit(
        &mut panel,
        "material:layer:coat:param:medium_absorption",
        ActionValue::text("0.01, 0.02, 0.03").unwrap(),
    );
    commit(
        &mut panel,
        "material:layer:coat:param:medium_thickness",
        ActionValue::integer(3),
    );
    commit(
        &mut panel,
        "material:substrate:schema",
        ActionValue::text("5").unwrap(),
    );
    commit(
        &mut panel,
        "material:substrate:hash",
        ActionValue::unsigned(42),
    );

    let stack = panel.layer_stack().unwrap();
    let coat = stack.layer("coat").unwrap();
    assert_eq!(coat.surface().schema().get(), 5);
    assert_eq!(coat.surface().content_hash(), 21);
    assert_eq!(coat.interface(), (1.08, 1.6));
    assert_eq!(coat.interface_roughness(), 0.35);
    assert_eq!(coat.medium(), ([0.01, 0.02, 0.03], 3.0));
    assert_eq!(stack.substrate().schema().get(), 5);
    assert_eq!(stack.substrate().content_hash(), 42);
    assert_eq!(panel.workbench().revision(), 9);
    assert!(panel.fenced());
    assert_eq!(panel.draft_revision(), 9);
    assert_ne!(panel.export_document(), initial_export);
    assert!(panel.status().contains("updated substrate schema=5 hash=42"));

    // Every edit goes through the workbench history.
    panel.event("material:undo", &UiEvent::Activate).unwrap();
    assert_eq!(panel.layer_stack().unwrap().substrate().content_hash(), 10);
    panel.event("material:redo", &UiEvent::Activate).unwrap();
    assert_eq!(panel.layer_stack().unwrap().substrate().content_hash(), 42);

    // The authored stack is persisted through the exported document.
    let reopened =
        LayerStackWorkbench::open_materialx(&panel.export_document()).expect("reopen export");
    assert_eq!(reopened.layer_stack().unwrap(), panel.layer_stack().unwrap());
}

#[test]
fn material_panel_rejects_invalid_commits_without_mutating_document_or_history() {
    let mut panel = panel();
    commit(
        &mut panel,
        "material:layer:coat:param:interface_roughness",
        ActionValue::float(0.2),
    );
    let revision = panel.workbench().revision();
    let snapshot = panel.export_document();
    let stack_snapshot = panel.layer_stack().unwrap();

    let invalid: [(&str, ActionValue); 12] = [
        (
            "material:layer:coat:param:interface_roughness",
            ActionValue::text("1.5").unwrap(),
        ),
        (
            "material:layer:coat:param:interface_roughness",
            ActionValue::text("-0.1").unwrap(),
        ),
        (
            "material:layer:coat:param:interface_eta_a",
            ActionValue::text("not-a-number").unwrap(),
        ),
        (
            "material:layer:coat:param:interface_eta_b",
            ActionValue::text("inf").unwrap(),
        ),
        (
            "material:layer:coat:param:interface_eta_b",
            ActionValue::text("nan").unwrap(),
        ),
        (
            "material:layer:coat:param:medium_absorption",
            ActionValue::text("0.1,0.2").unwrap(),
        ),
        (
            "material:layer:coat:param:medium_absorption",
            ActionValue::text("0.1,0.2,not").unwrap(),
        ),
        (
            "material:layer:coat:param:medium_absorption",
            ActionValue::text("-0.1,0.2,0.3").unwrap(),
        ),
        (
            "material:layer:coat:param:surface_schema",
            ActionValue::unsigned(0),
        ),
        (
            "material:layer:coat:param:surface_content_hash",
            ActionValue::integer(-1),
        ),
        (
            "material:layer:coat:param:medium_thickness",
            ActionValue::float(-1.0),
        ),
        ("material:substrate:schema", ActionValue::unsigned(0)),
    ];
    for (target, value) in invalid {
        panel
            .event(target, &UiEvent::Commit { value })
            .unwrap_or_else(|error| panic!("{target} should be a state error, got {error}"));
        assert!(panel.status().contains("error:"), "{target}: {}", panel.status());
        assert_eq!(panel.workbench().revision(), revision, "{target}");
        assert_eq!(panel.export_document(), snapshot, "{target}");
        assert_eq!(panel.layer_stack().unwrap(), stack_snapshot, "{target}");
    }

    // Unknown parameter names are rejected as unknown targets.
    assert!(panel
        .event(
            "material:layer:coat:param:no_such_parameter",
            &UiEvent::Commit {
                value: ActionValue::text("1").unwrap()
            }
        )
        .is_err());
    // Non-commit events on commit targets are ignored with status unchanged
    // document/history.
    panel
        .event(
            "material:layer:coat:param:interface_eta_a",
            &UiEvent::Activate,
        )
        .unwrap();
    assert!(panel.status().contains("ignored event"));
    assert_eq!(panel.workbench().revision(), revision);
    assert_eq!(panel.export_document(), snapshot);

    // Failed commits never enter history: undo reverts the only real edit.
    panel.event("material:undo", &UiEvent::Activate).unwrap();
    assert_eq!(panel.workbench().revision(), revision + 1);
    assert_eq!(panel.layer_stack().unwrap(), two_layer_stack());
}

#[test]
fn material_panel_save_and_save_xml_export_and_clear_the_dirty_fence() {
    let mut panel = panel();
    assert!(!panel.fenced());
    commit(
        &mut panel,
        "material:layer:coat:param:interface_roughness",
        ActionValue::float(0.2),
    );
    assert!(panel.fenced());
    let expected_document = panel.export_document();
    let revision = panel.workbench().revision();
    let saved = panel.save();
    assert_eq!(saved, expected_document);
    assert!(!panel.fenced());
    assert_eq!(panel.workbench().revision(), revision);
    assert!(panel.status().contains("saved revision"));
    assert_eq!(panel.export_document(), expected_document);

    // Save action through the panel event path.
    commit(
        &mut panel,
        "material:layer:coat:param:interface_eta_b",
        ActionValue::text("1.7").unwrap(),
    );
    assert!(panel.fenced());
    let expected_xml = panel.export_xml().unwrap();
    let xml_revision = panel.workbench().revision();
    panel
        .event("material:save-xml", &UiEvent::Activate)
        .unwrap();
    assert!(!panel.fenced());
    assert_eq!(panel.workbench().revision(), xml_revision);
    assert!(panel.status().contains("saved XML revision"));
    assert_eq!(panel.export_xml().unwrap(), expected_xml);
    assert_eq!(
        LayerStack::from_xml(&expected_xml).unwrap(),
        panel.layer_stack().unwrap()
    );

    // A rejected edit after save keeps the panel clean and revision stable.
    panel
        .event(
            "material:layer:coat:param:interface_roughness",
            &UiEvent::Commit {
                value: ActionValue::text("3").unwrap(),
            },
        )
        .unwrap();
    assert!(!panel.fenced());
    assert_eq!(panel.workbench().revision(), xml_revision);
    assert!(panel.status().contains("error:"));
}

#[test]
fn material_panel_validation_is_explicit_cached_and_stale_after_edits() {
    let mut panel = smooth_panel_with_white_provider();

    // Build never runs validation and reports its absence as state.
    let initial_view = panel.build().unwrap();
    let initial_text = view_text(&initial_view);
    assert!(initial_text.contains("validation: none"));
    assert!(!initial_text.contains("validation check "));
    assert!(panel.validation().is_none());
    assert!(!panel.validation_is_stale());
    assert_eq!(panel.workbench().revision(), 0);

    // Explicit action runs validation once and stores the report.
    panel
        .event("material:validate", &UiEvent::Activate)
        .unwrap();
    let report = panel.validation().expect("stored report").clone();
    assert_eq!(report.status, LayerStackValidationStatus::Passed);
    assert_eq!(panel.validation_error(), None);
    assert!(!panel.validation_is_stale());
    assert_eq!(panel.status(), "validated revision 0: passed");
    assert_eq!(panel.workbench().revision(), 0);
    assert!(!panel.fenced());
    assert_eq!(panel.export_document(), panel.workbench().export());

    let view = panel.build().unwrap();
    let text = view_text(&view);
    assert!(text.contains("validation: status=passed revision=0 stale=false"));
    assert!(text.contains("validation check compile_preview: status=pass required=true"));
    assert!(text.contains("validation check compile_source_budget: status="));
    assert!(text.contains("validation check ior_chain: status=pass required=true"));
    assert!(text.contains("validation check white_furnace: status=pass required=true"));
    assert!(text.contains("validation check reciprocity: status=pass required=true"));
    assert!(text.contains("validation check pt_comparison: status=pass required=true"));
    assert_eq!(
        report.check("white_furnace").unwrap().status,
        LayerStackCheckStatus::Pass
    );
    assert_eq!(
        report.check("pt_comparison").unwrap().status,
        LayerStackCheckStatus::Pass
    );
    assert!(report.issues.is_empty());
    assert!(text.contains("validation issues: none"));

    // Building again is deterministic and never validates again (the cached
    // report survives a provider change without a new run).
    let again = panel.build().unwrap();
    assert_eq!(view.element, again.element);
    assert_eq!(view.bindings, again.bindings);
    panel.set_provider(None);
    let cached = panel.build().unwrap();
    assert!(view_text(&cached).contains("validation: status=passed revision=0 stale=false"));
    assert!(panel.validation().is_some());

    // An edit keeps the old report but marks it stale; it does not re-run
    // validation on build or on the edit itself.
    panel.set_provider(Some(Box::new(WhiteProvider::white())));
    commit(
        &mut panel,
        "material:layer:coat:param:interface_roughness",
        ActionValue::float(0.25),
    );
    assert_eq!(panel.workbench().revision(), 1);
    assert!(panel.validation_is_stale());
    assert_eq!(panel.validation(), Some(&report));
    let stale_text = view_text(&panel.build().unwrap());
    assert!(stale_text.contains("validation: status=passed revision=0 stale=true"));
    assert!(stale_text.contains("validation check white_furnace: status=pass"));

    // Explicit re-validation refreshes the validated revision.
    panel
        .event("material:validate", &UiEvent::Activate)
        .unwrap();
    assert!(!panel.validation_is_stale());
    assert!(panel.status().starts_with("validated revision 1:"));
    let fresh_text = view_text(&panel.build().unwrap());
    assert!(fresh_text.contains("validation: status="));
    assert!(fresh_text.contains("revision=1 stale=false"));

    // Undo changes the revision again, so the stored report is stale until
    // the next explicit run.
    panel.event("material:undo", &UiEvent::Activate).unwrap();
    assert_eq!(panel.workbench().revision(), 2);
    assert!(panel.validation_is_stale());
}

#[test]
fn material_panel_validation_reports_errors_and_incomplete_state() {
    // Missing provider: the report itself is incomplete and stored as state.
    let mut panel = MaterialLayerStackPanel::new(
        LayerStackWorkbench::from_layer_stack(smooth_stack()).expect("workbench"),
        capable_profile(),
        template(),
    );
    panel.set_validation_options(white_bounded_options());
    panel
        .event("material:validate", &UiEvent::Activate)
        .unwrap();
    let report = panel.validation().expect("stored incomplete report").clone();
    assert_eq!(report.status, LayerStackValidationStatus::Incomplete);
    assert!(report
        .issues
        .iter()
        .any(|issue| issue.code == "missing_provider"));
    assert_eq!(panel.validation_error(), None);
    assert!(panel.status().contains("incomplete"));
    let text = view_text(&panel.build().unwrap());
    assert!(text.contains("validation: status=incomplete revision=0 stale=false"));
    assert!(text.contains("validation issue missing_provider:"));
    assert!(text.contains("validation check white_furnace: status=skipped required=true"));
    assert_eq!(panel.workbench().revision(), 0);
    assert!(!panel.fenced());

    // Invalid options: returned as a state error, the old report is cleared
    // and the document/revision remain untouched.
    let mut invalid = white_bounded_options();
    invalid.reference_batches = 0;
    panel.set_validation_options(invalid);
    let result = panel.event("material:validate", &UiEvent::Activate);
    assert!(result.is_ok());
    assert!(panel.validation().is_none());
    let message = panel.validation_error().expect("stored error").to_owned();
    assert!(panel.status().starts_with("error: validation failed:"));
    assert_eq!(panel.workbench().revision(), 0);
    let text = view_text(&panel.build().unwrap());
    assert!(text.contains("validation: none"));
    assert!(text.contains("validation error: "));
    assert!(!text.contains("validation check "));

    // Direct validate() returns the same error and stores it identically.
    let direct = panel.validate().unwrap_err();
    assert_eq!(direct, message);
    assert_eq!(panel.validation_error(), Some(message.as_str()));
    assert_eq!(panel.workbench().revision(), 0);
    assert!(!panel.fenced());
}

#[test]
fn material_panel_edit_fields_commit_through_focus_and_enter() {
    let mut ui = ui();
    ui.mount_native_panel("material", "Material", Box::new(panel()))
        .unwrap();
    click(&mut ui, "material:layer:coat:param:interface_roughness");
    assert!(ui.text_input_rect().is_some());
    ui.text("0.3").unwrap();
    ui.key(DesktopKey::Enter).unwrap();
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert_eq!(
            panel
                .layer_stack()
                .unwrap()
                .layer("coat")
                .unwrap()
                .interface_roughness(),
            0.3
        );
        assert_eq!(panel.workbench().revision(), 1);
        assert!(panel.fenced());
        assert_eq!(panel.draft_revision(), 1);
    }

    // Substrate editing through the same focus/enter path.
    click(&mut ui, "material:substrate:hash");
    assert!(ui.text_input_rect().is_some());
    ui.text("77").unwrap();
    ui.key(DesktopKey::Enter).unwrap();
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert_eq!(panel.layer_stack().unwrap().substrate().content_hash(), 77);
        assert_eq!(panel.workbench().revision(), 2);
    }

    // Invalid text reports a state error through the panel and keeps the
    // authored document, revision and dirty fence unchanged.
    click(&mut ui, "material:layer:coat:param:medium_absorption");
    ui.text("0.1,0.2").unwrap();
    ui.key(DesktopKey::Enter).unwrap();
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert_eq!(
            panel.layer_stack().unwrap().layer("coat").unwrap().medium(),
            ([0.1, 0.2, 0.3], 0.25)
        );
        assert_eq!(panel.workbench().revision(), 2);
        assert!(panel.status().contains("error:"));
    }
}

// ---------------------------------------------------------------------------
// Publish action: gate refusals, both-file export and I/O failures.
//
// The crate has no JSON dependency, so the manifest is proven to parse by the
// minimal strict reader below; it rejects trailing content, duplicate keys and
// malformed escapes instead of matching substrings.
// ---------------------------------------------------------------------------

use super::material_panel::{
    read_published_package, MaterialPublishOutcome, OPEN_PACKAGE_KEY, PRESETS_KEY,
    PUBLISH_KEY, REPORT_KEY,
};
use prism_render_material_authoring::compile_report::{CompileObservation, CompileResource};
use prism_render_material_authoring::LayerStackPublishRejection;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Auto-removed unique temporary directory.
struct Directory(PathBuf);

impl Directory {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "prism-material-publish-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).expect("create publish directory");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn directory_entries(dir: &Path) -> Vec<String> {
    let mut entries = fs::read_dir(dir)
        .expect("read publish directory")
        .map(|entry| {
            entry
                .expect("directory entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect::<Vec<_>>();
    entries.sort();
    entries
}

fn read_file(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
}

/// Parsed JSON value of the minimal reader.
#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

impl Json {
    fn parse(text: &str) -> Self {
        let mut reader = JsonReader {
            bytes: text.as_bytes(),
            index: 0,
        };
        let value = reader.value();
        reader.whitespace();
        assert_eq!(
            reader.index,
            reader.bytes.len(),
            "trailing content after JSON value"
        );
        value
    }

    fn get(&self, key: &str) -> &Self {
        self.object()
            .get(key)
            .unwrap_or_else(|| panic!("missing JSON key {key}"))
    }

    fn has(&self, key: &str) -> bool {
        matches!(self, Json::Object(entries) if entries.contains_key(key))
    }

    fn object(&self) -> &BTreeMap<String, Json> {
        match self {
            Json::Object(entries) => entries,
            other => panic!("expected JSON object, found {other:?}"),
        }
    }

    fn text(&self) -> &str {
        match self {
            Json::Text(text) => text,
            other => panic!("expected JSON string, found {other:?}"),
        }
    }

    fn unsigned(&self) -> u64 {
        match self {
            Json::Number(number) => {
                assert!(number.is_finite() && *number >= 0.0);
                *number as u64
            }
            other => panic!("expected JSON number, found {other:?}"),
        }
    }
}

struct JsonReader<'a> {
    bytes: &'a [u8],
    index: usize,
}

impl JsonReader<'_> {
    fn whitespace(&mut self) {
        while matches!(
            self.bytes.get(self.index),
            Some(b' ' | b'\t' | b'\n' | b'\r')
        ) {
            self.index += 1;
        }
    }

    fn expect(&mut self, byte: u8) {
        assert_eq!(
            self.bytes.get(self.index),
            Some(&byte),
            "expected JSON byte {}",
            byte as char
        );
        self.index += 1;
    }

    fn literal(&mut self, word: &str) {
        assert!(
            self.bytes[self.index..].starts_with(word.as_bytes()),
            "expected JSON literal {word}"
        );
        self.index += word.len();
    }

    fn value(&mut self) -> Json {
        self.whitespace();
        match self.bytes.get(self.index) {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Json::Text(self.string()),
            Some(b't') => {
                self.literal("true");
                Json::Bool(true)
            }
            Some(b'f') => {
                self.literal("false");
                Json::Bool(false)
            }
            Some(b'n') => {
                self.literal("null");
                Json::Null
            }
            Some(_) => self.number(),
            None => panic!("unexpected end of JSON input"),
        }
    }

    fn object(&mut self) -> Json {
        self.expect(b'{');
        let mut entries = BTreeMap::new();
        self.whitespace();
        if self.bytes.get(self.index) == Some(&b'}') {
            self.index += 1;
            return Json::Object(entries);
        }
        loop {
            self.whitespace();
            let key = self.string();
            self.whitespace();
            self.expect(b':');
            let value = self.value();
            assert!(
                entries.insert(key.clone(), value).is_none(),
                "duplicate JSON key {key}"
            );
            self.whitespace();
            match self.bytes.get(self.index) {
                Some(b',') => self.index += 1,
                Some(b'}') => {
                    self.index += 1;
                    return Json::Object(entries);
                }
                other => panic!("expected , or }} in JSON object, found {other:?}"),
            }
        }
    }

    fn array(&mut self) -> Json {
        self.expect(b'[');
        let mut values = Vec::new();
        self.whitespace();
        if self.bytes.get(self.index) == Some(&b']') {
            self.index += 1;
            return Json::Array(values);
        }
        loop {
            values.push(self.value());
            self.whitespace();
            match self.bytes.get(self.index) {
                Some(b',') => self.index += 1,
                Some(b']') => {
                    self.index += 1;
                    return Json::Array(values);
                }
                other => panic!("expected , or ] in JSON array, found {other:?}"),
            }
        }
    }

    fn string(&mut self) -> String {
        self.expect(b'"');
        let mut value = String::new();
        loop {
            let Some(&byte) = self.bytes.get(self.index) else {
                panic!("unterminated JSON string");
            };
            self.index += 1;
            match byte {
                b'"' => return value,
                b'\\' => {
                    let Some(&escape) = self.bytes.get(self.index) else {
                        panic!("unterminated JSON escape");
                    };
                    self.index += 1;
                    match escape {
                        b'"' => value.push('"'),
                        b'\\' => value.push('\\'),
                        b'/' => value.push('/'),
                        b'b' => value.push('\u{8}'),
                        b'f' => value.push('\u{c}'),
                        b'n' => value.push('\n'),
                        b'r' => value.push('\r'),
                        b't' => value.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(&self.bytes[self.index..self.index + 4])
                                .expect("utf-8 JSON escape");
                            let code = u32::from_str_radix(hex, 16).expect("hex JSON escape");
                            self.index += 4;
                            value.push(char::from_u32(code).expect("JSON code point"));
                        }
                        other => panic!("invalid JSON escape \\{}", other as char),
                    }
                }
                other if other.is_ascii() => value.push(other as char),
                _ => panic!("non-ASCII byte in JSON string"),
            }
        }
    }

    fn number(&mut self) -> Json {
        let start = self.index;
        while matches!(
            self.bytes.get(self.index),
            Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        ) {
            self.index += 1;
        }
        let text = std::str::from_utf8(&self.bytes[start..self.index]).expect("utf-8 JSON number");
        Json::Number(
            text.parse()
                .unwrap_or_else(|error| panic!("invalid JSON number {text}: {error}")),
        )
    }
}

fn published(
    panel: &MaterialLayerStackPanel,
    outcome: MaterialPublishOutcome,
) -> MaterialPublishOutcome {
    assert!(
        matches!(outcome, MaterialPublishOutcome::Published { .. }),
        "expected a published outcome, status: {}",
        panel.status()
    );
    outcome
}

#[test]
fn material_panel_publish_without_validation_writes_nothing() {
    let dir = Directory::new("missing");
    let mut panel = panel();
    assert_eq!(panel.publish_dir(), None);
    panel.set_publish_dir(Some(dir.path().to_path_buf()));
    assert_eq!(panel.publish_dir(), Some(dir.path()));
    assert_eq!(
        panel.status(),
        format!("publish directory: {}", dir.path().display())
    );

    assert_eq!(
        panel.publish(),
        MaterialPublishOutcome::Blocked {
            rejection: LayerStackPublishRejection::ValidationMissing,
        }
    );
    assert_eq!(
        panel.status(),
        "publish blocked: validation missing (run validate first)"
    );
    // The action reports the same refusal.
    panel.event("material:publish", &UiEvent::Activate).unwrap();
    assert_eq!(
        panel.status(),
        "publish blocked: validation missing (run validate first)"
    );
    assert!(directory_entries(dir.path()).is_empty());
    assert_eq!(panel.workbench().revision(), 0);

    panel.set_publish_dir(None);
    assert_eq!(panel.publish_dir(), None);
    assert_eq!(panel.status(), "publish directory: none");
}

#[test]
fn material_panel_publish_writes_xml_and_manifest_from_the_gate() {
    let dir = Directory::new("ok");
    let mut panel = smooth_panel_with_white_provider();
    panel.set_publish_dir(Some(dir.path().to_path_buf()));
    panel.validate().unwrap();
    assert_eq!(panel.status(), "validated revision 0: passed");
    let expected_xml = panel.export_xml().unwrap();
    let preview = panel.preview().unwrap();
    let expected_hash = preview
        .program
        .as_ref()
        .expect("admitted preview carries a program")
        .hash()
        .get();

    let outcome = panel.publish();
    let MaterialPublishOutcome::Published {
        name,
        revision,
        dir: published_dir,
        xml_bytes,
        manifest_bytes,
    } = outcome
    else {
        panic!("publish failed: {}", panel.status());
    };
    assert_eq!(name, "smooth");
    assert_eq!(revision, 0);
    assert_eq!(published_dir, dir.path().join("smooth"));
    assert_eq!(
        panel.status(),
        format!("published smooth rev 0 -> {}", dir.path().join("smooth").display())
    );
    assert_eq!(directory_entries(dir.path()), ["smooth"]);
    assert_eq!(
        directory_entries(&dir.path().join("smooth")),
        ["publish.json", "stack.xml"]
    );

    // The XML is byte-identical to the panel's own save-xml export.
    let xml = read_file(&dir.path().join("smooth").join(PUBLISH_XML_FILE));
    assert_eq!(xml, expected_xml);
    assert_eq!(xml.len(), xml_bytes);

    let manifest = read_file(&dir.path().join("smooth").join(PUBLISH_MANIFEST_FILE));
    assert_eq!(manifest.len(), manifest_bytes);
    let manifest = Json::parse(&manifest);
    assert_eq!(manifest.get("version").unsigned(), 1);
    assert_eq!(manifest.get("material").text(), "smooth");
    assert_eq!(manifest.get("revision").unsigned(), 0);
    assert_eq!(manifest.get("validation_status").text(), "passed");
    assert_eq!(manifest.get("publish_verdict").text(), "published");
    assert_eq!(manifest.get("decision").text(), "admitted");
    // The capability tier travels with the artifact, so a pipeline can detect
    // mode drift without re-reading the XML.
    assert_eq!(manifest.get("film_spectrum").text(), "three_channel");
    assert_eq!(manifest.get("medium_model").text(), "absorption_only");
    assert_eq!(
        manifest.get("program_hash").text(),
        expected_hash.to_string()
    );
    assert_eq!(manifest.get("xml_file").text(), PUBLISH_XML_FILE);
    assert_eq!(manifest.get("xml_bytes").unsigned(), xml.len() as u64);
    assert_eq!(manifest.get("manifest_file").text(), PUBLISH_MANIFEST_FILE);

    // Every layered transport resource is reported with its budget decision.
    let costs = manifest.get("layered_costs");
    for label in [
        "operations",
        "nodes",
        "scopes",
        "terminal-evaluations",
        "leaf-branches",
    ] {
        assert!(costs.has(label), "missing layered cost {label}");
        let entry = costs.get(label);
        assert!(entry.has("observation"));
        assert!(entry.has("budget"));
    }
    let operations = costs.get("operations");
    let expected_operations = match preview
        .report
        .costs
        .get(&CompileResource::LayeredTransportOperations)
    {
        Some(CompileObservation::Known(value)) => *value,
        other => panic!("unexpected operations cost: {other:?}"),
    };
    assert_eq!(operations.get("observation").text(), "known");
    assert_eq!(operations.get("value").unsigned(), expected_operations);

    // Publishing is not a save: the revision and dirty fence are untouched.
    assert_eq!(panel.workbench().revision(), 0);
    assert!(!panel.fenced());
}

#[test]
fn material_panel_publish_is_stale_after_edits_and_overwrite_is_idempotent() {
    let dir = Directory::new("stale");
    let mut panel = smooth_panel_with_white_provider();
    panel.set_publish_dir(Some(dir.path().to_path_buf()));
    panel.validate().unwrap();
    let MaterialPublishOutcome::Published { .. } = panel.publish() else {
        panic!("first publish failed: {}", panel.status());
    };
    let first_xml = read_file(&dir.path().join("smooth").join(PUBLISH_XML_FILE));

    // An edit invalidates the recorded report until validation runs again. The
    // interface roughness only redistributes lossless energy, so the re-run
    // validates the new revision again.
    commit(
        &mut panel,
        "material:layer:coat:param:interface_roughness",
        ActionValue::float(0.2),
    );
    assert!(panel.validation_is_stale());
    assert_eq!(
        panel.publish(),
        MaterialPublishOutcome::Blocked {
            rejection: LayerStackPublishRejection::ValidationStale,
        }
    );
    assert_eq!(
        panel.status(),
        "publish blocked: validation stale (re-validate)"
    );
    assert_eq!(read_file(&dir.path().join("smooth").join(PUBLISH_XML_FILE)), first_xml);
    assert_eq!(directory_entries(dir.path()), ["smooth"]);
    assert_eq!(directory_entries(&dir.path().join("smooth")).len(), 2);

    // Re-validating the new revision publishes again, overwriting both files.
    panel.validate().unwrap();
    assert!(
        panel.status().starts_with("validated revision 1:"),
        "status: {}",
        panel.status()
    );
    let outcome = panel.publish();
    let _ = published(&panel, outcome);
    assert_eq!(
        panel.status(),
        format!("published smooth rev 1 -> {}", dir.path().join("smooth").display())
    );
    assert_eq!(directory_entries(dir.path()), ["smooth"]);
    assert_eq!(
        directory_entries(&dir.path().join("smooth")),
        ["publish.json", "stack.xml"]
    );
    let second_xml = read_file(&dir.path().join("smooth").join(PUBLISH_XML_FILE));
    assert_eq!(second_xml, panel.export_xml().unwrap());
    let manifest = Json::parse(&read_file(&dir.path().join("smooth").join(PUBLISH_MANIFEST_FILE)));
    assert_eq!(manifest.get("revision").unsigned(), 1);
}

#[test]
fn material_panel_publish_reports_failed_validation_without_writing() {
    let dir = Directory::new("failed");
    let mut panel = MaterialLayerStackPanel::new(
        LayerStackWorkbench::from_layer_stack(two_layer_stack()).expect("workbench"),
        capable_profile(),
        template(),
    );
    panel.set_provider(Some(Box::new(WhiteProvider::white())));
    panel.set_validation_options(white_bounded_options());
    panel.set_publish_dir(Some(dir.path().to_path_buf()));
    panel.validate().unwrap();
    let status = panel.validation().expect("report").status.as_str();
    assert_eq!(status, "failed", "expected a failing white furnace");
    let codes = panel
        .validation()
        .expect("report")
        .issues
        .iter()
        .map(|issue| issue.code)
        .collect::<Vec<_>>();

    let outcome = panel.publish();
    assert_eq!(
        outcome,
        MaterialPublishOutcome::Blocked {
            rejection: LayerStackPublishRejection::ValidationFailed,
        }
    );
    let status = panel.status();
    assert!(status.starts_with("publish blocked: validation FAILED rev 0"));
    assert!(status.contains("rejection=validation_failed"));
    for code in &codes {
        assert!(status.contains(code), "status {status} lacks code {code}");
    }
    assert!(directory_entries(dir.path()).is_empty());
}

#[test]
fn material_panel_publish_reports_io_errors_without_partial_files() {
    let parent = Directory::new("io");
    let mut panel = smooth_panel_with_white_provider();
    panel.validate().unwrap();

    // Missing directory: the temporaries cannot be created.
    let missing = parent.path().join("missing");
    panel.set_publish_dir(Some(missing.clone()));
    let MaterialPublishOutcome::Failed { message } = panel.publish() else {
        panic!("expected an I/O failure, status: {}", panel.status());
    };
    assert!(!message.is_empty());
    assert_eq!(panel.status(), format!("publish failed: {message}"));
    assert!(!missing.exists());
    assert!(directory_entries(parent.path()).is_empty());

    // A regular file where the directory should be is refused as well and the
    // file itself stays untouched.
    let file_path = parent.path().join("not-a-dir");
    fs::write(&file_path, b"keep").expect("write blocking file");
    panel.set_publish_dir(Some(file_path.clone()));
    let MaterialPublishOutcome::Failed { .. } = panel.publish() else {
        panic!("expected an I/O failure, status: {}", panel.status());
    };
    assert!(panel.status().starts_with("publish failed: "));
    assert_eq!(read_file(&file_path), "keep");
    assert_eq!(directory_entries(parent.path()), ["not-a-dir"]);
}

#[test]
fn material_panel_publish_action_accepts_an_explicit_directory() {
    let dir = Directory::new("action");
    let mut panel = smooth_panel_with_white_provider();
    panel.validate().unwrap();
    let target = format!("material:publish:{}", dir.path().display());
    panel.event(&target, &UiEvent::Activate).unwrap();
    assert_eq!(panel.publish_dir(), Some(dir.path()));
    assert_eq!(
        panel.status(),
        format!("published smooth rev 0 -> {}", dir.path().join("smooth").display())
    );
    assert_eq!(directory_entries(dir.path()), ["smooth"]);
    assert_eq!(
        directory_entries(&dir.path().join("smooth")),
        ["publish.json", "stack.xml"]
    );
}

#[test]
fn material_panel_publish_button_is_bound_and_publishes() {
    let dir = Directory::new("ui");
    let mut panel = smooth_panel_with_white_provider();
    panel.set_publish_dir(Some(dir.path().to_path_buf()));
    panel.validate().unwrap();
    let view = panel.build().unwrap();
    assert!(view
        .bindings
        .iter()
        .any(|(key, trigger)| key == "material:publish" && *trigger == UiTrigger::Activate));

    let mut ui = ui();
    ui.mount_native_panel("material", "Material", Box::new(panel))
        .unwrap();
    click(&mut ui, "material:publish");
    let panel = ui
        .native_panel::<MaterialLayerStackPanel>("material")
        .unwrap();
    assert_eq!(
        panel.status(),
        format!("published smooth rev 0 -> {}", dir.path().join("smooth").display())
    );
    assert_eq!(directory_entries(dir.path()), ["smooth"]);
    assert_eq!(
        directory_entries(&dir.path().join("smooth")),
        ["publish.json", "stack.xml"]
    );
}

#[test]
fn material_panel_publish_reports_incomplete_validation_without_writing() {
    let dir = Directory::new("incomplete");
    let mut panel = MaterialLayerStackPanel::new(
        LayerStackWorkbench::from_layer_stack(smooth_stack()).expect("workbench"),
        capable_profile(),
        template(),
    );
    panel.set_validation_options(white_bounded_options());
    panel.set_publish_dir(Some(dir.path().to_path_buf()));
    panel.validate().unwrap();
    assert_eq!(
        panel.validation().expect("report").status,
        LayerStackValidationStatus::Incomplete
    );

    assert_eq!(
        panel.publish(),
        MaterialPublishOutcome::Blocked {
            rejection: LayerStackPublishRejection::ValidationIncomplete,
        }
    );
    let status = panel.status();
    assert!(status.starts_with("publish blocked: validation INCOMPLETE rev 0"));
    assert!(status.contains("rejection=validation_incomplete"));
    assert!(status.contains("missing_provider"), "status: {status}");
    assert!(directory_entries(dir.path()).is_empty());
}

#[test]
fn material_panel_publish_manifest_records_budget_decisions() {
    let dir = Directory::new("budget");
    let mut limited = capable_profile();
    limited
        .limits
        .insert(CompileResource::LayeredTransportNodes, 4096);
    let mut panel = MaterialLayerStackPanel::new(
        LayerStackWorkbench::from_layer_stack(smooth_stack()).expect("workbench"),
        limited,
        template(),
    );
    panel.set_provider(Some(Box::new(WhiteProvider::white())));
    panel.set_validation_options(white_bounded_options());
    panel.set_publish_dir(Some(dir.path().to_path_buf()));
    panel.validate().unwrap();
    let outcome = panel.publish();
    let _ = published(&panel, outcome);

    let manifest = Json::parse(&read_file(&dir.path().join("smooth").join(PUBLISH_MANIFEST_FILE)));
    let nodes = manifest.get("layered_costs").get("nodes");
    assert_eq!(nodes.get("observation").text(), "known");
    assert_eq!(nodes.get("budget").text(), "within_limit");
    assert_eq!(nodes.get("limit").unsigned(), 4096);
    assert_eq!(nodes.get("value").unsigned(), 17);
}

/// One scalar parameter of the authored stack, by layer id.
fn scalar_parameter(
    panel: &MaterialLayerStackPanel,
    layer: &str,
    parameter: LayerParameter,
) -> f32 {
    let stack = panel.layer_stack().expect("layer stack");
    match stack.parameter(layer, parameter).expect("parameter") {
        LayerParameterValue::Scalar(value) => value,
        other => panic!("{layer} {parameter:?} is not a scalar: {other:?}"),
    }
}

#[test]
fn material_panel_state_row_reports_a_configured_binding() {
    let mut panel = panel();
    assert_eq!(panel.state_time_ms(), 0);
    assert!(panel.state_bindings().is_empty());

    panel
        .event("material:layer:coat", &UiEvent::Activate)
        .unwrap();
    panel
        .event("material:state:add", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.state_bindings().len(), 1);

    let view = panel.build().unwrap();
    let text = view_text(&view);
    assert!(
        text.contains("state: t=0ms wetness=0.000 snow=0.000 (bindings: 1)"),
        "{text}"
    );
    // The demo timeline binds a runtime-overridden parameter, so the row must
    // warn that a published override can still win at draw time.
    assert!(
        text.contains(
            "state binding wetness -> layer L2 (index 0) interface_roughness [0.000, 1.000] \
             (runtime override may win)"
        ),
        "{text}"
    );
    let mut keys = BTreeSet::new();
    collect_keys(&view.element, &mut keys);
    for key in [
        "material:state:time",
        "material:state:time-up",
        "material:state:time-down",
        "material:state:add",
        "material:state:clear",
    ] {
        assert!(keys.contains(key), "missing {key}: {keys:?}");
    }
}

#[test]
fn material_panel_state_time_step_drives_the_bound_parameter() {
    let mut panel = panel();
    panel
        .event("material:layer:coat", &UiEvent::Activate)
        .unwrap();
    panel
        .event("material:state:add", &UiEvent::Activate)
        .unwrap();
    let start_revision = panel.workbench().revision();
    assert_eq!(
        scalar_parameter(&panel, "coat", LayerParameter::InterfaceRoughness),
        0.0
    );

    // Ten steps of +100ms walk the cursor to the wet end of the demo ramp.
    for _ in 0..10 {
        panel
            .event("material:state:time-up", &UiEvent::Activate)
            .unwrap();
    }
    assert_eq!(panel.state_time_ms(), 1_000);
    assert_eq!(
        scalar_parameter(&panel, "coat", LayerParameter::InterfaceRoughness),
        1.0
    );
    // The drive went through the workbench, so it is a real undoable edit.
    assert!(panel.workbench().revision() > start_revision);
    assert!(panel.workbench().is_dirty());
    assert_eq!(
        panel.status(),
        "state t=1000ms: 1 binding(s), 1 parameter(s) driven"
    );
    let text = view_text(&panel.build().unwrap());
    assert!(
        text.contains("state: t=1000ms wetness=1.000 snow=0.000 (bindings: 1)"),
        "{text}"
    );
    assert!(text.contains("roughness=1.000"), "{text}");
    assert!(
        text.contains(&format!(
            "revision={} dirty=true",
            panel.workbench().revision()
        )),
        "{text}"
    );

    // Halfway back the ramp is interpolated, and the preview follows again.
    for _ in 0..5 {
        panel
            .event("material:state:time-down", &UiEvent::Activate)
            .unwrap();
    }
    assert_eq!(panel.state_time_ms(), 500);
    assert_eq!(
        scalar_parameter(&panel, "coat", LayerParameter::InterfaceRoughness),
        0.5
    );
    let text = view_text(&panel.build().unwrap());
    assert!(text.contains("roughness=0.500"), "{text}");

    // The cursor accepts an absolute time and clamps at the timeline ceiling.
    commit(
        &mut panel,
        "material:state:time",
        ActionValue::text("125").unwrap(),
    );
    assert_eq!(panel.state_time_ms(), 125);
    assert!(scalar_parameter(&panel, "coat", LayerParameter::InterfaceRoughness) > 0.062);
    commit(
        &mut panel,
        "material:state:time",
        ActionValue::text("not-a-time").unwrap(),
    );
    assert_eq!(panel.state_time_ms(), 125);
    assert!(panel.status().starts_with("error:"), "{}", panel.status());
    // An out-of-range time is clamped rather than rejecting the edit.
    commit(
        &mut panel,
        "material:state:time",
        ActionValue::text("999999999").unwrap(),
    );
    assert_eq!(panel.state_time_ms(), STATE_TIME_MAX_MS);
}

#[test]
fn material_panel_state_binding_add_and_clear_round_trip() {
    let mut panel = panel();
    panel
        .event("material:layer:base", &UiEvent::Activate)
        .unwrap();
    panel
        .event("material:state:add", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.state_bindings().len(), 1);
    let binding = panel
        .state_bindings()
        .iter()
        .next()
        .copied()
        .expect("binding");
    assert_eq!(binding.kind(), MaterialStateKind::Wetness);
    assert_eq!(
        binding.layer(),
        panel
            .layer_stack()
            .expect("layer stack")
            .layer("base")
            .expect("base layer")
            .identity(),
        "the binding names base's identity, not its position"
    );
    assert_eq!(binding.layer().to_string(), "L1");
    assert_eq!(binding.parameter(), LayerParameter::InterfaceRoughness);
    assert_eq!(binding.range(), STATE_BINDING_ROUGHNESS_RANGE);
    assert_eq!(
        binding.precedence(),
        StateBindingPrecedence::RuntimeOverrideWins
    );
    assert!(binding.is_shadowable());
    assert_eq!(
        panel.status(),
        "bound wetness -> layer base interface_roughness [0.000, 1.000] \
         (runtime override may win)"
    );

    panel
        .event("material:state:clear", &UiEvent::Activate)
        .unwrap();
    assert!(panel.state_bindings().is_empty());
    assert_eq!(
        panel.status(),
        "cleared 1 state binding(s); driven values stay in the stack"
    );
    let text = view_text(&panel.build().unwrap());
    assert!(
        text.contains("state: t=0ms wetness=0.000 snow=0.000 (bindings: 0)"),
        "{text}"
    );
    assert!(!text.contains("state binding wetness"), "{text}");
    // Clearing an empty set is reported, not treated as an error.
    panel
        .event("material:state:clear", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.status(), "no state bindings to clear");
}

#[test]
fn material_panel_state_actions_reject_missing_graph_and_selection() {
    // No timeline configured: both the add and the time step explain themselves
    // instead of panicking, and the row says so.
    let mut unconfigured = panel();
    unconfigured
        .event("material:layer:coat", &UiEvent::Activate)
        .unwrap();
    unconfigured.set_state_graph(None);
    assert!(unconfigured.state_graph_mut().is_none());
    unconfigured
        .event("material:state:add", &UiEvent::Activate)
        .unwrap();
    assert!(unconfigured.state_bindings().is_empty());
    assert_eq!(
        unconfigured.status(),
        "error: no state graph is configured for this panel"
    );
    unconfigured
        .event("material:state:time-up", &UiEvent::Activate)
        .unwrap();
    assert_eq!(unconfigured.state_time_ms(), 0);
    assert_eq!(
        unconfigured.status(),
        "error: no state graph is configured for this panel"
    );
    let text = view_text(&unconfigured.build().unwrap());
    assert!(text.contains("state: unconfigured (bindings: 0)"), "{text}");

    // Nothing selected: the add action refuses instead of guessing a layer.
    let mut unselected = panel();
    unselected
        .event("material:state:add", &UiEvent::Activate)
        .unwrap();
    assert!(unselected.state_bindings().is_empty());
    assert_eq!(
        unselected.status(),
        "error: select a layer before binding its roughness"
    );
}

#[test]
fn material_panel_state_binding_survives_removing_another_layer() {
    // Binding `base` and deleting `coat` used to leave the binding pointing past
    // the end of the stack; identity addressing keeps it on `base`, which simply
    // moves to index 0.
    let mut panel = panel();
    panel
        .event("material:layer:base", &UiEvent::Activate)
        .unwrap();
    panel
        .event("material:state:add", &UiEvent::Activate)
        .unwrap();
    let identity = panel
        .state_bindings()
        .iter()
        .next()
        .copied()
        .expect("binding")
        .layer();
    assert_eq!(identity.to_string(), "L1");

    panel
        .event("material:layer:coat:remove", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.status(), "removed layer coat");
    panel
        .event("material:state:time-up", &UiEvent::Activate)
        .unwrap();
    assert!(
        panel.status().starts_with("state t="),
        "driving must still succeed: {}",
        panel.status()
    );

    let text = view_text(&panel.build().unwrap());
    assert!(
        text.contains(&format!(
            "state binding wetness -> layer {identity} (index 0) interface_roughness"
        )),
        "{text}"
    );
    assert!(!text.contains("(removed)"), "{text}");
    assert!(!text.contains("missing"), "{text}");

    // The surviving layer kept its own value, so the binding still drives it.
    let stack = panel.layer_stack().expect("layer stack");
    assert_eq!(
        matches!(
            stack
                .parameter("base", LayerParameter::InterfaceRoughness)
                .expect("roughness"),
            LayerParameterValue::Scalar(_)
        ),
        true
    );
}

#[test]
fn material_panel_reports_a_removed_bound_layer() {
    // Deleting the layer the binding names invalidates it: driving reports the
    // error, the binding is not silently dropped, and the row says `(removed)`.
    let mut stale = panel();
    stale
        .event("material:layer:base", &UiEvent::Activate)
        .unwrap();
    stale
        .event("material:state:add", &UiEvent::Activate)
        .unwrap();
    let identity = stale
        .state_bindings()
        .iter()
        .next()
        .copied()
        .expect("binding")
        .layer();
    assert_eq!(identity.to_string(), "L1");
    assert_eq!(stale.state_bindings().len(), 1);

    stale
        .event("material:layer:base:remove", &UiEvent::Activate)
        .unwrap();
    stale
        .event("material:state:time-up", &UiEvent::Activate)
        .unwrap();
    assert!(stale.status().starts_with("error:"), "{}", stale.status());
    assert!(
        stale.status().contains("L1"),
        "the error names the identity: {}",
        stale.status()
    );

    let text = view_text(&stale.build().unwrap());
    assert!(
        text.contains(&format!(
            "state binding wetness -> layer {identity} (removed) interface_roughness"
        )),
        "{text}"
    );
    // The surviving layer is not a fallback target.
    assert!(!text.contains("layer L2"), "{text}");

    // Clearing still works, so a stale binding is recoverable from the panel.
    stale
        .event("material:state:clear", &UiEvent::Activate)
        .unwrap();
    assert!(stale.state_bindings().is_empty());
}

/// Rows of `text` whose content mentions `needle`, in tree order.
fn rows_mentioning(text: &str, needle: &str) -> Vec<String> {
    text.lines()
        .filter(|line| line.contains(needle))
        .map(str::to_owned)
        .collect()
}

/// Switches the panel to `view` through its real action key.
fn switch_to(panel: &mut MaterialLayerStackPanel, view: MaterialPanelView) {
    panel
        .event(view.action_key(), &UiEvent::Activate)
        .unwrap_or_else(|error| panic!("switch to {} failed: {error}", view.label()));
    assert_eq!(panel.view(), view);
}

/// Every keyed target the snapshot renders.
fn snapshot_keys(view: &DesktopPanelView) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    collect_keys(&view.element, &mut keys);
    keys
}

#[test]
fn material_panel_starts_in_the_layers_view() {
    let mut panel = panel();
    assert_eq!(panel.view(), MaterialPanelView::Layers);
    assert_eq!(panel.view().label(), "layers");
    let view = panel.build().unwrap();
    let text = view_text(&view);

    assert!(text.contains("view: layers | status: ready"), "{text}");
    // The historic authoring body is byte-identical to before the toolbar grew.
    assert!(
        text.contains("stack: stack graph=material layers=2 revision=0 dirty=false selected=none"),
        "{text}"
    );
    assert!(
        text.contains(
            "layer 0: id=coat surface schema=4 hash=11 interface eta_a=1.000 eta_b=1.500 roughness=0.000 medium absorption=[0.100,0.200,0.300] thickness=0.250"
        ),
        "{text}"
    );
    // The active view is marked in place and all three switches are bound.
    assert!(text.contains("[layers]"), "{text}");
    let targets: BTreeSet<&str> = view
        .bindings
        .iter()
        .map(|(target, _trigger)| target.as_str())
        .collect();
    for view_kind in MaterialPanelView::ALL {
        assert!(
            targets.contains(view_kind.action_key()),
            "missing {} in {targets:?}",
            view_kind.action_key()
        );
    }
}

#[test]
fn material_panel_view_switch_is_presentation_only() {
    let mut panel = panel();
    let layers_text = view_text(&panel.build().unwrap());
    let revision = panel.workbench().revision();
    let layers = panel.layer_stack().unwrap();

    switch_to(&mut panel, MaterialPanelView::Graph);
    let graph_text = view_text(&panel.build().unwrap());
    assert!(graph_text.contains("view: graph | status: ready"), "{graph_text}");
    assert!(!graph_text.contains("layer 0: id=coat"), "{graph_text}");

    switch_to(&mut panel, MaterialPanelView::Medium);
    let medium_text = view_text(&panel.build().unwrap());
    assert!(medium_text.contains("view: medium"), "{medium_text}");
    assert!(!medium_text.contains("substrate: schema=4 hash=10"), "{medium_text}");

    // A switch is not an edit: no revision, no dirty fence, no status change.
    assert_eq!(panel.workbench().revision(), revision);
    assert!(!panel.workbench().is_dirty());
    assert_eq!(panel.status(), "ready");
    // `LayerStack` has no structural equality, so compare the authored content
    // through its derived debug projection.
    assert_eq!(
        format!("{:?}", panel.layer_stack().unwrap()),
        format!("{layers:?}")
    );

    switch_to(&mut panel, MaterialPanelView::Layers);
    let restored = view_text(&panel.build().unwrap());
    assert_eq!(restored, layers_text, "layers view must come back byte for byte");

    // Nothing was pushed onto the history either: undo has nothing to revert.
    panel.event("material:undo", &UiEvent::Activate).unwrap();
    assert_eq!(panel.status(), "nothing to undo");
    assert_eq!(panel.workbench().revision(), revision);
}

#[test]
fn material_panel_graph_view_summarizes_the_admitted_program() {
    let mut panel = panel();
    switch_to(&mut panel, MaterialPanelView::Graph);
    let text = view_text(&panel.build().unwrap());

    // Counts are asserted against the very program the preview admitted, so a
    // lowering change cannot silently desynchronise the summary.
    let preview = panel.preview().unwrap();
    let program = preview.program.as_ref().expect("admitted program");
    let nodes = program.nodes().len();
    let terminals = program
        .nodes()
        .iter()
        .filter(|node| matches!(&node.op, OpticalOp::SurfaceClosure { .. }))
        .count();
    let interfaces = program
        .nodes()
        .iter()
        .filter(|node| matches!(&node.op, OpticalOp::Interface { .. }))
        .count();
    let media = program
        .nodes()
        .iter()
        .filter(|node| matches!(&node.op, OpticalOp::Medium { .. }))
        .count();
    let layer_nodes = program
        .nodes()
        .iter()
        .filter(|node| matches!(&node.op, OpticalOp::Layer { .. }))
        .count();
    assert!(
        text.contains(&format!(
            "graph: program hash={:016x} root={} nodes={nodes}",
            program.hash().get(),
            program.root().get(),
        )),
        "{text}"
    );
    assert!(
        text.contains(&format!(
            "graph: terminals={terminals} interfaces={interfaces} media={media} layers=2 layer-nodes={layer_nodes}"
        )),
        "{text}"
    );
    assert!(terminals >= 1 && interfaces >= 1 && media >= 1 && layer_nodes >= 1, "{text}");
    assert!(
        text.contains("graph: decision=Admitted blocked=false layered response=composed strategy=KeepAuthored"),
        "{text}"
    );
    assert!(text.contains(&format!(
        "graph: bound response={} bound coverage={}",
        preview.response_source.is_some(),
        preview.coverage_source.is_some(),
    )));
    // The transport costs are the same rows the authoring body renders.
    let costs = rows_mentioning(&text, "layered cost");
    assert!(!costs.is_empty(), "{text}");
}

#[test]
fn material_panel_medium_view_reports_the_bridged_stack() {
    let mut panel = panel();
    switch_to(&mut panel, MaterialPanelView::Medium);
    let text = view_text(&panel.build().unwrap());

    // No declared exterior: the row says so and quotes the implicit vacuum the
    // bridge actually uses, which is the top interface IOR.
    assert!(
        text.contains(
            "medium exterior: undeclared (implicit vacuum; bridge uses ior=1.0000 absorption=[0.0000,0.0000,0.0000] thickness=0.0000)"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "medium layer 0 coat: ior=1.500 absorption=[0.100,0.200,0.300] thickness=0.250"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "medium layer 1 base: ior=1.000 absorption=[0.000,0.000,0.000] thickness=0.000"
        ),
        "{text}"
    );
    // The bottom layer is the substrate marker, so the bridged absolute stack
    // owns exactly one absorbing slab and one interface.
    assert!(
        text.contains(
            "medium stack: name=stack layers=1 interfaces=1 thickness=0.2500 scattering=none"
        ),
        "{text}"
    );
}

#[test]
fn material_panel_medium_view_reports_a_rejected_bridge() {
    let mut stack =
        LayerStack::new("broken", "material", surface(4, 10)).expect("valid empty stack");
    // The substrate marker carries a medium, which the bridge refuses to guess
    // around; the panel must surface that error instead of a repaired number.
    stack
        .add_bottom_layer(layer("base", 4, 12, 1.5, 1.0, [0.2, 0.0, 0.0], 0.5))
        .expect("add base");
    stack
        .add_top_layer(layer("coat", 4, 11, 1.0, 1.5, [0.0; 3], 0.0))
        .expect("add coat");
    let mut panel = MaterialLayerStackPanel::new(
        LayerStackWorkbench::from_layer_stack(stack).expect("workbench"),
        capable_profile(),
        template(),
    );
    switch_to(&mut panel, MaterialPanelView::Medium);
    let text = view_text(&panel.build().unwrap());
    assert!(text.contains("medium: unavailable ("), "{text}");
    assert!(!text.contains("medium stack:"), "{text}");
}

#[test]
fn material_panel_unknown_view_target_still_fails() {
    let mut panel = panel();
    assert!(
        panel
            .event("material:view:bogus", &UiEvent::Activate)
            .is_err()
    );
    assert_eq!(panel.view(), MaterialPanelView::Layers);
    assert_eq!(panel.status(), "ready");
}

#[test]
fn material_panel_view_buttons_are_reachable_at_900px() {
    let mut ui = ui();
    ui.mount_native_panel("material", "Material", Box::new(panel()))
        .unwrap();
    let toolbar_top = ui
        .hits
        .iter()
        .find(|hit| hit.target == "material:undo")
        .expect("undo button")
        .rect
        .top();
    for view in MaterialPanelView::ALL {
        let hit = ui
            .hits
            .iter()
            .find(|hit| hit.target == view.action_key())
            .unwrap_or_else(|| panic!("missing hit box for {}", view.action_key()));
        assert!(
            hit.rect.size.width > 0.0 && hit.rect.size.height > 0.0,
            "{} is not clickable at 900px",
            view.action_key()
        );
        // Sharing the toolbar row is what keeps the body rows in place.
        assert!(
            (hit.rect.top() - toolbar_top).abs() < 1.0,
            "{} moved off the toolbar row",
            view.action_key()
        );
    }
    // The package opener shares the toolbar row with publish/report/presets, so
    // adding it cannot have pushed any body row down.
    for key in [PUBLISH_KEY, REPORT_KEY, PRESETS_KEY, OPEN_PACKAGE_KEY] {
        let hit = ui
            .hits
            .iter()
            .find(|hit| hit.target == key)
            .unwrap_or_else(|| panic!("missing hit box for {key}"));
        assert!(
            hit.rect.size.width > 0.0 && hit.rect.size.height > 0.0,
            "{key} is not clickable at 900px"
        );
        assert!(
            (hit.rect.top() - toolbar_top).abs() < 1.0,
            "{key} moved off the toolbar row"
        );
    }
    click(&mut ui, "material:view:graph");
    let panel = ui
        .native_panel::<MaterialLayerStackPanel>("material")
        .unwrap();
    assert_eq!(panel.view(), MaterialPanelView::Graph);
    click(&mut ui, "material:view:layers");
    let panel = ui
        .native_panel::<MaterialLayerStackPanel>("material")
        .unwrap();
    assert_eq!(panel.view(), MaterialPanelView::Layers);
}

#[test]
fn material_panel_every_view_binds_only_rendered_keys() {
    let mut panel = panel();
    for view in MaterialPanelView::ALL {
        switch_to(&mut panel, view);
        let snapshot = panel.build().unwrap();
        let keys = snapshot_keys(&snapshot);
        for (target, _trigger) in &snapshot.bindings {
            assert!(
                keys.contains(target),
                "{} view binds unrendered target {target}",
                view.label()
            );
            assert!(
                !target.starts_with("editor.") && !target.starts_with("content:"),
                "{} view binds reserved prefix {target}",
                view.label()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Editable graph and medium views (L26).
//
// Both views used to be read-only projections. They now expose a small, closed
// set of mutations — pick a layer, move it, step a medium value — and every one
// of them goes through the workbench/session edit flow, so revision, dirty
// fence, validation staleness and undo history behave exactly like the layer
// rows of the authoring view.
// ---------------------------------------------------------------------------

/// Selects a layer through the same action the layer rows use.
fn select_layer(panel: &mut MaterialLayerStackPanel, id: &str) {
    panel
        .event(&format!("material:layer:{id}"), &UiEvent::Activate)
        .unwrap();
}

/// Authored isotropic scattering strength of one layer, if any.
fn medium_scattering_of(panel: &MaterialLayerStackPanel, id: &str) -> Option<f32> {
    panel
        .layer_stack()
        .expect("layer stack")
        .layer(id)
        .expect("layer")
        .medium_scattering()
        .map(|scattering| scattering.sigma_s())
}

/// Authored absorption triple and thickness of one layer.
fn medium_of(panel: &MaterialLayerStackPanel, id: &str) -> ([f32; 3], f32) {
    panel
        .layer_stack()
        .expect("layer stack")
        .layer(id)
        .expect("layer")
        .medium()
}

/// Admitted optical program hash, which is the byte-fidelity contract.
fn program_hash(panel: &MaterialLayerStackPanel) -> u64 {
    panel
        .preview()
        .expect("preview")
        .program
        .as_ref()
        .expect("admitted program")
        .hash()
        .get()
}

#[test]
fn material_panel_medium_scattering_step_bumps_revision_and_undoes() {
    let mut panel = panel();
    panel.set_validation_options(white_bounded_options());
    panel
        .event("material:validate", &UiEvent::Activate)
        .unwrap();
    assert!(panel.validation().is_some());
    assert!(!panel.validation_is_stale());
    select_layer(&mut panel, "coat");

    panel
        .event("material:view:medium:scattering:up", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.workbench().revision(), 1);
    assert!(panel.workbench().is_dirty());
    // A previously recorded validation is now stale but not re-run.
    assert!(panel.validation_is_stale());
    assert_eq!(medium_scattering_of(&panel, "coat"), Some(MEDIUM_STEP));
    assert_eq!(medium_scattering_of(&panel, "base"), None);
    assert_eq!(
        panel.status(),
        "updated medium scattering of layer coat to 0.050"
    );

    // The medium view is still the active projection after an edit.
    assert_eq!(panel.view(), MaterialPanelView::Layers);
    switch_to(&mut panel, MaterialPanelView::Medium);
    let text = view_text(&panel.build().unwrap());
    assert!(
        text.contains(
            "medium layer 0 coat: ior=1.500 absorption=[0.100,0.200,0.300] thickness=0.250 \
             scattering=0.050 [+/-]"
        ),
        "{text}"
    );

    panel.event("material:undo", &UiEvent::Activate).unwrap();
    assert_eq!(medium_scattering_of(&panel, "coat"), None);
    assert_eq!(panel.workbench().revision(), 2);
    assert_eq!(panel.view(), MaterialPanelView::Medium);
    assert!(view_text(&panel.build().unwrap()).contains("scattering=0.000 [+/-]"));
}

#[test]
fn material_panel_medium_scattering_clamps_and_restores_the_no_scattering_hash() {
    let mut panel = panel();
    select_layer(&mut panel, "coat");
    let baseline = program_hash(&panel);

    for _ in 0..80 {
        panel
            .event("material:view:medium:scattering:up", &UiEvent::Activate)
            .unwrap();
    }
    assert_eq!(
        medium_scattering_of(&panel, "coat"),
        Some(MEDIUM_SCATTERING_MAX)
    );
    // Scattering really reaches the optical program.
    assert_ne!(program_hash(&panel), baseline);

    // A step at the clamp reports the bound and is not an edit.
    let clamped_revision = panel.workbench().revision();
    panel
        .event("material:view:medium:scattering:up", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.workbench().revision(), clamped_revision);
    assert_eq!(
        panel.status(),
        "error: medium scattering of layer coat is already 4.000"
    );

    // Stepping back to zero removes the authored scattering entirely, so the
    // lowered program returns to the exact absorption-only hash.
    for _ in 0..80 {
        panel
            .event("material:view:medium:scattering:down", &UiEvent::Activate)
            .unwrap();
    }
    assert_eq!(medium_scattering_of(&panel, "coat"), None);
    assert_eq!(program_hash(&panel), baseline);
    assert_eq!(
        panel.status(),
        "updated medium scattering of layer coat to 0.000"
    );
}

#[test]
fn material_panel_medium_absorption_steps_all_three_channels_and_clamps() {
    let mut panel = panel();
    select_layer(&mut panel, "coat");
    let (before, _) = medium_of(&panel, "coat");
    assert_eq!(before, [0.1, 0.2, 0.3]);

    panel
        .event("material:view:medium:absorption-up", &UiEvent::Activate)
        .unwrap();
    let (after, _) = medium_of(&panel, "coat");
    for (next, previous) in after.iter().zip(before) {
        assert!(
            (next - previous - MEDIUM_STEP).abs() < 1.0e-3,
            "{after:?} vs {before:?}"
        );
    }
    // All three channels moved in a single edit.
    assert_eq!(panel.workbench().revision(), 1);
    assert_eq!(
        panel.status(),
        "updated medium absorption of layer coat to [0.150,0.250,0.350]"
    );

    // The other layer is untouched: steps only ever target the selection.
    assert_eq!(medium_of(&panel, "base").0, [0.0, 0.0, 0.0]);

    for _ in 0..2000 {
        panel
            .event("material:view:medium:absorption-up", &UiEvent::Activate)
            .unwrap();
    }
    assert_eq!(medium_of(&panel, "coat").0, [MEDIUM_ABSORPTION_MAX; 3]);
    let clamped_revision = panel.workbench().revision();
    panel
        .event("material:view:medium:absorption-up", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.workbench().revision(), clamped_revision);
    assert!(panel.status().starts_with(
        "error: medium absorption of layer coat is already [64.000,64.000,64.000]"
    ));

    for _ in 0..2000 {
        panel
            .event("material:view:medium:absorption-down", &UiEvent::Activate)
            .unwrap();
    }
    assert_eq!(medium_of(&panel, "coat").0, [0.0; 3]);
    panel
        .event("material:view:medium:absorption-down", &UiEvent::Activate)
        .unwrap();
    assert_eq!(
        panel.status(),
        "error: medium absorption of layer coat is already [0.000,0.000,0.000]"
    );
}

#[test]
fn material_panel_medium_thickness_steps_and_clamps() {
    let mut panel = panel();
    select_layer(&mut panel, "coat");

    panel
        .event("material:view:medium:thickness-up", &UiEvent::Activate)
        .unwrap();
    assert!((medium_of(&panel, "coat").1 - 0.3).abs() < 1.0e-4);
    assert_eq!(panel.workbench().revision(), 1);
    assert_eq!(
        panel.status(),
        "updated medium thickness of layer coat to 0.300"
    );
    assert_eq!(medium_of(&panel, "base").1, 0.0);

    for _ in 0..2000 {
        panel
            .event("material:view:medium:thickness-up", &UiEvent::Activate)
            .unwrap();
    }
    assert_eq!(medium_of(&panel, "coat").1, MEDIUM_THICKNESS_MAX);
    let clamped_revision = panel.workbench().revision();
    panel
        .event("material:view:medium:thickness-up", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.workbench().revision(), clamped_revision);
    assert_eq!(
        panel.status(),
        "error: medium thickness of layer coat is already 100.000"
    );

    for _ in 0..2001 {
        panel
            .event("material:view:medium:thickness-down", &UiEvent::Activate)
            .unwrap();
    }
    assert_eq!(medium_of(&panel, "coat").1, 0.0);
    let floor_revision = panel.workbench().revision();
    panel
        .event("material:view:medium:thickness-down", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.workbench().revision(), floor_revision);
    assert_eq!(
        panel.status(),
        "error: medium thickness of layer coat is already 0.000"
    );
}

#[test]
fn material_panel_medium_rows_advertise_the_step_affordance() {
    let mut panel = panel();
    switch_to(&mut panel, MaterialPanelView::Medium);
    let view = panel.build().unwrap();
    let text = view_text(&view);

    // Every editable medium row carries the hint, so the affordance cannot
    // silently disappear from the projection.
    assert!(text.contains("scattering=0.000 [+/-]"), "{text}");
    assert_eq!(
        rows_mentioning(&text, "medium layer")
            .into_iter()
            .filter(|row| row.contains(MEDIUM_EDIT_HINT))
            .count(),
        2,
        "{text}"
    );
    assert!(
        text.contains("medium edit: selected=none (steps apply to the selected layer; [+/-] marks the editable numbers)"),
        "{text}"
    );
    // A step without a selection reports it and edits nothing.
    let revision = panel.workbench().revision();
    panel
        .event("material:view:medium:scattering:up", &UiEvent::Activate)
        .unwrap();
    assert_eq!(
        panel.status(),
        "error: select a layer before stepping its medium"
    );
    assert_eq!(panel.workbench().revision(), revision);

    // The six step keys are rendered and bound in this view.
    let keys = snapshot_keys(&view);
    for key in [
        "material:view:medium:scattering:up",
        "material:view:medium:scattering:down",
        "material:view:medium:absorption-up",
        "material:view:medium:absorption-down",
        "material:view:medium:thickness-up",
        "material:view:medium:thickness-down",
        "material:view:medium:select:coat",
        "material:view:medium:select:base",
    ] {
        assert!(keys.contains(key), "missing {key}: {keys:?}");
    }
}

#[test]
fn material_panel_graph_view_selects_and_reorders_keeping_identity() {
    let mut panel = panel();
    let coat_identity = panel
        .layer_stack()
        .unwrap()
        .layer("coat")
        .unwrap()
        .identity();
    switch_to(&mut panel, MaterialPanelView::Graph);

    panel
        .event("material:view:graph:select:coat", &UiEvent::Activate)
        .unwrap();
    let text = view_text(&panel.build().unwrap());
    assert!(text.contains("graph edit: selected=coat"), "{text}");
    assert!(text.contains("[*] coat"), "{text}");
    assert!(text.contains("[ ] base"), "{text}");

    panel
        .event("material:view:graph:down", &UiEvent::Activate)
        .unwrap();
    let stack = panel.layer_stack().unwrap();
    assert_eq!(stack.layer_index("coat"), Some(1));
    assert_eq!(stack.layer_index("base"), Some(0));
    // The identity follows the layer through the reorder (L22 guarantee).
    assert_eq!(stack.layer("coat").unwrap().identity(), coat_identity);
    assert_eq!(panel.status(), "moved layer coat to index 1");
    assert_eq!(panel.workbench().revision(), 1);
    // The view is presentation state and survives the edit.
    assert_eq!(panel.view(), MaterialPanelView::Graph);

    panel.event("material:undo", &UiEvent::Activate).unwrap();
    let stack = panel.layer_stack().unwrap();
    assert_eq!(stack.layer_index("coat"), Some(0));
    assert_eq!(stack.layer("coat").unwrap().identity(), coat_identity);
    assert_eq!(panel.view(), MaterialPanelView::Graph);
}

#[test]
fn material_panel_graph_reorder_out_of_range_leaves_document_and_reports() {
    let mut panel = panel();
    switch_to(&mut panel, MaterialPanelView::Graph);

    // No selection: reported, never an edit.
    let revision = panel.workbench().revision();
    panel
        .event("material:view:graph:up", &UiEvent::Activate)
        .unwrap();
    assert_eq!(
        panel.status(),
        "error: select a layer before moving it"
    );
    assert_eq!(panel.workbench().revision(), revision);

    panel
        .event("material:view:graph:select:coat", &UiEvent::Activate)
        .unwrap();
    let before = format!("{:?}", panel.layer_stack().unwrap());
    // `coat` is the top layer, so up is out of range.
    panel
        .event("material:view:graph:up", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.status(), "error: layer coat is already at the top");
    assert_eq!(panel.workbench().revision(), revision);
    assert_eq!(format!("{:?}", panel.layer_stack().unwrap()), before);

    // `base` is the bottom layer, so down is out of range.
    panel
        .event("material:view:graph:select:base", &UiEvent::Activate)
        .unwrap();
    panel
        .event("material:view:graph:down", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.status(), "error: layer base is already at the bottom");
    assert_eq!(panel.workbench().revision(), revision);
    assert_eq!(format!("{:?}", panel.layer_stack().unwrap()), before);
}

#[test]
fn material_panel_graph_reorder_keeps_the_state_binding_on_its_layer() {
    let mut panel = panel();
    // Bind wetness to `coat`'s roughness while `coat` sits at index 0.
    select_layer(&mut panel, "coat");
    panel
        .event("material:state:add", &UiEvent::Activate)
        .unwrap();
    let coat_identity = panel
        .layer_stack()
        .unwrap()
        .layer("coat")
        .unwrap()
        .identity();
    let binding = *panel.state_bindings().iter().next().expect("binding");
    assert_eq!(binding.layer(), coat_identity);

    switch_to(&mut panel, MaterialPanelView::Graph);
    panel
        .event("material:view:graph:select:coat", &UiEvent::Activate)
        .unwrap();
    panel
        .event("material:view:graph:down", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.layer_stack().unwrap().layer_index("coat"), Some(1));

    // The binding still names the same identity, and the view resolves it to
    // the new index rather than to whatever layer now sits at the old one.
    assert_eq!(panel.state_bindings().iter().next().unwrap().layer(), coat_identity);
    switch_to(&mut panel, MaterialPanelView::Layers);
    let text = view_text(&panel.build().unwrap());
    assert!(
        text.contains(&format!(
            "state binding wetness -> layer {coat_identity} (index 1) interface_roughness"
        )),
        "{text}"
    );

    // Sampling still drives the moved layer, not the layer that took its index.
    let graph = panel.state_graph_mut().expect("state graph").clone();
    let stack = panel.layer_stack().unwrap();
    let applied = sample_and_apply(&stack, &graph, panel.state_bindings(), 1_000)
        .expect("sample and apply");
    assert!(
        (applied.layer("coat").unwrap().interface_roughness()
            - STATE_BINDING_ROUGHNESS_RANGE.1)
            .abs()
            < 1.0e-4,
        "{}",
        applied.layer("coat").unwrap().interface_roughness()
    );
    assert_eq!(applied.layer("base").unwrap().interface_roughness(), 0.0);
}

#[test]
fn material_panel_view_survives_edit_and_undo() {
    let mut panel = panel();
    switch_to(&mut panel, MaterialPanelView::Medium);
    panel
        .event("material:view:medium:select:coat", &UiEvent::Activate)
        .unwrap();
    panel
        .event("material:view:medium:thickness-up", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.view(), MaterialPanelView::Medium);
    let edited = view_text(&panel.build().unwrap());
    assert!(
        edited.contains(
            "medium layer 0 coat: ior=1.500 absorption=[0.100,0.200,0.300] thickness=0.300"
        ),
        "{edited}"
    );
    panel.event("material:undo", &UiEvent::Activate).unwrap();
    assert_eq!(panel.view(), MaterialPanelView::Medium);
    let undone = view_text(&panel.build().unwrap());
    assert!(
        undone.contains(
            "medium layer 0 coat: ior=1.500 absorption=[0.100,0.200,0.300] thickness=0.250"
        ),
        "{undone}"
    );

    // The same holds for the graph view around a reorder.
    switch_to(&mut panel, MaterialPanelView::Graph);
    panel
        .event("material:view:graph:select:coat", &UiEvent::Activate)
        .unwrap();
    panel
        .event("material:view:graph:down", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.view(), MaterialPanelView::Graph);
    panel.event("material:undo", &UiEvent::Activate).unwrap();
    assert_eq!(panel.view(), MaterialPanelView::Graph);
}

#[test]
fn material_panel_graph_and_medium_edits_are_reachable_at_900px() {
    let mut ui = ui();
    ui.mount_native_panel("material", "Material", Box::new(panel()))
        .unwrap();

    // Graph view: every pick and move button is hit-testable and effective.
    click(&mut ui, "material:view:graph");
    click(&mut ui, "material:view:graph:select:coat");
    click(&mut ui, "material:view:graph:down");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert_eq!(panel.view(), MaterialPanelView::Graph);
        assert_eq!(panel.layer_stack().unwrap().layer_index("coat"), Some(1));
        assert_eq!(panel.status(), "moved layer coat to index 1");
    }
    click(&mut ui, "material:view:graph:up");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert_eq!(panel.layer_stack().unwrap().layer_index("coat"), Some(0));
    }

    // Medium view: the pick row and all six steps are hit-testable and the
    // clicks really edit the selected medium.
    //
    // Every read between clicks is immutable: `native_panel_mut` marks the
    // panel stale, and the stale guard deliberately consumes the next click.
    click(&mut ui, "material:view:medium");
    click(&mut ui, "material:view:medium:select:coat");
    click(&mut ui, "material:view:medium:thickness-up");
    click(&mut ui, "material:view:medium:scattering:up");
    click(&mut ui, "material:view:medium:absorption-up");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert_eq!(panel.view(), MaterialPanelView::Medium);
        assert!((medium_of(panel, "coat").1 - 0.3).abs() < 1.0e-4);
        assert_eq!(medium_scattering_of(panel, "coat"), Some(MEDIUM_STEP));
        assert!((medium_of(panel, "coat").0[0] - 0.15).abs() < 1.0e-4);
    }

    // The down steps land too and bring the medium back to its authored state.
    click(&mut ui, "material:view:medium:absorption-down");
    click(&mut ui, "material:view:medium:scattering:down");
    click(&mut ui, "material:view:medium:thickness-down");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert_eq!(medium_scattering_of(panel, "coat"), None);
        assert!((medium_of(panel, "coat").1 - 0.25).abs() < 1.0e-4);
        assert!((medium_of(panel, "coat").0[0] - 0.1).abs() < 1.0e-4);
    }

    // The projected medium rows carry the edits and the edit affordance.
    let panel = ui
        .native_panel_mut::<MaterialLayerStackPanel>("material")
        .unwrap();
    let text = view_text(&panel.build().unwrap());
    assert!(text.contains("thickness=0.250 scattering=0.000 [+/-]"), "{text}");
}

#[test]
fn material_panel_inserts_a_neighbour_layer_and_reports_its_revision() {
    let mut ui = ui();
    ui.mount_native_panel("material", "Material", Box::new(panel()))
        .unwrap();

    // Insert below the coat: the new layer lands between coat and base and
    // copies the neighbour's optics, which is what "split this interface"
    // means while authoring.
    click(&mut ui, "material:layer:coat:insert-below");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["coat", "layer", "base"]);
        let inserted = stack.layer("layer").unwrap();
        assert_eq!(inserted.interface(), (1.0, 1.5));
        assert_eq!(inserted.medium(), ([0.1, 0.2, 0.3], 0.25));
        assert_eq!(inserted.surface(), surface(4, 11));
        assert_eq!(panel.workbench().selected_layer(), Some("layer"));
        assert_eq!(panel.workbench().revision(), 1);
        assert!(panel.workbench().is_dirty());
        assert_eq!(
            panel.status(),
            "inserted layer layer below coat (revision 1)"
        );
    }

    // Insert above the same neighbour: the id generator never reuses `layer`.
    click(&mut ui, "material:layer:coat:insert-above");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["layer-2", "coat", "layer", "base"]);
        assert_eq!(panel.workbench().selected_layer(), Some("layer-2"));
        assert_eq!(panel.workbench().revision(), 2);
        assert_eq!(
            panel.status(),
            "inserted layer layer-2 above coat (revision 2)"
        );
    }

    // Both inserts are ordinary edits: undo walks them back one at a time.
    ui.key(DesktopKey::Undo).unwrap();
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["coat", "layer", "base"]);
        assert_eq!(panel.workbench().revision(), 3);
    }
}

#[test]
fn material_panel_report_summarizes_the_revision_without_editing_it() {
    let mut ui = ui();
    ui.mount_native_panel("material", "Material", Box::new(panel()))
        .unwrap();

    click(&mut ui, "material:report");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let status = panel.status();
        assert!(status.starts_with("report: stack "), "{status}");
        for needle in [
            "rev=0",
            "layers=2",
            "film=three-channel",
            "validation=not run",
            "decision=",
            "admitted=",
            "hash=",
            "xml=",
        ] {
            assert!(status.contains(needle), "{needle} missing from {status}");
        }
        // Read-only: the report never touches the document, its dirty fence or
        // the recorded validation.
        assert_eq!(panel.workbench().revision(), 0);
        assert!(!panel.workbench().is_dirty());
        assert!(panel.validation().is_none());
    }

    // A later edit is reflected in the next report, and the report itself never
    // becomes an undo entry.
    click(&mut ui, "material:layer:coat:roughness-up");
    click(&mut ui, "material:report");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        assert!(panel.status().contains("rev=1"), "{}", panel.status());
        assert!(panel.status().contains("layers=2"), "{}", panel.status());
        ui.key(DesktopKey::Undo).unwrap();
    }
    let panel = ui
        .native_panel::<MaterialLayerStackPanel>("material")
        .unwrap();
    assert_eq!(panel.workbench().revision(), 2);
}

#[test]
fn material_panel_copies_a_layer_with_every_authored_parameter() {
    // Start from a stack whose top layer carries every advanced interface feature
    // the panel exposes, so a copy that falls back to any default is visible.
    let mut stack = two_layer_stack();
    for (parameter, value) in [
        (LayerParameter::InterfaceRoughness, LayerParameterValue::Scalar(0.42)),
        (LayerParameter::NormalVariance, LayerParameterValue::Scalar(0.17)),
        (LayerParameter::InterfaceAnisotropy, LayerParameterValue::Scalar(0.63)),
        (LayerParameter::InterfaceRotation, LayerParameterValue::Scalar(-0.85)),
        (LayerParameter::FilmIor, LayerParameterValue::Scalar(1.38)),
        (LayerParameter::FilmThickness, LayerParameterValue::Scalar(275.5)),
        (LayerParameter::GlintDensity, LayerParameterValue::Scalar(0.72)),
        (LayerParameter::GlintScale, LayerParameterValue::Scalar(0.31)),
        (LayerParameter::SheenWeight, LayerParameterValue::Scalar(0.55)),
        (LayerParameter::SheenRoughness, LayerParameterValue::Scalar(0.28)),
    ] {
        stack
            .set_parameter("coat", parameter, value)
            .expect("set coat parameter");
    }
    let mut ui = ui();
    ui.mount_native_panel(
        "material",
        "Material",
        Box::new(
            MaterialLayerStackPanel::from_layer_stack(stack, capable_profile(), template())
                .expect("panel from stack"),
        ),
    )
    .unwrap();

    click(&mut ui, "material:layer:coat:copy");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["layer", "coat", "base"]);
        assert_eq!(panel.workbench().selected_layer(), Some("layer"));
        assert_eq!(panel.workbench().revision(), 1);
        assert!(panel.workbench().is_dirty());
        assert_eq!(panel.status(), "copied layer coat to layer (revision 1)");

        // Every parameter, identity-bearing fields excluded, must match the source.
        for parameter in LayerParameter::ALL {
            if matches!(
                parameter,
                LayerParameter::SurfaceSchema | LayerParameter::SurfaceContentHash
            ) {
                continue;
            }
            assert_eq!(
                stack.parameter("layer", parameter).unwrap(),
                stack.parameter("coat", parameter).unwrap(),
                "copy differs at {parameter:?}"
            );
        }
        let source = stack.layer("coat").unwrap();
        let copy = stack.layer("layer").unwrap();
        assert_eq!(copy.surface(), source.surface());
        assert_eq!(copy.interface(), source.interface());
        assert_eq!(copy.medium(), source.medium());
        // The copy is a new layer with its own identity, so bindings and the
        // medium bridge keep pointing at the source.
        assert_ne!(
            copy.identity(),
            source.identity(),
            "a copy must not share the source identity"
        );
    }

    // One undo removes the whole copy.
    ui.key(DesktopKey::Undo).unwrap();
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let stack = panel.layer_stack().unwrap();
        let ids: Vec<_> = stack.layers().iter().map(LayerSpec::id).collect();
        assert_eq!(ids, ["coat", "base"]);
        assert_eq!(panel.workbench().revision(), 2);
    }
}

#[test]
fn material_panel_lists_the_shipped_preset_manifest() {
    let mut ui = ui();
    ui.mount_native_panel("material", "Material", Box::new(panel()))
        .unwrap();
    let revision = {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        panel.workbench().revision()
    };

    click(&mut ui, "material:presets");
    {
        let panel = ui
            .native_panel::<MaterialLayerStackPanel>("material")
            .unwrap();
        let status = panel.status();
        assert!(status.starts_with("presets: "), "status was '{status}'");
        for tag in [
            "automotive_paint",
            "brushed_metal",
            "frosted_glass",
            "car_paint_flakes",
            "skin_like",
            "snow",
        ] {
            assert!(status.contains(tag), "missing preset {tag} in '{status}'");
        }
        assert!(status.contains("layers="), "status was '{status}'");
        assert!(
            status.contains(&format!("manifest version {PRESET_MANIFEST_VERSION}")),
            "status was '{status}'"
        );
        // Listing is read-only: no revision, no dirty flag, no undo entry.
        assert_eq!(panel.workbench().revision(), revision);
        assert!(!panel.workbench().is_dirty());
    }
}

#[test]
fn material_panel_publish_keeps_the_previous_pair_when_a_write_fails() {
    let dir = Directory::new("rollback");
    let mut panel = smooth_panel_with_white_provider();
    panel.set_publish_dir(Some(dir.path().to_path_buf()));
    panel.validate().unwrap();
    let outcome = panel.publish();
    let _ = published(&panel, outcome);
    let first_xml = read_file(&dir.path().join("smooth").join(PUBLISH_XML_FILE));

    // A file squatting on the staging directory makes the package stage fail
    // before anything is swapped, so the previous package must survive intact.
    let staging = dir.path().join(".smooth.staging");
    fs::write(&staging, b"in the way").expect("squat the staging path");

    commit(
        &mut panel,
        "material:layer:coat:param:interface_roughness",
        ActionValue::float(0.35),
    );
    panel.validate().unwrap();
    let changed = panel.export_xml().unwrap();
    assert_ne!(changed, first_xml, "the edit must change the payload");

    let outcome = panel.publish();
    assert!(
        matches!(outcome, MaterialPublishOutcome::Failed { .. }),
        "expected a failure, got {outcome:?}"
    );
    assert!(
        panel.status().starts_with("publish failed: "),
        "status: {}",
        panel.status()
    );
    assert_eq!(
        read_file(&dir.path().join("smooth").join(PUBLISH_XML_FILE)),
        first_xml,
        "the previous xml must be restored"
    );
    assert_eq!(
        directory_entries(dir.path()),
        [".smooth.staging", "smooth"],
        "only the squatter and the previous package may remain"
    );
    assert_eq!(
        directory_entries(&dir.path().join("smooth")),
        ["publish.json", "stack.xml"],
        "the previous package must be complete"
    );
}

#[test]
fn material_panel_publish_manifest_records_the_spectral_mode() {
    let dir = Directory::new("spectral-manifest");
    let mut panel = smooth_panel_with_white_provider();
    panel.set_publish_dir(Some(dir.path().to_path_buf()));
    panel.event("material:spectral:spectral", &UiEvent::Activate).unwrap();
    panel.validate().unwrap();
    let outcome = panel.publish();
    let _ = published(&panel, outcome);
    let manifest = read_file(&dir.path().join("smooth").join(PUBLISH_MANIFEST_FILE));
    let manifest = Json::parse(&manifest);
    assert_eq!(manifest.get("film_spectrum").text(), "spectral");
    assert_eq!(manifest.get("medium_model").text(), "absorption_only");
}

#[test]
fn material_panel_deletes_a_layer_from_the_graph_view_and_keeps_the_neighbour() {
    let mut panel = panel();
    switch_to(&mut panel, MaterialPanelView::Graph);
    let revision = panel.workbench().revision();

    // No selection: reported, never an edit.
    panel
        .event("material:view:graph:delete", &UiEvent::Activate)
        .unwrap();
    assert_eq!(
        panel.status(),
        "error: select a layer in the graph view before deleting it"
    );
    assert_eq!(panel.workbench().revision(), revision);

    panel
        .event("material:view:graph:select:coat", &UiEvent::Activate)
        .unwrap();
    panel
        .event("material:view:graph:delete", &UiEvent::Activate)
        .unwrap();
    let stack = panel.layer_stack().unwrap();
    assert_eq!(
        stack.layers().iter().map(|layer| layer.id()).collect::<Vec<_>>(),
        ["base"]
    );
    assert_eq!(stack.layer_index("coat"), None);
    assert_eq!(panel.workbench().revision(), revision + 1);
    assert!(panel.workbench().is_dirty());
    // The neighbour stays selected so repeated deletes keep working.
    assert_eq!(
        panel.status(),
        format!("deleted layer coat, selected base (revision {})", revision + 1)
    );
    assert_eq!(
        panel.workbench().view(&panel.profile()).unwrap().selected_layer.as_deref(),
        Some("base")
    );
    // Still the graph view: deletion is an edit, not a view switch.
    assert_eq!(panel.view(), MaterialPanelView::Graph);

    // Undo restores the deleted layer.
    panel
        .event("material:undo", &UiEvent::Activate)
        .unwrap();
    let stack = panel.layer_stack().unwrap();
    assert_eq!(
        stack.layers().iter().map(|layer| layer.id()).collect::<Vec<_>>(),
        ["coat", "base"]
    );
}

#[test]
fn material_panel_refuses_to_empty_the_stack() {
    // A one-layer stack is the boundary: deleting it would leave no layer to
    // compile, so the panel reports the refusal and leaves the document alone.
    let mut panel = MaterialLayerStackPanel::from_layer_stack(
        one_layer_stack(),
        profile(&[]),
        template(),
    )
    .expect("panel from one-layer stack");
    switch_to(&mut panel, MaterialPanelView::Medium);
    let revision = panel.workbench().revision();
    let before = format!("{:?}", panel.layer_stack().unwrap());

    panel
        .event("material:view:medium:select:coat", &UiEvent::Activate)
        .unwrap();
    panel
        .event("material:view:medium:delete", &UiEvent::Activate)
        .unwrap();
    assert_eq!(
        panel.status(),
        "error: cannot delete layer coat: a stack keeps at least one layer"
    );
    assert_eq!(panel.workbench().revision(), revision);
    assert!(!panel.workbench().is_dirty());
    assert_eq!(format!("{:?}", panel.layer_stack().unwrap()), before);
}

#[test]
fn material_panel_reorders_from_the_medium_view_with_the_same_contract() {
    // Ordering is a stack property: the medium view exposes the same move, with
    // the same out-of-range reporting and the same identity-preserving edit.
    let mut panel = panel();
    switch_to(&mut panel, MaterialPanelView::Medium);
    let revision = panel.workbench().revision();

    panel
        .event("material:view:medium:up", &UiEvent::Activate)
        .unwrap();
    assert_eq!(panel.status(), "error: select a layer before moving it");
    assert_eq!(panel.workbench().revision(), revision);

    let coat_identity = panel
        .layer_stack()
        .unwrap()
        .layer("coat")
        .unwrap()
        .identity();
    panel
        .event("material:view:medium:select:coat", &UiEvent::Activate)
        .unwrap();
    panel
        .event("material:view:medium:down", &UiEvent::Activate)
        .unwrap();
    let stack = panel.layer_stack().unwrap();
    assert_eq!(
        stack.layers().iter().map(|layer| layer.id()).collect::<Vec<_>>(),
        ["base", "coat"]
    );
    // The move keeps the identity, so a state binding on the layer follows it.
    assert_eq!(stack.layer("coat").unwrap().identity(), coat_identity);
    assert_eq!(panel.workbench().revision(), revision + 1);
    assert_eq!(panel.view(), MaterialPanelView::Medium);
}

// ---------------------------------------------------------------------------
// Reading a published package back: the manifest is data, the stack is truth.
// ---------------------------------------------------------------------------

#[test]
fn material_panel_opens_the_package_it_published() {
    let dir = Directory::new("open");
    let mut panel = smooth_panel_with_white_provider();
    panel.set_publish_dir(Some(dir.path().to_path_buf()));
    panel.validate().unwrap();
    let expected_hash = panel
        .preview()
        .unwrap()
        .program
        .as_ref()
        .expect("admitted preview carries a program")
        .hash()
        .get();
    let expected_bytes = panel.export_xml().unwrap().len();
    assert!(matches!(
        panel.publish(),
        MaterialPublishOutcome::Published { .. }
    ));
    let package = dir.path().join("smooth");

    let summary = read_published_package(&package).expect("read the published package");
    assert_eq!(summary.material, "smooth");
    assert_eq!(summary.revision, 0);
    assert_eq!(summary.validation_status, "passed");
    assert_eq!(
        summary.film_spectrum,
        prism_render_material::spectral::FilmSpectrum::ThreeChannel.as_str()
    );
    assert_eq!(summary.medium_model, "absorption_only");
    assert_eq!(summary.program_hash, Some(expected_hash));
    assert_eq!(summary.xml_bytes, expected_bytes);
    // The recorded cost table is the manifest's own five resources, in order.
    assert_eq!(
        summary
            .recorded_costs
            .iter()
            .map(|(label, _)| label.as_str())
            .collect::<Vec<_>>(),
        super::material_panel::LAYERED_COST_RESOURCES
            .iter()
            .map(|(label, _)| *label)
            .collect::<Vec<_>>()
    );
    assert!(summary
        .recorded_costs
        .iter()
        .all(|(_, raw)| raw.starts_with('{')));

    // A fresh panel opens the package and re-derives the recorded hash.
    let mut fresh = smooth_panel_with_white_provider();
    fresh.set_publish_dir(Some(package.clone()));
    fresh
        .event(OPEN_PACKAGE_KEY, &UiEvent::Activate)
        .unwrap();
    assert_eq!(
        fresh.status(),
        format!(
            "opened package smooth rev 0 (hash ok; recorded costs: {})",
            summary
                .recorded_costs
                .iter()
                .map(|(label, _)| label.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    );
    assert_eq!(fresh.workbench().revision(), 0);
    assert!(!fresh.fenced());
    assert!(fresh.validation().is_none());
    assert_eq!(fresh.publish_dir(), Some(package.as_path()));
}

#[test]
fn material_panel_rejects_a_package_that_does_not_match_its_manifest() {
    let dir = Directory::new("open-mismatch");
    let mut panel = smooth_panel_with_white_provider();
    panel.set_publish_dir(Some(dir.path().to_path_buf()));
    panel.validate().unwrap();
    assert!(matches!(
        panel.publish(),
        MaterialPublishOutcome::Published { .. }
    ));
    let package = dir.path().join("smooth");
    let xml_path = package.join(PUBLISH_XML_FILE);

    // A stack that grew after packaging must not pass the byte-length check.
    let original = read_file(&xml_path);
    let mut extended = original.clone();
    extended.push('\n');
    fs::write(&xml_path, extended).expect("extend stack.xml");
    let error = read_published_package(&package).expect_err("byte length must be checked");
    assert!(
        error.contains("declares"),
        "the mismatch must name the manifest claim, got: {error}"
    );
    fs::write(&xml_path, original).expect("restore stack.xml");

    // A field named twice is ambiguous, not "first one wins".
    let manifest_path = package.join(PUBLISH_MANIFEST_FILE);
    let manifest = read_file(&manifest_path);
    let duplicated = manifest.replace(
        "  \"revision\": 0,\n",
        "  \"revision\": 0,\n  \"revision\": 7,\n",
    );
    fs::write(&manifest_path, duplicated).expect("duplicate a manifest field");
    let error = read_published_package(&package).expect_err("duplicate fields are ambiguous");
    assert!(
        error.contains("more than once"),
        "the reader must refuse an ambiguous manifest, got: {error}"
    );

    // An unsupported version is refused before any field is trusted.
    let manifest = read_file(&manifest_path).replace("\"version\": 1", "\"version\": 9");
    fs::write(&manifest_path, manifest).expect("bump the manifest version");
    let error = read_published_package(&package).expect_err("unknown versions are refused");
    assert!(
        error.contains("unsupported publish manifest version 9"),
        "the reader must name the refused version, got: {error}"
    );
}

#[test]
fn material_panel_reads_a_reformatted_manifest_without_trusting_layout() {
    let dir = Directory::new("open-layout");
    let mut panel = smooth_panel_with_white_provider();
    panel.set_publish_dir(Some(dir.path().to_path_buf()));
    panel.validate().unwrap();
    assert!(matches!(
        panel.publish(),
        MaterialPublishOutcome::Published { .. }
    ));
    let package = dir.path().join("smooth");
    let manifest_path = package.join(PUBLISH_MANIFEST_FILE);
    let baseline = read_published_package(&package).expect("read the published package");

    // A manifest re-serialised onto one line must still parse: the reader
    // tracks nesting, it does not rely on the writer's line breaks.
    let compact = read_file(&manifest_path)
        .lines()
        .map(str::trim)
        .collect::<Vec<_>>()
        .join(" ");
    fs::write(&manifest_path, &compact).expect("compact the manifest");
    let summary = read_published_package(&package).expect("one-line manifest parses");
    assert_eq!(summary, baseline);

    // A nested member may not shadow a top-level field, even when it reuses the
    // name: `layered_costs` carries resource labels as keys.
    let shadowed = compact.replace(
        "\"layered_costs\": {",
        "\"layered_costs\": { \"revision\": 7, \"material\": \"shadow\",",
    );
    fs::write(&manifest_path, &shadowed).expect("nest a shadowing field");
    let summary = read_published_package(&package).expect("nested members are recorded, not flattened");
    assert_eq!(summary.revision, 0);
    assert_eq!(summary.material, "smooth");
    // The injected members are namespaced under the cost table, so they appear
    // as recorded costs and never as top-level fields.
    assert!(summary
        .recorded_costs
        .iter()
        .any(|(label, value)| label == "revision" && value == "7"));
    assert!(summary
        .recorded_costs
        .iter()
        .any(|(label, value)| label == "material" && value == "shadow"));

    // A truncated manifest is an error, not a partial package.
    let truncated = compact.trim_end_matches('}').trim_end_matches(' ').to_owned();
    fs::write(&manifest_path, &truncated).expect("truncate the manifest");
    let error = read_published_package(&package).expect_err("truncated manifests are refused");
    assert!(
        error.contains("not closed") || error.contains("missing"),
        "the reader must refuse a truncated manifest, got: {error}"
    );
}
