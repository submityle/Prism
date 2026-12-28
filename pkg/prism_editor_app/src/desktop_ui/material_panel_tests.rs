//! Headless behavior of the native material layer-stack panel.
use super::*;
use prism_render_material::{ClosureSchemaId, OpticalBudget};
use prism_render_material_authoring::compile_report::{CompileCapability, CompileReportProfile};
use prism_render_material_authoring::{
    LayerParameter, LayerParameterValue, LayerSpec, LayerStack, LayerStackWorkbench,
    SurfaceIdentity,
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
