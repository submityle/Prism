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
    assert!(text.contains(
        "preview: version=1 decision=Admitted strategy=KeepAuthored admitted=true blocked=false"
    ));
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
