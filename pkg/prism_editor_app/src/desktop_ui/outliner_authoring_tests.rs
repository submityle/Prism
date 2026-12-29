//! Retained-layout row authoring regressions. No window/GPU acceptance implied.

use super::outliner_authoring::RowOperation;
use super::*;
use alloc::sync::Arc;
use core::any::TypeId;
use core::sync::atomic::{AtomicUsize, Ordering};
use prism_editor_panels::{OutlinerId, OutlinerNode};
use prism_reflect::{Reflect, TypeRegistry};

use crate::{ControllerLimits, ControllerObjectDuplicator};

#[derive(Clone, Debug, PartialEq, Reflect)]
struct RowModel {
    label: String,
}

fn id(raw: u128) -> OutlinerId {
    OutlinerId::from_raw(raw)
}

fn fixture(limits: ControllerLimits, policy: Option<bool>) -> EditorDesktopUi {
    fixture_with_hidden_child(limits, policy, false)
}

fn fixture_with_hidden_child(
    limits: ControllerLimits,
    policy: Option<bool>,
    hidden: bool,
) -> EditorDesktopUi {
    fixture_with_policies(limits, [policy; 2], hidden)
}

fn fixture_with_policies(
    limits: ControllerLimits,
    policies: [Option<bool>; 2],
    hidden: bool,
) -> EditorDesktopUi {
    let mut controller = EditorController::with_limits(limits);
    for (object, policy) in [1, 2].into_iter().zip(policies) {
        let mut registry = TypeRegistry::new();
        registry.register::<RowModel>();
        if let Some(fail) = policy {
            registry.get_mut(TypeId::of::<RowModel>()).unwrap().insert(
                ControllerObjectDuplicator::new(move |_, root, _| {
                    if fail {
                        Err("copy policy rejected candidate".into())
                    } else {
                        Ok(root.reflect_clone())
                    }
                }),
            );
        }
        controller
            .register_object(
                SelectionItem::entity(object),
                Box::new(RowModel {
                    label: format!("model {object}"),
                }),
                registry,
            )
            .unwrap();
    }
    // Two aliases for object 1 have intentionally identical labels. Only row 2
    // owns descendants; choosing row 4 must never copy/move that other subtree.
    for (raw, parent, object, label) in [
        (1, None, None, "Source group"),
        (2, Some(1), Some(1), "Alias"),
        (3, Some(2), Some(2), "Child"),
        (4, None, Some(1), "Alias"),
        (5, None, None, "Destination"),
        (6, Some(2), None, "Empty group"),
    ] {
        let mut row = OutlinerNode::new(id(raw), parent.map(id), label);
        if hidden && raw == 6 {
            row.set_visible(false);
        }
        if let Some(object) = object {
            row.set_selection(SelectionItem::entity(object));
        }
        controller.register_outliner_node(row).unwrap();
    }
    EditorDesktopUi::new(controller).unwrap()
}

fn ui() -> EditorDesktopUi {
    fixture(ControllerLimits::default(), Some(false))
}

fn hit(ui: &EditorDesktopUi, target: &str) -> Rect {
    let rect = ui
        .hits
        .iter()
        .find(|hit| hit.target == target)
        .unwrap_or_else(|| panic!("missing target {target}"))
        .rect;
    assert!(
        rect.size.width > 0.0 && rect.size.height > 0.0,
        "clipped {target}: {rect:?}"
    );
    rect
}

fn click_mode(
    ui: &mut EditorDesktopUi,
    target: &str,
    mode: SelectionMode,
) -> Result<bool, DesktopUiError> {
    let rect = hit(ui, target);
    // Row labels, not disclosure arrows; also works for the toolbar buttons.
    ui.click(
        rect.left() + rect.size.width * 0.75,
        rect.top() + rect.size.height * 0.5,
        mode,
    )
}

fn click(ui: &mut EditorDesktopUi, target: &str) -> bool {
    click_mode(ui, target, SelectionMode::Replace).unwrap()
}

fn row(ui: &mut EditorDesktopUi, raw: u128) {
    assert!(click(ui, &format!("outliner:{raw}")));
    assert_eq!(ui.outliner_authoring.active, Some(id(raw)));
}

fn operation(ui: &mut EditorDesktopUi, operation: RowOperation) -> Result<bool, DesktopUiError> {
    let target = match operation {
        RowOperation::Duplicate => "outliner-authoring:duplicate",
        RowOperation::BeginMove => "outliner-authoring:move",
        RowOperation::ToRoot => "outliner-authoring:root",
        RowOperation::ConfirmMove => "outliner-authoring:confirm",
        RowOperation::CancelMove => "outliner-authoring:cancel",
    };
    click_mode(ui, target, SelectionMode::Replace)
}

#[derive(Debug, PartialEq)]
struct Snapshot {
    rows: Vec<OutlinerNode>,
    objects: Vec<(SelectionItem, String)>,
    selection: prism_editor_core::Selection,
    anchor: Option<OutlinerId>,
    history: (usize, usize),
    revision: u64,
    model_revision: u64,
    shape_revision: u64,
}

fn snapshot(ui: &EditorDesktopUi) -> Snapshot {
    Snapshot {
        rows: ui.controller.document_outliner_nodes().to_vec(),
        objects: ui
            .controller
            .document_objects()
            .map(|(item, root, _)| {
                (
                    item.clone(),
                    reflect_path(root, &ParsedPath::parse(".label").unwrap())
                        .unwrap()
                        .downcast_ref::<String>()
                        .unwrap()
                        .clone(),
                )
            })
            .collect(),
        selection: ui.controller.selection().clone(),
        anchor: ui.controller.outliner_anchor(),
        history: ui.controller.document_history_lengths(),
        revision: ui.controller.revision(),
        model_revision: ui.controller.model_revision(),
        shape_revision: ui.controller.shape_revision(),
    }
}

fn glyphs(ui: &EditorDesktopUi) -> Vec<String> {
    ui.draw_list()
        .commands()
        .iter()
        .filter_map(|cmd| match cmd {
            DrawCommand::Glyph(glyph) => Some(ui.draw_list().text(glyph.text).to_owned()),
            _ => None,
        })
        .collect()
}

#[test]
fn exact_alias_row_drives_duplicate_not_the_first_object_alias() {
    let mut ui = ui();
    row(&mut ui, 4);
    assert_eq!(ui.controller.selected_outliner(), Some(id(2)));
    assert_eq!(ui.controller.outliner_anchor(), Some(id(4)));
    assert!(operation(&mut ui, RowOperation::Duplicate).unwrap());
    assert_eq!(ui.controller.document_objects().len(), 3);
    let rows = ui.controller.document_outliner_nodes();
    assert_eq!(rows.len(), 7);
    let copy = rows.iter().find(|row| row.id().raw() > 6).unwrap();
    assert_eq!(copy.parent(), None);
    assert_eq!(copy.label(), "Alias");
    assert_ne!(copy.selection(), Some(&SelectionItem::entity(1)));
    assert_eq!(
        ui.controller.outliner().node(id(2)).unwrap().children(),
        &[id(3), id(6)]
    );
    assert!(ui.outliner_authoring.active.is_none());
    assert_eq!(ui.controller.document_history_lengths(), (1, 0));
    ui.execute(EditorAction::Undo).unwrap();
    assert_eq!(ui.controller.document_objects().len(), 2);
    assert_eq!(ui.controller.document_outliner_nodes().len(), 6);
    ui.execute(EditorAction::Redo).unwrap();
    assert_eq!(ui.controller.document_outliner_nodes().len(), 7);
}

#[test]
fn duplicate_group_includes_hidden_and_collapsed_descendants_and_undoes_once() {
    let mut ui = fixture_with_hidden_child(ControllerLimits::default(), Some(false), true);
    assert!(!ui.hits.iter().any(|hit| hit.target == "outliner:6"));
    // A disclosure click must not acquire an authoring source row.
    assert!(click(&mut ui, "outliner-disclosure:1"));
    assert!(ui.outliner_authoring.active.is_none());
    row(&mut ui, 1);
    assert!(ui.controller.selection().items().is_empty());
    assert!(operation(&mut ui, RowOperation::Duplicate).unwrap());
    assert_eq!(ui.controller.document_objects().len(), 4);
    assert_eq!(ui.controller.document_outliner_nodes().len(), 10);
    assert_eq!(
        ui.controller
            .document_outliner_nodes()
            .iter()
            .filter(|row| !row.is_visible())
            .count(),
        2
    );
    assert_eq!(ui.controller.document_history_lengths(), (1, 0));
    ui.execute(EditorAction::Undo).unwrap();
    assert_eq!(ui.controller.document_outliner_nodes().len(), 6);
    assert!(ui
        .controller
        .outliner()
        .node(id(1))
        .unwrap()
        .children()
        .contains(&id(2)));
}

#[test]
fn modifier_object_selection_never_expands_authoring_to_all_selected_rows_or_aliases() {
    let mut ui = ui();
    row(&mut ui, 3);
    assert!(click_mode(&mut ui, "outliner:4", SelectionMode::Add).unwrap());
    assert_eq!(ui.controller.selection().items().len(), 2);
    assert_eq!(ui.outliner_authoring.active, Some(id(4)));
    assert!(operation(&mut ui, RowOperation::Duplicate).unwrap());
    assert_eq!(ui.controller.document_objects().len(), 3);
    assert_eq!(ui.controller.document_outliner_nodes().len(), 7);

    let mut ui = self::ui();
    row(&mut ui, 3);
    assert!(click_mode(&mut ui, "outliner:4", SelectionMode::Extend).unwrap());
    assert_eq!(ui.controller.selection().items().len(), 2);
    assert!(operation(&mut ui, RowOperation::BeginMove).unwrap());
    row(&mut ui, 5);
    assert!(operation(&mut ui, RowOperation::ConfirmMove).unwrap());
    assert_eq!(
        ui.controller.outliner().node(id(4)).unwrap().parent(),
        Some(id(5))
    );
    assert_eq!(
        ui.controller.outliner().node(id(3)).unwrap().parent(),
        Some(id(2))
    );
}

#[test]
fn move_pins_source_and_destination_group_without_changing_selection_or_object_roots() {
    let mut ui = ui();
    row(&mut ui, 4);
    let before = snapshot(&ui);
    assert!(operation(&mut ui, RowOperation::BeginMove).unwrap());
    assert!(!ui.row_operation_enabled(RowOperation::ConfirmMove));
    assert!(glyphs(&ui)
        .iter()
        .any(|text| text.contains("click destination row")));
    row(&mut ui, 5);
    assert_eq!(snapshot(&ui), before);
    assert!(ui.row_operation_enabled(RowOperation::ConfirmMove));
    assert!(glyphs(&ui)
        .iter()
        .any(|text| text.contains("Alias [4]") && text.contains("Destination [5]")));
    assert!(operation(&mut ui, RowOperation::ConfirmMove).unwrap());
    assert_eq!(
        ui.controller.outliner().node(id(4)).unwrap().parent(),
        Some(id(5))
    );
    assert_eq!(
        ui.controller.outliner().node(id(2)).unwrap().parent(),
        Some(id(1))
    );
    assert_eq!(ui.controller.selection(), &before.selection);
    assert_eq!(snapshot(&ui).objects, before.objects);
    assert_eq!(ui.controller.document_history_lengths(), (1, 0));
    assert_eq!(ui.outliner_authoring.active, Some(id(4)));
    ui.execute(EditorAction::Undo).unwrap();
    assert!(ui.outliner_authoring.active.is_none());
    assert_eq!(ui.controller.outliner().node(id(4)).unwrap().parent(), None);
    ui.execute(EditorAction::Redo).unwrap();
    assert_eq!(
        ui.controller.outliner().node(id(4)).unwrap().parent(),
        Some(id(5))
    );
    row(&mut ui, 4);
    assert!(operation(&mut ui, RowOperation::ToRoot).unwrap());
    assert_eq!(ui.controller.outliner().node(id(4)).unwrap().parent(), None);
}

#[test]
fn cycle_destination_is_disabled_cancel_and_escape_restore_exact_source_without_history() {
    let mut ui = ui();
    row(&mut ui, 2);
    let before = snapshot(&ui);
    assert!(operation(&mut ui, RowOperation::BeginMove).unwrap());
    for destination in [2, 3, 6] {
        row(&mut ui, destination);
        assert!(!ui.row_operation_enabled(RowOperation::ConfirmMove));
        assert!(!operation(&mut ui, RowOperation::ConfirmMove).unwrap());
        assert_eq!(snapshot(&ui), before);
    }
    assert!(operation(&mut ui, RowOperation::CancelMove).unwrap());
    assert_eq!(ui.outliner_authoring.active, Some(id(2)));
    assert_eq!(snapshot(&ui), before);
    assert!(operation(&mut ui, RowOperation::BeginMove).unwrap());
    row(&mut ui, 5);
    assert!(ui.key(DesktopKey::Escape).unwrap());
    assert_eq!(ui.outliner_authoring.active, Some(id(2)));
    assert_eq!(snapshot(&ui), before);
}

#[test]
fn unsupported_policy_and_absent_row_disable_controls_without_guessing_an_object_alias() {
    let mut ui = fixture(ControllerLimits::default(), None);
    let before = snapshot(&ui);
    for operation in [
        RowOperation::Duplicate,
        RowOperation::BeginMove,
        RowOperation::ToRoot,
    ] {
        assert!(!ui.row_operation_enabled(operation));
        assert!(!self::operation(&mut ui, operation).unwrap());
    }
    assert_eq!(snapshot(&ui), before);
    row(&mut ui, 4);
    let before = snapshot(&ui);
    assert!(!ui.row_operation_enabled(RowOperation::Duplicate));
    assert!(!operation(&mut ui, RowOperation::Duplicate).unwrap());
    assert_eq!(snapshot(&ui), before);
    assert!(ui.row_operation_enabled(RowOperation::BeginMove));
    // An external object selection (including the same primary) clears row
    // provenance. Its controller anchor is not an authoring fallback.
    ui.controller_mut()
        .select(SelectionItem::entity(1))
        .unwrap();
    ui.refresh().unwrap();
    assert_eq!(ui.controller.outliner_anchor(), Some(id(2)));
    assert!(ui.outliner_authoring.active.is_none());
    assert!(!ui.row_operation_enabled(RowOperation::BeginMove));
}

#[test]
fn capability_query_borrows_typed_and_dynamic_roots_without_running_copy_policy() {
    let calls = Arc::new(AtomicUsize::new(0));
    for dynamic in [false, true] {
        let mut controller = EditorController::new();
        let mut registry = TypeRegistry::new();
        registry.register::<RowModel>();
        let callback_calls = Arc::clone(&calls);
        registry.get_mut(TypeId::of::<RowModel>()).unwrap().insert(
            ControllerObjectDuplicator::new(move |_, _, _| {
                callback_calls.fetch_add(1, Ordering::Relaxed);
                Err("capability checks must not prepare a copy".into())
            }),
        );
        let model = RowModel {
            label: "capability".into(),
        };
        let root: Box<dyn Reflect> = if dynamic {
            model.reflect_clone()
        } else {
            Box::new(model)
        };
        assert_eq!(root.downcast_ref::<RowModel>().is_none(), dynamic);
        controller
            .register_object(SelectionItem::entity(1), root, registry)
            .unwrap();
        let before = (
            controller.revision(),
            controller.model_revision(),
            controller.shape_revision(),
            controller.document_history_lengths(),
        );
        for _ in 0..3 {
            assert!(controller
                .object_supports_duplication(&SelectionItem::entity(1))
                .unwrap());
        }
        assert!(matches!(
            controller.object_supports_duplication(&SelectionItem::entity(99)),
            Err(ControllerError::MissingObject(item)) if item == SelectionItem::entity(99)
        ));
        assert_eq!(
            (
                controller.revision(),
                controller.model_revision(),
                controller.shape_revision(),
                controller.document_history_lengths(),
            ),
            before
        );
    }
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
fn scoped_capability_uses_each_objects_registry_and_ignores_unrelated_unsupported_objects() {
    // Identical root schemas deliberately carry different per-object policies.
    let mut ui = fixture_with_policies(ControllerLimits::default(), [Some(false), None], false);
    assert!(ui
        .controller
        .object_supports_duplication(&SelectionItem::entity(1))
        .unwrap());
    assert!(!ui
        .controller
        .object_supports_duplication(&SelectionItem::entity(2))
        .unwrap());
    row(&mut ui, 4);
    let before = snapshot(&ui);
    assert!(ui.row_operation_enabled(RowOperation::Duplicate));
    assert_eq!(snapshot(&ui), before);
    // The other alias owns an unsupported descendant, even when collapsed.
    row(&mut ui, 2);
    assert!(click(&mut ui, "outliner-disclosure:2"));
    let before = snapshot(&ui);
    assert!(!ui.row_operation_enabled(RowOperation::Duplicate));
    assert!(!operation(&mut ui, RowOperation::Duplicate).unwrap());
    assert_eq!(snapshot(&ui), before);
    row(&mut ui, 1);
    assert!(!ui.row_operation_enabled(RowOperation::Duplicate));
    // A group with no object descendants needs no object copy policy at all.
    row(&mut ui, 5);
    assert!(ui.row_operation_enabled(RowOperation::Duplicate));
    row(&mut ui, 4);
    assert!(operation(&mut ui, RowOperation::Duplicate).unwrap());
    assert_eq!(ui.controller.document_objects().len(), 3);
    assert_eq!(ui.controller.document_outliner_nodes().len(), 7);
    ui.execute(EditorAction::Undo).unwrap();
    assert_eq!(ui.controller.document_objects().len(), 2);
}

#[test]
fn policy_failure_retains_every_document_component_and_explicit_row() {
    let mut ui = fixture(ControllerLimits::default(), Some(true));
    row(&mut ui, 4);
    let before = snapshot(&ui);
    assert!(ui.row_operation_enabled(RowOperation::Duplicate));
    assert!(operation(&mut ui, RowOperation::Duplicate).is_err());
    assert_eq!(snapshot(&ui), before);
    assert_eq!(ui.outliner_authoring.active, Some(id(4)));
    assert!(ui
        .error_message()
        .unwrap()
        .contains("copy policy rejected candidate"));
}

#[test]
fn reparent_depth_failure_keeps_pinned_source_destination_selection_and_history() {
    let mut ui = fixture(
        ControllerLimits {
            max_outliner_depth: 2,
            ..ControllerLimits::default()
        },
        Some(false),
    );
    // Group grandchildren already reach depth 2. Moving below a separate root
    // would put them at depth 3; the controller must reject before publication.
    row(&mut ui, 1);
    let before_group = snapshot(&ui);
    assert!(operation(&mut ui, RowOperation::BeginMove).unwrap());
    row(&mut ui, 4);
    assert!(ui.row_operation_enabled(RowOperation::ConfirmMove));
    assert!(operation(&mut ui, RowOperation::ConfirmMove).is_err());
    assert_eq!(snapshot(&ui), before_group);
    assert_eq!(ui.outliner_authoring.active, Some(id(4)));
    assert!(ui.outliner_authoring.moving.is_some());
}

#[test]
fn noop_reparent_preserves_redo_and_reports_only_real_ui_state_changes() {
    let mut ui = ui();
    row(&mut ui, 4);
    assert!(operation(&mut ui, RowOperation::Duplicate).unwrap());
    ui.execute(EditorAction::Undo).unwrap();
    // Row 5 is already the final root: moving it to root is a document no-op.
    row(&mut ui, 5);
    let before = snapshot(&ui);
    assert_eq!(before.history, (0, 1));
    assert!(!operation(&mut ui, RowOperation::ToRoot).unwrap());
    assert_eq!(snapshot(&ui), before);
    assert!(operation(&mut ui, RowOperation::BeginMove).unwrap());
    assert!(operation(&mut ui, RowOperation::ToRoot).unwrap());
    assert_eq!(snapshot(&ui), before);
    assert!(ui.outliner_authoring.moving.is_none());
    assert_eq!(ui.outliner_authoring.active, Some(id(5)));
    assert!(operation(&mut ui, RowOperation::BeginMove).unwrap());
    row(&mut ui, 5);
    assert!(!operation(&mut ui, RowOperation::ConfirmMove).unwrap());
    assert_eq!(snapshot(&ui), before);
    assert!(operation(&mut ui, RowOperation::CancelMove).unwrap());
    // Row 6 is already the final child of row 2: a valid destination that is a
    // document no-op must still finish the UI's two-step move and retain redo.
    row(&mut ui, 6);
    let before = snapshot(&ui);
    assert!(operation(&mut ui, RowOperation::BeginMove).unwrap());
    row(&mut ui, 2);
    assert!(ui.row_operation_enabled(RowOperation::ConfirmMove));
    assert!(operation(&mut ui, RowOperation::ConfirmMove).unwrap());
    assert_eq!(snapshot(&ui), before);
    assert!(ui.outliner_authoring.moving.is_none());
    assert_eq!(ui.outliner_authoring.active, Some(id(6)));
    ui.execute(EditorAction::Redo).unwrap();
    assert_eq!(ui.controller.document_outliner_nodes().len(), 7);
}

#[test]
fn draft_and_ime_disabled_clicks_do_not_blur_or_mutate_and_destination_picking_is_fenced() {
    let mut ui = ui();
    row(&mut ui, 4);
    assert!(click(&mut ui, "field:.label"));
    ui.text("pending").unwrap();
    ui.preedit("输入").unwrap();
    let draft = ui.focus.clone();
    let before = snapshot(&ui);
    for operation in [
        RowOperation::Duplicate,
        RowOperation::BeginMove,
        RowOperation::ToRoot,
    ] {
        assert!(!ui.row_operation_enabled(operation));
        assert!(self::operation(&mut ui, operation).is_err());
        assert_eq!(ui.focus, draft);
        assert_eq!(snapshot(&ui), before);
    }
    assert!(ui.key(DesktopKey::Escape).unwrap());
    assert!(operation(&mut ui, RowOperation::BeginMove).unwrap());
    // Inspector is still usable, but acquiring a draft cannot make a pending
    // reparent silently discard that draft through a destination row click.
    assert!(click(&mut ui, "field:.label"));
    ui.text("another draft").unwrap();
    ui.preedit("组合").unwrap();
    let draft = ui.focus.clone();
    assert!(click_mode(&mut ui, "outliner:5", SelectionMode::Replace).is_err());
    assert_eq!(ui.focus, draft);
    assert_eq!(snapshot(&ui), before);
    assert!(ui.outliner_authoring.moving.is_some());
}

#[cfg(feature = "desktop")]
#[test]
fn active_controller_gesture_rejects_control_and_group_focus_without_mutation() {
    let mut ui = ui();
    row(&mut ui, 4);
    ui.controller.begin_edit().unwrap();
    ui.invalidated = true;
    ui.refresh().unwrap();
    let before = snapshot(&ui);
    assert!(!ui.row_operation_enabled(RowOperation::Duplicate));
    assert!(operation(&mut ui, RowOperation::Duplicate).is_err());
    assert!(click_mode(&mut ui, "outliner:5", SelectionMode::Replace).is_err());
    assert_eq!(snapshot(&ui), before);
    assert_eq!(ui.outliner_authoring.active, Some(id(4)));
    ui.controller.end_edit();
    ui.invalidated = true;
    ui.refresh().unwrap();
    assert!(ui.row_operation_enabled(RowOperation::Duplicate));
}

#[test]
fn stale_bound_button_and_row_clicks_never_retarget_after_external_changes() {
    let mut ui = ui();
    row(&mut ui, 4);
    let button = hit(&ui, "outliner-authoring:duplicate");
    let old_row = hit(&ui, "outliner:4");
    ui.controller_mut()
        .select(SelectionItem::entity(2))
        .unwrap();
    let before = snapshot(&ui);
    ui.click(
        button.left() + button.size.width * 0.5,
        button.top() + button.size.height * 0.5,
        SelectionMode::Replace,
    )
    .unwrap();
    assert_eq!(snapshot(&ui), before);
    assert!(ui.outliner_authoring.active.is_none());
    // No explicit row selection is inferred during the refresh above.
    assert!(!ui.row_operation_enabled(RowOperation::Duplicate));
    ui.controller_mut()
        .execute(EditorAction::ToggleOutlinerExpansion { node: id(1) })
        .unwrap();
    let before = snapshot(&ui);
    ui.click(
        old_row.left() + old_row.size.width * 0.75,
        old_row.top() + old_row.size.height * 0.5,
        SelectionMode::Replace,
    )
    .unwrap();
    assert_eq!(snapshot(&ui), before);
    assert!(ui.outliner_authoring.active.is_none());
}

#[test]
fn intervening_edit_or_shape_change_cancels_destination_mode_and_cannot_reuse_bound_confirm() {
    let mut ui = ui();
    row(&mut ui, 4);
    assert!(operation(&mut ui, RowOperation::BeginMove).unwrap());
    row(&mut ui, 5);
    let confirm = hit(&ui, "outliner-authoring:confirm");
    // Mutate internally to cover revision fencing independently of the public
    // controller_mut provenance reset.
    ui.controller
        .execute(EditorAction::EditInspectorField {
            path: prism_editor_reflect::FieldPath::parse(".label").unwrap(),
            value: ActionValue::text("changed externally").unwrap(),
        })
        .unwrap();
    let before = snapshot(&ui);
    ui.click(
        confirm.left() + confirm.size.width * 0.5,
        confirm.top() + confirm.size.height * 0.5,
        SelectionMode::Replace,
    )
    .unwrap();
    assert_eq!(snapshot(&ui), before);
    assert!(ui.outliner_authoring.moving.is_none());
    row(&mut ui, 4);
    assert!(operation(&mut ui, RowOperation::BeginMove).unwrap());
    row(&mut ui, 5);
    ui.controller
        .delete_objects(&[SelectionItem::entity(1)])
        .unwrap();
    ui.refresh().unwrap();
    assert!(ui.outliner_authoring.moving.is_none());
    assert!(ui.outliner_authoring.active.is_none());
}
