//! Generic row-only authoring shares the atomic scalar/structure timeline.

extern crate alloc;

use alloc::sync::Arc;
use core::any::{type_name, Any};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;

use prism_editor_app::{
    ControllerAuthoringCommand, ControllerDocumentBudget, ControllerError, ControllerFieldEdit,
    ControllerLimits, ControllerObject, EditorController,
};
use prism_editor_core::{Selection, SelectionItem};
use prism_editor_panels::{OutlinerError, OutlinerId, OutlinerNode};
use prism_editor_reflect::FieldPath;
use prism_editor_ui::{ActionValue, EditorAction, SelectionMode};
use prism_reflect::{Reflect, ReflectMut, ReflectRef, TypeInfo, TypeRegistry, ValueInfo};

#[derive(Reflect)]
struct Model {
    value: i32,
    payload: Vec<u8>,
}

fn item(id: u128) -> SelectionItem {
    SelectionItem::entity(id)
}

fn id(raw: u128) -> OutlinerId {
    OutlinerId::from_raw(raw)
}

fn row(raw: u128, parent: Option<u128>, selected: Option<u128>) -> OutlinerNode {
    let mut row = OutlinerNode::new(id(raw), parent.map(id), format!("row {raw}"));
    if let Some(selected) = selected {
        row.set_selection(item(selected));
    }
    row
}

fn object(raw: u128, parent: Option<u128>) -> ControllerObject {
    let mut registry = TypeRegistry::new();
    registry.register::<Model>();
    ControllerObject {
        item: item(raw),
        root: Box::new(Model {
            value: 1,
            payload: vec![7; 64],
        }),
        registry,
        row: row(raw, parent, Some(raw)),
    }
}

fn bootstrap(c: &mut EditorController, raw: u128, parent: Option<u128>) {
    let object = object(raw, parent);
    c.register_object(object.item, object.root, object.registry)
        .unwrap();
    c.register_outliner_node(object.row).unwrap();
}

fn ids(c: &EditorController) -> Vec<u128> {
    c.document_outliner_nodes()
        .iter()
        .map(|row| row.id().raw())
        .collect()
}

fn children(c: &EditorController, parent: u128) -> Vec<u128> {
    c.outliner()
        .node(id(parent))
        .unwrap()
        .children()
        .iter()
        .map(|id| id.raw())
        .collect()
}

fn root(c: &EditorController, raw: u128) -> &Model {
    c.object_root(&item(raw))
        .unwrap()
        .downcast_ref::<Model>()
        .unwrap()
}

fn select(c: &mut EditorController, raw: u128, mode: SelectionMode) {
    c.execute(EditorAction::SelectOutliner {
        node: id(raw),
        mode,
    })
    .unwrap();
}

fn edit(raw: u128, value: i64) -> ControllerFieldEdit {
    ControllerFieldEdit {
        item: item(raw),
        path: FieldPath::parse("value").unwrap(),
        value: ActionValue::integer(value),
    }
}

fn apply(c: &mut EditorController, raw: u128, value: i64) {
    let prepared = c.prepare_edits(vec![edit(raw, value)]).unwrap();
    c.commit_edits(prepared).unwrap();
}

#[derive(Debug, PartialEq)]
struct Snapshot {
    revisions: (u64, u64, u64),
    history: (usize, usize),
    rows: Vec<OutlinerNode>,
    selection: Selection,
    objects: Vec<(SelectionItem, i32, Vec<u8>, usize, usize)>,
    identity: Option<(SelectionItem, OutlinerId)>,
    dirty: bool,
}

fn snapshot(c: &EditorController) -> Snapshot {
    Snapshot {
        revisions: (c.revision(), c.model_revision(), c.shape_revision()),
        history: c.document_history_lengths(),
        rows: c.document_outliner_nodes().to_vec(),
        selection: c.selection().clone(),
        objects: c
            .document_objects()
            .map(|(item, root, _)| {
                let model = root.downcast_ref::<Model>().unwrap();
                (
                    item.clone(),
                    model.value,
                    model.payload.clone(),
                    core::ptr::from_ref(model).addr(),
                    model.payload.as_ptr().addr(),
                )
            })
            .collect(),
        identity: c.next_entity_identity().ok(),
        dirty: c.is_dirty(),
    }
}

#[test]
fn hidden_subtree_moves_under_later_parent_without_touching_roots_or_flags() {
    let mut c = EditorController::new();
    bootstrap(&mut c, 1, None);
    bootstrap(&mut c, 2, Some(1));
    bootstrap(&mut c, 3, Some(2));
    bootstrap(&mut c, 4, None);
    bootstrap(&mut c, 5, Some(4));
    let mut hidden = row(20, Some(2), Some(2));
    hidden.set_visible(false);
    hidden.set_expanded(false);
    c.register_outliner_node(hidden).unwrap();
    let before = snapshot(&c);
    let outcome = c.reparent_rows(&[id(2)], Some(id(4))).unwrap();
    assert!(outcome.changed && outcome.model_changed && c.is_dirty());
    assert_eq!(ids(&c), vec![1, 4, 5, 2, 3, 20]);
    assert!(children(&c, 1).is_empty());
    assert_eq!(children(&c, 4), vec![5, 2]);
    assert_eq!(children(&c, 2), vec![3, 20]);
    let moved = c.outliner().node(id(20)).unwrap();
    assert!(!moved.is_visible() && !moved.is_expanded());
    assert_eq!(snapshot(&c).objects, before.objects);
    assert_eq!(snapshot(&c).identity, before.identity);
    assert_eq!(c.changed_objects_since(before.revisions.1), None);
    let after = c.document_outliner_nodes().to_vec();
    c.execute(EditorAction::Undo).unwrap();
    assert_eq!(c.document_outliner_nodes(), before.rows);
    assert_eq!(snapshot(&c).objects, before.objects);
    c.execute(EditorAction::Redo).unwrap();
    assert_eq!(c.document_outliner_nodes(), after);
    c.reparent_rows(&[id(2)], None).unwrap();
    assert_eq!(c.outliner().node(id(2)).unwrap().parent(), None);
    assert_eq!(ids(&c), vec![1, 4, 5, 2, 3, 20]);
}

#[test]
fn aliases_are_row_local_and_history_attribution_is_deduplicated() {
    let mut c = EditorController::new();
    bootstrap(&mut c, 1, None);
    bootstrap(&mut c, 2, Some(1));
    bootstrap(&mut c, 3, None);
    c.register_outliner_node(row(10, None, Some(1))).unwrap();
    c.register_outliner_node(row(11, Some(10), Some(2)))
        .unwrap();
    c.register_outliner_node(row(12, Some(11), Some(2)))
        .unwrap();
    c.register_outliner_node(row(13, None, None)).unwrap();
    c.reparent_rows(&[id(10)], Some(id(3))).unwrap();
    assert_eq!(children(&c, 1), vec![2]);
    assert_eq!(c.outliner().node(id(1)).unwrap().parent(), None);
    assert_eq!(children(&c, 3), vec![10]);
    assert_eq!(children(&c, 10), vec![11]);
    assert_eq!(children(&c, 11), vec![12]);
    for raw in 1..=3 {
        assert_eq!(c.history_lengths(&item(raw)).unwrap(), (1, 0));
    }
    c.execute(EditorAction::Undo).unwrap();
    for raw in 1..=3 {
        assert_eq!(c.history_lengths(&item(raw)).unwrap(), (0, 1));
    }
    c.execute(EditorAction::Redo).unwrap();
    c.reparent_rows(&[id(10)], Some(id(13))).unwrap();
    assert_eq!(children(&c, 13), vec![10]);
    assert_eq!(c.document_objects().len(), 3);
}

#[test]
fn source_tree_order_not_request_or_topological_registration_order_controls_append() {
    let mut c = EditorController::new();
    // Parent-before-child storage is deliberately NOT a DFS traversal.
    for (raw, parent) in [
        (1, None),
        (2, None),
        (3, Some(2)),
        (4, Some(1)),
        (5, Some(4)),
        (6, None),
    ] {
        c.register_outliner_node(row(raw, parent, None)).unwrap();
    }
    let before = c.document_outliner_nodes().to_vec();
    c.reparent_rows(&[id(3), id(5), id(4)], Some(id(6)))
        .unwrap();
    // Descendant 5 is normalized out; 4's subtree precedes 3 in the source tree.
    assert_eq!(children(&c, 6), vec![4, 3]);
    assert_eq!(children(&c, 4), vec![5]);
    assert_eq!(ids(&c), vec![1, 2, 6, 4, 5, 3]);
    c.execute(EditorAction::Undo).unwrap();
    assert_eq!(c.document_outliner_nodes(), before);
    c.execute(EditorAction::Redo).unwrap();
    assert_eq!(children(&c, 6), vec![4, 3]);
}

#[test]
fn same_parent_append_reorders_siblings_and_noops_keep_exact_state_and_redo() {
    let mut c = EditorController::new();
    for (raw, parent) in [
        (1, None),
        (2, None),
        (3, Some(1)),
        (4, Some(2)),
        (5, Some(1)),
        (6, Some(5)),
    ] {
        c.register_outliner_node(row(raw, parent, None)).unwrap();
    }
    c.reparent_rows(&[id(3)], Some(id(1))).unwrap();
    assert_eq!(children(&c, 1), vec![5, 3]);
    c.execute(EditorAction::Undo).unwrap();
    let before = snapshot(&c);
    // Includes a redundant child; no serialization canonicalization is allowed.
    assert!(
        !c.reparent_rows(&[id(6), id(5)], Some(id(1)))
            .unwrap()
            .changed
    );
    assert!(!c.reparent_rows(&[], None).unwrap().changed);
    assert_eq!(snapshot(&c), before);
    assert_eq!(before.history, (0, 1));
    c.execute(EditorAction::Redo).unwrap();
    assert_eq!(children(&c, 1), vec![5, 3]);
    c.reparent_rows(&[id(1)], None).unwrap();
    assert_eq!(
        c.outliner().visible_window(0, 99),
        vec![id(2), id(4), id(1), id(5), id(6), id(3)]
    );
    let before = snapshot(&c);
    assert!(!c.reparent_rows(&[id(2), id(1)], None).unwrap().changed);
    assert_eq!(snapshot(&c), before);
}

#[test]
fn invalid_requests_reject_the_whole_batch_and_preserve_redo() {
    let mut c = EditorController::new();
    bootstrap(&mut c, 1, None);
    bootstrap(&mut c, 2, Some(1));
    bootstrap(&mut c, 3, Some(2));
    bootstrap(&mut c, 4, None);
    c.reparent_rows(&[id(2)], Some(id(4))).unwrap();
    c.execute(EditorAction::Undo).unwrap();
    let before = snapshot(&c);
    for (rows, parent) in [
        (vec![id(1), id(999)], Some(id(4))),
        (vec![id(2), id(2)], Some(id(4))),
        (vec![id(2)], Some(id(999))),
        (vec![], Some(id(999))),
        (vec![id(2)], Some(id(2))),
        (vec![id(1), id(4)], Some(id(3))),
    ] {
        assert!(c.reparent_rows(&rows, parent).is_err());
        assert_eq!(snapshot(&c), before);
    }
    assert!(matches!(c.reparent_rows(&[id(1)], Some(id(3))),
        Err(ControllerError::Outliner(OutlinerError::ParentCycle(node))) if node == id(3)));
    assert_eq!(snapshot(&c), before);
    // Selection range still starts at the original anchor after every rejection.
    select(&mut c, 2, SelectionMode::Replace);
    assert!(c.reparent_rows(&[id(1)], Some(id(3))).is_err());
    select(&mut c, 4, SelectionMode::Extend);
    assert_eq!(c.selection().items(), &[item(2), item(3), item(4)]);
}

#[test]
fn resulting_descendant_depth_and_request_size_are_checked_atomically() {
    let mut c = EditorController::with_limits(ControllerLimits {
        max_outliner_depth: 2,
        max_outliner_nodes: 6,
        ..ControllerLimits::default()
    });
    for (raw, parent) in [
        (1, None),
        (2, Some(1)),
        (3, Some(2)),
        (4, None),
        (5, Some(4)),
        (6, Some(5)),
    ] {
        c.register_outliner_node(row(raw, parent, None)).unwrap();
    }
    let before = snapshot(&c);
    assert!(c.reparent_rows(&[id(2)], Some(id(5))).is_err());
    assert_eq!(snapshot(&c), before);
    assert!(c.reparent_rows(&[id(1); 7], None).is_err());
    assert_eq!(snapshot(&c), before);
    c.reparent_rows(&[id(2)], Some(id(4))).unwrap();
    assert_eq!(children(&c, 4), vec![5, 2]);
    assert_eq!(children(&c, 2), vec![3]);
}

#[test]
fn nonlast_primary_and_alias_range_anchor_survive_commit_undo_and_redo() {
    // Each phase independently probes the private anchor through range selection.
    for phase in 0..3 {
        let mut c = EditorController::new();
        for raw in 1..=4 {
            bootstrap(&mut c, raw, None);
        }
        c.register_outliner_node(row(10, None, Some(2))).unwrap();
        c.register_outliner_node(row(11, None, Some(3))).unwrap();
        c.register_outliner_node(row(12, None, Some(2))).unwrap();
        select(&mut c, 10, SelectionMode::Replace);
        // A repeated item at the far endpoint makes it primary without moving
        // its earlier insertion position or the range anchor at alias row 10.
        select(&mut c, 12, SelectionMode::Extend);
        let selected = c.selection().clone();
        assert_eq!(selected.items(), &[item(2), item(3)]);
        assert_eq!(selected.primary(), Some(&item(2)));
        c.reparent_rows(&[id(10)], Some(id(1))).unwrap();
        assert_eq!(c.selection(), &selected);
        if phase >= 1 {
            // UI selection changes between history operations must not replace
            // the snapshots captured by the structural command.
            select(&mut c, 4, SelectionMode::Replace);
            c.execute(EditorAction::Undo).unwrap();
            assert_eq!(c.selection(), &selected);
        }
        if phase == 2 {
            c.execute(EditorAction::Redo).unwrap();
            // Redo restores selection from immediately before Undo (row 4).
            assert_eq!(c.selection().items(), &[item(4)]);
            select(&mut c, 3, SelectionMode::Extend);
            assert_eq!(c.selection().items(), &[item(3), item(4)]);
        } else {
            select(&mut c, 11, SelectionMode::Extend);
            if phase == 0 {
                assert_eq!(c.selection().items(), &[item(2), item(3), item(4)]);
            } else {
                assert_eq!(c.selection().items(), &[item(2), item(3)]);
            }
        }
    }
}

#[test]
fn touched_objects_include_descendants_and_old_new_parents_once() {
    let mut c = EditorController::with_limits(ControllerLimits {
        max_history_per_object: 1,
        ..ControllerLimits::default()
    });
    bootstrap(&mut c, 1, None);
    bootstrap(&mut c, 2, Some(1));
    bootstrap(&mut c, 3, Some(2));
    bootstrap(&mut c, 4, None);
    bootstrap(&mut c, 5, None);
    c.register_outliner_node(row(20, Some(2), Some(2))).unwrap();
    c.reparent_rows(&[id(2)], Some(id(4))).unwrap();
    for raw in 1..=4 {
        assert_eq!(c.history_lengths(&item(raw)).unwrap(), (1, 0));
        let before = snapshot(&c);
        assert!(c.prepare_edits(vec![edit(raw, 9)]).is_err());
        assert_eq!(snapshot(&c), before);
    }
    assert_eq!(c.history_lengths(&item(5)).unwrap(), (0, 0));
    apply(&mut c, 5, 9);
    let before = snapshot(&c);
    assert!(c.reparent_rows(&[id(3)], Some(id(5))).is_err());
    assert_eq!(snapshot(&c), before);
    c.execute(EditorAction::Undo).unwrap();
    c.execute(EditorAction::Undo).unwrap();
    // Abandoning redo frees its history budget, not its identity high-water.
    c.reparent_rows(&[id(2)], Some(id(5))).unwrap();
    assert_eq!(c.document_history_lengths(), (1, 0));
}

#[test]
fn prior_scalar_and_create_entries_charge_reparent_and_delete_sees_row_touches() {
    let limits = ControllerLimits {
        max_history_per_object: 1,
        ..ControllerLimits::default()
    };
    for prior_create in [false, true] {
        let mut c = EditorController::with_limits(limits);
        bootstrap(&mut c, 1, None);
        if prior_create {
            c.create_objects(vec![object(2, None)]).unwrap();
        } else {
            bootstrap(&mut c, 2, None);
            apply(&mut c, 2, 9);
        }
        let before = snapshot(&c);
        assert!(c.reparent_rows(&[id(2)], Some(id(1))).is_err());
        assert_eq!(snapshot(&c), before);
    }
    let mut c = EditorController::with_limits(limits);
    bootstrap(&mut c, 1, None);
    bootstrap(&mut c, 2, None);
    c.reparent_rows(&[id(2)], Some(id(1))).unwrap();
    let before = snapshot(&c);
    assert!(c.delete_objects(&[item(2)]).is_err());
    assert_eq!(snapshot(&c), before);
    assert!(c.reparent_rows(&[id(2)], None).is_err());
    assert_eq!(snapshot(&c), before);
    // Even with a full per-object budget a semantic no-op is accepted.
    assert!(!c.reparent_rows(&[id(2)], Some(id(1))).unwrap().changed);
    assert_eq!(snapshot(&c), before);
}

#[test]
fn pure_groups_use_global_history_only_including_zero_per_object_budget() {
    for global_limit in [0, 1] {
        let mut c = EditorController::with_limits(ControllerLimits {
            max_history: global_limit,
            max_history_per_object: 0,
            ..ControllerLimits::default()
        });
        for raw in 1..=3 {
            c.register_outliner_node(row(raw, None, None)).unwrap();
        }
        let before = snapshot(&c);
        if global_limit == 0 {
            assert!(c.reparent_rows(&[id(1)], Some(id(2))).is_err());
            assert_eq!(snapshot(&c), before);
        } else {
            c.reparent_rows(&[id(1)], Some(id(2))).unwrap();
            let full = snapshot(&c);
            assert!(c.reparent_rows(&[id(3)], Some(id(2))).is_err());
            assert_eq!(snapshot(&c), full);
            c.execute(EditorAction::Undo).unwrap();
            assert_eq!(c.document_outliner_nodes(), before.rows);
            let before = snapshot(&c);
            assert!(!c.reparent_rows(&[id(3)], None).unwrap().changed);
            assert_eq!(snapshot(&c), before);
            c.execute(EditorAction::Redo).unwrap();
            assert_eq!(children(&c, 2), vec![1]);
        }
    }
}

#[test]
fn scalar_reparent_create_delete_share_one_timeline_and_reject_stale_preparation() {
    let mut c = EditorController::new();
    bootstrap(&mut c, 1, None);
    bootstrap(&mut c, 2, None);
    let rows = c.document_outliner_nodes().to_vec();
    apply(&mut c, 2, 8);
    let prepared = c.prepare_edits(vec![edit(2, 10)]).unwrap();
    c.reparent_rows(&[id(2)], Some(id(1))).unwrap();
    let before = snapshot(&c);
    assert!(c.commit_edits(prepared).is_err());
    assert_eq!(snapshot(&c), before);
    c.create_objects(vec![object(3, Some(2))]).unwrap();
    c.delete_objects(&[item(1)]).unwrap();
    assert!(c.document_outliner_nodes().is_empty());
    assert_eq!(c.document_history_lengths(), (4, 0));
    c.execute(EditorAction::Undo).unwrap();
    assert_eq!(root(&c, 2).value, 8);
    assert_eq!(children(&c, 2), vec![3]);
    c.execute(EditorAction::Undo).unwrap();
    assert!(c.object_root(&item(3)).is_err());
    c.execute(EditorAction::Undo).unwrap();
    assert_eq!(c.document_outliner_nodes(), rows);
    assert_eq!(root(&c, 2).value, 8);
    c.execute(EditorAction::Undo).unwrap();
    assert_eq!(root(&c, 2).value, 1);
    for _ in 0..4 {
        c.execute(EditorAction::Redo).unwrap();
    }
    assert!(c.document_outliner_nodes().is_empty());
    assert_eq!(c.document_history_lengths(), (4, 0));
}

#[test]
fn replay_failure_keeps_retained_entry_rows_selection_and_roots() {
    for redo in [false, true] {
        let mut c = EditorController::with_limits(ControllerLimits {
            max_outliner_depth: 2,
            ..ControllerLimits::default()
        });
        bootstrap(&mut c, 1, None);
        bootstrap(&mut c, 2, if redo { None } else { Some(1) });
        if redo {
            c.reparent_rows(&[id(2)], Some(id(1))).unwrap();
            c.execute(EditorAction::Undo).unwrap();
        } else {
            c.reparent_rows(&[id(2)], None).unwrap();
        }
        c.register_outliner_node(row(3, Some(2), None)).unwrap();
        c.register_outliner_node(row(4, Some(3), None)).unwrap();
        // Bootstrap additions make replay's resulting depth invalid. Neither
        // the failed navigation nor a retry may consume the retained entry.
        let before = snapshot(&c);
        for _ in 0..2 {
            let action = if redo {
                EditorAction::Redo
            } else {
                EditorAction::Undo
            };
            assert!(c.execute(action).is_err());
            assert_eq!(snapshot(&c), before);
        }
    }
}

#[test]
fn selection_and_alias_anchor_roundtrip_without_intervening_ui_changes() {
    let mut c = EditorController::new();
    for raw in 1..=4 {
        bootstrap(&mut c, raw, None);
    }
    c.register_outliner_node(row(10, None, Some(2))).unwrap();
    select(&mut c, 10, SelectionMode::Replace);
    let selected = c.selection().clone();
    c.reparent_rows(&[id(10)], Some(id(3))).unwrap();
    for _ in 0..2 {
        c.execute(EditorAction::Undo).unwrap();
        assert_eq!(c.selection(), &selected);
        c.execute(EditorAction::Redo).unwrap();
        assert_eq!(c.selection(), &selected);
    }
    // Anchor is the moved alias 10, not the first row 2 for the same object.
    select(&mut c, 4, SelectionMode::Extend);
    assert_eq!(c.selection().items(), &[item(2), item(4)]);
}

#[test]
fn registered_reparent_factory_uses_normal_command_execution() {
    let mut c = EditorController::new();
    bootstrap(&mut c, 1, None);
    bootstrap(&mut c, 2, None);
    c.register_authoring_command("test.reparent", |_| {
        Ok(ControllerAuthoringCommand::Reparent {
            rows: vec![id(2)],
            parent: Some(id(1)),
        })
    })
    .unwrap();
    c.execute(EditorAction::ExecuteCommand {
        command_id: "test.reparent".into(),
    })
    .unwrap();
    assert_eq!(children(&c, 1), vec![2]);
    assert_eq!(c.document_history_lengths(), (1, 0));
    let before = snapshot(&c);
    c.execute(EditorAction::ExecuteCommand {
        command_id: "test.reparent".into(),
    })
    .unwrap();
    assert_eq!(snapshot(&c), before);
}

// A real opaque, non-mesh reflected root that fails if any code clones it.
// Together with a poisoned contribution callback this observes work, not just
// output equality or allocation preservation after a temporary clone.
struct CloneTrap(Vec<u8>);

impl Reflect for CloneTrap {
    fn type_name(&self) -> &'static str {
        type_name::<Self>()
    }
    fn type_info(&self) -> &'static TypeInfo {
        static INFO: OnceLock<TypeInfo> = OnceLock::new();
        INFO.get_or_init(|| TypeInfo::Value(ValueInfo::new(type_name::<Self>())))
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }
    fn as_reflect(&self) -> &dyn Reflect {
        self
    }
    fn as_reflect_mut(&mut self) -> &mut dyn Reflect {
        self
    }
    fn reflect_ref(&self) -> ReflectRef<'_> {
        ReflectRef::Value(self)
    }
    fn reflect_mut(&mut self) -> ReflectMut<'_> {
        ReflectMut::Value(self)
    }
    fn reflect_clone(&self) -> Box<dyn Reflect> {
        panic!("row-only editing cloned an opaque root")
    }
}

#[test]
fn row_commit_replay_and_rejections_never_clone_roots_or_measure_costs() {
    let mut c = EditorController::new();
    c.register_object(
        item(1),
        Box::new(CloneTrap(vec![3; 64])),
        TypeRegistry::new(),
    )
    .unwrap();
    c.register_outliner_node(row(1, None, Some(1))).unwrap();
    c.register_outliner_node(row(2, None, None)).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let poison = Arc::new(AtomicBool::new(false));
    let counted = Arc::clone(&calls);
    let poisoned = Arc::clone(&poison);
    c.register_document_budgets([ControllerDocumentBudget::new(
        "test.bytes",
        64,
        move |_, root| {
            counted.fetch_add(1, Ordering::SeqCst);
            assert!(
                !poisoned.load(Ordering::SeqCst),
                "row-only operation measured geometry"
            );
            Ok(u64::try_from(root.downcast_ref::<CloneTrap>().unwrap().0.len()).unwrap())
        },
    )])
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    poison.store(true, Ordering::SeqCst);
    let address = c
        .object_root(&item(1))
        .unwrap()
        .downcast_ref::<CloneTrap>()
        .unwrap()
        .0
        .as_ptr();
    let identity = c.next_entity_identity().unwrap();
    c.reparent_rows(&[id(1)], Some(id(2))).unwrap();
    c.execute(EditorAction::Undo).unwrap();
    let before = (c.revision(), c.document_history_lengths());
    assert!(!c.reparent_rows(&[id(2)], None).unwrap().changed);
    assert_eq!((c.revision(), c.document_history_lengths()), before);
    c.execute(EditorAction::Redo).unwrap();
    assert!(c.reparent_rows(&[id(2)], Some(id(1))).is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(c.document_budget_usage("test.bytes"), Some((64, 64)));
    assert_eq!(c.next_entity_identity().unwrap(), identity);
    assert_eq!(
        c.object_root(&item(1))
            .unwrap()
            .downcast_ref::<CloneTrap>()
            .unwrap()
            .0
            .as_ptr(),
        address
    );
}
