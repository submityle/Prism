//! Schema-aware subtree copy: references, aliases, admission and inverse history.

use std::{
    any::type_name,
    collections::BTreeMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use prism_editor_app::{
    ControllerAuthoringCommand, ControllerDocumentBudget, ControllerDuplicationMap,
    ControllerError, ControllerLimits, ControllerObjectDuplicator, ControllerObjectValidator,
    DocumentCodec, DocumentLimits, DocumentSchemaCatalog, EditorController,
};
use prism_editor_core::{Selection, SelectionItem, SelectionKind};
use prism_editor_panels::{OutlinerId, OutlinerNode};
use prism_editor_ui::{EditorAction, SelectionMode};
use prism_reflect::{DynamicStruct, Reflect, ReflectRef, TypeRegistry};

#[derive(Reflect)]
struct Model {
    identity: u128,
    target: u128,
    external: u128,
    number: u128,
    value: i64,
    payload: Vec<u8>,
}

fn id(n: u128) -> OutlinerId {
    OutlinerId::from_raw(n)
}
fn item(n: u128) -> SelectionItem {
    SelectionItem::entity(n)
}
fn field<'a>(root: &'a dyn Reflect, name: &str) -> &'a dyn Reflect {
    let ReflectRef::Struct(root) = root.reflect_ref() else {
        panic!("expected struct")
    };
    root.field(name).unwrap()
}
fn uint(root: &dyn Reflect, name: &str) -> u128 {
    *field(root, name).downcast_ref::<u128>().unwrap()
}
fn entity(item: &SelectionItem) -> u128 {
    let SelectionKind::Entity(id) = item.kind() else {
        panic!("expected entity")
    };
    *id
}
fn model(root: &dyn Reflect) -> Model {
    let mut value = Model {
        identity: 0,
        target: 0,
        external: 0,
        number: 0,
        value: 0,
        payload: vec![],
    };
    value.apply(root).unwrap();
    value
}
fn remap(root: &dyn Reflect, map: &ControllerDuplicationMap) -> Model {
    let mut copy = model(root);
    for reference in [&mut copy.identity, &mut copy.target, &mut copy.external] {
        if let Some(target) = map.object(&item(*reference)) {
            *reference = entity(target);
        }
    }
    copy
}
fn registry_with(policy: ControllerObjectDuplicator) -> TypeRegistry {
    let mut registry = TypeRegistry::new();
    registry.register::<Model>();
    registry.register::<u128>();
    registry.register::<i64>();
    registry.register::<Vec<u8>>();
    registry.register::<u8>();
    registry.register_type_data::<Model, _>(policy);
    registry
}
fn registry() -> TypeRegistry {
    registry_with(ControllerObjectDuplicator::new(|_, root, map| {
        Ok(Box::new(remap(root, map)))
    }))
}
fn root(n: u128, dynamic: bool) -> Box<dyn Reflect> {
    let value = Model {
        identity: n,
        target: if n == 1 { 2 } else { 1 },
        external: 3,
        number: 1,
        value: 7,
        payload: vec![9; 32],
    };
    if dynamic {
        let mut dynamic = DynamicStruct::new();
        dynamic.set_represented_type_name(type_name::<Model>());
        dynamic.insert("identity", value.identity);
        dynamic.insert("target", value.target);
        dynamic.insert("external", value.external);
        dynamic.insert("number", value.number);
        dynamic.insert("value", value.value);
        dynamic.insert("payload", value.payload);
        Box::new(dynamic)
    } else {
        Box::new(value)
    }
}
fn row(n: u128, parent: Option<u128>, object: Option<SelectionItem>) -> OutlinerNode {
    let mut row = OutlinerNode::new(id(n), parent.map(id), format!("row {n}"));
    if let Some(object) = object {
        row.set_selection(object);
    }
    row
}
fn fixture(limits: ControllerLimits, dynamic: bool) -> EditorController {
    fixture_with(limits, dynamic, registry)
}
fn fixture_with(
    limits: ControllerLimits,
    dynamic: bool,
    registry: impl Fn() -> TypeRegistry,
) -> EditorController {
    let mut c = EditorController::with_limits(limits);
    for n in 1..=3 {
        c.register_object(item(n), root(n, dynamic), registry())
            .unwrap();
    }
    for row in [
        row(10, None, None),
        row(11, Some(10), Some(item(1))),
        row(12, Some(11), Some(item(2))),
        row(13, Some(10), Some(item(1))),
        row(30, None, Some(item(3))),
        row(40, None, Some(item(1))),
    ] {
        c.register_outliner_node(row).unwrap();
    }
    c.execute(EditorAction::SelectOutliner {
        node: id(11),
        mode: SelectionMode::Replace,
    })
    .unwrap();
    c.execute(EditorAction::SelectOutliner {
        node: id(12),
        mode: SelectionMode::Extend,
    })
    .unwrap();
    c
}

#[derive(Debug, PartialEq)]
struct Snapshot {
    objects: Vec<(SelectionItem, u128, u128, u128, u128, i64, Vec<u8>)>,
    rows: Vec<OutlinerNode>,
    selection: Selection,
    revisions: (u64, u64, u64),
    history: (usize, usize),
    dirty: bool,
    next: Option<(SelectionItem, OutlinerId)>,
    anchor: Option<OutlinerId>,
}
fn snapshot(c: &EditorController) -> Snapshot {
    Snapshot {
        objects: c
            .document_objects()
            .map(|(item, root, _)| {
                let m = model(root);
                (
                    item.clone(),
                    m.identity,
                    m.target,
                    m.external,
                    m.number,
                    m.value,
                    m.payload,
                )
            })
            .collect(),
        rows: c.document_outliner_nodes().to_vec(),
        selection: c.selection().clone(),
        revisions: (c.revision(), c.model_revision(), c.shape_revision()),
        history: c.document_history_lengths(),
        dirty: c.is_dirty(),
        next: c.next_entity_identity().ok(),
        anchor: c.outliner_anchor(),
    }
}
fn copied(c: &EditorController, n: u128) -> Model {
    model(c.object_root(&item(n)).unwrap())
}

#[test]
fn complete_maps_remap_forward_cycles_but_not_external_or_numeric_fields() {
    for dynamic in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut c = fixture_with(ControllerLimits::default(), dynamic, || {
            let calls = calls.clone();
            registry_with(ControllerObjectDuplicator::new(move |source, root, map| {
                assert_eq!(map.objects().len(), 2);
                assert_eq!(map.rows().len(), 4);
                assert_eq!(map.row(id(10)), Some(id(43)));
                assert_eq!(map.row(id(40)), None);
                assert!(map.object(source).is_some());
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(Box::new(remap(root, map)))
            }))
        });
        let before = snapshot(&c);
        assert!(
            c.duplicate_rows(&[id(10), id(11), id(12)])
                .unwrap()
                .model_changed
        );
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(c.document_objects().len(), 5);
        let a = copied(&c, 41);
        let b = copied(&c, 42);
        assert_eq!((a.identity, a.target, a.external, a.number), (41, 42, 3, 1));
        assert_eq!((b.identity, b.target, b.external, b.number), (42, 41, 3, 1));
        let rows = c.document_outliner_nodes();
        assert_eq!(
            rows.iter().map(|r| r.id().raw()).collect::<Vec<_>>(),
            [10, 11, 12, 13, 30, 40, 43, 44, 45, 46]
        );
        assert_eq!(rows[7].selection(), Some(&item(41)));
        assert_eq!(rows[9].selection(), Some(&item(41)));
        assert_eq!(rows[5].selection(), Some(&item(1)));
        assert_eq!(rows[8].parent(), Some(id(44)));
        assert_eq!(c.selection().items(), &[item(41), item(42)]);
        assert_eq!(c.selection().primary(), Some(&item(42)));
        assert_eq!(c.outliner_anchor(), Some(id(44)));
        let after = snapshot(&c);
        c.execute(EditorAction::Undo).unwrap();
        assert_eq!(snapshot(&c).objects, before.objects);
        assert_eq!(c.document_outliner_nodes(), &before.rows);
        assert_eq!(c.selection(), &before.selection);
        assert_eq!(c.outliner_anchor(), before.anchor);
        c.execute(EditorAction::Redo).unwrap();
        assert_eq!(snapshot(&c).objects, after.objects);
        assert_eq!(c.document_outliner_nodes(), &after.rows);
        assert_eq!(c.selection(), &after.selection);
        assert_eq!(c.outliner_anchor(), after.anchor);
        assert_eq!(
            calls.load(Ordering::Relaxed),
            2,
            "replay moves owned roots, never clones again"
        );
    }
}

#[test]
fn only_explicit_alias_subtree_is_copied_and_original_parent_is_retained() {
    let mut c = fixture(ControllerLimits::default(), false);
    c.duplicate_rows(&[id(13)]).unwrap();
    assert_eq!(c.document_objects().len(), 4);
    let rows = c.document_outliner_nodes();
    assert_eq!(rows.len(), 7);
    assert_eq!(
        (rows[6].id(), rows[6].parent(), rows[6].selection()),
        (id(42), Some(id(10)), Some(&item(41)))
    );
    assert_eq!(
        copied(&c, 41).target,
        2,
        "reference outside the scope is unchanged"
    );
    assert_eq!(
        rows.iter()
            .filter(|r| r.selection() == Some(&item(1)))
            .count(),
        3
    );
}

#[test]
fn missing_duplicate_requests_and_empty_map_mismatches_preserve_everything() {
    let mut c = fixture(ControllerLimits::default(), false);
    c.duplicate_rows(&[id(13)]).unwrap();
    c.execute(EditorAction::Undo).unwrap();
    let before = snapshot(&c);
    for rows in [vec![id(999)], vec![id(11), id(11)]] {
        assert!(c.duplicate_rows(&rows).is_err());
        assert_eq!(snapshot(&c), before);
    }
    assert!(!c.duplicate_rows(&[]).unwrap().changed);
    assert_eq!(snapshot(&c), before);
    assert!(c
        .duplicate_rows_with_identities(&[], &BTreeMap::from([(item(1), item(99))]))
        .is_err());
    assert_eq!(snapshot(&c), before);
}

#[test]
fn policy_missing_failure_schema_change_and_validator_failure_are_atomic() {
    for mode in 0..4 {
        let mut c = fixture_with(ControllerLimits::default(), false, || {
            if mode == 0 {
                let mut r = TypeRegistry::new();
                r.register::<Model>();
                return r;
            }
            let mut r = registry_with(ControllerObjectDuplicator::new(move |_, root, map| {
                if mode == 1 && uint(root, "identity") == 2 {
                    return Err("copy refused".into());
                }
                if mode == 2 {
                    return Ok(Box::new(4i64));
                }
                let mut copy = remap(root, map);
                if mode == 3 {
                    copy.value = -1;
                }
                Ok(Box::new(copy))
            }));
            r.register_type_data::<Model, _>(ControllerObjectValidator::new(|root, _| {
                if model(root).value < 0 {
                    Err("negative value".into())
                } else {
                    Ok(())
                }
            }));
            r
        });
        let before = snapshot(&c);
        assert!(c.duplicate_rows(&[id(10)]).is_err());
        assert_eq!(snapshot(&c), before);
    }
}

#[test]
fn capacity_admission_precedes_any_payload_copy() {
    let limits = [
        ControllerLimits {
            max_objects: 3,
            ..ControllerLimits::default()
        },
        ControllerLimits {
            max_outliner_nodes: 6,
            ..ControllerLimits::default()
        },
        ControllerLimits {
            max_selection: 1,
            ..ControllerLimits::default()
        },
        ControllerLimits {
            max_history: 0,
            ..ControllerLimits::default()
        },
        ControllerLimits {
            max_history_per_object: 0,
            ..ControllerLimits::default()
        },
    ];
    for limits in limits {
        let calls = Arc::new(AtomicUsize::new(0));
        // Selection capacity 1 cannot bootstrap the two-item selection fixture.
        let mut c = EditorController::with_limits(limits);
        for n in 1..=3 {
            let calls = calls.clone();
            c.register_object(
                item(n),
                root(n, false),
                registry_with(ControllerObjectDuplicator::new(move |_, root, map| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok(Box::new(remap(root, map)))
                })),
            )
            .unwrap();
        }
        for row in [
            row(10, None, None),
            row(11, Some(10), Some(item(1))),
            row(12, Some(10), Some(item(2))),
            row(13, None, None),
            row(14, None, None),
            row(15, None, None),
        ] {
            c.register_outliner_node(row).unwrap();
        }
        let before = snapshot(&c);
        assert!(c.duplicate_rows(&[id(10)]).is_err());
        assert_eq!(snapshot(&c), before);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn aggregate_budget_rejects_before_publication_and_undo_redo_restore_usage() {
    let mut c = fixture(ControllerLimits::default(), false);
    c.register_document_budgets([ControllerDocumentBudget::new("units", 28, |_, root| {
        Ok(u64::try_from(model(root).value).unwrap())
    })])
    .unwrap();
    let before = snapshot(&c);
    assert!(matches!(
        c.duplicate_rows(&[id(10)]),
        Err(ControllerError::DocumentBudgetExceeded {
            budget: "units",
            limit: 28
        })
    ));
    assert_eq!(snapshot(&c), before);
    assert_eq!(c.document_budget_usage("units"), Some((21, 28)));
    c.duplicate_rows(&[id(13)]).unwrap();
    assert_eq!(c.document_budget_usage("units"), Some((28, 28)));
    c.execute(EditorAction::Undo).unwrap();
    assert_eq!(c.document_budget_usage("units"), Some((21, 28)));
    c.execute(EditorAction::Redo).unwrap();
    assert_eq!(c.document_budget_usage("units"), Some((28, 28)));
}

#[test]
fn hidden_collapsed_groups_copy_flags_without_requiring_object_policy() {
    let mut c = EditorController::with_limits(ControllerLimits {
        max_history_per_object: 0,
        ..ControllerLimits::default()
    });
    let mut group = row(1, None, None);
    group.set_expanded(false);
    group.set_visible(false);
    c.register_outliner_node(group).unwrap();
    c.register_outliner_node(row(2, Some(1), None)).unwrap();
    c.duplicate_rows(&[id(1)]).unwrap();
    assert_eq!(c.document_objects().len(), 0);
    let rows = c.document_outliner_nodes();
    assert!(!rows[2].is_visible());
    assert!(!rows[2].is_expanded());
    assert_eq!(rows[3].parent(), Some(id(3)));
    assert!(c.selection().items().is_empty());
    c.execute(EditorAction::Undo).unwrap();
    assert_eq!(c.document_outliner_nodes().len(), 2);
    c.execute(EditorAction::Redo).unwrap();
    assert_eq!(c.document_outliner_nodes().len(), 4);
}

#[test]
fn explicit_host_identities_support_assets_and_subobjects_without_guessing_ownership() {
    let mut c = EditorController::new();
    let sources = [
        SelectionItem::asset(100),
        SelectionItem::sub_object(100, "part", 0),
    ];
    let targets = [
        SelectionItem::asset(200),
        SelectionItem::sub_object(200, "part", 7),
    ];
    for (index, source) in sources.iter().enumerate() {
        c.register_object(
            source.clone(),
            root(index as u128 + 1, false),
            registry_with(ControllerObjectDuplicator::new(|_, root, _| {
                Ok(root.reflect_clone())
            })),
        )
        .unwrap();
        c.register_outliner_node(row(
            index as u128 + 1,
            if index == 0 { None } else { Some(1) },
            Some(source.clone()),
        ))
        .unwrap();
    }
    let before = snapshot(&c);
    assert!(c.duplicate_rows(&[id(1)]).is_err());
    assert_eq!(snapshot(&c), before);
    let mapping = BTreeMap::from([
        (sources[0].clone(), targets[0].clone()),
        (sources[1].clone(), targets[1].clone()),
    ]);
    c.duplicate_rows_with_identities(&[id(1)], &mapping)
        .unwrap();
    assert!(c.object_root(&targets[0]).is_ok());
    assert!(c.object_root(&targets[1]).is_ok());
    assert_eq!(c.document_outliner_nodes()[3].parent(), Some(id(3)));
    assert_eq!(c.selection().items(), &targets);
    c.execute(EditorAction::Undo).unwrap();
    assert_eq!(snapshot(&c).objects, before.objects);
}

#[test]
fn incomplete_extraneous_repeated_and_live_target_maps_are_rejected_atomically() {
    let mut c = fixture(ControllerLimits::default(), false);
    let before = snapshot(&c);
    for map in [
        BTreeMap::new(),
        BTreeMap::from([(item(1), item(91))]),
        BTreeMap::from([
            (item(1), item(91)),
            (item(2), item(92)),
            (item(3), item(93)),
        ]),
        BTreeMap::from([(item(1), item(91)), (item(2), item(91))]),
        BTreeMap::from([(item(1), item(3)), (item(2), item(92))]),
        BTreeMap::from([(item(1), item(2)), (item(2), item(1))]),
    ] {
        assert!(c.duplicate_rows_with_identities(&[id(10)], &map).is_err());
        assert_eq!(snapshot(&c), before);
    }
}

#[test]
fn discarded_redo_identity_is_never_reused_and_command_dispatch_is_atomic() {
    let mut c = fixture(ControllerLimits::default(), false);
    c.register_authoring_command("copy.row", |_| {
        Ok(ControllerAuthoringCommand::Duplicate(vec![id(13)]))
    })
    .unwrap();
    c.execute(EditorAction::ExecuteCommand {
        command_id: "copy.row".into(),
    })
    .unwrap();
    assert!(c.object_root(&item(41)).is_ok());
    c.execute(EditorAction::Undo).unwrap();
    c.execute(EditorAction::ExecuteCommand {
        command_id: "copy.row".into(),
    })
    .unwrap();
    assert!(c.object_root(&item(43)).is_ok());
    assert!(c.object_root(&item(41)).is_err());
    assert_eq!(c.document_history_lengths(), (1, 0));
}

#[test]
fn schema_policy_survives_real_document_codec_and_dynamic_roots() {
    let original = fixture(ControllerLimits::default(), false);
    let mut catalog = DocumentSchemaCatalog::new();
    catalog.register(type_name::<Model>(), 1, registry).unwrap();
    let bytes = DocumentCodec::encode(&original, &catalog, DocumentLimits::default()).unwrap();
    let decoded = DocumentCodec::decode(
        &bytes,
        &catalog,
        DocumentLimits::default(),
        ControllerLimits::default(),
    )
    .unwrap();
    let mut c = decoded.into_controller();
    c.duplicate_rows(&[id(10)]).unwrap();
    assert_eq!(copied(&c, 41).target, 42);
    let bytes = DocumentCodec::encode(&c, &catalog, DocumentLimits::default()).unwrap();
    let decoded = DocumentCodec::decode(
        &bytes,
        &catalog,
        DocumentLimits::default(),
        ControllerLimits::default(),
    )
    .unwrap();
    assert_eq!(snapshot(decoded.controller()).objects, snapshot(&c).objects);
}

#[test]
fn exhaustion_rejects_without_copying_or_wrapping_ids() {
    let mut c = EditorController::new();
    c.register_outliner_node(row(u128::MAX, None, None))
        .unwrap();
    let before = snapshot(&c);
    assert!(matches!(
        c.duplicate_rows(&[id(u128::MAX)]),
        Err(ControllerError::RevisionExhausted)
    ));
    assert_eq!(snapshot(&c), before);
}
