//! Unit tests for the prefab inheritance chain (`src/prefab_chain.rs`).
//!
//! The fixtures here are deliberately tiny (two components, two entities) so
//! that every assertion can name the exact byte span and the exact node it must
//! have come from. Fixture helpers may `panic!` — a fixture that cannot build is
//! a broken test, not a behaviour under test — while every assertion about the
//! code under test goes through `match`/`matches!`.

use alloc::vec;
use alloc::vec::Vec;

use crate::identity::LocalEntityId;
use crate::overrides::{ComponentTypeId, OverrideSet, OverrideValue, PropertyOverride};
use crate::path::FieldPath;
use crate::prefab_chain::{
    ChainInstance, FieldOrigin, PrefabChain, PrefabChainBudgets, PrefabChainError, PrefabId,
    PrefabNode, ResolvedFields,
};
use crate::prefab_override::{
    merge_override_layers, retain_override_set, ComponentLayout, DeclaredField, DropReason,
    FieldKind, FieldMetadata, LayerEntry, LayerRank, OverrideBudgets, OverrideLayer, OverridePlan,
    OverrideSource,
};

const TRANSFORM: u64 = 0x11;
const MATERIAL: u64 = 0x22;
const TRANSFORM_ROW: u32 = 16;
const MATERIAL_ROW: u32 = 8;

fn component(raw: u64) -> ComponentTypeId {
    ComponentTypeId::from_raw(raw)
}

fn local(index: u32) -> LocalEntityId {
    LocalEntityId::new(index)
}

fn prefab(raw: u64) -> PrefabId {
    PrefabId::new(raw)
}

fn plan() -> OverridePlan {
    let mut plan = OverridePlan::new(2);
    match plan.add_layout(ComponentLayout::new(component(TRANSFORM), TRANSFORM_ROW, 4)) {
        Ok(()) => {}
        Err(error) => panic!("transform layout must be valid: {}", error.code()),
    }
    match plan.add_layout(ComponentLayout::new(component(MATERIAL), MATERIAL_ROW, 4)) {
        Ok(()) => {}
        Err(error) => panic!("material layout must be valid: {}", error.code()),
    }
    plan
}

fn field_bytes(value: f32) -> Vec<u8> {
    value.to_le_bytes().to_vec()
}

fn entry(
    target: LocalEntityId,
    component: ComponentTypeId,
    start: u32,
    payload: &[u8],
) -> LayerEntry {
    match LayerEntry::new(target, component, start, payload.to_vec()) {
        Ok(entry) => entry,
        Err(error) => panic!("fixture span must be valid: {}", error.code()),
    }
}

fn node(raw: u64, parent: Option<u64>, generation: u32, entries: Vec<LayerEntry>) -> PrefabNode {
    match PrefabNode::new(prefab(raw), parent.map(prefab), generation, entries) {
        Ok(node) => node,
        Err(error) => panic!("fixture node must be canonical: {}", error.code()),
    }
}

/// `base → mid → leaf`, three nodes, three declarations each of one field.
fn three_nodes() -> Vec<PrefabNode> {
    vec![
        node(
            7,
            None,
            1,
            vec![
                entry(local(0), component(TRANSFORM), 0, &field_bytes(1.0)),
                entry(local(0), component(TRANSFORM), 4, &field_bytes(2.0)),
                entry(local(1), component(MATERIAL), 0, &field_bytes(0.5)),
            ],
        ),
        node(
            8,
            Some(7),
            2,
            vec![entry(local(0), component(TRANSFORM), 0, &field_bytes(3.0))],
        ),
        node(
            9,
            Some(8),
            3,
            vec![entry(local(0), component(TRANSFORM), 4, &field_bytes(4.0))],
        ),
    ]
}

fn parse(nodes: Vec<PrefabNode>) -> PrefabChain {
    match PrefabChain::new(nodes, PrefabChainBudgets::default()) {
        Ok(chain) => chain,
        Err(error) => panic!("fixture chain must parse: {}", error.code()),
    }
}

fn parse_error(nodes: Vec<PrefabNode>, budgets: PrefabChainBudgets) -> PrefabChainError {
    match PrefabChain::new(nodes, budgets) {
        Ok(_) => panic!("the parse was expected to be refused"),
        Err(error) => error,
    }
}

fn resolve(chain: &PrefabChain, plan: &OverridePlan) -> ResolvedFields {
    match chain.resolve(ChainInstance::new(plan)) {
        Ok(fields) => fields,
        Err(error) => panic!("fixture chain must resolve: {}", error.code()),
    }
}

fn resolve_error(chain: &PrefabChain, instance: ChainInstance<'_>) -> PrefabChainError {
    match chain.resolve(instance) {
        Ok(_) => panic!("the resolve was expected to be refused"),
        Err(error) => error,
    }
}

fn path(text: &str) -> FieldPath {
    match FieldPath::parse(text) {
        Some(path) => path,
        None => panic!("fixture path must parse"),
    }
}

fn metadata() -> FieldMetadata {
    let mut metadata = FieldMetadata::new();
    let declarations = [
        DeclaredField::new(component(TRANSFORM), 0, 4, path("position"), FieldKind::F32),
        DeclaredField::new(component(TRANSFORM), 4, 4, path("rotation"), FieldKind::F32),
        DeclaredField::new(component(MATERIAL), 0, 4, path("albedo"), FieldKind::F32),
    ];
    for declaration in declarations {
        match metadata.add(declaration) {
            Ok(()) => {}
            Err(error) => panic!("fixture field must be declared: {}", error.code()),
        }
    }
    metadata
}

fn authored() -> OverrideSet {
    let mut set = OverrideSet::new();
    let properties = [
        PropertyOverride::new(
            local(0),
            component(TRANSFORM),
            path("position"),
            OverrideValue::F32(1.5),
        ),
        PropertyOverride::new(
            local(0),
            component(TRANSFORM),
            path("rotation"),
            OverrideValue::F32(2.5),
        ),
        PropertyOverride::new(
            local(1),
            component(MATERIAL),
            path("albedo"),
            OverrideValue::F32(0.25),
        ),
    ];
    for property in properties {
        let _ = set.set_property(property);
    }
    set
}

fn single_layer(entries: Vec<LayerEntry>) -> OverrideLayer {
    OverrideLayer::new(OverrideSource::Prefab, LayerRank::new(0), entries)
}

fn assert_field(
    fields: &ResolvedFields,
    target: LocalEntityId,
    component: ComponentTypeId,
    start: u32,
    expected: &[u8],
    origin: FieldOrigin,
) {
    match fields.field(target, component, start) {
        Some(field) => {
            assert_eq!(field.payload(), expected, "field bytes at {}", start);
            assert_eq!(field.origin(), origin, "field origin at {}", start);
        }
        None => panic!("expected a resolved field at start {}", start),
    }
}

#[test]
fn single_node_chain_matches_single_layer_merge() {
    let entries = vec![
        entry(local(0), component(TRANSFORM), 0, &field_bytes(1.5)),
        entry(local(0), component(TRANSFORM), 4, &field_bytes(2.5)),
        entry(local(1), component(MATERIAL), 0, &field_bytes(9.0)),
    ];
    let chain = parse(vec![node(5, None, 1, entries.clone())]);
    let plan = plan();
    let resolved = resolve(&chain, &plan);

    let merged =
        match merge_override_layers(&plan, &[single_layer(entries)], OverrideBudgets::default()) {
            Ok(merged) => merged,
            Err(error) => panic!("single layer must merge: {}", error.code()),
        };

    assert_eq!(resolved.len(), merged.entry_count());
    for (mine, theirs) in resolved.merged().entries().iter().zip(merged.entries()) {
        assert_eq!(mine.target(), theirs.target());
        assert_eq!(mine.component(), theirs.component());
        assert_eq!(mine.start(), theirs.start());
        assert_eq!(mine.payload(), theirs.payload());
    }
    assert!(resolved.fields().all(|field| field.origin()
        == FieldOrigin::Prefab {
            depth: 0,
            id: prefab(5),
        }));
}

#[test]
fn single_node_chain_round_trips_authored_override_set() {
    let metadata = metadata();
    let set = authored();
    let node = match PrefabNode::from_override_set(prefab(5), None, 1, &set, &metadata) {
        Ok(node) => node,
        Err(error) => panic!("authored set must convert: {}", error.code()),
    };
    let chain = parse(vec![node]);
    let plan = plan();
    let resolved = resolve(&chain, &plan);

    let rebuilt = match resolved.to_override_set(&metadata) {
        Ok(rebuilt) => rebuilt,
        Err(error) => panic!("resolved fields must rebuild: {}", error.code()),
    };
    assert_eq!(rebuilt, set);

    // The existing single-layer retention decision keeps exactly this set, so a
    // one-node chain and the pre-existing path agree on the typed form too.
    let retained = retain_override_set(&set, &plan);
    assert_eq!(&rebuilt, retained.set());
    assert!(retained.is_fully_preserved());
}

#[test]
fn three_node_chain_resolves_nearest_field_with_origin() {
    let chain = parse(three_nodes());
    assert_eq!(chain.depth(), 3);
    match chain.root() {
        Some(root) => assert_eq!(root.id(), prefab(7)),
        None => panic!("chain must have a base"),
    }
    match chain.leaf() {
        Some(leaf) => assert_eq!(leaf.id(), prefab(9)),
        None => panic!("chain must have a leaf"),
    }
    assert_eq!(chain.depth_of(prefab(8)), Some(1));

    let resolved = resolve(&chain, &plan());
    // mid overrides base for `position`.
    assert_field(
        &resolved,
        local(0),
        component(TRANSFORM),
        0,
        &field_bytes(3.0),
        FieldOrigin::Prefab {
            depth: 1,
            id: prefab(8),
        },
    );
    // leaf overrides mid and base for `rotation`.
    assert_field(
        &resolved,
        local(0),
        component(TRANSFORM),
        4,
        &field_bytes(4.0),
        FieldOrigin::Prefab {
            depth: 2,
            id: prefab(9),
        },
    );
    // nobody above base touched `albedo`.
    assert_field(
        &resolved,
        local(1),
        component(MATERIAL),
        0,
        &field_bytes(0.5),
        FieldOrigin::Prefab {
            depth: 0,
            id: prefab(7),
        },
    );
    assert_eq!(resolved.len(), 3);
    assert_eq!(resolved.inherited_count(), 3);
    assert_eq!(resolved.instance_count(), 0);
    assert_eq!(resolved.generation(), 3);
}

#[test]
fn two_node_cycle_is_refused() {
    let nodes = vec![
        node(1, Some(2), 1, Vec::new()),
        node(2, Some(1), 1, Vec::new()),
    ];
    let error = parse_error(nodes, PrefabChainBudgets::default());
    assert!(matches!(error, PrefabChainError::Cycle { .. }));
    assert_eq!(error.code(), "prefab_chain/cycle");
}

#[test]
fn self_parent_is_refused() {
    let nodes = vec![node(4, Some(4), 1, Vec::new())];
    let error = parse_error(nodes, PrefabChainBudgets::default());
    assert!(matches!(error, PrefabChainError::Cycle { at } if at == prefab(4)));
}

#[test]
fn three_node_cycle_is_refused() {
    let nodes = vec![
        node(1, Some(3), 1, Vec::new()),
        node(2, Some(1), 1, Vec::new()),
        node(3, Some(2), 1, Vec::new()),
    ];
    let error = parse_error(nodes, PrefabChainBudgets::default());
    assert!(matches!(error, PrefabChainError::Cycle { .. }));
}

#[test]
fn over_depth_chain_is_refused_as_depth_not_cycle() {
    let mut nodes = Vec::new();
    for raw in 0..5u64 {
        let parent = if raw == 0 { None } else { Some(raw - 1) };
        nodes.push(node(raw, parent, 1, Vec::new()));
    }
    let budgets = PrefabChainBudgets {
        max_depth: 4,
        ..PrefabChainBudgets::default()
    };
    let error = parse_error(nodes, budgets);
    assert!(
        matches!(
            error,
            PrefabChainError::DepthExceeded { depth: 5, limit: 4 }
        ),
        "expected a depth refusal, got {}",
        error.code()
    );
}

#[test]
fn shuffled_definitions_resolve_byte_identically() {
    let ordered = parse(three_nodes());
    let mut shuffled = three_nodes();
    shuffled.reverse();
    let reversed = parse(shuffled);
    let mut rotated = three_nodes();
    rotated.rotate_left(1);
    let rotated = parse(rotated);

    assert_eq!(ordered.fingerprint(), reversed.fingerprint());
    assert_eq!(ordered.fingerprint(), rotated.fingerprint());
    let plan = plan();
    let a = resolve(&ordered, &plan);
    let b = resolve(&reversed, &plan);
    let c = resolve(&rotated, &plan);
    assert_eq!(a, b);
    assert_eq!(a, c);
    assert_eq!(a.resolved_fingerprint(), b.resolved_fingerprint());
}

#[test]
fn independent_chains_are_unaffected_by_ordering() {
    let a = parse(vec![
        node(
            1,
            None,
            1,
            vec![entry(local(0), component(TRANSFORM), 0, &field_bytes(1.0))],
        ),
        node(
            2,
            Some(1),
            1,
            vec![entry(local(0), component(TRANSFORM), 0, &field_bytes(2.0))],
        ),
    ]);
    let b = parse(vec![
        node(
            3,
            None,
            1,
            vec![entry(local(0), component(MATERIAL), 0, &field_bytes(7.0))],
        ),
        node(
            4,
            Some(3),
            1,
            vec![entry(local(0), component(MATERIAL), 0, &field_bytes(8.0))],
        ),
    ]);
    let plan = plan();
    let before = resolve(&a, &plan);
    let _ = resolve(&b, &plan);
    let after = resolve(&a, &plan);
    assert_eq!(before, after);
    assert_field(
        &after,
        local(0),
        component(TRANSFORM),
        0,
        &field_bytes(2.0),
        FieldOrigin::Prefab {
            depth: 1,
            id: prefab(2),
        },
    );
}

#[test]
fn base_field_removal_drops_inherited_value_only() {
    // base declares two fields, leaf only overrides the second.
    let with_position = parse(vec![
        node(
            1,
            None,
            1,
            vec![
                entry(local(0), component(TRANSFORM), 0, &field_bytes(1.0)),
                entry(local(0), component(TRANSFORM), 4, &field_bytes(2.0)),
            ],
        ),
        node(
            2,
            Some(1),
            2,
            vec![entry(local(0), component(TRANSFORM), 4, &field_bytes(4.0))],
        ),
    ]);
    // the base no longer declares `position` at all.
    let without_position = parse(vec![
        node(
            1,
            None,
            1,
            vec![entry(local(0), component(TRANSFORM), 4, &field_bytes(2.0))],
        ),
        node(
            2,
            Some(1),
            2,
            vec![entry(local(0), component(TRANSFORM), 4, &field_bytes(4.0))],
        ),
    ]);
    let plan = plan();
    let before = resolve(&with_position, &plan);
    let after = resolve(&without_position, &plan);

    // The inherited value disappears — inheritance is by value, and the base no
    // longer supplies one — so the field falls back to the template default.
    assert!(before.field(local(0), component(TRANSFORM), 0).is_some());
    assert!(after.field(local(0), component(TRANSFORM), 0).is_none());
    // The leaf's own override is untouched by the base's edit.
    assert_field(
        &after,
        local(0),
        component(TRANSFORM),
        4,
        &field_bytes(4.0),
        FieldOrigin::Prefab {
            depth: 1,
            id: prefab(2),
        },
    );
    assert_ne!(before.resolved_fingerprint(), after.resolved_fingerprint());
}

#[test]
fn budget_nodes_minus_one_is_refused() {
    let required = parse(three_nodes()).required_budgets();
    let error = parse_error(
        three_nodes(),
        PrefabChainBudgets {
            max_nodes: required.max_nodes - 1,
            ..required
        },
    );
    assert!(matches!(error, PrefabChainError::NodeBudgetExceeded { .. }));
    assert_eq!(error.code(), "prefab_chain/budget_nodes");
    // exactly the minimum is accepted.
    let _ = parse(three_nodes());
}

#[test]
fn budget_fields_minus_one_is_refused() {
    let required = parse(three_nodes()).required_budgets();
    let error = parse_error(
        three_nodes(),
        PrefabChainBudgets {
            max_fields: required.max_fields - 1,
            ..required
        },
    );
    assert!(matches!(
        error,
        PrefabChainError::FieldBudgetExceeded { .. }
    ));
    assert_eq!(error.code(), "prefab_chain/budget_fields");
}

#[test]
fn budget_bytes_minus_one_is_refused() {
    let required = parse(three_nodes()).required_budgets();
    let error = parse_error(
        three_nodes(),
        PrefabChainBudgets {
            max_bytes: required.max_bytes - 1,
            ..required
        },
    );
    assert!(matches!(error, PrefabChainError::ByteBudgetExceeded { .. }));
    assert_eq!(error.code(), "prefab_chain/budget_bytes");
}

#[test]
fn budget_work_minus_one_is_refused_at_resolve() {
    let required = parse(three_nodes()).required_budgets();
    // Parsing needs less than resolving, so the parse survives and the resolve
    // is the call that gets refused.
    let refused = match PrefabChain::new(
        three_nodes(),
        PrefabChainBudgets {
            max_work: required.max_work - 1,
            ..required
        },
    ) {
        Ok(chain) => chain,
        Err(error) => panic!("parse must still fit: {}", error.code()),
    };
    let error = resolve_error(&refused, ChainInstance::new(&plan()));
    assert!(matches!(error, PrefabChainError::WorkBudgetExceeded { .. }));
    assert_eq!(error.code(), "prefab_chain/budget_work");
}

#[test]
fn budget_work_exact_minimum_resolves() {
    let required = parse(three_nodes()).required_budgets();
    let exact = match PrefabChain::new(three_nodes(), required) {
        Ok(chain) => chain,
        Err(error) => panic!("exact budgets must parse: {}", error.code()),
    };
    let resolved = resolve(&exact, &plan());
    assert_eq!(resolved.len(), 3);
}

#[test]
fn budget_depth_minus_one_is_refused() {
    let required = parse(three_nodes()).required_budgets();
    let error = parse_error(
        three_nodes(),
        PrefabChainBudgets {
            max_depth: required.max_depth - 1,
            ..required
        },
    );
    assert!(matches!(error, PrefabChainError::DepthExceeded { .. }));
    assert_eq!(error.code(), "prefab_chain/depth");
}

#[test]
fn budget_output_minus_one_is_refused() {
    let chain = parse(three_nodes());
    let bound = chain.output_upper_bound(None);
    assert!(bound > 0);
    let tight = match PrefabChain::new(
        three_nodes(),
        PrefabChainBudgets {
            max_output_bytes: bound - 1,
            ..chain.required_budgets()
        },
    ) {
        Ok(chain) => chain,
        Err(error) => panic!("output budget must not gate the parse: {}", error.code()),
    };
    let error = resolve_error(&tight, ChainInstance::new(&plan()));
    assert!(matches!(
        error,
        PrefabChainError::OutputBudgetExceeded { .. }
    ));
    assert_eq!(error.code(), "prefab_chain/budget_output");
    // The same chain with the exact bound resolves.
    let roomy = match PrefabChain::new(
        three_nodes(),
        PrefabChainBudgets {
            max_output_bytes: bound,
            ..chain.required_budgets()
        },
    ) {
        Ok(chain) => chain,
        Err(error) => panic!("exact output budget must parse: {}", error.code()),
    };
    assert_eq!(resolve(&roomy, &plan()).len(), 3);
}

#[test]
fn refused_parses_leave_the_chain_usable() {
    let chain = parse(three_nodes());
    let plan = plan();
    let before = resolve(&chain, &plan);
    let required = chain.required_budgets();
    let refused = [
        PrefabChainBudgets {
            max_nodes: required.max_nodes - 1,
            ..required
        },
        PrefabChainBudgets {
            max_fields: required.max_fields - 1,
            ..required
        },
        PrefabChainBudgets {
            max_bytes: required.max_bytes - 1,
            ..required
        },
        PrefabChainBudgets {
            max_depth: required.max_depth - 1,
            ..required
        },
    ];
    for budgets in refused {
        assert!(
            PrefabChain::new(three_nodes(), budgets).is_err(),
            "shrunken budgets must be refused"
        );
    }
    let after = resolve(&chain, &plan);
    assert_eq!(before, after);
    assert_eq!(before.resolved_fingerprint(), after.resolved_fingerprint());
    assert_eq!(chain.fingerprint(), parse(three_nodes()).fingerprint());
}

#[test]
fn instance_layer_outranks_the_chain_and_is_tagged() {
    let chain = parse(three_nodes());
    let plan = plan();
    let leaf_rank = chain.depth() as u32 - 1;
    let layer = OverrideLayer::new(
        OverrideSource::Instance,
        LayerRank::new(leaf_rank + 1),
        vec![entry(local(0), component(TRANSFORM), 0, &field_bytes(42.0))],
    );
    let resolved = match chain.resolve(ChainInstance::with_layer(&plan, &layer)) {
        Ok(fields) => fields,
        Err(error) => panic!("instance layer must resolve: {}", error.code()),
    };
    assert_field(
        &resolved,
        local(0),
        component(TRANSFORM),
        0,
        &field_bytes(42.0),
        FieldOrigin::Instance,
    );
    assert_eq!(resolved.instance_count(), 1);
    assert_eq!(resolved.inherited_count(), 2);
    // A non-overridden inherited value keeps its prefab origin.
    assert_field(
        &resolved,
        local(1),
        component(MATERIAL),
        0,
        &field_bytes(0.5),
        FieldOrigin::Prefab {
            depth: 0,
            id: prefab(7),
        },
    );
}

#[test]
fn instance_rank_must_exceed_leaf() {
    let chain = parse(three_nodes());
    let plan = plan();
    let leaf_rank = chain.depth() as u32 - 1;
    let tied = OverrideLayer::new(
        OverrideSource::Instance,
        LayerRank::new(leaf_rank),
        vec![entry(local(0), component(TRANSFORM), 0, &field_bytes(1.0))],
    );
    let error = resolve_error(&chain, ChainInstance::with_layer(&plan, &tied));
    assert!(matches!(
        error,
        PrefabChainError::InstanceRankBelowChain { .. }
    ));
    assert_eq!(error.code(), "prefab_chain/instance_rank");
}

#[test]
fn row_bytes_overlays_template_default() {
    let chain = parse(three_nodes());
    let plan = plan();
    let resolved = resolve(&chain, &plan);
    let mut default = Vec::new();
    for value in [9.0f32, 9.0, 9.0, 9.0] {
        default.extend_from_slice(&value.to_le_bytes());
    }
    let row = match resolved.row_bytes(&plan, local(0), component(TRANSFORM), &default) {
        Ok(row) => row,
        Err(error) => panic!("row must assemble: {}", error.code()),
    };
    assert_eq!(row.len(), TRANSFORM_ROW as usize);
    assert_eq!(&row[0..4], &field_bytes(3.0)[..]);
    assert_eq!(&row[4..8], &field_bytes(4.0)[..]);
    assert_eq!(&row[8..12], &field_bytes(9.0)[..]);
    assert_eq!(&row[12..16], &field_bytes(9.0)[..]);
}

#[test]
fn row_width_mismatch_and_unknown_component_are_refused() {
    let chain = parse(three_nodes());
    let plan = plan();
    let resolved = resolve(&chain, &plan);
    match resolved.row_bytes(&plan, local(0), component(TRANSFORM), &[0u8; 8]) {
        Ok(_) => panic!("a short default row must be refused"),
        Err(error) => assert!(matches!(error, PrefabChainError::RowWidthMismatch { .. })),
    }
    match resolved.row_bytes(&plan, local(0), component(0x99), &[0u8; 4]) {
        Ok(_) => panic!("an undeclared component must be refused"),
        Err(error) => assert!(matches!(error, PrefabChainError::UnknownComponent { .. })),
    }
}

#[test]
fn unknown_component_fields_are_dropped() {
    let chain = parse(vec![node(
        1,
        None,
        1,
        vec![entry(local(0), component(0x99), 0, &field_bytes(1.0))],
    )]);
    let resolved = resolve(&chain, &plan());
    assert!(resolved.is_empty());
    assert_eq!(resolved.dropped().len(), 1);
    assert_eq!(resolved.dropped()[0].reason(), DropReason::UnknownComponent);
}

#[test]
fn unknown_target_fields_are_dropped() {
    let chain = parse(vec![node(
        1,
        None,
        1,
        vec![entry(local(9), component(TRANSFORM), 0, &field_bytes(1.0))],
    )]);
    let resolved = resolve(&chain, &plan());
    assert!(resolved.is_empty());
    assert_eq!(resolved.dropped()[0].reason(), DropReason::UnknownTarget);
}

#[test]
fn duplicate_node_id_is_refused() {
    let nodes = vec![
        node(1, None, 1, Vec::new()),
        node(1, Some(1), 2, Vec::new()),
    ];
    let error = parse_error(nodes, PrefabChainBudgets::default());
    assert!(matches!(error, PrefabChainError::DuplicatePrefabId { .. }));
    assert_eq!(error.code(), "prefab_chain/duplicate_node");
}

#[test]
fn unknown_parent_is_refused() {
    let nodes = vec![node(1, Some(2), 1, Vec::new())];
    let error = parse_error(nodes, PrefabChainBudgets::default());
    assert!(matches!(error, PrefabChainError::UnknownParent { .. }));
    assert_eq!(error.code(), "prefab_chain/unknown_parent");
}

#[test]
fn branching_chain_is_refused() {
    let nodes = vec![
        node(1, None, 1, Vec::new()),
        node(2, Some(1), 1, Vec::new()),
        node(3, Some(1), 1, Vec::new()),
    ];
    let error = parse_error(nodes, PrefabChainBudgets::default());
    assert!(matches!(error, PrefabChainError::BranchingChain { .. }));
    assert_eq!(error.code(), "prefab_chain/branching");
}

#[test]
fn multiple_roots_are_refused() {
    let nodes = vec![node(1, None, 1, Vec::new()), node(2, None, 1, Vec::new())];
    let error = parse_error(nodes, PrefabChainBudgets::default());
    assert!(matches!(
        error,
        PrefabChainError::MultipleRoots { roots: 2 }
    ));
    assert_eq!(error.code(), "prefab_chain/multiple_roots");
}

#[test]
fn empty_chain_is_refused() {
    let error = parse_error(Vec::new(), PrefabChainBudgets::default());
    assert!(matches!(error, PrefabChainError::EmptyChain));
    assert_eq!(error.code(), "prefab_chain/empty");
}

#[test]
fn unordered_duplicate_and_overlapping_entries_are_refused() {
    let unordered = PrefabNode::new(
        prefab(1),
        None,
        1,
        vec![
            entry(local(0), component(TRANSFORM), 8, &field_bytes(1.0)),
            entry(local(0), component(TRANSFORM), 0, &field_bytes(2.0)),
        ],
    );
    assert!(matches!(
        unordered,
        Err(PrefabChainError::UnorderedField { .. })
    ));

    let duplicate = PrefabNode::new(
        prefab(1),
        None,
        1,
        vec![
            entry(local(0), component(TRANSFORM), 0, &field_bytes(1.0)),
            entry(local(0), component(TRANSFORM), 0, &field_bytes(2.0)),
        ],
    );
    assert!(matches!(
        duplicate,
        Err(PrefabChainError::DuplicateField { .. })
    ));

    let overlapping = PrefabNode::new(
        prefab(1),
        None,
        1,
        vec![
            entry(local(0), component(TRANSFORM), 0, &[0u8; 8]),
            entry(local(0), component(TRANSFORM), 4, &field_bytes(2.0)),
        ],
    );
    assert!(matches!(
        overlapping,
        Err(PrefabChainError::OverlappingField { .. })
    ));
}

#[test]
fn two_resolves_are_identical() {
    let chain = parse(three_nodes());
    let plan = plan();
    let first = resolve(&chain, &plan);
    let second = resolve(&chain, &plan);
    assert_eq!(first, second);
    assert_eq!(first.resolved_fingerprint(), second.resolved_fingerprint());
    assert_eq!(first.chain_fingerprint(), chain.fingerprint());
}

#[test]
fn fingerprint_covers_payload_and_generation() {
    let base = parse(three_nodes());
    // same shape, one payload byte differs.
    let mut mutated = three_nodes();
    let replacement = node(
        9,
        Some(8),
        3,
        vec![entry(local(0), component(TRANSFORM), 4, &field_bytes(4.5))],
    );
    mutated[2] = replacement;
    let mutated = parse(mutated);
    assert_ne!(base.fingerprint(), mutated.fingerprint());

    // same shape, one generation differs.
    let mut bumped = three_nodes();
    let replacement = node(
        8,
        Some(7),
        7,
        vec![entry(local(0), component(TRANSFORM), 0, &field_bytes(3.0))],
    );
    bumped[1] = replacement;
    let bumped = parse(bumped);
    assert_ne!(base.fingerprint(), bumped.fingerprint());
    assert_eq!(bumped.generation(), 7);

    let plan = plan();
    assert_ne!(
        resolve(&base, &plan).resolved_fingerprint(),
        resolve(&mutated, &plan).resolved_fingerprint()
    );
}
