//! Executable evidence for the scene transform hierarchy and its dirty
//! propagation.
//!
//! Nothing here trusts the incremental path to check itself. World transforms are
//! compared against a from-scratch, top-down recomposition over the same node
//! list, and index agreement is compared against a *fresh* index rebuilt from the
//! reported world boxes, so agreement is evidence rather than a tautology.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use crate::identity::LocalEntityId;
use crate::spatial_index::{
    Aabb3, IndexVersion, InstanceEntry, InstanceRef, SlotPath, SpatialIndex, SpatialIndexError,
    SpatialIndexLimits, MAX_COORD_MM,
};
use crate::transform::{
    Affine3, Axis3, FrameReport, HierarchyNode, SceneInstanceBounds, SceneTransforms,
    TransformBudget, TransformBudgetReject, TransformBudgetScope, TransformError,
    TransformHierarchy, TransformReport, BOUNDS_WORK, COMPOSE_WORK, FIXED_ONE, MAX_BASIS_Q16,
    VISIT_WORK,
};
use prism_ecs::entity::{Entities, Entity};

fn local(value: u32) -> LocalEntityId {
    LocalEntityId::new(value)
}

/// Distinct entity handles without touching a world.
fn entity_pool(count: usize) -> Vec<Entity> {
    let entities = Entities::default();
    (0..count).map(|_| entities.reserve_entity()).collect()
}

fn aabb(min: [i64; 3], max: [i64; 3]) -> Aabb3 {
    let valid = Aabb3::new(min, max);
    assert!(
        valid.is_some(),
        "fixture box {min:?}..{max:?} must be ordered"
    );
    match valid {
        Some(bounds) => bounds,
        None => Aabb3::origin(),
    }
}

fn translation(x: i64, y: i64, z: i64) -> Affine3 {
    let valid = Affine3::from_translation([x, y, z]);
    assert!(valid.is_some(), "fixture translation must be representable");
    match valid {
        Some(transform) => transform,
        None => Affine3::IDENTITY,
    }
}

fn rotation(axis: Axis3, turns: u32) -> Affine3 {
    Affine3::from_quarter_turns(axis, turns)
}

fn compose(outer: &Affine3, inner: &Affine3) -> Affine3 {
    let valid = outer.compose(inner);
    assert!(valid.is_some(), "fixture composition must be representable");
    match valid {
        Some(transform) => transform,
        None => Affine3::IDENTITY,
    }
}

fn node(local: LocalEntityId, parent: Option<LocalEntityId>, transform: Affine3) -> HierarchyNode {
    HierarchyNode {
        local,
        parent,
        transform,
    }
}

/// A `depth`-node chain: node `i` is one step right of `i - 1`, and every third
/// node also turns a quarter turn around z, so composition has to mix translation
/// and rotation instead of only adding offsets.
fn chain(depth: u32) -> Vec<HierarchyNode> {
    (0..depth)
        .map(|index| {
            let mut transform = translation(1_000, -250, 375);
            if index % 3 == 0 {
                transform = compose(&transform, &rotation(Axis3::Z, 1));
            }
            node(
                local(index),
                if index == 0 {
                    None
                } else {
                    Some(local(index - 1))
                },
                transform,
            )
        })
        .collect()
}

/// A ten-node tree whose pre-order is `0, 1, 4, 5, 2, 6, 3, 7, 8, 9`.
fn tree() -> Vec<HierarchyNode> {
    vec![
        node(local(0), None, translation(100, 0, 0)),
        node(local(1), Some(local(0)), translation(10, 0, 0)),
        node(local(4), Some(local(1)), translation(1, 0, 0)),
        node(
            local(5),
            Some(local(1)),
            compose(&translation(2, 0, 0), &rotation(Axis3::Z, 1)),
        ),
        node(local(2), Some(local(0)), translation(20, 0, 0)),
        node(local(6), Some(local(2)), translation(3, 0, 0)),
        node(local(3), Some(local(0)), translation(30, 0, 0)),
        node(local(7), Some(local(3)), translation(4, 0, 0)),
        node(local(8), Some(local(3)), translation(5, 0, 0)),
        node(local(9), Some(local(3)), translation(6, 0, 0)),
    ]
}

/// A complete 8-ary tree: `(8^(depth+1) - 1) / 7` nodes, `4681` at depth `4`.
fn complete_tree(depth: u32) -> Vec<HierarchyNode> {
    let total = (8_u32.pow(depth + 1) - 1) / 7;
    (0..total)
        .map(|index| {
            let mut transform = translation(
                i64::from(index % 11) * 10 - 50,
                i64::from(index % 5) * 7,
                i64::from(index % 3) * 3,
            );
            if index % 7 == 0 {
                transform = compose(&transform, &rotation(Axis3::X, (index / 7) % 4));
            }
            node(
                local(index),
                if index == 0 {
                    None
                } else {
                    Some(local((index - 1) / 8))
                },
                transform,
            )
        })
        .collect()
}

/// The local box every instance fixture uses.
fn unit_box() -> Aabb3 {
    aabb([0, 0, 0], [1_000, 1_000, 1_000])
}

fn instances_of(nodes: &[HierarchyNode], entities: &[Entity]) -> Vec<SceneInstanceBounds> {
    nodes
        .iter()
        .zip(entities.iter())
        .map(|(node, entity)| SceneInstanceBounds {
            local: node.local,
            path: SlotPath::root(),
            entity: *entity,
            bounds: unit_box(),
        })
        .collect()
}

/// Recomposes world transforms from zero, top-down, the way a caller with no
/// caching at all would: a pure function over the node list.
fn naive_worlds(nodes: &[HierarchyNode]) -> BTreeMap<LocalEntityId, Affine3> {
    let mut unresolved: Vec<&HierarchyNode> = nodes.iter().collect();
    let mut worlds = BTreeMap::new();
    while !unresolved.is_empty() {
        let mut remaining = Vec::new();
        let mut progress = 0usize;
        for node in unresolved {
            match node.parent {
                None => {
                    worlds.insert(node.local, node.transform);
                    progress += 1;
                }
                Some(parent) => match worlds.get(&parent).copied() {
                    Some(parent_world) => {
                        worlds.insert(node.local, compose(&parent_world, &node.transform));
                        progress += 1;
                    }
                    None => remaining.push(node),
                },
            }
        }
        assert!(
            progress > 0,
            "naive recomposition stalled, so the fixture has a cycle"
        );
        unresolved = remaining;
    }
    worlds
}

/// Compares every published world transform against the naive recomposition and
/// returns how many were compared.
fn compare_worlds(
    hierarchy: &TransformHierarchy,
    naive: &BTreeMap<LocalEntityId, Affine3>,
) -> usize {
    let mut compared = 0;
    for (expected_local, expected) in naive {
        let actual = hierarchy.world_transform_of(*expected_local);
        assert_eq!(
            actual.as_ref().ok(),
            Some(expected),
            "world transform of {expected_local:?} must match the naive recomposition bit for bit"
        );
        compared += 1;
    }
    compared
}

fn snapshot(hierarchy: &TransformHierarchy, locals: &[LocalEntityId]) -> Vec<Affine3> {
    locals
        .iter()
        .filter_map(|&local| hierarchy.world_transform_of(local).ok())
        .collect()
}

/// The union of the marked subtrees, ascending by local id: what a correct dirty
/// propagation must recompute.
fn expected_closure(nodes: &[HierarchyNode], marks: &[u32]) -> Vec<LocalEntityId> {
    let mut children: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for node in nodes {
        if let Some(parent) = node.parent {
            children.entry(parent.0).or_default().push(node.local.0);
        }
    }
    let mut closure = BTreeSet::new();
    let mut stack: Vec<u32> = marks.to_vec();
    while let Some(current) = stack.pop() {
        closure.insert(current);
        if let Some(kids) = children.get(&current) {
            stack.extend(kids.iter().copied());
        }
    }
    closure.into_iter().map(LocalEntityId::new).collect()
}

fn report_of(result: Result<TransformReport, TransformError>) -> Option<TransformReport> {
    assert!(
        result.is_ok(),
        "propagation must succeed: {:?}",
        result.err()
    );
    result.ok()
}

fn frame_of(result: Result<FrameReport, TransformError>) -> Option<FrameReport> {
    assert!(result.is_ok(), "frame must succeed: {:?}", result.err());
    result.ok()
}

fn budget_reject<T>(result: Result<T, TransformError>) -> Option<TransformBudgetReject> {
    match result {
        Err(TransformError::Budget(reject)) => Some(reject),
        _ => None,
    }
}

fn hits(scene: &mut SceneTransforms, query: &Aabb3) -> Vec<LocalEntityId> {
    let found = scene.query_aabb(query);
    assert!(found.is_ok(), "query must succeed: {:?}", found.err());
    match found {
        Ok(found) => found.iter().map(InstanceRef::local).collect(),
        Err(_) => Vec::new(),
    }
}

#[test]
fn affine_quarter_turns_are_exact() {
    for axis in [Axis3::X, Axis3::Y, Axis3::Z] {
        assert_eq!(
            rotation(axis, 0),
            Affine3::IDENTITY,
            "zero turns must be the identity"
        );
        assert_eq!(
            rotation(axis, 4),
            Affine3::IDENTITY,
            "four quarter turns must return to the identity"
        );
        for turns in 0..8 {
            assert_eq!(
                rotation(axis, turns),
                rotation(axis, turns % 4),
                "quarter turns must be periodic with period four"
            );
            let basis = rotation(axis, turns).basis();
            for value in basis.iter().flatten() {
                assert!(
                    *value == 0 || *value == FIXED_ONE || *value == -FIXED_ONE,
                    "a quarter turn must have exact 0/+1/-1 basis entries, got {value}"
                );
            }
            assert_eq!(
                rotation(axis, turns).translation(),
                [0, 0, 0],
                "a quarter turn must not translate"
            );
        }
    }

    // A 90° turn around z maps x to y exactly, so the box hull is exact too.
    let turned = rotation(Axis3::Z, 1).transform_aabb(&aabb([0, 0, 0], [1_000, 2_000, 3_000]));
    assert_eq!(
        turned,
        Some(aabb([-2_000, 0, 0], [0, 1_000, 3_000])),
        "a quarter turn must map the box hull exactly"
    );

    let sample = compose(&translation(5, -7, 9), &rotation(Axis3::Y, 3));
    assert_eq!(
        sample.compose(&Affine3::IDENTITY),
        Some(sample),
        "the identity must be a compose unit on the right"
    );
    assert_eq!(
        Affine3::IDENTITY.compose(&sample),
        Some(sample),
        "the identity must be a compose unit on the left"
    );
}

#[test]
fn affine_compose_matches_naive_product() {
    let outer = compose(&translation(120, -40, 7), &rotation(Axis3::X, 1));
    let inner = compose(&translation(-9, 3_000, 11), &rotation(Axis3::Z, 3));
    let composed = compose(&outer, &inner);

    // Naive i128 matrix product of the same two matrices, rounded the same way.
    let outer_basis = outer.basis();
    let inner_basis = inner.basis();
    for (row, outer_row) in outer_basis.iter().enumerate() {
        for (column, expected) in composed.basis()[row].iter().enumerate() {
            let mut sum = 0_i128;
            for (value, inner_row) in outer_row.iter().zip(inner_basis.iter()) {
                sum += i128::from(*value) * i128::from(inner_row[column]);
            }
            let rounded = if sum >= 0 {
                (sum + i128::from(1 << 15)) >> 16
            } else {
                -((-sum + i128::from(1 << 15)) >> 16)
            };
            assert_eq!(
                i128::from(*expected),
                rounded,
                "basis[{row}][{column}] must match the naive product"
            );
        }
    }

    let point = [123, -456, 789];
    let via_compose = composed.transform_point(point);
    let via_steps = inner
        .transform_point(point)
        .and_then(|middle| outer.transform_point(middle));
    assert_eq!(
        via_compose, via_steps,
        "compose must agree with applying the two transforms in order"
    );
}

#[test]
fn affine_range_limits_fail_closed() {
    let max_scale = Affine3::from_scale_q16([MAX_BASIS_Q16; 3]);
    assert!(max_scale.is_some(), "the maximum basis must be buildable");
    let doubled = match max_scale {
        Some(scale) => scale.compose(&scale),
        None => None,
    };
    assert!(
        doubled.is_none(),
        "composing the maximum basis with itself must overflow instead of wrapping"
    );

    let edge = translation(MAX_COORD_MM, 0, 0);
    assert!(
        edge.transform_point([MAX_COORD_MM, 0, 0]).is_none(),
        "a point beyond the millimetre range must be refused"
    );
    assert!(
        Affine3::from_translation([MAX_COORD_MM + 1, 0, 0]).is_none(),
        "a translation beyond the millimetre range must be refused"
    );
    assert!(
        Affine3::from_scale_q16([MAX_BASIS_Q16 + 1, 0, 0]).is_none(),
        "a basis beyond the fixed-point range must be refused"
    );
}

#[test]
fn chain_of_32_layers_matches_naive_recomposition() {
    let nodes = chain(32);
    let built = TransformHierarchy::new(nodes.clone());
    assert!(
        built.is_ok(),
        "the 32-layer chain must build: {:?}",
        built.err()
    );
    let Some(hierarchy) = built.ok() else {
        return;
    };

    assert_eq!(hierarchy.len(), 32, "the chain must hold 32 nodes");
    assert_eq!(
        hierarchy.depth_of(local(31)),
        Some(31),
        "the deepest node must sit at depth 31"
    );
    assert_eq!(
        hierarchy.subtree_size(local(0)),
        Some(32),
        "the root subtree must be the whole chain"
    );
    assert_eq!(
        hierarchy.subtree_size(local(31)),
        Some(1),
        "the leaf subtree must be one node"
    );
    assert_eq!(
        compare_worlds(&hierarchy, &naive_worlds(&nodes)),
        32,
        "all 32 layers must match the naive recomposition"
    );

    let deepest = hierarchy.world_transform_of(local(31));
    assert!(deepest.is_ok(), "the deepest transform must be readable");
    if let Ok(deepest) = deepest {
        assert_ne!(
            deepest,
            hierarchy
                .local_transform_of(local(31))
                .unwrap_or(Affine3::IDENTITY),
            "a 32-layer node must have a composed world transform, not its local one"
        );
    }

    let chains_of_15 = chain(15);
    let Some(short) = TransformHierarchy::new(chains_of_15.clone()).ok() else {
        return;
    };
    assert_eq!(
        compare_worlds(&short, &naive_worlds(&chains_of_15)),
        15,
        "a second depth must match its own naive recomposition"
    );
}

#[test]
fn leaf_change_recomputes_only_the_leaf() {
    let nodes = chain(32);
    let Some(mut hierarchy) = TransformHierarchy::new(nodes.clone()).ok() else {
        return;
    };
    let locals = chain(32).iter().map(|node| node.local).collect::<Vec<_>>();
    let before = snapshot(&hierarchy, &locals);

    let marked = hierarchy.set_local_transform(local(31), translation(1, 2, 3));
    assert_eq!(marked, Ok(true), "a fresh leaf mark must be new");
    assert_eq!(hierarchy.dirty_count(), 1, "exactly one node is marked");
    assert_eq!(
        hierarchy.pending_closure(),
        1,
        "the pending closure of a leaf is the leaf"
    );
    assert!(
        hierarchy.is_stale(local(31)),
        "the marked leaf must read as stale"
    );
    assert!(
        !hierarchy.is_stale(local(30)),
        "the leaf's parent must stay clean"
    );

    let Some(report) = report_of(hierarchy.propagate(&TransformBudget::default())) else {
        return;
    };
    assert_eq!(
        report.recomputed,
        vec![local(31)],
        "only the changed leaf may be recomposed, got {} nodes",
        report.recomputed.len()
    );
    assert_eq!(
        report.work,
        VISIT_WORK + COMPOSE_WORK,
        "one recomposed node must cost {VISIT_WORK} + {COMPOSE_WORK} work units"
    );
    assert_eq!(report.requested, 1, "one node was requested");
    assert_eq!(report.max_depth, 31, "the leaf sits at depth 31");
    assert_eq!(
        hierarchy.dirty_count(),
        0,
        "propagation must clear the mark"
    );

    // Every ancestor keeps the exact value it had before the leaf moved.
    let after = snapshot(&hierarchy, &locals);
    assert_eq!(
        &after[..31],
        &before[..31],
        "the 31 ancestors must be bit-for-bit untouched"
    );
    assert_ne!(
        after[31], before[31],
        "the leaf itself must have moved: {:?} -> {:?}",
        before[31], after[31]
    );

    // The new value must equal a rebuild from scratch with the same locals.
    let mut rebuilt_nodes = nodes;
    rebuilt_nodes[31].transform = translation(1, 2, 3);
    let Some(rebuilt) = TransformHierarchy::new(rebuilt_nodes).ok() else {
        return;
    };
    assert_eq!(
        hierarchy.world_transform_of(local(31)).ok(),
        rebuilt.world_transform_of(local(31)).ok(),
        "the incrementally recomposed leaf must equal a full rebuild"
    );
}

#[test]
fn root_change_recomputes_the_whole_subtree_only() {
    let Some(mut hierarchy) = TransformHierarchy::new(tree()).ok() else {
        return;
    };
    let preorder = vec![
        local(0),
        local(1),
        local(4),
        local(5),
        local(2),
        local(6),
        local(3),
        local(7),
        local(8),
        local(9),
    ];
    let before = snapshot(&hierarchy, &preorder);

    let marked = hierarchy.mark_dirty(local(1));
    assert_eq!(marked, Ok(true), "the first mark is new");
    let Some(report) = report_of(hierarchy.propagate(&TransformBudget::default())) else {
        return;
    };
    assert_eq!(
        report.recomputed,
        vec![local(1), local(4), local(5)],
        "only the subtree of local 1 may be recomposed, got {:?}",
        report.recomputed
    );
    assert_eq!(
        report.work,
        3 * (VISIT_WORK + COMPOSE_WORK),
        "three nodes must cost three recompositions"
    );
    assert_eq!(
        report.max_depth, 2,
        "the deepest node of the subtree is a grandchild"
    );

    let after = snapshot(&hierarchy, &preorder);
    for (index, (before, after)) in before.iter().zip(after.iter()).enumerate() {
        if (1..=2).contains(&index) {
            continue;
        }
        assert_eq!(
            before, after,
            "node {index} of the other subtrees must be untouched"
        );
    }
    assert_eq!(
        after[1], before[1],
        "marking a dirty root does not change a stored local transform"
    );

    // Replacing the root's local transform must recompose the whole tree.
    let Some(mut hierarchy) = TransformHierarchy::new(tree()).ok() else {
        return;
    };
    let marked = hierarchy.set_local_transform(local(0), translation(500, 0, 0));
    assert_eq!(marked, Ok(true), "the root mark is new");
    let Some(report) = report_of(hierarchy.propagate(&TransformBudget::default())) else {
        return;
    };
    assert_eq!(
        report.recomputed, preorder,
        "a root change must recompose all 10 nodes"
    );
    assert_eq!(
        report.work,
        10 * (VISIT_WORK + COMPOSE_WORK),
        "ten nodes must cost ten recompositions"
    );
    assert_eq!(report.max_depth, 2, "the tree is two levels deep");

    // The whole tree must still match a naive recomposition after the change.
    let mut changed = tree();
    changed[0].transform = translation(500, 0, 0);
    assert_eq!(
        compare_worlds(&hierarchy, &naive_worlds(&changed)),
        10,
        "the changed tree must match a naive recomposition"
    );
}

#[test]
fn redundant_marks_merge_into_one_closure() {
    let Some(mut hierarchy) = TransformHierarchy::new(tree()).ok() else {
        return;
    };
    assert_eq!(
        hierarchy.mark_dirty(local(4)),
        Ok(true),
        "the first mark is new"
    );
    assert_eq!(
        hierarchy.mark_dirty(local(5)),
        Ok(true),
        "a sibling mark is new"
    );
    assert_eq!(
        hierarchy.mark_dirty(local(1)),
        Ok(true),
        "the parent mark is new"
    );
    assert_eq!(
        hierarchy.mark_dirty(local(4)),
        Ok(false),
        "a mark under a dirty ancestor is redundant"
    );
    assert_eq!(
        hierarchy.mark_dirty(local(1)),
        Ok(false),
        "re-marking a dirty node is redundant"
    );

    let Some(report) = report_of(hierarchy.propagate(&TransformBudget::default())) else {
        return;
    };
    assert_eq!(
        report.recomputed,
        vec![local(1), local(4), local(5)],
        "merged marks must produce one pre-order closure"
    );
    assert_eq!(
        report.requested, 3,
        "three marks were requested even though the parent covers two of them"
    );
    assert_eq!(
        report.work,
        3 * (VISIT_WORK + COMPOSE_WORK),
        "the merged closure must be charged once per node"
    );
    assert_eq!(hierarchy.dirty_count(), 0, "the closure must be cleared");

    let Some(empty) = report_of(hierarchy.propagate(&TransformBudget::new(0, 0, 0))) else {
        return;
    };
    assert_eq!(
        empty.recomputed,
        Vec::new(),
        "a clean hierarchy must recompose nothing"
    );
    assert_eq!(empty.work, 0, "a clean hierarchy must spend no work");
}

#[test]
fn world_transform_is_stale_until_propagated() {
    let Some(mut hierarchy) = TransformHierarchy::new(tree()).ok() else {
        return;
    };
    assert_eq!(
        hierarchy.mark_dirty(local(3)),
        Ok(true),
        "mark the subtree root"
    );
    assert!(
        hierarchy.is_stale(local(7)),
        "a descendant of a dirty node is stale even though it is not marked"
    );
    assert!(
        !hierarchy.is_stale(local(2)),
        "an unrelated subtree is fresh"
    );
    assert_eq!(
        hierarchy.world_transform_of(local(7)),
        Err(TransformError::Stale { local: local(7) }),
        "reading a stale node must be an explicit error, not a stale value"
    );
    let Some(other_world) = hierarchy.world_transform_of(local(2)).ok() else {
        return;
    };
    assert_eq!(
        other_world,
        translation(120, 0, 0),
        "an unrelated node must keep its composed world transform"
    );

    let Some(report) = report_of(hierarchy.propagate(&TransformBudget::default())) else {
        return;
    };
    assert_eq!(
        report.recomputed,
        vec![local(3), local(7), local(8), local(9)],
        "the dirty subtree is the four nodes under local 3"
    );
    assert!(
        hierarchy.world_transform_of(local(7)).is_ok(),
        "propagation must make the subtree readable again"
    );
}

#[test]
fn hierarchy_budgets_reject_without_publishing() {
    let Some(mut hierarchy) = TransformHierarchy::new(chain(32)).ok() else {
        return;
    };
    let locals = chain(32).iter().map(|node| node.local).collect::<Vec<_>>();
    let before = snapshot(&hierarchy, &locals);
    assert_eq!(before.len(), 32, "a clean chain must be fully readable");
    assert_eq!(
        hierarchy.mark_dirty(local(0)),
        Ok(true),
        "mark the chain root"
    );

    let dirty_reject =
        budget_reject(hierarchy.propagate(&TransformBudget::new(31, 100_000, 100_000)));
    assert_eq!(
        dirty_reject,
        Some(TransformBudgetReject {
            scope: TransformBudgetScope::Dirty,
            limit: 31,
            required: 32,
        }),
        "one dirty slot too few must be refused"
    );
    assert_eq!(
        hierarchy.pending_closure(),
        32,
        "a dirty-budget rejection must consume no part of the closure"
    );
    assert_eq!(
        hierarchy.dirty_count(),
        1,
        "a rejected frame must keep its dirty marks"
    );
    assert_eq!(
        snapshot(&hierarchy, &locals).len(),
        0,
        "a rejected frame must leave every world transform unpublished"
    );

    let full_work = 32 * (VISIT_WORK + COMPOSE_WORK);
    let work_reject =
        budget_reject(hierarchy.propagate(&TransformBudget::new(32, full_work - 1, 100_000)));
    assert_eq!(
        work_reject,
        Some(TransformBudgetReject {
            scope: TransformBudgetScope::Work,
            limit: full_work - 1,
            required: full_work,
        }),
        "one work unit too few must be refused"
    );
    assert_eq!(
        hierarchy.pending_closure(),
        32,
        "a work-budget rejection must consume no part of the closure"
    );
    assert_eq!(
        hierarchy.dirty_count(),
        1,
        "a work rejection must keep the dirty mark"
    );

    let Some(report) = report_of(hierarchy.propagate(&TransformBudget::new(32, full_work, 0)))
    else {
        return;
    };
    assert_eq!(
        report.recomputed.len(),
        32,
        "the exact budget must be admitted"
    );
    assert_eq!(report.work, full_work, "the reported work must be exact");
    assert_eq!(
        snapshot(&hierarchy, &locals),
        before,
        "the admitted frame must republish the same values the clean chain held"
    );
    assert_eq!(
        compare_worlds(&hierarchy, &naive_worlds(&chain(32))),
        32,
        "the admitted frame must still be correct"
    );
}

#[test]
fn scene_index_follows_world_transforms() {
    let nodes = chain(8);
    let entities = entity_pool(nodes.len());
    let instances = instances_of(&nodes, &entities);
    let limits = SpatialIndexLimits::default();
    let built = SceneTransforms::new(nodes.clone(), instances, limits);
    assert!(built.is_ok(), "the scene must build: {:?}", built.err());
    let Some(mut scene) = built.ok() else {
        return;
    };

    let start = scene.index_version();
    assert_eq!(scene.instance_count(), 8, "all eight nodes are indexed");
    for node in &nodes {
        assert_eq!(
            scene.bounds_of(node.local),
            scene
                .world_transform_of(node.local)
                .ok()
                .and_then(|world| world.transform_aabb(&unit_box())),
            "the cached index box must be the published world box"
        );
    }
    assert_eq!(
        hits(&mut scene, &aabb([10, 10, 10], [240, 700, 990])),
        vec![local(0)],
        "the initial index must answer the root's own footprint"
    );

    let marked = scene.set_local_transform(local(0), translation(0, 5_000, 0));
    assert_eq!(marked, Ok(true), "the root mark is new");
    let Some(report) = frame_of(scene.apply(&TransformBudget::default())) else {
        return;
    };
    assert_eq!(
        report.recomputed,
        nodes.iter().map(|node| node.local).collect::<Vec<_>>(),
        "a root change must recompose all eight instances"
    );
    assert_eq!(report.moved, 8, "all eight boxes must move");
    assert_eq!(
        report.index_updates, 8,
        "the index must take eight replacements"
    );
    assert_eq!(
        report.transform_work,
        8 * (VISIT_WORK + COMPOSE_WORK),
        "eight composed transforms"
    );
    assert_eq!(report.bounds_work, 8 * BOUNDS_WORK, "eight mapped boxes");
    assert_eq!(
        report.work,
        8 * (VISIT_WORK + COMPOSE_WORK + BOUNDS_WORK),
        "the frame work must be transform work plus bounds work"
    );
    assert_eq!(
        report.index_version,
        start.next(),
        "one non-empty batch must bump the version exactly once"
    );
    assert!(
        report.index_version > start,
        "the version must be monotone: {} -> {}",
        start.value(),
        report.index_version.value()
    );
    assert_eq!(
        scene.world_transform_of(local(0)).ok(),
        Some(translation(0, 5_000, 0)),
        "the published root transform must be the stored local one"
    );

    // The old footprint is empty, the new one holds exactly the moved root.
    assert_eq!(
        hits(&mut scene, &aabb([10, 10, 10], [990, 990, 990])),
        Vec::new(),
        "the stale footprint must answer nothing"
    );
    assert_eq!(
        hits(&mut scene, &aabb([10, 5_010, 10], [990, 5_990, 990])),
        vec![local(0)],
        "the new footprint must answer the moved instance"
    );

    // The incrementally maintained index must equal one rebuilt from scratch.
    let mut entries = Vec::new();
    for node in &nodes {
        let Some(bounds) = scene.bounds_of(node.local) else {
            continue;
        };
        entries.push(InstanceEntry {
            path: SlotPath::root(),
            local: node.local,
            entity: entities[node.local.0 as usize],
            bounds,
        });
    }
    let rebuilt = SpatialIndex::build(limits, entries);
    assert!(rebuilt.is_ok(), "the reference build must succeed");
    if let Ok(fresh) = rebuilt {
        assert!(
            scene.index().same_contents(&fresh),
            "the incremental index must hold the same contents as a fresh build"
        );
    }

    let stale = scene.query_aabb_at(start, &aabb([10, 5_010, 10], [990, 5_990, 990]));
    assert!(
        matches!(
            stale,
            Err(TransformError::Index(SpatialIndexError::Stale { .. }))
        ),
        "an old version must be refused instead of answering stale boxes"
    );
    let current = scene.index_version();
    let fresh_hit = scene.query_aabb_at(current, &aabb([10, 5_010, 10], [990, 5_990, 990]));
    assert!(
        fresh_hit.is_ok(),
        "the current version must answer: {:?}",
        fresh_hit.err()
    );
}

#[test]
fn scene_budgets_reject_without_half_update() {
    let nodes = chain(4);
    let entities = entity_pool(nodes.len());
    let instances = instances_of(&nodes, &entities);
    let built = SceneTransforms::new(nodes.clone(), instances, SpatialIndexLimits::default());
    assert!(built.is_ok(), "the scene must build: {:?}", built.err());
    let Some(mut scene) = built.ok() else {
        return;
    };
    let version = scene.index_version();
    let before: Vec<Aabb3> = nodes
        .iter()
        .filter_map(|node| scene.bounds_of(node.local))
        .collect();
    assert_eq!(before.len(), 4, "four cached boxes");
    assert_eq!(
        scene.set_local_transform(local(0), translation(2_000, 0, 0)),
        Ok(true),
        "the root mark is new"
    );

    let frame_work = 4 * (VISIT_WORK + COMPOSE_WORK + BOUNDS_WORK);
    let index_reject = budget_reject(scene.apply(&TransformBudget::new(4, frame_work, 3)));
    assert_eq!(
        index_reject,
        Some(TransformBudgetReject {
            scope: TransformBudgetScope::IndexUpdates,
            limit: 3,
            required: 4,
        }),
        "one index replacement too few must be refused"
    );
    assert_eq!(
        scene.index_version(),
        version,
        "a rejected frame must not bump the index version"
    );
    assert_eq!(
        scene.bounds_of(local(0)),
        Some(before[0]),
        "a rejected frame must leave the cached box alone"
    );
    assert_eq!(
        hits(&mut scene, &aabb([10, 10, 10], [240, 700, 990])),
        vec![local(0)],
        "a rejected frame must leave the index boxes alone"
    );
    assert_eq!(
        scene.dirty_count(),
        1,
        "a rejected frame must keep the dirty mark for a retry"
    );

    let work_reject = budget_reject(scene.apply(&TransformBudget::new(4, frame_work - 1, 4)));
    assert_eq!(
        work_reject,
        Some(TransformBudgetReject {
            scope: TransformBudgetScope::Work,
            limit: frame_work - 1,
            required: frame_work,
        }),
        "the work budget must cover transform work plus bounds work"
    );
    assert_eq!(
        scene.index_version(),
        version,
        "a work rejection must not bump the index version"
    );

    let dirty_reject = budget_reject(scene.apply(&TransformBudget::new(3, frame_work, 4)));
    assert_eq!(
        dirty_reject,
        Some(TransformBudgetReject {
            scope: TransformBudgetScope::Dirty,
            limit: 3,
            required: 4,
        }),
        "one dirty slot too few must be refused"
    );

    let Some(report) = frame_of(scene.apply(&TransformBudget::new(4, frame_work, 4))) else {
        return;
    };
    assert_eq!(report.moved, 4, "the retried frame must move every box");
    assert_eq!(
        report.index_updates, 4,
        "the retried frame must replace four boxes"
    );
    assert_eq!(
        report.work, frame_work,
        "the retried frame must spend exactly the budgeted work"
    );
    assert_eq!(
        scene.index_version(),
        version.next(),
        "the retried frame must bump the version once"
    );
    assert_eq!(
        scene.dirty_count(),
        0,
        "the retried frame must clear the mark"
    );
}

#[test]
fn frame_is_deterministic_across_two_runs() {
    let nodes = complete_tree(4);
    assert_eq!(
        nodes.len(),
        4_681,
        "an 8-ary tree of depth 4 has 4681 nodes"
    );
    let entities = entity_pool(nodes.len());
    let instances = instances_of(&nodes, &entities);

    let first = SceneTransforms::new(
        nodes.clone(),
        instances.clone(),
        SpatialIndexLimits::default(),
    );
    let second = SceneTransforms::new(nodes.clone(), instances, SpatialIndexLimits::default());
    assert!(
        first.is_ok(),
        "the first scene must build: {:?}",
        first.err()
    );
    assert!(
        second.is_ok(),
        "the second scene must build: {:?}",
        second.err()
    );
    let (Some(mut first), Some(mut second)) = (first.ok(), second.ok()) else {
        return;
    };

    for round in 0..2 {
        let stride = if round == 0 { 97 } else { 89 };
        let marks: Vec<u32> = (0..nodes.len())
            .filter(|index| index % stride == 0)
            .filter_map(|index| u32::try_from(index).ok())
            .collect();
        for &mark in &marks {
            let transform = translation(i64::from(mark) + 1, -3, 5);
            let first_mark = first.set_local_transform(local(mark), transform);
            let second_mark = second.set_local_transform(local(mark), transform);
            assert_eq!(first_mark, second_mark, "identical marks must agree");
        }
        let first_report = frame_of(first.apply(&TransformBudget::default()));
        let second_report = frame_of(second.apply(&TransformBudget::default()));
        assert_eq!(
            first_report, second_report,
            "round {round}: two identical runs must produce identical reports"
        );

        let mut compared = 0usize;
        for node in &nodes {
            assert_eq!(
                first.bounds_of(node.local),
                second.bounds_of(node.local),
                "round {round}: cached box of {:?} must agree",
                node.local
            );
            assert_eq!(
                first.world_transform_of(node.local).ok(),
                second.world_transform_of(node.local).ok(),
                "round {round}: world transform of {:?} must agree",
                node.local
            );
            compared += 1;
        }
        assert_eq!(
            compared, 4_681,
            "round {round}: every node must be compared"
        );

        let Some(report) = first_report else {
            return;
        };
        let mut reported = report.recomputed.clone();
        reported.sort_unstable();
        assert_eq!(
            reported,
            expected_closure(&nodes, &marks),
            "round {round}: the recomputed set must be exactly the union of the marked subtrees"
        );
        assert!(
            reported.windows(2).all(|pair| pair[0] < pair[1]),
            "round {round}: the recomputed set must not repeat a node"
        );
        assert!(
            report.index_version > IndexVersion::initial(),
            "a non-empty frame must publish a version"
        );
    }
}

#[test]
fn full_recompute_versus_dirty_work() {
    let nodes = complete_tree(4);
    let entities = entity_pool(nodes.len());
    let instances = instances_of(&nodes, &entities);
    let built = SceneTransforms::new(nodes.clone(), instances, SpatialIndexLimits::default());
    assert!(built.is_ok(), "the scene must build: {:?}", built.err());
    let Some(mut scene) = built.ok() else {
        return;
    };

    // Whole-scene frame: replace the root transform, so every instance moves.
    assert_eq!(
        scene.set_local_transform(local(0), translation(1_000, 0, 0)),
        Ok(true),
        "the root mark is new"
    );
    let Some(full) = frame_of(scene.apply(&TransformBudget::default())) else {
        return;
    };
    assert_eq!(
        full.recomputed.len(),
        4_681,
        "the full frame recomposes all"
    );
    assert_eq!(
        full.transform_work,
        4_681 * 37,
        "4681 * (1 + 36) transform work"
    );
    assert_eq!(full.bounds_work, 4_681 * 24, "4681 * 24 bounds work");
    assert_eq!(full.work, 285_541, "4681 * (37 + 24) = 285541 total work");
    assert_eq!(full.moved, 4_681, "every box moves under a root change");
    assert_eq!(full.index_updates, 4_681, "every index box is replaced");

    // Leaf-only frame: no other instance may be touched.
    assert_eq!(
        scene.set_local_transform(local(4_680), translation(1, 2, 3)),
        Ok(true),
        "the leaf mark is new"
    );
    let Some(leaf) = frame_of(scene.apply(&TransformBudget::default())) else {
        return;
    };
    assert_eq!(
        leaf.recomputed,
        vec![local(4_680)],
        "only the leaf recomposes"
    );
    assert_eq!(
        leaf.transform_work, 37,
        "one node costs 1 + 36 transform work"
    );
    assert_eq!(leaf.bounds_work, 24, "one box costs 24 bounds work");
    assert_eq!(leaf.work, 61, "one leaf costs 61 work units");
    assert_eq!(leaf.moved, 1, "only the leaf box moves");
    assert_eq!(leaf.index_updates, 1, "one index box is replaced");
    assert_eq!(
        full.work / leaf.work,
        4_681,
        "the full frame must cost 4681 times the dirty leaf frame ({} / {})",
        full.work,
        leaf.work
    );
    assert_eq!(
        full.transform_work / leaf.transform_work,
        4_681,
        "the transform work ratio must be the node count"
    );
}

#[test]
fn invalid_hierarchies_and_instances_are_rejected() {
    let duplicate = TransformHierarchy::new(vec![
        node(local(1), None, translation(0, 0, 0)),
        node(local(1), None, translation(0, 0, 0)),
    ]);
    assert_eq!(
        duplicate.err(),
        Some(TransformError::DuplicateLocal(local(1))),
        "a repeated local id must be refused"
    );

    let missing =
        TransformHierarchy::new(vec![node(local(1), Some(local(9)), translation(0, 0, 0))]);
    assert_eq!(
        missing.err(),
        Some(TransformError::MissingParent {
            child: local(1),
            parent: local(9),
        }),
        "a dangling parent link must be refused"
    );

    let cycle = TransformHierarchy::new(vec![
        node(local(0), Some(local(1)), translation(0, 0, 0)),
        node(local(1), Some(local(0)), translation(0, 0, 0)),
    ]);
    assert_eq!(
        cycle.err(),
        Some(TransformError::Cycle(local(0))),
        "a two-node cycle must be refused and name its smallest local id"
    );

    let self_parent =
        TransformHierarchy::new(vec![node(local(0), Some(local(0)), translation(0, 0, 0))]);
    assert_eq!(
        self_parent.err(),
        Some(TransformError::Cycle(local(0))),
        "a self parent must be refused"
    );

    let nodes = vec![node(local(0), None, translation(0, 0, 0))];
    let entities = entity_pool(4);
    let unknown = SceneTransforms::new(
        nodes.clone(),
        vec![SceneInstanceBounds {
            local: local(7),
            path: SlotPath::root(),
            entity: entities[0],
            bounds: unit_box(),
        }],
        SpatialIndexLimits::default(),
    );
    assert_eq!(
        unknown.err(),
        Some(TransformError::UnknownInstance(local(7))),
        "an instance that names no node must be refused"
    );

    let duplicated = SceneTransforms::new(
        nodes.clone(),
        vec![
            SceneInstanceBounds {
                local: local(0),
                path: SlotPath::root(),
                entity: entities[0],
                bounds: unit_box(),
            },
            SceneInstanceBounds {
                local: local(0),
                path: SlotPath::root(),
                entity: entities[1],
                bounds: unit_box(),
            },
        ],
        SpatialIndexLimits::default(),
    );
    assert_eq!(
        duplicated.err(),
        Some(TransformError::DuplicateInstance(local(0))),
        "two instances with one local id must be refused"
    );

    let too_many = SceneTransforms::new(
        nodes,
        vec![SceneInstanceBounds {
            local: local(0),
            path: SlotPath::root(),
            entity: entities[2],
            bounds: unit_box(),
        }],
        SpatialIndexLimits {
            max_instances: 0,
            ..SpatialIndexLimits::default()
        },
    );
    assert!(
        matches!(
            too_many.err(),
            Some(TransformError::Index(
                SpatialIndexError::InstanceBudget { .. }
            ))
        ),
        "the index budget must surface as an index error"
    );

    let Some(mut hierarchy) =
        TransformHierarchy::new(vec![node(local(0), None, translation(0, 0, 0))]).ok()
    else {
        return;
    };
    assert_eq!(
        hierarchy.mark_dirty(local(9)),
        Err(TransformError::UnknownLocal(local(9))),
        "marking an unknown node must be an error"
    );
    assert_eq!(
        hierarchy.set_local_transform(local(9), translation(0, 0, 0)),
        Err(TransformError::UnknownLocal(local(9))),
        "setting an unknown node must be an error"
    );
    assert_eq!(
        hierarchy.world_transform_of(local(9)),
        Err(TransformError::UnknownLocal(local(9))),
        "reading an unknown node must be an error"
    );
    assert_eq!(
        hierarchy.children_of(local(9)).map(Iterator::count),
        None,
        "an unknown node has no children"
    );
    assert!(
        !hierarchy.is_marked(local(9)),
        "an unknown node is not marked"
    );
}

#[test]
fn children_roots_and_lookups_are_ordered() {
    let Some(hierarchy) = TransformHierarchy::new(tree()).ok() else {
        return;
    };
    assert_eq!(
        hierarchy.roots().collect::<Vec<_>>(),
        vec![local(0)],
        "the tree has one root"
    );
    let children = hierarchy.children_of(local(3));
    assert_eq!(
        children.map(Iterator::collect::<Vec<_>>),
        Some(vec![local(7), local(8), local(9)]),
        "children must ascend by local id"
    );
    assert_eq!(
        hierarchy.children_of(local(3)).map(Iterator::count),
        Some(3),
        "local 3 has three children"
    );
    assert_eq!(
        hierarchy.children_of(local(7)).map(Iterator::count),
        Some(0),
        "a leaf has no children"
    );
    assert_eq!(hierarchy.parent_of(local(9)), Some(local(3)));
    assert_eq!(hierarchy.parent_of(local(0)), None, "a root has no parent");
    assert_eq!(
        hierarchy.depth_of(local(0)),
        Some(0),
        "a root sits at depth 0"
    );
    assert_eq!(
        hierarchy.depth_of(local(6)),
        Some(2),
        "local 6 sits at depth 2"
    );
    assert_eq!(
        hierarchy.position_of(local(9)),
        Some(9),
        "local 9 is the last node in pre-order"
    );
    assert_eq!(hierarchy.len(), 10, "the fixture holds ten nodes");
    assert!(!hierarchy.is_empty(), "the fixture is not empty");
    assert!(
        TransformHierarchy::new(Vec::new()).is_ok(),
        "an empty hierarchy must be buildable"
    );
    if let Ok(empty) = TransformHierarchy::new(Vec::new()) {
        assert!(empty.is_empty(), "an empty hierarchy must report empty");
        assert_eq!(empty.roots().count(), 0, "an empty hierarchy has no roots");
        assert_eq!(
            empty.pending_closure(),
            0,
            "an empty hierarchy has no pending closure"
        );
    }
}

#[test]
fn rotated_box_mapping_matches_corner_walk() {
    let nodes = vec![node(
        local(0),
        None,
        compose(&translation(500, -500, 0), &rotation(Axis3::Z, 1)),
    )];
    let entities = entity_pool(1);
    let built = SceneTransforms::new(
        nodes.clone(),
        instances_of(&nodes, &entities),
        SpatialIndexLimits::default(),
    );
    assert!(
        built.is_ok(),
        "the rotated scene must build: {:?}",
        built.err()
    );
    let Some(scene) = built.ok() else {
        return;
    };

    let Some(world) = scene.world_transform_of(local(0)).ok() else {
        return;
    };
    let Some(bounds) = scene.bounds_of(local(0)) else {
        return;
    };
    let Some(expected) = world.transform_aabb(&unit_box()) else {
        return;
    };
    assert_eq!(
        bounds, expected,
        "the indexed box must be the mapped local box"
    );

    // Independent corner walk: min/max over the eight mapped corners.
    let mut low = [i64::MAX; 3];
    let mut high = [i64::MIN; 3];
    for x in [0, 1_000] {
        for y in [0, 1_000] {
            for z in [0, 1_000] {
                let Some(corner) = world.transform_point([x, y, z]) else {
                    return;
                };
                for ((low, high), value) in low.iter_mut().zip(high.iter_mut()).zip(corner.iter()) {
                    *low = (*low).min(*value);
                    *high = (*high).max(*value);
                }
            }
        }
    }
    assert_eq!(
        Some(aabb(low, high)),
        Some(bounds),
        "the mapped box must be the hull of its eight mapped corners"
    );
    assert_eq!(
        bounds.min(),
        [-500, -500, 0],
        "a quarter turn around z must rotate the box footprint"
    );
    assert_eq!(bounds.max(), [500, 500, 1_000], "the far corner must match");
}
