//! Executable evidence for the deterministic HLOD cluster partitioner.
//!
//! Every test either builds the partition it needs or records a failed
//! assertion; nothing here unwraps an error, so a failure reports which step
//! broke instead of a panic site.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    build_hlod_clusters, HlodClusterBounds, HlodClusterBudget, HlodClusterBudgetKind,
    HlodClusterConfig, HlodClusterError, HlodClusterErrorPolicy, HlodClusterLeaf,
    HlodClusterPartition,
};

/// Identity seed used by every test.
const SEED: u64 = 0x5eed_1234;
/// World units between two neighbouring leaves of a test grid.
const STEP: i32 = 10;
/// World units between two neighbouring leaves of a binary ladder.
const LADDER_STEP: i32 = 16;

/// Returns the projection coefficients used by most tests.
///
/// The scale equals the error budget, so a derived switch distance is exactly
/// the world-space error in units; that keeps the expected numbers readable.
fn policy() -> HlodClusterErrorPolicy {
    HlodClusterErrorPolicy::new(1000, 1000, 1, 100_000, 4)
}

/// Returns a budget that no test exceeds by accident.
fn generous_budget() -> HlodClusterBudget {
    HlodClusterBudget::new(1024, 1_000_000, 1024, 10_000_000)
}

/// Returns a configuration with the given member range and depth cap.
fn config_with(min_members: u32, max_members: u32, max_level: u32) -> HlodClusterConfig {
    HlodClusterConfig::new(
        min_members,
        max_members,
        max_level,
        policy(),
        generous_budget(),
        SEED,
    )
}

/// Returns the default 4x4-plane configuration: two to four members, depth two.
fn config() -> HlodClusterConfig {
    config_with(2, 4, 2)
}

/// Builds a partition, recording a failed assertion when the build fails.
///
/// Folding the message into the helper keeps a failing test reporting the step
/// that broke instead of a panic site, without unwrapping the result.
fn try_build(
    config: HlodClusterConfig,
    leaves: &[HlodClusterLeaf],
    message: &str,
) -> Option<HlodClusterPartition> {
    accepted(build_hlod_clusters(config, leaves), message)
}

/// Returns the value of a successful result, or records a failed assertion.
fn accepted<T>(outcome: Result<T, HlodClusterError>, message: &str) -> Option<T> {
    assert!(outcome.is_ok(), "{message}");
    outcome.ok()
}

/// Returns the error of a rejection, or records a failed assertion.
fn rejected<T>(outcome: Result<T, HlodClusterError>, message: &str) -> Option<HlodClusterError> {
    assert!(outcome.is_err(), "{message}");
    outcome.err()
}

/// Returns the value of an `Option`, or records a failed assertion.
fn present<T>(value: Option<T>, message: &str) -> Option<T> {
    assert!(value.is_some(), "{message}");
    value
}

/// Returns the sixteen leaves of a 4x4 grid on the `z = 0` plane.
///
/// Identity is row-major, so leaf `4 * row + column` sits at
/// `[10 * column, 10 * row, 0]` and every leaf is a zero-volume point.
fn grid_leaves() -> Vec<HlodClusterLeaf> {
    let mut leaves = Vec::with_capacity(16);
    for row in 0..4_u32 {
        for column in 0..4_u32 {
            let id = u64::from(row * 4 + column);
            let at = [column as i32 * STEP, row as i32 * STEP, 0];
            leaves.push(HlodClusterLeaf::new(
                id,
                HlodClusterBounds::point(at),
                id ^ 0xa5a5,
            ));
        }
    }
    leaves
}

/// Returns `count` leaves on the `x` axis, one every sixteen units.
///
/// Sixteen is the cell size of the derived cube for this extent at the finest
/// resolution, so a ladder of these leaves nests exactly as a binary
/// subdivision: every level doubles the proxy span and therefore the error.
fn ladder_leaves(count: u64) -> Vec<HlodClusterLeaf> {
    let mut leaves = Vec::with_capacity(count as usize);
    for id in 0..count {
        let at = [id as i32 * LADDER_STEP, 0, 0];
        leaves.push(HlodClusterLeaf::new(
            id,
            HlodClusterBounds::point(at),
            id ^ 0x3c3c,
        ));
    }
    leaves
}

/// Returns the identities of a partition's clusters in stored order.
fn node_ids(partition: &HlodClusterPartition) -> Vec<u64> {
    partition.nodes().iter().map(|node| node.id()).collect()
}

/// Returns the cluster count of one level.
fn level_size(partition: &HlodClusterPartition, level: u32) -> usize {
    partition.clusters_at_level(level).count()
}

#[test]
fn grid_of_sixteen_leaves_builds_two_levels_with_expected_counts() {
    let Some(partition) = try_build(config(), &grid_leaves(), "the 4x4 grid must partition") else {
        return;
    };

    // Four finest cells of four leaves, then one root over the four cells.
    assert_eq!(partition.level_count(), 2, "device depth");
    assert_eq!(partition.level_counts(), vec![4, 1], "clusters per level");
    assert_eq!(partition.cluster_count(), 5);
    assert_eq!(partition.roots().len(), 1, "exactly one root");

    for level in 1..=2 {
        for node in partition.clusters_at_level(level) {
            assert!(
                node.child_count() >= 2,
                "a cluster must merge at least two children"
            );
            assert!(node.members().windows(2).all(|pair| pair[0] < pair[1]));
        }
    }

    // Level one groups four neighbouring points: the cell spans ten units on
    // both axes, so the half-diagonal is ceil(sqrt(200) / 2) = 8.
    for node in partition.clusters_at_level(1) {
        assert_eq!(node.child_count(), 4);
        assert_eq!(node.members().len(), 4);
        assert_eq!(node.radius_units(), 8);
        assert_eq!(node.error_units(), 8, "points expand to the cell radius");
        assert_eq!(node.enter_distance(), 8);
        assert_eq!(node.bounds().extent(), [10, 10, 0]);
    }

    // The root spans the whole grid: ceil(sqrt(1800) / 2) = 22, and it expands
    // the level-one proxy by 22 - 8 = 14 units.
    let Some(root) = present(
        partition.clusters_at_level(2).next(),
        "the root level must hold one cluster",
    ) else {
        return;
    };
    assert_eq!(root.child_count(), 4);
    assert_eq!(root.radius_units(), 22);
    assert_eq!(root.error_units(), 14);
    assert_eq!(root.enter_distance(), 14);
    assert_eq!(root.bounds().extent(), [30, 30, 0]);
    assert_eq!(root.members(), (0..16).collect::<Vec<u64>>().as_slice());
    assert_eq!(root.parent(), None);

    // Every level-one cluster is a child of the root.
    for node in partition.clusters_at_level(1) {
        assert_eq!(node.parent(), Some(root.id()));
        assert!(root.bounds().contains(node.bounds()));
    }

    // The recorded work matches the arithmetic the budget was checked against.
    let work = partition.work();
    assert_eq!(work.leaves, 16);
    assert_eq!(
        work.merge_steps, 20,
        "16 level-one children plus 4 root children"
    );
    assert_eq!(work.clusters, 5);
    assert_eq!(work.member_links, 32, "4 * 4 members plus 16 at the root");
    assert_eq!(work.units(), 176);
}

#[test]
fn level_cap_of_one_groups_leaves_without_a_parent() {
    let Some(partition) = try_build(
        config_with(2, 4, 1),
        &grid_leaves(),
        "the capped grid must partition",
    ) else {
        return;
    };
    // One resolution only: sixteen leaves split into four balanced chunks.
    assert_eq!(partition.level_counts(), vec![4]);
    assert_eq!(partition.cluster_count(), 4);
    assert_eq!(level_size(&partition, 1), 4);
    for node in partition.nodes() {
        assert_eq!(node.parent(), None, "no level above the cap exists");
        assert_eq!(node.child_count(), 4);
        assert_eq!(node.members().len(), 4);
    }
    // The four roots together cover every leaf exactly once.
    let mut covered: Vec<u64> = partition
        .roots()
        .iter()
        .flat_map(|id| match partition.node(*id) {
            Some(node) => node.members().to_vec(),
            None => Vec::new(),
        })
        .collect();
    covered.sort_unstable();
    assert_eq!(covered, (0..16).collect::<Vec<u64>>());
}

#[test]
fn permuting_the_leaf_table_produces_the_same_partition() {
    let leaves = grid_leaves();
    let mut reversed = leaves.clone();
    reversed.reverse();
    // A rotation that shares no prefix with either previous order.
    let mut rotated = leaves.clone();
    rotated.rotate_left(7);

    let Some(base) = try_build(config(), &leaves, "canonical order must build") else {
        return;
    };
    let Some(from_reversed) = try_build(config(), &reversed, "reversed order must build") else {
        return;
    };
    let Some(from_rotated) = try_build(config(), &rotated, "rotated order must build") else {
        return;
    };

    assert_eq!(base.input_hash(), from_reversed.input_hash());
    assert_eq!(base.partition_hash(), from_reversed.partition_hash());
    assert_eq!(base.partition_hash(), from_rotated.partition_hash());
    assert_eq!(node_ids(&base), node_ids(&from_reversed));
    assert_eq!(node_ids(&base), node_ids(&from_rotated));
    assert_eq!(base.level_counts(), from_rotated.level_counts());
    assert_eq!(base.roots(), from_rotated.roots());
    assert_eq!(base.leaves(), from_rotated.leaves());
    assert_eq!(base.leaves(), (0..16).collect::<Vec<u64>>().as_slice());
}

#[test]
fn deleting_one_leaf_changes_at_most_depth_plus_one_clusters() {
    let leaves = grid_leaves();
    let kept: Vec<HlodClusterLeaf> = leaves.iter().copied().filter(|leaf| leaf.id != 5).collect();

    let Some(base) = try_build(config(), &leaves, "the full grid must build") else {
        return;
    };
    let Some(reduced) = try_build(config(), &kept, "the reduced grid must build") else {
        return;
    };

    // An interior removal cannot move the extent-derived grid.
    assert_eq!(base.root_span_bits(), reduced.root_span_bits());
    assert_eq!(base.root_min(), reduced.root_min());

    let diff = base.diff(&reduced);
    // The edited cell and the root are rewritten; the other three cells keep
    // their identity, so exactly two identity slots changed.
    assert_eq!(diff.removed, 2);
    assert_eq!(diff.added, 2);
    assert_eq!(diff.changed(), 2);
    assert_eq!(diff.total(), 4);
    assert!(diff.removed <= partition_depth_bound(&base));
    assert!(
        diff.changed() <= partition_depth_bound(&base),
        "locality bound must hold"
    );

    let shared = base
        .nodes()
        .iter()
        .filter(|node| reduced.node(node.id()).is_some())
        .count();
    assert_eq!(shared, 3, "the three untouched cells survive verbatim");
    assert_eq!(reduced.cluster_count(), 5);
    assert_eq!(reduced.clusters_at_level(1).count(), 4);
    assert_eq!(reduced.roots().len(), 1);
}

#[test]
fn inserting_one_leaf_invalidates_only_its_ancestor_chain() {
    let leaves = grid_leaves();
    let mut grown = leaves.clone();
    // An interior insert: the union extent and therefore the root cube stay put.
    grown.push(HlodClusterLeaf::new(
        200,
        HlodClusterBounds::point([5, 5, 0]),
        0xcafe,
    ));

    let Some(base) = try_build(config(), &leaves, "the full grid must build") else {
        return;
    };
    let Some(extended) = try_build(config(), &grown, "the grown grid must build") else {
        return;
    };

    assert_eq!(base.root_span_bits(), extended.root_span_bits());
    assert_eq!(base.root_min(), extended.root_min());

    // Exactly the ancestor chain of the new leaf is invalidated: its cell and
    // the root.
    let diff = base.diff(&extended);
    assert_eq!(diff.removed, 2);
    assert_eq!(partition_depth_bound(&base), 3);
    assert!(
        diff.removed <= partition_depth_bound(&base),
        "the invalidated set is the ancestor chain"
    );

    // The cell now holds five leaves, one above the cap, so it splits into a
    // chunk of three and a chunk of two. The coarsest resolution holds five
    // children against the same cap, so it splits as well and the hierarchy
    // becomes a two-root forest over the sibling chunks.
    assert_eq!(extended.clusters_at_level(1).count(), 5);
    assert_eq!(extended.level_counts(), vec![5, 2]);
    assert_eq!(extended.roots().len(), 2, "an over-wide top level splits");
    assert_eq!(diff.added, 4, "two cell chunks plus two root chunks");
    assert_eq!(diff.total(), 6);

    let covered: usize = extended
        .roots()
        .iter()
        .filter_map(|id| extended.node(*id))
        .map(|node| node.members().len())
        .sum();
    assert_eq!(covered, 17, "the roots together cover every leaf");
    assert_eq!(extended.leaves().len(), 17);

    // With a cap that absorbs the fifth leaf nothing splits, and the churn is
    // the ancestor chain on both sides: two removed, two added.
    let Some(roomy) = try_build(
        config_with(2, 8, 2),
        &grown,
        "the grown grid must build under a wider cap",
    ) else {
        return;
    };
    let Some(roomy_base) = try_build(
        config_with(2, 8, 2),
        &leaves,
        "the full grid must build under a wider cap",
    ) else {
        return;
    };
    let roomy_diff = roomy_base.diff(&roomy);
    assert_eq!(roomy_diff.removed, 2);
    assert_eq!(roomy_diff.added, 2);
    assert_eq!(roomy_diff.changed(), 2);
    assert!(roomy_diff.changed() <= partition_depth_bound(&roomy_base));
    assert_eq!(roomy.roots().len(), 1);
    assert_eq!(roomy.clusters_at_level(1).count(), 4);
    let Some(root) = present(
        roomy.roots().first().and_then(|id| roomy.node(*id)),
        "the wide-cap root must exist",
    ) else {
        return;
    };
    assert_eq!(root.members().len(), 17);
}

/// Returns the locality bound `max_level + 1` of a partition.
fn partition_depth_bound(partition: &HlodClusterPartition) -> u32 {
    partition.max_level() + 1
}

#[test]
fn enter_distance_follows_bounds_and_error_proportionally() {
    // A binary ladder on one axis: each level doubles the span, so each level
    // doubles the added volume and therefore the switch distance. Spacing the
    // leaves by the cell size keeps every level balanced.
    let Some(partition) = try_build(
        config_with(2, 2, 4),
        &ladder_leaves(8),
        "the binary ladder must build",
    ) else {
        return;
    };
    assert_eq!(partition.level_counts(), vec![4, 2, 1]);

    let expected = [(8_u64, 8_u32), (16, 16), (32, 32)];
    for (index, (error, distance)) in expected.iter().enumerate() {
        let level = index as u32 + 1;
        for node in partition.clusters_at_level(level) {
            assert_eq!(node.error_units(), *error, "added volume at level {level}");
            assert_eq!(node.enter_distance(), *distance);
            assert_eq!(node.enter_distance(), policy().enter_distance(*error));
            // The chosen distance is exactly where the projected error meets
            // the configured budget, because the scale equals that budget.
            assert_eq!(
                policy().screen_error_milli(*error, *distance),
                policy().max_screen_error_milli
            );
        }
    }

    // Doubling the error doubles the distance, and the ladder is monotone.
    let distances: Vec<u32> = (1..=3)
        .filter_map(|level| partition.clusters_at_level(level).next())
        .map(|node| node.enter_distance())
        .collect();
    assert_eq!(distances, vec![8, 16, 32]);
    assert_eq!(distances[1], distances[0] * 2);
    assert_eq!(distances[2], distances[1] * 2);
    assert!(distances.windows(2).all(|pair| pair[0] < pair[1]));

    // The root doubles the span once more: it covers the whole ladder.
    let Some(root) = present(partition.clusters_at_level(3).next(), "the root must exist") else {
        return;
    };
    assert_eq!(root.radius_units(), 56);
    assert_eq!(root.error_units(), 32);
    assert_eq!(root.bounds().extent(), [112, 0, 0]);
}

#[test]
fn enter_distance_is_monotone_and_clamped_by_the_policy() {
    let scaled = HlodClusterErrorPolicy::new(2000, 1000, 1, 500, 6);
    // Half the scale-to-budget ratio doubles every distance.
    assert_eq!(scaled.enter_distance(50), 100);
    assert_eq!(scaled.enter_distance(100), 200);

    let mut previous = 0_u32;
    for error in 1_u64..=200 {
        let distance = policy().enter_distance(error);
        assert!(distance >= previous, "distance must never fall with error");
        assert!(distance >= policy().min_enter_distance);
        assert!(distance <= policy().distance_ceiling);
        previous = distance;
    }
    // The floor covers a proxy that adds no volume at all, the ceiling absorbs
    // an error far above the projection budget.
    assert_eq!(policy().enter_distance(0), policy().min_enter_distance);
    assert_eq!(
        policy().enter_distance(1_000_000),
        policy().distance_ceiling
    );
}

#[test]
fn cluster_projections_are_valid_declarations_for_every_node() {
    let Some(partition) = try_build(
        config_with(2, 2, 4),
        &ladder_leaves(8),
        "the binary ladder must build",
    ) else {
        return;
    };
    for node in partition.nodes() {
        let Some(declaration) = accepted(
            partition.hlod_cluster(node.id()),
            "every node must project to a declaration",
        ) else {
            return;
        };
        assert_eq!(declaration.id(), node.id());
        assert_eq!(declaration.members(), node.members());
        assert!(
            declaration.levels().len() >= 2,
            "a projection always declares the member set plus at least its own proxy"
        );
        assert_eq!(declaration.levels()[0].enter_distance, 0);
        assert_eq!(declaration.levels()[0].asset_key, node.leaf_set_asset_key());
        for level in declaration.levels() {
            assert_eq!(level.transition_width, policy().transition_width);
        }
    }

    // A finest-level cluster resolves leaf set, own proxy, parent, and root.
    let Some(finest) = present(
        partition.clusters_at_level(1).next(),
        "level one must hold clusters",
    ) else {
        return;
    };
    let Some(declaration) = accepted(
        partition.hlod_cluster(finest.id()),
        "the level-one cluster must project",
    ) else {
        return;
    };
    let distances: Vec<u32> = declaration
        .levels()
        .iter()
        .map(|level| level.enter_distance)
        .collect();
    assert_eq!(distances, vec![0, 8, 16, 32]);
    assert_eq!(declaration.levels()[1].asset_key, finest.id());
    // The declaration is consumed by the existing selector unchanged.
    assert_eq!(declaration.level_for_distance(4), 0);
    assert_eq!(declaration.level_for_distance(8), 1);
    assert_eq!(declaration.level_for_distance(12), 1);
    assert_eq!(declaration.level_for_distance(16), 2);
    assert_eq!(declaration.level_for_distance(20), 2);
    assert_eq!(declaration.level_for_distance(32), 3);
    assert_eq!(declaration.level_for_distance(1000), 3);

    // The root projects to a two-entry declaration: the member set and itself.
    let Some(root) = present(partition.clusters_at_level(3).next(), "the root must exist") else {
        return;
    };
    let Some(root_declaration) =
        accepted(partition.hlod_cluster(root.id()), "the root must project")
    else {
        return;
    };
    assert_eq!(root_declaration.levels().len(), 2);
    assert_eq!(root_declaration.levels()[1].enter_distance, 32);

    // An unknown identity is reported, not defaulted.
    let Some(error) = rejected(
        partition.hlod_cluster(0xdead_beef),
        "an unknown cluster must be reported",
    ) else {
        return;
    };
    assert_eq!(error, HlodClusterError::UnknownCluster(0xdead_beef));
}

#[test]
fn two_runs_produce_bit_identical_results() {
    let leaves = grid_leaves();
    let Some(first) = try_build(config(), &leaves, "the first run must build") else {
        return;
    };
    let Some(second) = try_build(config(), &leaves, "the second run must build") else {
        return;
    };
    assert_eq!(first.input_hash(), second.input_hash());
    assert_eq!(first.partition_hash(), second.partition_hash());
    assert_eq!(node_ids(&first), node_ids(&second));
    assert_eq!(first.roots(), second.roots());
    assert_eq!(first.diff(&second).changed(), 0);
    // A different seed is a different partition.
    let reseeded = HlodClusterConfig::new(2, 4, 2, policy(), generous_budget(), SEED ^ 1);
    let Some(other) = try_build(reseeded, &leaves, "the reseeded run must build") else {
        return;
    };
    assert_ne!(other.partition_hash(), first.partition_hash());
}

#[test]
fn revising_one_leaf_content_rewrites_only_its_ancestors() {
    let leaves = grid_leaves();
    let mut revised = leaves.clone();
    // Same geometry, new content revision: the cell and the root must change.
    let revised_leaf = present(
        revised.iter_mut().find(|leaf| leaf.id == 5),
        "leaf 5 must exist",
    );
    let Some(leaf) = revised_leaf else {
        return;
    };
    leaf.content_hash ^= 0xffff;

    let Some(base) = try_build(config(), &leaves, "the base grid must build") else {
        return;
    };
    let Some(updated) = try_build(config(), &revised, "the revised grid must build") else {
        return;
    };
    assert_ne!(updated.input_hash(), base.input_hash());
    assert_ne!(updated.partition_hash(), base.partition_hash());
    let diff = base.diff(&updated);
    assert_eq!(diff.changed(), 2, "one cell plus the root");
    assert_eq!(
        base.nodes()
            .iter()
            .filter(|node| updated.node(node.id()).is_some())
            .count(),
        3
    );
}

#[test]
fn empty_input_yields_an_empty_partition() {
    let Some(empty) = try_build(config(), &[], "an empty table must partition") else {
        return;
    };
    assert_eq!(empty.cluster_count(), 0);
    assert_eq!(empty.level_count(), 0);
    assert!(empty.level_counts().is_empty());
    assert!(empty.roots().is_empty());
    assert!(empty.leaves().is_empty());
    assert_eq!(empty.undersized_clusters(), 0);
    assert_eq!(empty.root_span_bits(), 0);
    assert_eq!(empty.work().units(), 0);

    let Some(again) = try_build(config(), &[], "the repeat must partition") else {
        return;
    };
    assert_eq!(empty.partition_hash(), again.partition_hash());
}

#[test]
fn a_single_leaf_yields_no_cluster() {
    let leaves = [HlodClusterLeaf::new(
        7,
        HlodClusterBounds::point([1, 2, 3]),
        0x11,
    )];
    let Some(partition) = try_build(config(), &leaves, "a single leaf is valid input") else {
        return;
    };
    // A one-member proxy is a copy of the leaf, so no cluster is emitted.
    assert_eq!(partition.cluster_count(), 0);
    assert!(partition.roots().is_empty());
    assert_eq!(partition.leaves(), [7]);
    let Some(error) = rejected(
        partition.hlod_cluster(7),
        "a leaf identity is not a cluster identity",
    ) else {
        return;
    };
    assert_eq!(error, HlodClusterError::UnknownCluster(7));
}

#[test]
fn coincident_leaves_split_into_balanced_clusters() {
    let mut leaves = Vec::with_capacity(8);
    for id in 0..8_u64 {
        leaves.push(HlodClusterLeaf::new(
            id,
            HlodClusterBounds::point([4, 4, 4]),
            id ^ 0x77,
        ));
    }
    let Some(partition) = try_build(
        config_with(2, 4, 3),
        &leaves,
        "coincident leaves must partition",
    ) else {
        return;
    };
    // One cell holds all eight: it splits into two chunks of four, then the two
    // chunks merge at the coarser resolution.
    assert_eq!(partition.level_counts(), vec![2, 1]);
    assert_eq!(partition.cluster_count(), 3);
    for node in partition.clusters_at_level(1) {
        assert_eq!(node.members().len(), 4);
        assert!(node.bounds().is_zero_volume(), "points stay coincident");
        assert_eq!(node.radius_units(), 0, "a point adds no volume");
        assert_eq!(node.error_units(), 0);
        assert_eq!(node.enter_distance(), policy().min_enter_distance);
    }
    let Some(root) = present(
        partition.clusters_at_level(2).next(),
        "the coincident root must exist",
    ) else {
        return;
    };
    assert_eq!(root.members(), (0..8).collect::<Vec<u64>>().as_slice());
    assert_eq!(root.child_count(), 2);
    assert!(root.bounds().contains(HlodClusterBounds::point([4, 4, 4])));
}

#[test]
fn zero_volume_bounds_report_zero_radius_and_zero_extent() {
    let point = HlodClusterBounds::point([-5, 9, 0]);
    assert!(point.is_zero_volume());
    assert_eq!(point.extent(), [0, 0, 0]);
    assert_eq!(point.center(), [-5, 9, 0]);
    assert_eq!(point.radius_units(), 0);
    let proxy = point.to_hlod_bounds();
    assert_eq!(proxy.radius, 0.0);
    assert_eq!(proxy.min, [-5.0, 9.0, 0.0]);
    assert_eq!(proxy.max, [-5.0, 9.0, 0.0]);
    assert_eq!(proxy.center, [-5.0, 9.0, 0.0]);

    // An inverted corner pair is normalized instead of rejected.
    let normalized = HlodClusterBounds::new([10, 0, -3], [-10, 5, 3]);
    assert_eq!(normalized.min, [-10, 0, -3]);
    assert_eq!(normalized.max, [10, 5, 3]);
    assert_eq!(normalized.extent(), [20, 5, 6]);
}

#[test]
fn extreme_span_uses_exact_arithmetic_and_saturates() {
    let leaves = [
        HlodClusterLeaf::new(
            0,
            HlodClusterBounds::point([i32::MIN, i32::MIN, i32::MIN]),
            0x01,
        ),
        HlodClusterLeaf::new(
            1,
            HlodClusterBounds::point([i32::MAX, i32::MAX, i32::MAX]),
            0x02,
        ),
    ];
    let Some(partition) = try_build(config(), &leaves, "the full i32 span must partition") else {
        return;
    };
    // The extent needs 32 bits; the derived cube covers the whole domain.
    assert_eq!(partition.root_span_bits(), 32);
    assert_eq!(partition.root_min(), [i64::from(i32::MIN); 3]);
    assert_eq!(partition.level_counts(), vec![1]);
    let Some(root) = present(
        partition.clusters_at_level(1).next(),
        "the extreme root must exist",
    ) else {
        return;
    };
    assert_eq!(root.bounds().extent(), [u32::MAX; 3]);
    assert!(
        root.radius_units() > 3_000_000_000,
        "half the domain diagonal is billions of units"
    );
    // The projected distance saturates instead of overflowing.
    assert_eq!(root.enter_distance(), policy().distance_ceiling);

    // Pinning a cube smaller than the input extent is rejected up front.
    let Some(error) = rejected(
        build_hlod_clusters(config().with_span_bits(8), &leaves),
        "a too-small pinned cube must be rejected",
    ) else {
        return;
    };
    assert_eq!(
        error,
        HlodClusterError::SpanTooSmall {
            required_bits: 32,
            pinned_bits: 8,
        }
    );
    // A cube beyond the supported exponent range is an invalid configuration.
    let Some(error) = rejected(
        build_hlod_clusters(config().with_span_bits(40), &leaves),
        "an unsupported exponent must be rejected",
    ) else {
        return;
    };
    assert_eq!(error, HlodClusterError::InvalidConfig);
}

#[test]
fn collinear_leaves_leave_two_axes_degenerate() {
    let mut leaves = Vec::with_capacity(4);
    for (id, x) in [0_i32, 100, 200, 300].iter().enumerate() {
        leaves.push(HlodClusterLeaf::new(
            id as u64,
            HlodClusterBounds::point([*x, 0, 0]),
            0x09,
        ));
    }
    let Some(partition) = try_build(
        config_with(2, 2, 3),
        &leaves,
        "a collinear set must partition",
    ) else {
        return;
    };
    assert_eq!(partition.cluster_count(), 3);
    assert_eq!(partition.roots().len(), 1);
    let Some(root) = present(
        partition.roots().first().and_then(|id| partition.node(*id)),
        "the collinear root must exist",
    ) else {
        return;
    };
    assert_eq!(root.bounds().extent(), [300, 0, 0]);
    assert_eq!(root.members().len(), 4);
    assert_eq!(root.radius_units(), 150, "half the axis span");
}

#[test]
fn undersized_clusters_are_reported_not_crossed() {
    // Twelve coincident leaves fit three chunks of four: the minimum is met.
    let mut twelve = Vec::with_capacity(12);
    for id in 0..12_u64 {
        twelve.push(HlodClusterLeaf::new(
            id,
            HlodClusterBounds::point([0, 0, 0]),
            id,
        ));
    }
    let Some(satisfied) = try_build(
        config_with(3, 4, 2),
        &twelve,
        "twelve leaves must partition",
    ) else {
        return;
    };
    assert_eq!(satisfied.undersized_clusters(), 0);
    for node in satisfied.clusters_at_level(1) {
        assert_eq!(node.child_count(), 4);
        assert!(!node.is_undersized(3));
    }

    // Five coincident leaves cannot fill a minimum of three per cluster, so the
    // split is balanced at three plus two and the short one is reported.
    let mut five = Vec::with_capacity(5);
    for id in 0..5_u64 {
        five.push(HlodClusterLeaf::new(
            id,
            HlodClusterBounds::point([0, 0, 0]),
            id,
        ));
    }
    let Some(short) = try_build(config_with(3, 4, 2), &five, "five leaves must partition") else {
        return;
    };
    let sizes: Vec<usize> = short
        .clusters_at_level(1)
        .map(|node| node.child_count())
        .collect();
    assert_eq!(sizes, vec![3, 2]);
    assert_eq!(short.undersized_clusters(), 2, "the pair and the root");
}

#[test]
fn duplicate_leaf_identity_is_rejected() {
    let leaves = [
        HlodClusterLeaf::new(7, HlodClusterBounds::point([0, 0, 0]), 1),
        HlodClusterLeaf::new(7, HlodClusterBounds::point([5, 0, 0]), 2),
    ];
    let Some(error) = rejected(
        build_hlod_clusters(config(), &leaves),
        "a duplicate identity must be rejected",
    ) else {
        return;
    };
    assert_eq!(error, HlodClusterError::DuplicateLeaf(7));
}

#[test]
fn leaf_budget_is_checked_before_anything_is_allocated() {
    let leaves = grid_leaves();
    let budget = HlodClusterBudget::new(15, 1_000_000, 1024, 10_000_000);
    let config = HlodClusterConfig::new(2, 4, 2, policy(), budget, SEED);
    let Some(error) = rejected(
        build_hlod_clusters(config, &leaves),
        "sixteen leaves exceed a budget of fifteen",
    ) else {
        return;
    };
    assert_eq!(
        error,
        HlodClusterError::BudgetExceeded {
            kind: HlodClusterBudgetKind::Leaves,
            required: 16,
            limit: 15,
        }
    );
}

#[test]
fn merge_step_budget_is_checked_before_anything_is_allocated() {
    let leaves = grid_leaves();
    // The grid commits 20 child links; one fewer must be rejected.
    let budget = HlodClusterBudget::new(16, 19, 1024, 10_000_000);
    let config = HlodClusterConfig::new(2, 4, 2, policy(), budget, SEED);
    let Some(error) = rejected(
        build_hlod_clusters(config, &leaves),
        "twenty links exceed a budget of nineteen",
    ) else {
        return;
    };
    assert_eq!(
        error,
        HlodClusterError::BudgetExceeded {
            kind: HlodClusterBudgetKind::MergeSteps,
            required: 20,
            limit: 19,
        }
    );
}

#[test]
fn cluster_budget_is_checked_before_anything_is_allocated() {
    let leaves = grid_leaves();
    // The grid emits five clusters; one fewer must be rejected.
    let budget = HlodClusterBudget::new(16, 20, 4, 10_000_000);
    let config = HlodClusterConfig::new(2, 4, 2, policy(), budget, SEED);
    let Some(error) = rejected(
        build_hlod_clusters(config, &leaves),
        "five clusters exceed a budget of four",
    ) else {
        return;
    };
    assert_eq!(
        error,
        HlodClusterError::BudgetExceeded {
            kind: HlodClusterBudgetKind::Clusters,
            required: 5,
            limit: 4,
        }
    );
}

#[test]
fn work_budget_is_checked_before_anything_is_allocated() {
    let leaves = grid_leaves();
    // The grid charges 176 work units; one fewer must be rejected.
    let budget = HlodClusterBudget::new(16, 20, 5, 175);
    let config = HlodClusterConfig::new(2, 4, 2, policy(), budget, SEED);
    let Some(error) = rejected(
        build_hlod_clusters(config, &leaves),
        "176 units exceed a budget of 175",
    ) else {
        return;
    };
    assert_eq!(
        error,
        HlodClusterError::BudgetExceeded {
            kind: HlodClusterBudgetKind::Work,
            required: 176,
            limit: 175,
        }
    );

    // Exactly the required limits are admitted, with the same recorded work.
    let exact = HlodClusterBudget::new(16, 20, 5, 176);
    let config = HlodClusterConfig::new(2, 4, 2, policy(), exact, SEED);
    let Some(partition) = try_build(config, &leaves, "the exact budget must be admitted") else {
        return;
    };
    assert_eq!(partition.work().units(), 176);
}

#[test]
fn invalid_configurations_are_rejected() {
    let leaves = [HlodClusterLeaf::new(
        1,
        HlodClusterBounds::point([0, 0, 0]),
        0,
    )];
    let mut cases: Vec<HlodClusterConfig> = Vec::new();

    let mut no_minimum = config();
    no_minimum.min_members = 0;
    cases.push(no_minimum);

    let mut inverted = config();
    inverted.max_members = 1;
    cases.push(inverted);

    let mut no_depth = config();
    no_depth.max_level = 0;
    cases.push(no_depth);

    let mut no_band = config();
    no_band.error.transition_width = 0;
    cases.push(no_band);

    let mut bad_floor = config();
    bad_floor.error.min_enter_distance = bad_floor.error.distance_ceiling + 1;
    cases.push(bad_floor);

    let mut no_scale = config();
    no_scale.error.screen_scale_milli = 0;
    cases.push(no_scale);

    let mut no_work = config();
    no_work.budget.max_work = 0;
    cases.push(no_work);

    for config in cases {
        let Some(error) = rejected(
            build_hlod_clusters(config, &leaves),
            "an inconsistent configuration must be rejected",
        ) else {
            return;
        };
        assert_eq!(error, HlodClusterError::InvalidConfig);
    }
}
