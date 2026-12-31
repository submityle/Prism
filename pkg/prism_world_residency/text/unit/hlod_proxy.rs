//! Executable evidence for the deterministic HLOD proxy-mesh builder.
//!
//! Every test either builds the cluster partition it needs or records a failed
//! assertion; nothing here unwraps an error, so a failure reports which step
//! broke instead of a panic site.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    build_hlod_clusters, build_hlod_proxy, HlodClusterBounds, HlodClusterBudget, HlodClusterConfig,
    HlodClusterError, HlodClusterErrorPolicy, HlodClusterLeaf, HlodClusterNode,
    HlodClusterPartition, HlodProxyBudget, HlodProxyBudgetKind, HlodProxyConfig, HlodProxyError,
    HlodProxyMesh, PROXY_INDEX_COUNT, PROXY_TRIANGLE_COUNT, PROXY_VERTEX_COUNT,
};

/// Identity seed used by every test.
const SEED: u64 = 0x5eed_1234;
/// World units between two neighbouring leaves of the fixture grid.
const STEP: i32 = 10;
/// Edge length of one fixture leaf.
const LEAF_SIZE: i32 = 8;
/// Leaves per axis of the fixture grid.
const GRID: i32 = 4;
/// Bytes one encoded proxy must report.
const PROXY_BYTES: u64 = 352;

/// Returns the projection coefficients used by most tests.
///
/// The scale equals the error budget, so a switch distance is numerically the
/// world-space error and the expected numbers stay readable.
fn policy() -> HlodClusterErrorPolicy {
    HlodClusterErrorPolicy::new(1000, 1000, 1, 100_000, 4)
}

/// Returns a policy whose minimum switch distance dominates every small error.
fn floor_policy() -> HlodClusterErrorPolicy {
    HlodClusterErrorPolicy::new(1000, 1000, 50, 100_000, 4)
}

/// Returns a budget that exactly fits one box proxy for four members.
fn budget() -> HlodProxyBudget {
    HlodProxyBudget::new(PROXY_VERTEX_COUNT, PROXY_INDEX_COUNT, PROXY_BYTES, 4096)
}

/// Returns the proxy configuration used by most tests.
fn config() -> HlodProxyConfig {
    HlodProxyConfig::new(policy(), budget(), SEED, 64)
}

/// Returns the cluster configuration of the fixture partition.
fn cluster_config() -> HlodClusterConfig {
    HlodClusterConfig::new(
        2,
        4,
        2,
        policy(),
        HlodClusterBudget::new(64, 100_000, 64, 1_000_000),
        SEED,
    )
}

/// Returns the bounds of the fixture leaf at grid cell `(x, z)`.
fn leaf_bounds(x: i32, z: i32) -> HlodClusterBounds {
    let origin = [x * STEP, 0, z * STEP];
    HlodClusterBounds::new(
        origin,
        [
            origin[0] + LEAF_SIZE,
            origin[1] + LEAF_SIZE,
            origin[2] + LEAF_SIZE,
        ],
    )
}

/// Returns the fixture grid of leaves, one per cell.
fn grid_leaves() -> Vec<HlodClusterLeaf> {
    let mut leaves = Vec::new();
    for z in 0..GRID {
        for x in 0..GRID {
            let index = (z * GRID + x) as u64;
            leaves.push(HlodClusterLeaf::new(
                index + 1,
                leaf_bounds(x, z),
                0x1000 + index,
            ));
        }
    }
    leaves
}

/// Builds the fixture partition, recording a failed assertion when it fails.
fn grid_partition() -> Option<HlodClusterPartition> {
    accepted(
        build_hlod_clusters(cluster_config(), &grid_leaves()),
        "the fixture partition must build",
    )
}

/// Returns the leaves of the given cluster in input order.
fn members_of(
    partition: &HlodClusterPartition,
    node_id: u64,
    leaves: &[HlodClusterLeaf],
) -> Vec<HlodClusterLeaf> {
    let Some(node) = partition.node(node_id) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for leaf in leaves {
        if node.members().binary_search(&leaf.id).is_ok() {
            out.push(*leaf);
        }
    }
    out
}

/// Builds the proxy of one cluster, recording a failed assertion when it fails.
fn proxy_of(
    partition: &HlodClusterPartition,
    node_id: u64,
    leaves: &[HlodClusterLeaf],
    config: HlodProxyConfig,
) -> Option<HlodProxyMesh> {
    let node = partition.node(node_id)?;
    let member_leaves = members_of(partition, node_id, leaves);
    accepted(
        build_hlod_proxy(node, &member_leaves, config),
        "the proxy must build for a valid member set",
    )
}

/// Returns the value of a successful result, or records a failed assertion.
fn accepted<T, E>(outcome: Result<T, E>, message: &str) -> Option<T> {
    assert!(outcome.is_ok(), "{message}");
    outcome.ok()
}

/// Returns the budget rejection of a build, or records a failed assertion.
fn budget_rejection(
    outcome: Result<HlodProxyMesh, HlodProxyError>,
) -> Option<(HlodProxyBudgetKind, u64, u64)> {
    assert!(
        outcome.is_err(),
        "the build must be rejected by a budget limit"
    );
    match outcome {
        Err(HlodProxyError::BudgetExceeded {
            kind,
            required,
            limit,
        }) => Some((kind, required, limit)),
        _ => None,
    }
}

/// Returns a level-one cluster of the fixture partition.
///
/// Level-one clusters are the ones whose children are leaves, so a proxy for one
/// of them must declare exactly the node's error (see
/// `switch_distance_follows_the_cluster_error_model`).
fn level_one_cluster(partition: &HlodClusterPartition) -> Option<&HlodClusterNode> {
    let count = partition.clusters_at_level(1).count();
    assert!(count >= 1, "the fixture must produce a level-one cluster");
    partition.clusters_at_level(1).next()
}

/// Reads a little-endian `i32` at `at`, or reports a short buffer as `None`.
fn read_i32(bytes: &[u8], at: usize) -> Option<i32> {
    let slice = bytes.get(at..at + 4)?;
    let array: [u8; 4] = slice.try_into().ok()?;
    Some(i32::from_le_bytes(array))
}

/// Reads a little-endian `u64` at `at`, or reports a short buffer as `None`.
fn read_u64(bytes: &[u8], at: usize) -> Option<u64> {
    let slice = bytes.get(at..at + 8)?;
    let array: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(array))
}

/// Returns the sample points of a box: its corners, edge midpoints and center.
///
/// Sampling the interior keeps the containment test from only checking the eight
/// corners of the union, which a box built from the union would trivially pass.
fn sample_inside(bounds: HlodClusterBounds) -> Vec<[i32; 3]> {
    let mut out = Vec::new();
    for zi in 0..=2_i64 {
        for yi in 0..=2_i64 {
            for xi in 0..=2_i64 {
                let mut point = [0_i32; 3];
                for axis in 0..3 {
                    let min = i64::from(bounds.min[axis]);
                    let max = i64::from(bounds.max[axis]);
                    let step = [xi, yi, zi][axis];
                    point[axis] = (min + (max - min) * step / 2) as i32;
                }
                out.push(point);
            }
        }
    }
    out
}

/// Two builds of the same member set must encode to the same bytes.
///
/// This is the determinism contract of the module: no ordering, hashing or
/// floating-point rounding may leak into the emitted mesh.
#[test]
fn repeated_builds_are_byte_identical() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let Some(first) = proxy_of(&partition, node.id(), &leaves, config()) else {
        return;
    };
    let Some(second) = proxy_of(&partition, node.id(), &leaves, config()) else {
        return;
    };
    assert_eq!(first.encode(), second.encode(), "encoding must be stable");
    assert_eq!(first, second, "the whole mesh must compare equal");
    assert_eq!(first.encode().len(), PROXY_BYTES as usize);
    assert_eq!(first.hash(), second.hash(), "hash must be stable");
}

/// The member order handed to the builder must not change a single byte.
///
/// The builder folds min/max and measures coverage with order-independent
/// reductions, so reversal and rotation of the member slice are no-ops.
#[test]
fn member_order_does_not_change_the_bytes() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let members = members_of(&partition, node.id(), &leaves);
    assert!(
        members.len() >= 2,
        "a cluster must have at least two members"
    );
    let Some(reference) = accepted(
        build_hlod_proxy(node, &members, config()),
        "the reference build must succeed",
    ) else {
        return;
    };
    let mut reversed = members.clone();
    reversed.reverse();
    let mut rotated = members.clone();
    rotated.rotate_left(1);
    for variant in [reversed, rotated] {
        let Some(built) = accepted(
            build_hlod_proxy(node, &variant, config()),
            "a permuted member set must build",
        ) else {
            return;
        };
        assert_eq!(
            reference.encode(),
            built.encode(),
            "permuting members must not change the encoding"
        );
        assert_eq!(reference.members(), built.members());
    }
}

/// The proxy must contain every member, including its interior.
///
/// Containment of the member bounds is the conservativeness invariant: the proxy
/// covers at least what the replaced leaves covered, so it cannot open a hole.
#[test]
fn proxy_bounds_contain_every_member_and_its_interior() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    for node in partition.nodes() {
        let Some(proxy) = proxy_of(&partition, node.id(), &leaves, config()) else {
            return;
        };
        assert_eq!(
            proxy.members(),
            node.members(),
            "the proxy must report the cluster member set"
        );
        for leaf in members_of(&partition, node.id(), &leaves) {
            assert!(
                proxy.bounds().contains(leaf.bounds),
                "the proxy bounds must contain member {}",
                leaf.id
            );
            for sample in sample_inside(leaf.bounds) {
                assert!(
                    proxy.bounds().contains(HlodClusterBounds::point(sample)),
                    "the proxy must cover interior point {sample:?} of member {}",
                    leaf.id
                );
            }
        }
    }
}

/// Coarsening the hierarchy may never shrink the reported error bound.
///
/// A parent's bounds are the union of its children's bounds, so its radius
/// cannot be smaller; the expansion error deliberately lacks that property
/// because its subtracted term also grows.
#[test]
fn bound_units_never_shrink_up_the_hierarchy() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let mut compared = 0;
    for node in partition.nodes() {
        let Some(parent_id) = node.parent() else {
            continue;
        };
        let Some(child_proxy) = proxy_of(&partition, node.id(), &leaves, config()) else {
            return;
        };
        let Some(parent_proxy) = proxy_of(&partition, parent_id, &leaves, config()) else {
            return;
        };
        assert!(
            child_proxy.bound_units() <= parent_proxy.bound_units(),
            "cluster {} bound {} must not exceed parent {} bound {}",
            node.id(),
            child_proxy.bound_units(),
            parent_id,
            parent_proxy.bound_units()
        );
        assert!(
            child_proxy.error_units() <= child_proxy.bound_units(),
            "the expansion error cannot exceed the bound"
        );
        assert!(
            child_proxy.coverage_units() <= 2 * child_proxy.bound_units(),
            "the coverage bound cannot exceed the box diameter"
        );
        compared += 1;
    }
    assert!(compared > 0, "the fixture must produce a hierarchy");
}

/// Every budget axis rejects exactly one unit short of the requirement.
///
/// The limits are checked before allocation, so the reported requirement is the
/// exact amount the build needs and one unit less must fail.
#[test]
fn each_budget_axis_rejects_one_unit_short() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let members = members_of(&partition, node.id(), &leaves);
    let work = 4 * members.len() as u64 + 8 + u64::from(PROXY_VERTEX_COUNT) + 36;
    let exact = HlodProxyBudget::new(PROXY_VERTEX_COUNT, PROXY_INDEX_COUNT, PROXY_BYTES, work);
    let Some(mesh) = accepted(
        build_hlod_proxy(
            node,
            &members,
            HlodProxyConfig::new(policy(), exact, SEED, 64),
        ),
        "the exact budget must be accepted",
    ) else {
        return;
    };
    assert_eq!(mesh.work().units(), work);
    assert_eq!(mesh.bytes(), PROXY_BYTES);

    let short = [
        (
            HlodProxyBudgetKind::Vertices,
            HlodProxyBudget::new(PROXY_VERTEX_COUNT - 1, PROXY_INDEX_COUNT, PROXY_BYTES, work),
            u64::from(PROXY_VERTEX_COUNT),
        ),
        (
            HlodProxyBudgetKind::Indices,
            HlodProxyBudget::new(PROXY_VERTEX_COUNT, PROXY_INDEX_COUNT - 1, PROXY_BYTES, work),
            u64::from(PROXY_INDEX_COUNT),
        ),
        (
            HlodProxyBudgetKind::Bytes,
            HlodProxyBudget::new(PROXY_VERTEX_COUNT, PROXY_INDEX_COUNT, PROXY_BYTES - 1, work),
            PROXY_BYTES,
        ),
        (
            HlodProxyBudgetKind::Work,
            HlodProxyBudget::new(PROXY_VERTEX_COUNT, PROXY_INDEX_COUNT, PROXY_BYTES, work - 1),
            work,
        ),
    ];
    for (kind, budget, required) in short {
        let outcome = build_hlod_proxy(
            node,
            &members,
            HlodProxyConfig::new(policy(), budget, SEED, 64),
        );
        let Some((seen, seen_required, seen_limit)) = budget_rejection(outcome) else {
            return;
        };
        assert_eq!(seen, kind, "the reported budget axis must be {kind:?}");
        assert_eq!(seen_required, required, "the reported requirement is exact");
        assert_eq!(seen_limit + 1, required, "the limit must be one unit short");
    }
}

/// The switch distance must come from the shared cluster error model.
///
/// A level-one cluster's error and distance must equal the node declaration
/// exactly; a deeper cluster subtracts child *cluster* radii, so its declared
/// error is smaller and the proxy may only switch later, never earlier.
#[test]
fn switch_distance_follows_the_cluster_error_model() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let mut exact_matches = 0;
    let mut conservative_matches = 0;
    for node in partition.nodes() {
        let Some(proxy) = proxy_of(&partition, node.id(), &leaves, config()) else {
            return;
        };
        assert_eq!(
            proxy.selector_error_units(),
            node.error_units(),
            "the proxy must record the node's declared error"
        );
        assert_eq!(
            proxy.selector_enter_distance(),
            node.enter_distance(),
            "the proxy must record the node's declared distance"
        );
        assert_eq!(
            policy().enter_distance(proxy.error_units()),
            proxy.enter_distance(),
            "the distance must be the policy projection of the proxy error"
        );
        assert_eq!(proxy.policy(), policy());
        if node.level() == 1 {
            assert_eq!(
                proxy.error_units(),
                node.error_units(),
                "a level-one proxy error equals its node error"
            );
            assert_eq!(
                proxy.enter_distance(),
                node.enter_distance(),
                "a level-one proxy switches exactly when its node does"
            );
            exact_matches += 1;
        } else {
            assert!(
                proxy.error_units() >= node.error_units(),
                "a deeper proxy cannot declare less error than its node"
            );
            assert!(
                proxy.enter_distance() >= node.enter_distance(),
                "a deeper proxy cannot switch earlier than its node"
            );
            conservative_matches += 1;
        }
    }
    assert!(
        exact_matches > 0,
        "the fixture must contain level-one clusters"
    );
    assert!(
        conservative_matches > 0,
        "the fixture must contain a deeper level"
    );
}

/// The screen criterion must reject the expansion boundary and accept the
/// measured one.
///
/// The proxy over-covers by `coverage_units`, which is larger than the expansion
/// error, so the distance derived from the expansion error substitutes the box
/// too early; the measured distance is the honest boundary.
#[test]
fn screen_budget_rejects_the_early_boundary_and_accepts_the_measured_one() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let Some(proxy) = proxy_of(&partition, node.id(), &leaves, config()) else {
        return;
    };
    assert!(
        proxy.coverage_units() > proxy.error_units(),
        "a spread cluster over-covers more than it expands"
    );
    assert!(
        proxy.coverage_enter_distance() >= proxy.enter_distance(),
        "the measured boundary cannot precede the declared one"
    );
    assert!(
        !proxy.is_screen_aligned(),
        "the declared boundary must not claim the measured budget"
    );
    assert!(
        !proxy.fits_screen_budget(proxy.enter_distance()),
        "the declared boundary is too early for the measured over-coverage"
    );
    assert!(
        proxy.fits_screen_budget(proxy.coverage_enter_distance()),
        "the measured boundary must satisfy the budget"
    );
    assert!(
        proxy.fits_screen_budget(proxy.coverage_enter_distance() + 25),
        "further distances stay inside the budget"
    );
}

/// A policy floor larger than every error collapses both boundaries onto it.
///
/// With the floor dominating, the declared and measured switch distances are the
/// same value, so the alignment flag reports agreement instead of a mismatch.
#[test]
fn policy_floor_aligns_small_clusters() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let config = HlodProxyConfig::new(floor_policy(), budget(), SEED, 64);
    let Some(proxy) = proxy_of(&partition, node.id(), &leaves, config) else {
        return;
    };
    assert_eq!(proxy.enter_distance(), 50, "the floor must dominate");
    assert_eq!(
        proxy.coverage_enter_distance(),
        50,
        "the floor must dominate"
    );
    assert!(proxy.is_screen_aligned(), "equal boundaries are aligned");
    assert!(
        proxy.screen_error_milli(50) < floor_policy().max_screen_error_milli,
        "the floor must leave margin"
    );
}

/// A zero-volume member set still produces a usable box proxy.
///
/// Two coincident point leaves collapse the union to the point itself, so the
/// radius, the expansion error and the coverage bound are all zero and the only
/// remaining boundary is the policy floor. That pins the degenerate end of every
/// derived number instead of leaving it to chance.
#[test]
fn zero_volume_members_still_build_a_box() {
    let leaves = vec![
        HlodClusterLeaf::new(1, HlodClusterBounds::point([3, 4, 5]), 0x11),
        HlodClusterLeaf::new(2, HlodClusterBounds::point([3, 4, 5]), 0x22),
    ];
    let Some(partition) = accepted(
        build_hlod_clusters(cluster_config(), &leaves),
        "the point partition must build",
    ) else {
        return;
    };
    assert!(
        partition.clusters_at_level(1).count() >= 1,
        "the point partition must have a level-one cluster"
    );
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let members = members_of(&partition, node.id(), &leaves);
    let Some(proxy) = accepted(
        build_hlod_proxy(node, &members, config()),
        "the point proxy must build",
    ) else {
        return;
    };
    assert_eq!(proxy.bounds(), HlodClusterBounds::point([3, 4, 5]));
    assert!(proxy.bounds().is_zero_volume());
    assert_eq!(proxy.radius_units(), 0);
    assert_eq!(proxy.error_units(), 0);
    assert_eq!(proxy.bound_units(), 0);
    assert_eq!(proxy.coverage_units(), 0);
    assert_eq!(proxy.enter_distance(), 1, "only the policy floor remains");
    assert!(
        proxy.is_screen_aligned(),
        "zero error needs no extra margin"
    );
    assert_eq!(proxy.vertex_count(), PROXY_VERTEX_COUNT);
    assert_eq!(proxy.index_count(), PROXY_INDEX_COUNT);
    for corner in proxy.vertices() {
        assert_eq!(corner.position, [3, 4, 5], "every corner collapses");
    }
}

/// A leaf set that is not the member set must be rejected before any work.
#[test]
fn foreign_and_truncated_leaf_sets_are_rejected() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let members = members_of(&partition, node.id(), &leaves);

    assert!(
        leaves.len() > node.members().len(),
        "the fixture must contain a non-member leaf"
    );
    let Some(outsider) = leaves
        .iter()
        .find(|leaf| node.members().binary_search(&leaf.id).is_err())
    else {
        return;
    };
    let mut foreign = members.clone();
    let Some(first) = foreign.first_mut() else {
        return;
    };
    first.id = outsider.id;
    let outcome = build_hlod_proxy(node, &foreign, config());
    assert_eq!(
        outcome,
        Err(HlodProxyError::UnexpectedLeaf {
            cluster_id: node.id(),
            leaf: outsider.id,
        }),
        "a foreign leaf must be reported"
    );

    let truncated = &members[..members.len() - 1];
    let outcome = build_hlod_proxy(node, truncated, config());
    assert_eq!(
        outcome,
        Err(HlodProxyError::MemberCountMismatch {
            cluster_id: node.id(),
            members: node.members().len() as u32,
            leaves: truncated.len() as u32,
        }),
        "a short leaf set must be reported"
    );

    let outcome = build_hlod_proxy(node, &[], config());
    assert_eq!(
        outcome,
        Err(HlodProxyError::MemberCountMismatch {
            cluster_id: node.id(),
            members: node.members().len() as u32,
            leaves: 0,
        }),
        "an empty leaf set must be reported"
    );
}

/// A member whose bounds escape the cluster declaration must be rejected.
#[test]
fn escaping_member_is_rejected() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let members = members_of(&partition, node.id(), &leaves);
    let mut inflated = members.clone();
    let Some(victim) = inflated.last_mut() else {
        return;
    };
    victim.bounds = HlodClusterBounds::new(
        [
            victim.bounds.min[0] - 10_000,
            victim.bounds.min[1] - 10_000,
            victim.bounds.min[2] - 10_000,
        ],
        victim.bounds.max,
    );
    let victim_id = victim.id;
    let outcome = build_hlod_proxy(node, &inflated, config());
    assert_eq!(
        outcome,
        Err(HlodProxyError::LeafOutsideCluster {
            cluster_id: node.id(),
            leaf: victim_id,
        }),
        "an escaping member must be reported"
    );
}

/// A member cap smaller than the cluster must be rejected first.
#[test]
fn member_cap_is_enforced() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let members = members_of(&partition, node.id(), &leaves);
    let cap = node.members().len() as u32 - 1;
    let capped = HlodProxyConfig::new(policy(), budget(), SEED, cap);
    let outcome = build_hlod_proxy(node, &members, capped);
    assert_eq!(
        outcome,
        Err(HlodProxyError::TooManyLeaves {
            required: members.len() as u32,
            limit: cap,
        }),
        "the member cap must reject the cluster"
    );
}

/// An unusable configuration must be rejected before any input is read.
#[test]
fn invalid_configurations_are_rejected() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let members = members_of(&partition, node.id(), &leaves);
    let zero_vertices = HlodProxyConfig::new(
        policy(),
        HlodProxyBudget::new(0, PROXY_INDEX_COUNT, PROXY_BYTES, 4096),
        SEED,
        64,
    );
    let zero_indices = HlodProxyConfig::new(
        policy(),
        HlodProxyBudget::new(PROXY_VERTEX_COUNT, 0, PROXY_BYTES, 4096),
        SEED,
        64,
    );
    let zero_bytes = HlodProxyConfig::new(
        policy(),
        HlodProxyBudget::new(PROXY_VERTEX_COUNT, PROXY_INDEX_COUNT, 0, 4096),
        SEED,
        64,
    );
    let zero_work = HlodProxyConfig::new(
        policy(),
        HlodProxyBudget::new(PROXY_VERTEX_COUNT, PROXY_INDEX_COUNT, PROXY_BYTES, 0),
        SEED,
        64,
    );
    let zero_scale = HlodProxyConfig::new(
        HlodClusterErrorPolicy::new(0, 1000, 1, 100, 4),
        budget(),
        SEED,
        64,
    );
    let inverted_policy = HlodProxyConfig::new(
        HlodClusterErrorPolicy::new(1000, 1000, 200, 100, 4),
        budget(),
        SEED,
        64,
    );
    let zero_cap = HlodProxyConfig::new(policy(), budget(), SEED, 0);
    for bad in [
        zero_vertices,
        zero_indices,
        zero_bytes,
        zero_work,
        zero_scale,
        inverted_policy,
        zero_cap,
    ] {
        let outcome = build_hlod_proxy(node, &members, bad);
        assert_eq!(
            outcome,
            Err(HlodProxyError::InvalidConfig),
            "an unusable configuration must be rejected"
        );
    }
}

/// The triangle list must describe the outside of the box.
///
/// Each triangle's geometric normal must point away from the box center and lie
/// on the face axis, so a renderer with back-face culling keeps the proxy
/// visible instead of flipping it inside out.
#[test]
fn triangle_winding_describes_an_outward_box() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let Some(proxy) = proxy_of(&partition, node.id(), &leaves, config()) else {
        return;
    };
    assert_eq!(proxy.triangle_count(), PROXY_TRIANGLE_COUNT);
    let vertices = proxy.vertices();
    let center = proxy.bounds().center();
    let mut used = [false; PROXY_VERTEX_COUNT as usize];
    let mut faces = [0_u32; 6];
    for triangle in proxy.indices().chunks_exact(3) {
        let mut corners = [[0_i64; 3]; 3];
        for (slot, index) in triangle.iter().enumerate() {
            assert!(
                (*index as usize) < vertices.len(),
                "an index must address an emitted vertex"
            );
            used[*index as usize] = true;
            let position = vertices[*index as usize].position;
            corners[slot] = [
                i64::from(position[0]),
                i64::from(position[1]),
                i64::from(position[2]),
            ];
        }
        let ab = [
            corners[1][0] - corners[0][0],
            corners[1][1] - corners[0][1],
            corners[1][2] - corners[0][2],
        ];
        let ac = [
            corners[2][0] - corners[0][0],
            corners[2][1] - corners[0][1],
            corners[2][2] - corners[0][2],
        ];
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let nonzero = cross.iter().filter(|value| **value != 0).count();
        assert_eq!(nonzero, 1, "a box face triangle must be axis aligned");
        let mut offset = [0_i64; 3];
        for axis in 0..3 {
            offset[axis] = corners[0][axis] + corners[1][axis] + corners[2][axis]
                - 3 * i64::from(center[axis]);
        }
        let outward: i64 = (0..3).map(|axis| cross[axis] * offset[axis]).sum();
        assert!(
            outward > 0,
            "the triangle normal must point away from the box center"
        );
        for axis in 0..3 {
            if cross[axis] != 0 {
                faces[axis * 2 + usize::from(cross[axis] < 0)] += 1;
            }
        }
    }
    assert!(used.iter().all(|seen| *seen), "every corner must be used");
    assert!(
        faces.iter().all(|count| *count == 2),
        "each of the six face directions must have two triangles"
    );
}

/// The encoded layout must match the declared sizes field by field.
///
/// A byte-identical build is only useful if the bytes are also self-describing,
/// so the header, one vertex record and the trailing hash are parsed back.
#[test]
fn encoding_layout_matches_the_declared_sizes() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let Some(proxy) = proxy_of(&partition, node.id(), &leaves, config()) else {
        return;
    };
    let bytes = proxy.encode();
    assert_eq!(bytes.len() as u64, proxy.bytes());
    assert_eq!(read_u64(&bytes, 0), Some(proxy.cluster_id()));
    assert_eq!(read_i32(&bytes, 8), Some(proxy.level() as i32));
    assert_eq!(read_i32(&bytes, 12), Some(proxy.members().len() as i32));
    for axis in 0..3 {
        assert_eq!(
            read_i32(&bytes, 16 + axis * 4),
            Some(proxy.bounds().min[axis]),
            "the header must carry the minimum corner"
        );
        assert_eq!(
            read_i32(&bytes, 28 + axis * 4),
            Some(proxy.bounds().max[axis]),
            "the header must carry the maximum corner"
        );
    }
    let vertex_at = 40;
    let Some(vertex) = proxy.vertices().first() else {
        return;
    };
    for axis in 0..3 {
        assert_eq!(
            read_i32(&bytes, vertex_at + axis * 4),
            Some(vertex.position[axis])
        );
    }
    assert_eq!(bytes[vertex_at + 12] as i8, vertex.normal[0]);
    assert_eq!(bytes[vertex_at + 13] as i8, vertex.normal[1]);
    assert_eq!(bytes[vertex_at + 14] as i8, vertex.normal[2]);
    assert_eq!(bytes[vertex_at + 15], 0, "the normal padding must be zero");
    let index_at = vertex_at + 8 * 20;
    for (slot, index) in proxy.indices().iter().take(3).enumerate() {
        assert_eq!(
            read_i32(&bytes, index_at + slot * 4),
            Some(*index as i32),
            "the index block must follow the vertex block"
        );
    }
    let tail = bytes.len() - 8;
    assert_eq!(read_u64(&bytes, tail), Some(proxy.hash()));
}

/// The float seam must reproduce the integer mesh exactly.
///
/// The projection is the only floating-point step, so it has to be a pure rename
/// of the integer data: exact position casts, the shared corner literal and the
/// two exactly representable uv extremes.
#[test]
fn float_seam_matches_the_integer_mesh() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let Some(proxy) = proxy_of(&partition, node.id(), &leaves, config()) else {
        return;
    };
    let geometry = proxy.to_proxy_geometry();
    assert_eq!(geometry.vertices().len(), proxy.vertices().len());
    assert_eq!(geometry.indices(), proxy.indices());
    assert_eq!(*geometry.bounds(), proxy.to_hlod_bounds());
    for (integer, seam) in proxy.vertices().iter().zip(geometry.vertices()) {
        assert_eq!(
            seam.position,
            [
                integer.position[0] as f32,
                integer.position[1] as f32,
                integer.position[2] as f32,
            ]
        );
        for axis in 0..3 {
            let expected = if integer.normal[axis] < 0 {
                -0.577_350_26_f32
            } else {
                0.577_350_26_f32
            };
            assert_eq!(
                seam.normal[axis].to_bits(),
                expected.to_bits(),
                "the corner normal must be the shared literal"
            );
        }
        assert_eq!(seam.uv[0], f32::from(integer.uv[0]) / 65535.0);
        assert_eq!(seam.uv[1], f32::from(integer.uv[1]) / 65535.0);
    }
    assert_eq!(
        geometry.hash(),
        proxy.to_proxy_geometry().hash(),
        "the seam hash must be stable"
    );
}

/// One proxy must replace one draw call per member with a single one.
#[test]
fn draw_call_accounting_matches_membership() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let Some(proxy) = proxy_of(&partition, node.id(), &leaves, config()) else {
        return;
    };
    let members = node.members().len() as u64;
    assert_eq!(proxy.draw_calls(), 1);
    assert_eq!(u64::from(proxy.replaced_draw_calls()), members);
    assert_eq!(proxy.vertex_count(), PROXY_VERTEX_COUNT);
    assert_eq!(proxy.index_count(), PROXY_INDEX_COUNT);
    assert_eq!(u64::from(proxy.work().leaves), members);
    assert_eq!(proxy.work().boxes, 1);
    assert_eq!(
        proxy.work().units(),
        4 * members + 8 + u64::from(PROXY_VERTEX_COUNT) + u64::from(PROXY_INDEX_COUNT)
    );
    assert_eq!(proxy.bytes(), PROXY_BYTES);
    assert_eq!(proxy.members(), node.members());
}

/// The gap between two members is covered by the proxy, never exposed by it.
///
/// This is the hole argument in executable form: a point no leaf covers may
/// become covered, but a point a leaf covered can never stop being covered.
#[test]
fn proxy_closes_holes_instead_of_opening_them() {
    let leaves = vec![
        HlodClusterLeaf::new(1, leaf_bounds(0, 0), 0x11),
        HlodClusterLeaf::new(2, leaf_bounds(2, 0), 0x22),
    ];
    let Some(partition) = accepted(
        build_hlod_clusters(cluster_config(), &leaves),
        "the split partition must build",
    ) else {
        return;
    };
    assert!(
        partition.clusters_at_level(1).count() >= 1,
        "the split partition must have a level-one cluster"
    );
    let Some(node) = level_one_cluster(&partition) else {
        return;
    };
    let members = members_of(&partition, node.id(), &leaves);
    let Some(proxy) = accepted(
        build_hlod_proxy(node, &members, config()),
        "the split proxy must build",
    ) else {
        return;
    };
    // Leaves occupy `x in 0..=8` and `x in 20..=28`, so the union is
    // `28 x 8 x 8`: radius `ceil(sqrt(912) / 2) = 16`, the largest leaf radius is
    // `ceil(sqrt(192) / 2) = 7`, so the expansion is `9`. The coverage bound is
    // the closer of the two 20-unit corner gaps.
    assert_eq!(
        proxy.bounds(),
        HlodClusterBounds::new([0, 0, 0], [28, 8, 8])
    );
    assert_eq!(proxy.radius_units(), 16);
    assert_eq!(proxy.error_units(), 9);
    assert_eq!(proxy.coverage_units(), 20);
    // The gap centre belongs to no leaf but to the proxy: the proxy may fill a
    // hole, which is the direction the conservativeness argument allows.
    let gap = HlodClusterBounds::point([14, 4, 4]);
    let covered_by_leaf = leaves.iter().any(|leaf| leaf.bounds.contains(gap));
    assert!(
        !covered_by_leaf,
        "the gap centre must not be covered by a leaf"
    );
    assert!(proxy.bounds().contains(gap), "the proxy must cover the gap");
    for leaf in &leaves {
        for sample in sample_inside(leaf.bounds) {
            assert!(
                proxy.bounds().contains(HlodClusterBounds::point(sample)),
                "no leaf-covered point may become uncovered"
            );
        }
    }
}

/// Building from a partition is total: every node of the fixture builds.
///
/// The fixture walks the whole hierarchy so a regression in one level's member
/// derivation cannot hide behind a single representative cluster.
#[test]
fn every_fixture_cluster_builds() {
    let Some(partition) = grid_partition() else {
        return;
    };
    let leaves = grid_leaves();
    let mut built = 0;
    for node in partition.nodes() {
        let Some(proxy) = proxy_of(&partition, node.id(), &leaves, config()) else {
            return;
        };
        assert_eq!(proxy.cluster_id(), node.id());
        assert_eq!(proxy.level(), node.level());
        assert!(proxy.radius_units() > 0);
        assert!(proxy.hash() != 0, "a built proxy must have a content hash");
        built += 1;
    }
    assert!(built >= 2, "the fixture must contain several clusters");
}

/// A cluster error that cannot be derived must surface as `HlodClusterError`.
///
/// Guards the fixture itself: if the clustering pass changes its contract, the
/// proxy tests must fail here instead of silently testing a stale partition.
#[test]
fn fixture_partition_exposes_the_expected_contract() {
    let leaves = grid_leaves();
    let outcome = build_hlod_clusters(cluster_config(), &leaves);
    let Some(partition) = accepted(outcome, "the fixture partition must build") else {
        return;
    };
    assert_eq!(partition.leaves().len(), leaves.len());
    assert!(partition.nodes().len() >= 2);
    let level_one = partition.clusters_at_level(1).count();
    assert!(
        level_one >= 1,
        "the fixture must contain level-one clusters"
    );
    assert!(
        !partition.roots().is_empty(),
        "the fixture must expose at least one root"
    );
    let single = build_hlod_clusters(cluster_config(), &leaves[..1]);
    let clusters = match single {
        Ok(partition) => partition.nodes().len(),
        Err(error) => {
            assert!(
                matches!(error, HlodClusterError::InvalidConfig),
                "one leaf must either be rejected or form no cluster"
            );
            0
        }
    };
    assert_eq!(clusters, 0, "one leaf cannot form a cluster");
}
