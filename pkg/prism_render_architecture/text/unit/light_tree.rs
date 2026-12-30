//! Tests for the deterministic light tree (`lighting::light_tree`).
//!
//! These pin the contract the GPU twin and the many-light resolver depend on:
//! every nonzero-power light is covered exactly once, node AABBs are the tight
//! union of their subtree's influence boxes, building is bit-deterministic,
//! the exact fallback equals brute force bit-for-bit, the sampled weights
//! match `stochastic`'s draw mapping, and the draw distribution converges to
//! the analytic importance probability.

use super::*;
use crate::lighting::culling::{ClusterBounds, LightVolume};
use crate::lighting::stochastic::{select_tile_lights, MegaLight};
use crate::lighting::LightHandle;

fn spread_scene(count: u32) -> Vec<LightTreeSource> {
    (0..count)
        .map(|i| {
            let f = i as f32;
            LightTreeSource {
                center: [
                    (f * 0.37) % 11.0 - 5.5,
                    (f * 0.61) % 7.0 - 3.5,
                    (f * 0.29) % 13.0 - 6.5,
                ],
                radius: 0.05 + (f % 3.0) * 0.01,
                power: 1.0 + (f % 7.0) * 1.5,
                influence_range: 0.5 + (f % 5.0) * 0.25,
            }
        })
        .collect()
}

/// Evenly spaced, equal-power lights: the balanced build the memory budget
/// assumes (`~1 node per 32 lights`).
fn even_scene(count: u32) -> Vec<LightTreeSource> {
    (0..count)
        .map(|i| LightTreeSource {
            center: [i as f32, 0.0, 0.0],
            radius: 0.1,
            power: 1.0,
            influence_range: 0.5,
        })
        .collect()
}

fn leaf_block_count(tree: &LightTree) -> u32 {
    tree.nodes.iter().filter(|node| node.count > 0).count() as u32
}

fn leaf_lights(tree: &LightTree) -> Vec<u32> {
    let mut lights: Vec<u32> = tree.leaves.iter().map(|leaf| leaf.light).collect();
    lights.sort_unstable();
    lights
}

#[test]
fn empty_input_builds_empty_tree() {
    let tree = build_light_tree(&[]).expect("empty input is valid");
    assert!(tree.is_empty());
    assert_eq!(tree.stats, LightTreeStats::default());
    assert_eq!(tree.byte_size(), 0);

    let selection = sample_light(&tree, [0.0; 3], [0.0, 0.0, 1.0], 8, 1, 64);
    assert_eq!(
        selection.outcome,
        LightTreeOutcome::SkippedBudget(LightTreeSkipReason::NoLights)
    );
    assert!(selection.is_empty());
}

#[test]
fn single_light_leaf_and_exact_selection() {
    let sources = [LightTreeSource {
        center: [0.0, 0.0, 1.0],
        radius: 0.1,
        power: 2.0,
        influence_range: 1.5,
    }];
    let tree = build_light_tree(&sources).expect("build");
    assert_eq!(tree.nodes.len(), 1);
    assert_eq!(tree.nodes[0].count, 1);
    assert_eq!(tree.nodes[0].first_child, 0);
    assert_eq!(tree.leaves[0].light, 0);
    assert_eq!(
        tree.leaves[0].radius,
        sources[0].radius + sources[0].influence_range
    );
    assert_eq!(tree.stats.depth, 0);

    let selection = sample_light(&tree, [0.0; 3], [0.0, 0.0, 1.0], 4, 0, 16);
    assert_eq!(selection.outcome, LightTreeOutcome::Exact);
    assert_eq!(
        selection.samples,
        vec![LightSampleSelection {
            light: 0,
            weight: 1.0
        }]
    );
    assert_eq!(selection.estimate(|_| 3.0), 3.0);
}

#[test]
fn covers_every_light_exactly_once() {
    let count = 500u32;
    let tree = build_light_tree(&spread_scene(count)).expect("build");
    assert_eq!(tree.stats.light_count, count);
    assert_eq!(tree.stats.leaf_count, leaf_block_count(&tree));
    assert!(tree.stats.leaf_count <= count.div_ceil(LIGHT_TREE_LEAF_SIZE));
    let expected: Vec<u32> = (0..count).collect();
    assert_eq!(leaf_lights(&tree), expected);

    let covered: u32 = tree
        .nodes
        .iter()
        .filter(|node| node.count > 0)
        .map(|node| node.count)
        .sum();
    assert_eq!(covered, count);
}

#[test]
fn leaf_blocks_respect_leaf_size() {
    let exact = build_light_tree(&even_scene(LIGHT_TREE_LEAF_SIZE)).expect("build");
    assert_eq!(exact.nodes.len(), 1);
    assert_eq!(exact.nodes[0].count, LIGHT_TREE_LEAF_SIZE);
    assert_eq!(exact.stats.leaf_count, 1);

    let over = build_light_tree(&even_scene(LIGHT_TREE_LEAF_SIZE + 1)).expect("build");
    assert_eq!(over.nodes.len(), 3);
    assert_eq!(over.nodes[0].count, 0);
    assert_eq!(over.stats.leaf_count, 2);
    assert_eq!(over.stats.leaf_count, leaf_block_count(&over));

    for node in &over.nodes {
        if node.count > 0 {
            assert!(node.count <= LIGHT_TREE_LEAF_SIZE);
        } else {
            assert_eq!(node.count, 0);
            assert!(node.first_child as usize + 1 < over.nodes.len());
        }
    }
}

/// Recursively checks that a node's AABB is exactly the union of its subtree's
/// influence boxes, returning that union.
fn check_bounds(tree: &LightTree, index: usize) -> ([f32; 3], [f32; 3]) {
    let node = tree.nodes[index];
    let (min, max) = if node.count > 0 {
        let start = node.first_child as usize;
        let end = start + node.count as usize;
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for leaf in &tree.leaves[start..end] {
            let mut axis = 0;
            while axis < 3 {
                min[axis] = min[axis].min(leaf.center[axis] - leaf.radius);
                max[axis] = max[axis].max(leaf.center[axis] + leaf.radius);
                axis += 1;
            }
        }
        (min, max)
    } else {
        let left = check_bounds(tree, node.first_child as usize);
        let right = check_bounds(tree, node.first_child as usize + 1);
        let mut min = [0.0_f32; 3];
        let mut max = [0.0_f32; 3];
        let mut axis = 0;
        while axis < 3 {
            min[axis] = left.0[axis].min(right.0[axis]);
            max[axis] = left.1[axis].max(right.1[axis]);
            axis += 1;
        }
        (min, max)
    };
    assert_eq!(node.min, min, "node {index} min mismatch");
    assert_eq!(node.max, max, "node {index} max mismatch");
    (min, max)
}

/// Every influence box in a node's subtree must sit inside that node's AABB:
/// the property culling relies on (a point outside the AABB is outside every
/// sphere below it).
fn check_containment(tree: &LightTree, index: usize) {
    let node = tree.nodes[index];
    let mut stack = vec![index];
    while let Some(current) = stack.pop() {
        let current_node = tree.nodes[current];
        if current_node.count > 0 {
            let start = current_node.first_child as usize;
            let end = start + current_node.count as usize;
            for leaf in &tree.leaves[start..end] {
                let mut axis = 0;
                while axis < 3 {
                    assert!(
                        node.min[axis] <= leaf.center[axis] - leaf.radius,
                        "node {index} misses leaf {} on axis {axis}",
                        leaf.light
                    );
                    assert!(
                        node.max[axis] >= leaf.center[axis] + leaf.radius,
                        "node {index} misses leaf {} on axis {axis}",
                        leaf.light
                    );
                    axis += 1;
                }
            }
        } else {
            stack.push(current_node.first_child as usize);
            stack.push(current_node.first_child as usize + 1);
        }
    }
}

#[test]
fn node_bounds_are_tight_unions() {
    let tree = build_light_tree(&spread_scene(900)).expect("build");
    check_bounds(&tree, 0);
    for index in 0..tree.nodes.len() {
        check_containment(&tree, index);
    }
}

#[test]
fn build_is_deterministic() {
    let sources = spread_scene(400);
    let first = build_light_tree(&sources).expect("build");
    let second = build_light_tree(&sources).expect("build");
    assert_eq!(first.nodes, second.nodes);
    assert_eq!(first.leaves, second.leaves);
    assert_eq!(first.stats, second.stats);
}

#[test]
fn rejects_invalid_sources() {
    let good = LightTreeSource {
        center: [0.0, 0.0, 0.0],
        radius: 0.1,
        power: 1.0,
        influence_range: 0.5,
    };
    let cases = [
        (
            LightTreeSource { power: 0.0, ..good },
            LightTreeError::NonPositivePower { light: 0 },
        ),
        (
            LightTreeSource {
                power: -2.0,
                ..good
            },
            LightTreeError::NonPositivePower { light: 0 },
        ),
        (
            LightTreeSource {
                radius: -0.1,
                ..good
            },
            LightTreeError::NegativeExtent { light: 0 },
        ),
        (
            LightTreeSource {
                influence_range: -0.5,
                ..good
            },
            LightTreeError::NegativeExtent { light: 0 },
        ),
        (
            LightTreeSource {
                center: [f32::NAN, 0.0, 0.0],
                ..good
            },
            LightTreeError::NonFiniteValue { light: 0 },
        ),
        (
            LightTreeSource {
                radius: f32::INFINITY,
                ..good
            },
            LightTreeError::NonFiniteValue { light: 0 },
        ),
        (
            LightTreeSource {
                power: f32::INFINITY,
                ..good
            },
            LightTreeError::NonFiniteValue { light: 0 },
        ),
        (
            LightTreeSource {
                influence_range: f32::INFINITY,
                ..good
            },
            LightTreeError::NonFiniteValue { light: 0 },
        ),
    ];
    for (source, expected) in cases {
        assert_eq!(build_light_tree(&[source]).unwrap_err(), expected);
    }

    // A bad light reports its own index.
    let mut sources = spread_scene(8);
    sources[5].power = 0.0;
    assert_eq!(
        build_light_tree(&sources).unwrap_err(),
        LightTreeError::NonPositivePower { light: 5 }
    );
}

#[test]
fn exact_fallback_matches_brute_force_bit_for_bit() {
    let tree = build_light_tree(&spread_scene(96)).expect("build");
    let points = [
        [0.0, 0.0, 0.0],
        [1.5, -0.5, 0.25],
        [-3.0, 2.0, 1.0],
        [4.0, 3.0, -2.0],
        [2.0, -6.0, 0.5],
    ];
    let normals = [
        [0.0, 0.0, 1.0],
        [0.6, 0.8, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let contribution = |light: u32| 0.25 + light as f32 * 0.5;
    for point in points {
        for normal in normals {
            let mut brute: Vec<u32> = tree
                .leaves
                .iter()
                .filter(|leaf| light_importance(point, normal, **leaf) > 0.0)
                .map(|leaf| leaf.light)
                .collect();
            brute.sort_unstable();

            let budget = tree.stats.light_count + 1;
            let selection = sample_light(&tree, point, normal, budget, 7, u32::MAX);
            if brute.is_empty() {
                assert_eq!(
                    selection.outcome,
                    LightTreeOutcome::SkippedBudget(LightTreeSkipReason::NoLights),
                    "point {point:?} normal {normal:?}"
                );
                continue;
            }
            assert_eq!(selection.outcome, LightTreeOutcome::Exact);
            assert_eq!(
                selection
                    .samples
                    .iter()
                    .map(|sample| sample.light)
                    .collect::<Vec<_>>(),
                brute,
                "culling must not drop a contributing light"
            );
            for sample in &selection.samples {
                assert_eq!(sample.weight, 1.0);
            }
            let brute_sum: f32 = brute.iter().map(|&light| contribution(light)).sum();
            assert_eq!(
                selection.estimate(contribution).to_bits(),
                brute_sum.to_bits()
            );
        }
    }
}

#[test]
fn behind_surface_lights_are_culled() {
    let sources = [
        LightTreeSource {
            center: [0.0, 0.0, -1.0],
            radius: 0.5,
            power: 1.0,
            influence_range: 0.5,
        },
        LightTreeSource {
            center: [0.0, 0.0, 1.0],
            radius: 0.5,
            power: 1.0,
            influence_range: 0.5,
        },
    ];
    let tree = build_light_tree(&sources).expect("build");
    let selection = sample_light(&tree, [0.0; 3], [0.0, 0.0, 1.0], 8, 3, 64);
    assert_eq!(selection.outcome, LightTreeOutcome::Exact);
    assert_eq!(
        selection.samples,
        vec![LightSampleSelection {
            light: 1,
            weight: 1.0
        }]
    );

    // The back light is reachable (its influence sphere touches the point), so
    // it can only have been removed by the plane test: an unoriented query
    // keeps it.
    let unoriented = sample_light(&tree, [0.0; 3], [0.0; 3], 8, 3, 64);
    assert_eq!(unoriented.outcome, LightTreeOutcome::Exact);
    assert_eq!(unoriented.len(), 2);
    assert_eq!(
        unoriented
            .samples
            .iter()
            .map(|sample| sample.light)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
}

#[test]
fn sampling_frequency_matches_analytic_probability() {
    let sources = [
        LightTreeSource {
            center: [2.0, 0.0, 0.0],
            radius: 64.0,
            power: 1.0,
            influence_range: 0.0,
        },
        LightTreeSource {
            center: [0.0, 3.0, 0.0],
            radius: 64.0,
            power: 2.0,
            influence_range: 0.0,
        },
        LightTreeSource {
            center: [0.0, 0.0, 4.0],
            radius: 64.0,
            power: 3.0,
            influence_range: 0.0,
        },
        LightTreeSource {
            center: [-5.0, 0.0, 0.0],
            radius: 64.0,
            power: 4.0,
            influence_range: 0.0,
        },
    ];
    let tree = build_light_tree(&sources).expect("build");
    let point = [0.0; 3];
    // Zero normal disables the facing factor: importance is pure power / d².
    let normal = [0.0; 3];

    let mut importances = [0.0_f32; 4];
    for leaf in &tree.leaves {
        importances[leaf.light as usize] = light_importance(point, normal, *leaf);
    }
    let total: f32 = importances.iter().sum();
    assert!(total > 0.0);

    let seeds = 100_000u64;
    let mut counts = [0u32; 4];
    for seed in 0..seeds {
        let selection = sample_light(
            &tree,
            point,
            normal,
            1,
            seed.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            u32::MAX,
        );
        assert_eq!(selection.outcome, LightTreeOutcome::Sampled);
        assert_eq!(selection.len(), 1);
        counts[selection.samples[0].light as usize] += 1;
    }

    for light in 0..4usize {
        let expected = importances[light] / total;
        let observed = counts[light] as f32 / seeds as f32;
        let relative = (observed - expected).abs() / expected;
        assert!(
            relative < 0.02,
            "light {light}: observed {observed} vs analytic {expected} (rel {relative})"
        );
    }
}

#[test]
fn sampled_estimator_is_unbiased_over_seeds() {
    let mut sources: Vec<LightTreeSource> = (0..48)
        .map(|i| {
            let f = i as f32;
            LightTreeSource {
                center: [
                    (f * 0.7) % 9.0 - 4.5,
                    (f * 1.1) % 6.0 - 3.0,
                    (f * 0.3) % 5.0 - 2.5,
                ],
                radius: 100.0,
                power: 1.0 + (f % 9.0) * 0.75,
                influence_range: 0.0,
            }
        })
        .collect();
    sources[7].power = 0.25;
    let tree = build_light_tree(&sources).expect("build");
    let point = [0.0; 3];
    let normal = [0.0; 3];

    let mut exact: f32 = 0.0;
    for leaf in &tree.leaves {
        if light_importance(point, normal, *leaf) > 0.0 {
            exact += 0.5 + leaf.light as f32 * 0.37;
        }
    }
    assert!(exact > 0.0);

    let budget = 6;
    let seeds = 20_000u64;
    let mut accumulated = 0.0_f64;
    for seed in 0..seeds {
        let selection = sample_light(&tree, point, normal, budget, seed, u32::MAX);
        assert_eq!(selection.outcome, LightTreeOutcome::Sampled);
        accumulated += f64::from(selection.estimate(|light| 0.5 + light as f32 * 0.37));
    }
    let mean = (accumulated / seeds as f64) as f32;
    let relative = (mean - exact).abs() / exact;
    assert!(
        relative < 0.01,
        "mean {mean} vs exact {exact} (rel {relative})"
    );
}

#[test]
fn visit_budget_exhaustion_returns_skipped() {
    let tree = build_light_tree(&even_scene(3072)).expect("build");
    let point = [1536.0, 0.0, 0.0];
    let normal = [0.0; 3];

    for visit_budget in [0u32, 1, 2, 4] {
        let selection = sample_light(&tree, point, normal, 16, 11, visit_budget);
        assert_eq!(
            selection.outcome,
            LightTreeOutcome::SkippedBudget(LightTreeSkipReason::VisitBudget),
            "visit budget {visit_budget}"
        );
        assert!(selection.is_empty());
    }

    // With room to walk the tree the query completes.
    let full = sample_light(&tree, point, normal, 16, 11, u32::MAX);
    assert_ne!(
        full.outcome,
        LightTreeOutcome::SkippedBudget(LightTreeSkipReason::VisitBudget)
    );
    assert!(!full.is_empty());
}

#[test]
fn sampled_weights_match_stochastic_tile_selection() {
    // Lights on the +z axis with exactly representable distances, so the
    // normal-facing factor is exactly 1.0 and this tree's importance reduces to
    // `power / max(d², 1e-4)` — the same value `stochastic` computes for a
    // degenerate cluster at the shaded point.
    let zs = [1.0_f32, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0];
    let count = 64u32;
    let sources: Vec<LightTreeSource> = (0..count)
        .map(|i| LightTreeSource {
            center: [0.0, 0.0, zs[(i % 8) as usize]],
            radius: 1024.0,
            power: 1.0 + (i % 11) as f32,
            influence_range: 0.0,
        })
        .collect();
    let tree = build_light_tree(&sources).expect("build");

    let point = [0.0; 3];
    let normal = [0.0, 0.0, 1.0];
    let budget = 5u32;
    let seed = 99u64;
    let salt = light_selection_salt(point, normal);

    let selection = sample_light(&tree, point, normal, budget, seed, u32::MAX);
    assert_eq!(selection.outcome, LightTreeOutcome::Sampled);

    let lights: Vec<MegaLight> = sources
        .iter()
        .enumerate()
        .map(|(i, source)| MegaLight {
            volume: LightVolume {
                light: LightHandle(i as u32),
                center: source.center,
                radius: source.radius,
            },
            power: source.power,
        })
        .collect();
    let cluster = ClusterBounds {
        min: point,
        max: point,
    };
    let tile = select_tile_lights(cluster, &lights, budget, seed, salt);
    assert!(!tile.exact);
    assert_eq!(selection.len(), tile.len());
    for (mine, theirs) in selection.samples.iter().zip(tile.samples.iter()) {
        assert_eq!(mine.light, theirs.light_index);
        assert_eq!(mine.weight.to_bits(), theirs.weight.to_bits());
    }
}

#[test]
fn three_thousand_lights_scale_is_compact() {
    let tree = build_light_tree(&even_scene(3072)).expect("build");
    assert_eq!(size_of::<LightTreeNode>(), 36, "node layout budget");
    assert_eq!(size_of::<LightTreeLeaf>(), 24, "leaf layout budget");
    assert_eq!(tree.stats.light_count, 3072);
    assert_eq!(tree.stats.leaf_count, 96);
    assert_eq!(tree.stats.node_count, 191);
    assert_eq!(tree.stats.depth, 7);
    // 191 nodes * 36 B + 3072 leaf records * 24 B.
    assert_eq!(tree.stats.bytes, 191 * 36 + 3072 * 24);
    assert_eq!(tree.stats.bytes, 80604);
    // ≈ 26 B per light: the hierarchy overhead is 6876 B, the rest is the
    // per-light leaf array a flat list would need anyway.
    assert!(tree.stats.bytes < 96 * 1024);
    assert_eq!(tree.stats.leaf_count, leaf_block_count(&tree));
}

/// The GI material evaluator's punctual contribution for one light, evaluated
/// in `f64` exactly as `native_gi_material_evaluator.wesl` does in `f32`.
///
/// `intensity` is the emitter's radiance, `range` its falloff window (zero for
/// a light without one), `spot` the `(scale, offset)` pair of its cone and
/// `visibility` the published attenuation factor. The result is per channel.
fn evaluator_punctual_contribution(
    world_position: [f64; 3],
    center: [f64; 3],
    intensity: [f64; 3],
    range: f64,
    spot: (f64, f64),
    axis: [f64; 3],
    visibility: f64,
) -> [f64; 3] {
    let mut delta = [0.0_f64; 3];
    let mut distance_sq = 0.0_f64;
    for channel in 0..3 {
        delta[channel] = center[channel] - world_position[channel];
        distance_sq += delta[channel] * delta[channel];
    }
    if distance_sq <= 1.0e-8 {
        return [0.0; 3];
    }
    let distance = distance_sq.sqrt();
    let direction = [
        delta[0] / distance,
        delta[1] / distance,
        delta[2] / distance,
    ];
    let mut attenuation = 1.0 / distance_sq.max(1.0e-4);
    if range > 0.0 {
        let ratio = (distance_sq / (range * range)).min(1.0);
        let window = (1.0 - ratio * ratio).max(0.0);
        attenuation *= window * window;
    }
    let (scale, offset) = spot;
    if scale != 0.0 {
        let cosine = -(axis[0] * direction[0] + axis[1] * direction[1] + axis[2] * direction[2]);
        let cone = (cosine * scale + offset).clamp(0.0, 1.0);
        attenuation *= cone * cone;
    }
    [
        intensity[0] * attenuation * visibility,
        intensity[1] * attenuation * visibility,
        intensity[2] * attenuation * visibility,
    ]
}

#[test]
fn importance_bounds_every_evaluator_punctual_contribution() {
    // D1: the tree may only prune a light when the pruned importance is at
    // least what the light could still add. The evaluator has no cosine term in
    // its punctual sum (the BRDF owns it), so the bound is only valid for an
    // unoriented query — which is why the evaluator passes a zero normal.
    let intensity = [0.0_f32, 4.0, 1.5];
    let power = intensity[0].max(intensity[1]).max(intensity[2]);
    let range = 2.5_f32;
    let source = LightTreeSource {
        center: [1.0, -0.5, 0.25],
        radius: 0.05,
        power,
        influence_range: range,
    };
    let tree = build_light_tree(&[source]).expect("tree");
    let leaf = tree.leaves[0];
    let center = source.center.map(f64::from);
    let intensity_f64 = intensity.map(f64::from);
    let axis = [0.0, 1.0, 0.0];
    let mut checked = 0_u32;
    for distance in [
        0.0_f32, 1.0e-5, 0.3e-2, 1.0e-2, 0.05, 0.25, 1.0, 2.4, 2.4999, 2.5, 2.5001, 7.5,
    ] {
        for spot in [(0.0_f32, 0.0_f32), (1.0, 0.0), (4.0, 0.5), (2.0, 1.0)] {
            for visibility in [0.0_f32, 0.35, 1.0] {
                // Approach the light along `+x` and below the cone axis, so both
                // the window and the cone actually move the contribution.
                let point = [source.center[0] - distance, source.center[1], source.center[2]];
                let importance = f64::from(light_importance(point, [0.0; 3], leaf));
                let contribution = evaluator_punctual_contribution(
                    point.map(f64::from),
                    center,
                    intensity_f64,
                    f64::from(range),
                    (f64::from(spot.0), f64::from(spot.1)),
                    axis,
                    f64::from(visibility),
                );
                for (channel_index, channel) in contribution.iter().enumerate() {
                    assert!(
                        importance >= channel - 1.0e-6 * importance.abs(),
                        "distance {distance} spot {spot:?} visibility {visibility}: \
                         importance {importance} is below channel {channel_index} \
                         contribution {channel}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 12 * 4 * 3 * 3);
}

#[test]
fn importance_uses_the_maximum_channel_not_the_luminance() {
    // A saturated green emitter: luminance (0.7152 * 4) would sit below the
    // channel the evaluator can actually emit, so the bound would fail.
    let source = LightTreeSource {
        center: [0.0; 3],
        radius: 0.0,
        power: 4.0,
        influence_range: 1.0,
    };
    let tree = build_light_tree(&[source]).expect("tree");
    let leaf = tree.leaves[0];
    let importance = f64::from(light_importance([0.75, 0.0, 0.0], [0.0; 3], leaf));
    let contribution = evaluator_punctual_contribution(
        [0.75, 0.0, 0.0],
        [0.0; 3],
        [0.0, 4.0, 0.0],
        1.0,
        (0.0, 0.0),
        [0.0, 1.0, 0.0],
        1.0,
    );
    assert!(importance >= contribution[1]);
    let luminance = 0.2126 * contribution[0] + 0.7152 * contribution[1] + 0.0722 * contribution[2];
    assert!(
        luminance < contribution[1],
        "a luminance power would under-bound the saturated channel"
    );
}

// ---------------------------------------------------------------------------
// Area emitters (rect / disk / capsule)
// ---------------------------------------------------------------------------

use crate::lighting::shadow_area::{
    area_sample_position, area_sample_uv, AreaLightShape, AreaShapeKind,
};

/// The three emitter kinds, in declaration order.
const AREA_KINDS: [AreaShapeKind; 3] = [
    AreaShapeKind::Rect,
    AreaShapeKind::Disk,
    AreaShapeKind::Capsule,
];

/// A `AreaLightShape` with a deliberately sloppy basis.
///
/// `normal` and `right` are neither normalized nor orthogonal to each other, and
/// `up` is garbage: [`AreaLightShape::orthonormal`] owns fixing that, and a test
/// that pre-normalized its inputs would not notice if it stopped.
fn area_shape(kind: AreaShapeKind) -> AreaLightShape {
    AreaLightShape {
        kind,
        center: [1.5, -0.5, 2.0],
        normal: [0.0, 2.0, 0.0],
        right: [0.5, 0.0, 1.0],
        up: [9.0, 9.0, 9.0],
        half_extent: match kind {
            AreaShapeKind::Rect => [0.75, 0.5],
            AreaShapeKind::Disk => [0.6, 0.35],
            AreaShapeKind::Capsule => [0.0, 0.0],
        },
        length: match kind {
            AreaShapeKind::Capsule => 1.25,
            _ => 0.0,
        },
        // The sloppy fixture is a *thin* capsule on purpose: its tube must not
        // be the thing that makes the bounding sphere assertion pass.
        tube_radius: 0.0,
    }
}

/// Spaced-out area sources of mixed kinds, for the mixed-hierarchy test.
fn area_sources(count: u32) -> Vec<LightTreeSource> {
    (0..count)
        .map(|i| {
            let f = i as f32;
            let mut shape = area_shape(AREA_KINDS[(i % 3) as usize]);
            shape.center = [
                (f * 0.7) % 6.0 - 3.0,
                (f * 0.3) % 4.0 - 2.0,
                (f * 1.1) % 5.0 - 2.5,
            ];
            LightTreeSource::for_area(&shape, [0.5 + (f % 3.0), 1.0, 0.75]).expect("area source")
        })
        .collect()
}

fn distance(source: &LightTreeSource, point: [f32; 3]) -> f32 {
    let mut total = 0.0_f32;
    let mut axis = 0;
    while axis < 3 {
        let d = point[axis] - source.center[axis];
        total += d * d;
        axis += 1;
    }
    total.sqrt()
}

/// Worst-case per-channel contribution of an area emitter at `point`.
///
/// Mirrors `evaluate_area_direct`'s quadrature (deterministic stratified
/// samples, each weighted `area / count`, samples at `d² <= 1e-8` skipped) but
/// drops the factors the bound does not depend on: `cos_surface`/`cos_source`
/// are `<= 1` for *every* receiver orientation and the visibility is `<= 1`, so
/// forcing them to `1` is the worst case any orientation can reach. The
/// engine's per-kind intensity clamp is also `<= 1`, so ignoring it is safe.
fn evaluator_area_worst_case(
    shape: AreaLightShape,
    radiance: [f32; 3],
    point: [f32; 3],
    count: u32,
) -> [f64; 3] {
    let count = count.max(1);
    let weight = f64::from(shape.area()) / f64::from(count);
    let mut sum = [0.0_f64; 3];
    for index in 0..count {
        let position = area_sample_position(shape, area_sample_uv(index, count));
        let mut distance_sq = 0.0_f64;
        let mut axis = 0;
        while axis < 3 {
            let d = f64::from(position[axis]) - f64::from(point[axis]);
            distance_sq += d * d;
            axis += 1;
        }
        if distance_sq <= 1.0e-8 {
            continue;
        }
        for channel in 0..3 {
            sum[channel] += f64::from(radiance[channel]) * weight / distance_sq;
        }
    }
    sum
}

#[test]
fn an_area_source_sphere_contains_the_whole_emitter() {
    // The bounding sphere is the only geometric record the tree keeps, and
    // `radiance_bound` subtracts its radius from the receiver distance: if the
    // sphere missed a single emitter point, that subtraction would under-bound
    // the 1/d² term. Sample the emitter itself, not its box.
    let count = 64u32;
    for kind in AREA_KINDS {
        let shape = area_shape(kind);
        let orthonormal = shape.orthonormal().expect("shape");
        let source = LightTreeSource::for_area(&shape, [1.0, 2.0, 3.0]).expect("area source");
        for index in 0..count {
            let position = area_sample_position(orthonormal, area_sample_uv(index, count));
            let offset = distance(&source, position);
            assert!(
                offset <= source.radius * (1.0 + 1.0e-6),
                "{kind:?}: sample {index} at {position:?} is {offset} from the centre, \
                 outside the {} bounding sphere",
                source.radius
            );
        }
        // A half diagonal cannot be smaller than the emitter's own radius, and
        // for a capsule the two coincide (the endpoints are on the sphere).
        assert!(source.radius >= orthonormal.emitter_radius() * (1.0 - 1.0e-6));
        if kind == AreaShapeKind::Capsule {
            // Both endpoints sit on the sphere, so the half diagonal is the
            // length itself (up to the rounding of the squared sum).
            assert!(
                (source.radius - orthonormal.length).abs() <= 1.0e-6 * orthonormal.length,
                "{kind:?}: radius {} does not match the capsule length {}",
                source.radius,
                orthonormal.length
            );
        }
        // No distance window: an area emitter attenuates at every distance.
        assert_eq!(source.influence_range, UNBOUNDED_REACH);
        assert!(!source.has_bounded_reach());
        assert_eq!(source.light_extent(), UNBOUNDED_REACH);
    }
}

#[test]
fn area_power_is_the_maximum_channel_times_the_emitted_area() {
    // The punctual contract is `power = max(r, g, b)` for a delta emitter; the
    // area form multiplies by the measure the integral runs over. Both halves
    // are asserted because dropping either one loses the bound.
    for kind in AREA_KINDS {
        let shape = area_shape(kind);
        let orthonormal = shape.orthonormal().expect("shape");
        let radiance = [0.5_f32, 2.0, 1.0];
        let source = LightTreeSource::for_area(&shape, radiance).expect("area source");
        assert_eq!(
            source.power,
            2.0 * orthonormal.area(),
            "{kind:?}: power must be max(r, g, b) * area"
        );
        assert!(orthonormal.area() > 0.0);
    }

    // A dark emitter stays selectable (the app's punctual `source_for` does the
    // same) instead of silently vanishing from the hierarchy.
    let dark = LightTreeSource::for_area(&area_shape(AreaShapeKind::Rect), [0.0; 3])
        .expect("a black emitter is a light, not an error");
    assert_eq!(dark.power, f32::MIN_POSITIVE);
    assert!(build_light_tree(&[dark]).is_ok());
    let negative = LightTreeSource::for_area(&area_shape(AreaShapeKind::Rect), [-1.0, -2.0, -0.5])
        .expect("a negative radiance is clamped to the power floor");
    assert_eq!(negative.power, f32::MIN_POSITIVE);

    // A radiance that cannot be bounded is rejected rather than passed on.
    assert!(
        LightTreeSource::for_area(&area_shape(AreaShapeKind::Rect), [f32::NAN, 1.0, 1.0]).is_none()
    );
    assert!(
        LightTreeSource::for_area(&area_shape(AreaShapeKind::Rect), [f32::INFINITY, 1.0, 1.0])
            .is_none()
    );

    // Degenerate emitters: no area, no emitter.
    let mut flat = area_shape(AreaShapeKind::Rect);
    flat.half_extent = [0.75, 0.0];
    assert!(LightTreeSource::for_area(&flat, [1.0; 3]).is_none());
    let mut empty = area_shape(AreaShapeKind::Capsule);
    empty.length = 0.0;
    assert!(LightTreeSource::for_area(&empty, [1.0; 3]).is_none());
    let mut sideways = area_shape(AreaShapeKind::Disk);
    sideways.normal = [0.0; 3];
    assert!(LightTreeSource::for_area(&sideways, [1.0; 3]).is_none());
}

#[test]
fn the_area_bound_covers_every_receiver_and_orientation() {
    // D1: `radiance_bound` is the scalar a consumer may prune on. The receivers
    // sit *outside* the bounding sphere on purpose — inside it the emitter's own
    // 1/d² singularity is unbounded for any finite scalar (documented on
    // `radiance_bound`), so no bound can exist there.
    let radiance = [0.4_f32, 1.7, 0.9];
    let peak = 1.7_f32;
    let directions = [
        [1.0_f32, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, -1.0, 0.0],
        [0.5, -0.5, 0.7],
        [-0.2, 0.9, -0.4],
    ];
    let mut checked = 0_u32;
    for kind in AREA_KINDS {
        let shape = area_shape(kind);
        let orthonormal = shape.orthonormal().expect("shape");
        let source = LightTreeSource::for_area(&shape, radiance).expect("area source");
        assert_eq!(source.power, peak * orthonormal.area());
        let tree = build_light_tree(&[source]).expect("tree");
        let leaf = tree.leaves[0];
        assert_eq!(leaf.radius, UNBOUNDED_REACH);

        for gap in [1.0e-3_f32, 1.0e-2, 0.1, 0.5, 1.0, 3.0, 25.0, 400.0, 5.0e3] {
            for direction in directions {
                let length = (direction[0] * direction[0]
                    + direction[1] * direction[1]
                    + direction[2] * direction[2])
                    .sqrt();
                let reach = source.radius + gap;
                let point = [
                    source.center[0] + direction[0] / length * reach,
                    source.center[1] + direction[1] / length * reach,
                    source.center[2] + direction[2] / length * reach,
                ];
                let bound = f64::from(source.radiance_bound(point));
                assert!(bound > 0.0, "{kind:?}: the bound must not vanish");
                let contribution = evaluator_area_worst_case(orthonormal, radiance, point, 4);
                for (channel_index, channel) in contribution.iter().enumerate() {
                    assert!(
                        *channel <= bound + 1.0e-5 * bound.abs(),
                        "{kind:?} gap {gap} direction {direction:?}: channel {channel_index} \
                         contribution {channel} exceeds the bound {bound}"
                    );
                    checked += 1;
                }
                // The bound dominates the tree's own importance, which is why
                // the importance can stay a sampling density: it is the same
                // expression with the emitter radius *not* subtracted.
                let importance = f64::from(light_importance(point, [0.0; 3], leaf));
                assert!(
                    importance > 0.0,
                    "{kind:?} gap {gap}: an un-windowed light must stay selectable"
                );
                assert!(
                    importance <= bound + 1.0e-6 * bound.abs(),
                    "{kind:?} gap {gap}: importance {importance} must not exceed the bound {bound}"
                );
            }
        }
    }
    assert_eq!(checked, 3 * 9 * 6 * 3);
}

#[test]
fn an_area_source_without_a_distance_window_is_never_pruned_away() {
    // The failure mode this forbids: recording an area emitter as a
    // `range == 0` light leaves the leaf reach at the emitter radius, and a
    // receiver a few hundred metres away is silently dropped.
    let shape = area_shape(AreaShapeKind::Rect);
    let area = LightTreeSource::for_area(&shape, [1.0; 3]).expect("area source");
    assert_eq!(area.influence_range, UNBOUNDED_REACH);
    assert!(!area.has_bounded_reach());

    let far = [500.0_f32, 0.0, 0.0];
    let tree = build_light_tree(&[area]).expect("tree");
    assert_eq!(tree.leaves[0].radius, UNBOUNDED_REACH);
    let selection = sample_light(&tree, far, [0.0; 3], 4, 7, u32::MAX);
    assert_eq!(selection.outcome, LightTreeOutcome::Exact);
    assert_eq!(selection.samples.len(), 1, "the far receiver must see the light");
    assert_eq!(selection.samples[0].light, 0);

    // The same scene recorded the forbidden way *is* culled, so the assertion
    // above is testing the reach and not a traversal that ignores reach.
    let misrecorded = LightTreeSource {
        influence_range: 0.0,
        ..area
    };
    assert!(misrecorded.has_bounded_reach());
    let misrecorded_tree = build_light_tree(&[misrecorded]).expect("tree");
    assert_eq!(misrecorded_tree.leaves[0].radius, misrecorded.radius);
    assert_eq!(
        sample_light(&misrecorded_tree, far, [0.0; 3], 4, 7, u32::MAX).outcome,
        LightTreeOutcome::SkippedBudget(LightTreeSkipReason::NoLights)
    );

    // A finite window behaves the same way: this is what "no distance window"
    // distinguishes itself from, and it keeps the two recordings from being
    // conflated later.
    let windowed = LightTreeSource {
        center: area.center,
        radius: 0.0,
        power: 1.0,
        influence_range: 0.5,
    };
    assert!(windowed.has_bounded_reach());
    let windowed_tree = build_light_tree(&[windowed]).expect("tree");
    assert_eq!(
        sample_light(&windowed_tree, far, [0.0; 3], 4, 7, u32::MAX).outcome,
        LightTreeOutcome::SkippedBudget(LightTreeSkipReason::NoLights)
    );
}

#[test]
fn area_and_punctual_lights_share_one_hierarchy() {
    // The builder splits on the AABB, so an unbounded area light makes its
    // ancestors cover everything and the punctual lights in those subtrees stop
    // being AABB-cullable. That is conservative, not wrong — but only if the
    // leaves still cover every light exactly once and the AABB stays the exact
    // union of the leaves' reach boxes.
    let punctual_count = 40u32;
    let area_count = 24u32;
    let mut sources = spread_scene(punctual_count);
    sources.extend(area_sources(area_count));
    let tree = build_light_tree(&sources).expect("tree");

    assert_eq!(tree.stats.light_count, punctual_count + area_count);
    assert_eq!(
        leaf_lights(&tree),
        (0..punctual_count + area_count).collect::<Vec<_>>()
    );
    check_bounds(&tree, 0);
    check_containment(&tree, 0);

    for leaf in &tree.leaves {
        let source = sources[leaf.light as usize];
        assert_eq!(leaf.radius, source.light_extent());
        if leaf.light >= punctual_count {
            assert_eq!(leaf.radius, UNBOUNDED_REACH, "area reach");
            assert!(!source.has_bounded_reach());
        } else {
            assert!(source.has_bounded_reach(), "punctual reach stays finite");
        }
    }
    // The root box now spans the unbounded reach on every axis, which is the
    // only finite box that contains it.
    assert_eq!(tree.nodes[0].min, [-UNBOUNDED_REACH; 3]);
    assert_eq!(tree.nodes[0].max, [UNBOUNDED_REACH; 3]);

    let selection = sample_light(&tree, [0.0; 3], [0.0; 3], 8, 3, u32::MAX);
    assert_eq!(selection.outcome, LightTreeOutcome::Sampled);
    for sample in &selection.samples {
        let source = sources[sample.light as usize];
        assert!(sample.weight > 0.0);
        assert!(source.radiance_bound([0.0; 3]) > 0.0);
    }
}
