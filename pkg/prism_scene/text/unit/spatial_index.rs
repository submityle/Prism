//! Executable evidence for the deterministic scene-instance spatial index.
//!
//! The reference implementations here are written independently of the index:
//! they walk every instance and decide with their own exact rational slab test,
//! so agreement is evidence rather than a tautology.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::identity::LocalEntityId;
use crate::instantiate::{spawn_typed_plan, SceneSpawn, TypedSpawnPlan};
use crate::nested_runtime::{
    spawn_nested_typed, NestedProviderError, NestedSceneProvider, NestedSpawnLimits, SceneTreeSpawn,
};
use crate::overrides::ArchetypeSignature;
use crate::plan::{ArchetypeGroup, InstantiationPlan};
use crate::spatial_index::{
    build_instance_index, build_tree_index, Aabb3, InstanceEntry, InstanceRef, Ray3, RefreshMode,
    SlotPath, SpatialIndex, SpatialIndexError, SpatialIndexLimits, WorldBounds, MAX_COORD_MM,
    MAX_RAY_DIRECTION,
};
use crate::template::{NestedSlot, SceneTemplate};
use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::entity::Entity;
use prism_ecs::world::World;

/// World-space bounds of a spawned entity, in millimetres.
///
/// The production source would read the global transform of an entity; a test
/// component keeps that wiring out of this crate while still proving that the
/// index only ever consumes caller-supplied boxes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bounds(Aabb3);

impl Component for Bounds {}

/// A payload that proves the typed spawn path still runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Marker(u32);

impl Component for Marker {}

/// The [`WorldBounds`] implementation used by every wiring test.
struct BoundsSource;

impl WorldBounds for BoundsSource {
    fn world_aabb(&self, world: &World, entity: Entity) -> Option<Aabb3> {
        world.get::<Bounds>(entity).map(|bounds| bounds.0)
    }
}

/// A deterministic `xorshift64` generator: seeded evidence without a dependency.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut state = self.0;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        self.0 = state;
        state
    }

    /// A value in `low..high`; `high` must be strictly greater than `low`.
    fn range_i64(&mut self, low: i64, high: i64) -> i64 {
        let span = (high - low) as u64;
        low + (self.next_u64() % span) as i64
    }

    /// A value in `low..high`; `high` must be strictly greater than `low`.
    fn range_usize(&mut self, low: usize, high: usize) -> usize {
        let span = (high - low) as u64;
        low + (self.next_u64() % span) as usize
    }
}

fn guid(value: u128) -> StableGuid {
    StableGuid::from_u128(value)
}

fn local(value: u32) -> LocalEntityId {
    LocalEntityId::new(value)
}

/// A valid box; the assertion makes a malformed fixture loud.
/// A wide query box: random instances only fill a few entities per query
/// otherwise, which would make the brute-force comparison too weak.
fn wide_box(rng: &mut Rng) -> Aabb3 {
    let min = random_origin(rng);
    aabb(min, [min[0] + 60_000, min[1] + 60_000, min[2] + 60_000])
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

/// An irregular box inside a 200 m cube, one millimetre to four metres across.
fn random_box(rng: &mut Rng) -> Aabb3 {
    let mut min = [0i64; 3];
    let mut max = [0i64; 3];
    let mut axis = 0;
    while axis < 3 {
        let start = rng.range_i64(-100_000, 100_000);
        let size = rng.range_i64(1, 4_000);
        min[axis] = start;
        max[axis] = start + size;
        axis += 1;
    }
    aabb(min, max)
}

/// A sparse grid box: instances are one metre apart and 400 mm wide.
fn grid_box(index: usize) -> Aabb3 {
    let column = (index % 32) as i64;
    let row = (index / 32) as i64;
    let start = [column * 1_000, row * 1_000, 0];
    aabb(start, [start[0] + 400, start[1] + 400, start[2] + 400])
}

fn random_origin(rng: &mut Rng) -> [i64; 3] {
    [
        rng.range_i64(-150_000, 150_000),
        rng.range_i64(-150_000, 150_000),
        rng.range_i64(-150_000, 150_000),
    ]
}

/// A ray from a random origin through `target`, so the box is provably hit.
fn aimed_ray(rng: &mut Rng, target: [i64; 3]) -> Option<Ray3> {
    let origin = random_origin(rng);
    let direction = [
        target[0] - origin[0],
        target[1] - origin[1],
        target[2] - origin[2],
    ];
    Ray3::new(origin, direction)
}

/// An arbitrary ray whose parameters are legal.
fn random_ray(rng: &mut Rng) -> Option<Ray3> {
    let origin = random_origin(rng);
    let mut direction = [0i64; 3];
    while direction == [0i64; 3] {
        direction = [
            rng.range_i64(-MAX_RAY_DIRECTION, MAX_RAY_DIRECTION + 1),
            rng.range_i64(-MAX_RAY_DIRECTION, MAX_RAY_DIRECTION + 1),
            rng.range_i64(-MAX_RAY_DIRECTION, MAX_RAY_DIRECTION + 1),
        ];
    }
    Ray3::new(origin, direction)
}

fn plan(count: u32) -> InstantiationPlan {
    InstantiationPlan {
        entity_count: count,
        groups: if count == 0 {
            Box::new([])
        } else {
            vec![ArchetypeGroup::new(
                ArchetypeSignature::default(),
                (0..count)
                    .map(LocalEntityId::new)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                Box::new([]),
            )]
            .into_boxed_slice()
        },
        entity_valued_fields: Box::new([]),
        hierarchy: (1..count)
            .map(|child| (LocalEntityId::new(child), LocalEntityId::new(0)))
            .collect::<Vec<_>>()
            .into_boxed_slice(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

fn template(id: u128, count: u32, nested: &[(u32, u128)]) -> SceneTemplate {
    let mut scene = SceneTemplate::new(guid(id), plan(count));
    scene.nested = nested
        .iter()
        .map(|&(slot, child)| NestedSlot::new(local(slot), guid(child)))
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let mut deps = nested
        .iter()
        .map(|&(_, child)| guid(child))
        .collect::<Vec<_>>();
    deps.sort_unstable();
    deps.dedup();
    scene.deps = deps.into_boxed_slice();
    assert!(
        scene.validate().is_ok(),
        "fixture template {id} is invalid: {:?}",
        scene.validate().err()
    );
    scene
}

/// A flat template with `count` entities and no nested slots.
fn flat_template(count: u32) -> SceneTemplate {
    template(20, count, &[])
}

#[derive(Default)]
struct Fixture {
    templates: BTreeMap<StableGuid, SceneTemplate>,
}

impl Fixture {
    fn add(&mut self, scene: SceneTemplate) {
        self.templates.insert(scene.guid, scene);
    }
}

impl NestedSceneProvider for Fixture {
    fn template(&self, guid: StableGuid) -> Option<&SceneTemplate> {
        self.templates.get(&guid)
    }

    fn typed_plan(&self, guid: StableGuid) -> Result<TypedSpawnPlan, NestedProviderError> {
        let Some(scene) = self.templates.get(&guid) else {
            return Err(NestedProviderError::Unavailable);
        };
        Ok(root_plan(scene.entity_count()))
    }

    fn replay_instance_overrides(
        &self,
        _world: &mut World,
        _template: StableGuid,
        _previous: &crate::instance::SceneInstance,
        _replacement: &SceneSpawn,
    ) -> Result<(), NestedProviderError> {
        Ok(())
    }
}

/// A typed plan that puts [`Marker`] on every local of a `count`-entity template.
fn root_plan(count: u32) -> TypedSpawnPlan {
    let mut plan = TypedSpawnPlan::new();
    for index in 0..count {
        plan = plan.with_bundle(local(index), Marker(index + 10));
    }
    plan
}

/// Two leaves and a root with both child slots: seven live entities.
fn nested_fixture() -> Fixture {
    let mut fixture = Fixture::default();
    fixture.add(template(2, 2, &[]));
    fixture.add(template(3, 2, &[]));
    fixture.add(template(4, 3, &[(1, 2), (2, 3)]));
    fixture
}

fn spawn_tree(world: &mut World, fixture: &Fixture) -> Option<SceneTreeSpawn> {
    let scene = fixture.template(guid(4))?;
    spawn_nested_typed(
        world,
        scene,
        root_plan(3),
        fixture,
        NestedSpawnLimits::default(),
    )
    .ok()
}

fn spawn_flat(world: &mut World, scene: &SceneTemplate) -> Option<SceneSpawn> {
    spawn_typed_plan(world, &scene.plan, root_plan(scene.entity_count())).ok()
}

/// A flat spawn wrapped in a tree with no children, so both entry points work.
fn as_tree(spawn: &SceneSpawn) -> SceneTreeSpawn {
    SceneTreeSpawn {
        root: spawn.clone(),
        children: Vec::new(),
    }
}

/// Attaches a box to every live entity of `spawn`; returns how many landed.
fn attach_bounds(
    world: &mut World,
    spawn: &SceneSpawn,
    mut produce: impl FnMut(u32) -> Aabb3,
) -> usize {
    let mut attached = 0;
    for (local, entity) in spawn.remap().entities() {
        world.insert(entity, Bounds(produce(local.index())));
        assert!(
            world.get::<Bounds>(entity).is_some(),
            "bounds must be readable after insert"
        );
        attached += 1;
    }
    attached
}

fn attach_tree_bounds(world: &mut World, tree: &SceneTreeSpawn, rng: &mut Rng) -> usize {
    let mut attached = attach_bounds(world, &tree.root, |_| random_box(rng));
    for child in &tree.children {
        attached += attach_tree_bounds(world, &child.tree, rng);
    }
    attached
}

/// Rebuilds an entry set from an index, so a budget test can re-offer exactly
/// the same instances under tighter limits.
fn entries_of(index: &SpatialIndex) -> Vec<InstanceEntry> {
    let mut entries = Vec::new();
    for instance in index.instances() {
        let path = match index.path_of(instance) {
            Some(path) => path.clone(),
            None => SlotPath::root(),
        };
        let bounds = match index.bounds_of(instance) {
            Some(bounds) => bounds,
            None => Aabb3::origin(),
        };
        entries.push(InstanceEntry {
            path,
            local: instance.local(),
            entity: instance.entity(),
            bounds,
        });
    }
    entries
}

fn take_ok<T, E: core::fmt::Debug>(result: Result<T, E>) -> Option<T> {
    assert!(result.is_ok(), "expected Ok, got {:?}", result.err());
    result.ok()
}

fn take_err<T, E: core::fmt::Debug>(result: Result<T, E>) -> Option<E> {
    assert!(result.is_err(), "expected Err, got Ok");
    result.err()
}

fn shuffle<T>(items: &mut [T], rng: &mut Rng) {
    let mut index = items.len();
    while index > 1 {
        index -= 1;
        let other = rng.range_usize(0, index + 1);
        items.swap(index, other);
    }
}

/// The instance entities a query reported, sorted for set comparison.
fn result_entities(index: &SpatialIndex) -> Vec<Entity> {
    let mut entities = index
        .results()
        .iter()
        .map(InstanceRef::entity)
        .collect::<Vec<_>>();
    entities.sort_unstable();
    entities
}

fn assert_ascending(results: &[InstanceRef]) {
    let mut previous: Option<InstanceRef> = None;
    for instance in results {
        if let Some(earlier) = previous {
            assert!(
                earlier < *instance,
                "results must be strictly ascending by InstanceRef"
            );
        }
        previous = Some(*instance);
    }
}

/// Reference box overlap, decided on raw corners.
fn overlaps(left: &Aabb3, right: &Aabb3) -> bool {
    let (left_min, left_max) = (left.min(), left.max());
    let (right_min, right_max) = (right.min(), right.max());
    let mut axis = 0;
    while axis < 3 {
        if left_min[axis] > right_max[axis] || right_min[axis] > left_max[axis] {
            return false;
        }
        axis += 1;
    }
    true
}

fn brute_aabb(index: &SpatialIndex, query: &Aabb3) -> Vec<Entity> {
    let mut entities = Vec::new();
    for instance in index.instances() {
        let Some(bounds) = index.bounds_of(instance) else {
            continue;
        };
        if overlaps(&bounds, query) {
            entities.push(instance.entity());
        }
    }
    entities.sort_unstable();
    entities
}

/// Squared distance from `point` to `bounds`, computed on raw corners.
fn gap_squared(bounds: &Aabb3, point: &[i64; 3]) -> i128 {
    let min = bounds.min();
    let max = bounds.max();
    let mut total = 0i128;
    let mut axis = 0;
    while axis < 3 {
        let value = i128::from(point[axis]);
        let gap = if value < i128::from(min[axis]) {
            i128::from(min[axis]) - value
        } else if value > i128::from(max[axis]) {
            value - i128::from(max[axis])
        } else {
            0
        };
        total += gap * gap;
        axis += 1;
    }
    total
}

fn brute_sphere(index: &SpatialIndex, centre: [i64; 3], radius_mm: i64) -> Vec<Entity> {
    let radius = i128::from(radius_mm);
    let limit = radius * radius;
    let mut entities = Vec::new();
    for instance in index.instances() {
        let Some(bounds) = index.bounds_of(instance) else {
            continue;
        };
        if gap_squared(&bounds, &centre) <= limit {
            entities.push(instance.entity());
        }
    }
    entities.sort_unstable();
    entities
}

/// An exact ray parameter held as a positive-denominator ratio.
///
/// This is the test-side formulation: every axis is normalised on its own
/// before the extrema are taken, which is a different code path from the
/// sign-swapping slab the index uses.
#[derive(Clone, Copy, Debug)]
struct TestParam {
    numerator: i128,
    denominator: i128,
}

impl TestParam {
    fn new(numerator: i128, denominator: i128) -> Self {
        if denominator < 0 {
            Self {
                numerator: -numerator,
                denominator: -denominator,
            }
        } else {
            Self {
                numerator,
                denominator,
            }
        }
    }
}

impl PartialEq for TestParam {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for TestParam {}

impl PartialOrd for TestParam {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TestParam {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.numerator * other.denominator).cmp(&(other.numerator * self.denominator))
    }
}

/// Reference slab test: the entry parameter of `ray` into `bounds`, if any.
fn slab_param(bounds: &Aabb3, ray: &Ray3) -> Option<TestParam> {
    let origin = ray.origin();
    let direction = ray.direction();
    let min = bounds.min();
    let max = bounds.max();
    let mut enter: Option<TestParam> = None;
    let mut exit: Option<TestParam> = None;
    let mut axis = 0;
    while axis < 3 {
        let step = i128::from(direction[axis]);
        let start = i128::from(origin[axis]);
        if step == 0 {
            if origin[axis] < min[axis] || origin[axis] > max[axis] {
                return None;
            }
            axis += 1;
            continue;
        }
        let first = TestParam::new(i128::from(min[axis]) - start, step);
        let second = TestParam::new(i128::from(max[axis]) - start, step);
        let (low, high) = if first <= second {
            (first, second)
        } else {
            (second, first)
        };
        enter = Some(match enter {
            Some(value) if value > low => value,
            _ => low,
        });
        exit = Some(match exit {
            Some(value) if value < high => value,
            _ => high,
        });
        axis += 1;
    }
    let exit = exit?;
    if exit.numerator < 0 {
        return None;
    }
    match enter {
        Some(value) if value > exit => None,
        Some(value) if value.numerator > 0 => Some(value),
        _ => Some(TestParam::new(0, 1)),
    }
}

/// Reference nearest hit; ties break on [`InstanceRef`] order like the index.
fn brute_raycast(index: &SpatialIndex, ray: &Ray3) -> Option<(InstanceRef, TestParam)> {
    let mut best: Option<(InstanceRef, TestParam)> = None;
    for instance in index.instances() {
        let Some(bounds) = index.bounds_of(instance) else {
            continue;
        };
        let Some(param) = slab_param(&bounds, ray) else {
            continue;
        };
        best = match best {
            None => Some((instance, param)),
            Some((current_instance, current)) => {
                let better = match param.cmp(&current) {
                    Ordering::Less => true,
                    Ordering::Greater => false,
                    Ordering::Equal => instance < current_instance,
                };
                if better {
                    Some((instance, param))
                } else {
                    Some((current_instance, current))
                }
            }
        };
    }
    best
}

/// An independent float formulation of the same slab test, used only to check
/// the integer kernel's arithmetic, never to decide a tie.
fn float_slab(bounds: &Aabb3, ray: &Ray3) -> Option<f64> {
    let origin = ray.origin();
    let direction = ray.direction();
    let min = bounds.min();
    let max = bounds.max();
    let mut enter = f64::NEG_INFINITY;
    let mut exit = f64::INFINITY;
    let mut axis = 0;
    while axis < 3 {
        let step = direction[axis] as f64;
        let start = origin[axis] as f64;
        if step == 0.0 {
            if start < min[axis] as f64 || start > max[axis] as f64 {
                return None;
            }
            axis += 1;
            continue;
        }
        let mut near = (min[axis] as f64 - start) / step;
        let mut far = (max[axis] as f64 - start) / step;
        if near > far {
            core::mem::swap(&mut near, &mut far);
        }
        if near > enter {
            enter = near;
        }
        if far < exit {
            exit = far;
        }
        axis += 1;
    }
    if enter > exit || exit < 0.0 {
        return None;
    }
    Some(if enter < 0.0 { 0.0 } else { enter })
}

#[test]
fn empty_index_answers_every_query_without_indexing_anything() {
    let Some(mut index) = take_ok(SpatialIndex::build(
        SpatialIndexLimits::default(),
        Vec::new(),
    )) else {
        return;
    };
    assert_eq!(index.len(), 0);
    assert!(index.is_empty());
    assert_eq!(index.node_count(), 0);
    assert_eq!(index.depth(), 0);
    assert_eq!(index.build_work(), 0);
    assert!(index.paths().is_empty());
    assert_eq!(index.instances().count(), 0);

    let query = aabb([-10_000; 3], [10_000; 3]);
    let hits = take_ok(index.query_aabb(&query)).map(<[InstanceRef]>::len);
    assert_eq!(hits, Some(0));
    let hits = take_ok(index.query_sphere([0; 3], 1_000)).map(<[InstanceRef]>::len);
    assert_eq!(hits, Some(0));
    let hits = take_ok(index.interaction_range([0; 3], 1_000)).map(<[InstanceRef]>::len);
    assert_eq!(hits, Some(0));

    let Some(ray) = Ray3::from_f64([0.0; 3], [1.0, 0.0, 0.0]) else {
        return;
    };
    let hit = take_ok(index.raycast(&ray));
    assert!(matches!(hit, Some(None)), "an empty index must miss");
    assert_eq!(index.stats().queries, 4);
}

#[test]
fn aabb_queries_match_brute_force_on_random_boxes() {
    let mut world = World::default();
    let scene = flat_template(400);
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let mut rng = Rng::new(0x5eed_0001);
    let attached = attach_bounds(&mut world, &spawn, |_| random_box(&mut rng));
    assert_eq!(attached, 400);

    let Some(mut index) = take_ok(build_instance_index(
        &world,
        &spawn,
        &BoundsSource,
        SpatialIndexLimits::default(),
    )) else {
        return;
    };
    assert_eq!(index.len(), 400);
    assert!(index.node_count() > 1, "a 400-instance tree must branch");

    let mut non_empty = 0;
    for _ in 0..500 {
        let query = wide_box(&mut rng);
        let expected = brute_aabb(&index, &query);
        let Some(results) = take_ok(index.query_aabb(&query)) else {
            return;
        };
        assert_ascending(results);
        let reported = result_entities(&index);
        assert_eq!(
            reported, expected,
            "query {query:?} disagreed with brute force"
        );
        if !reported.is_empty() {
            non_empty += 1;
        }
    }
    assert!(
        non_empty > 50,
        "the random queries must mostly hit something"
    );
}

#[test]
fn sphere_queries_match_brute_force_and_interaction_range() {
    let mut world = World::default();
    let scene = flat_template(300);
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let mut rng = Rng::new(0x5eed_0002);
    let attached = attach_bounds(&mut world, &spawn, |_| random_box(&mut rng));
    assert_eq!(attached, 300);

    let Some(mut index) = take_ok(build_instance_index(
        &world,
        &spawn,
        &BoundsSource,
        SpatialIndexLimits::default(),
    )) else {
        return;
    };

    let mut non_empty = 0;
    for _ in 0..400 {
        let centre = [
            rng.range_i64(-120_000, 120_000),
            rng.range_i64(-120_000, 120_000),
            rng.range_i64(-120_000, 120_000),
        ];
        let radius = rng.range_i64(0, 60_000);
        let expected = brute_sphere(&index, centre, radius);
        let Some(results) = take_ok(index.query_sphere(centre, radius)) else {
            return;
        };
        assert_ascending(results);
        let reported = result_entities(&index);
        assert_eq!(
            reported, expected,
            "sphere {centre:?} r={radius} disagreed with brute force"
        );
        if !reported.is_empty() {
            non_empty += 1;
        }

        let from_range =
            take_ok(index.interaction_range(centre, radius)).map(<[InstanceRef]>::to_vec);
        let from_sphere = take_ok(index.query_sphere(centre, radius)).map(<[InstanceRef]>::to_vec);
        assert_eq!(
            from_range, from_sphere,
            "the wind-field entry point must be the sphere query"
        );
    }
    assert!(
        non_empty > 40,
        "the random spheres must mostly hit something"
    );
}

#[test]
fn raycast_matches_brute_force_with_exact_parameters() {
    let mut world = World::default();
    let scene = flat_template(400);
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let mut rng = Rng::new(0x5eed_0003);
    let attached = attach_bounds(&mut world, &spawn, |_| random_box(&mut rng));
    assert_eq!(attached, 400);

    let Some(mut index) = take_ok(build_instance_index(
        &world,
        &spawn,
        &BoundsSource,
        SpatialIndexLimits::default(),
    )) else {
        return;
    };

    let mut hits = 0;
    for iteration in 0..400 {
        let ray = if iteration % 4 == 0 {
            random_ray(&mut rng)
        } else {
            let pick = rng.range_usize(0, index.len());
            let Some(instance) = index.instances().nth(pick) else {
                return;
            };
            let Some(bounds) = index.bounds_of(instance) else {
                return;
            };
            let min = bounds.min();
            let max = bounds.max();
            let target = [
                rng.range_i64(min[0], max[0] + 1),
                rng.range_i64(min[1], max[1] + 1),
                rng.range_i64(min[2], max[2] + 1),
            ];
            aimed_ray(&mut rng, target)
        };
        let Some(ray) = ray else {
            continue;
        };
        let expected = brute_raycast(&index, &ray);
        let Some(reported) = take_ok(index.raycast(&ray)) else {
            return;
        };
        let reported = reported.map(|hit| {
            (
                hit.instance,
                TestParam::new(hit.t.numerator(), hit.t.denominator()),
            )
        });
        assert_eq!(reported, expected, "raycast disagreed with brute force");
        if reported.is_some() {
            hits += 1;
        }
    }
    assert!(hits > 20, "the random rays must mostly hit something");
}

#[test]
fn raycast_parameters_match_a_float_oracle() {
    let mut world = World::default();
    let scene = flat_template(1);
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let mut rng = Rng::new(0x5eed_0004);
    let attached = attach_bounds(&mut world, &spawn, |_| random_box(&mut rng));
    assert_eq!(attached, 1);
    let Some(mut index) = take_ok(build_instance_index(
        &world,
        &spawn,
        &BoundsSource,
        SpatialIndexLimits::default(),
    )) else {
        return;
    };
    let Some((_, entity)) = spawn.remap().entities().next() else {
        return;
    };

    let mut compared = 0;
    let mut misses = 0;
    for iteration in 0..300 {
        let bounds = random_box(&mut rng);
        world.insert(entity, Bounds(bounds));
        let refreshed = take_ok(index.refresh_instance(&world, &spawn, &BoundsSource));
        assert!(
            refreshed.is_some(),
            "the single-instance refresh must succeed"
        );

        let ray = if iteration % 3 == 0 {
            random_ray(&mut rng)
        } else {
            let min = bounds.min();
            let max = bounds.max();
            let target = [
                rng.range_i64(min[0], max[0] + 1),
                rng.range_i64(min[1], max[1] + 1),
                rng.range_i64(min[2], max[2] + 1),
            ];
            aimed_ray(&mut rng, target)
        };
        let Some(ray) = ray else {
            continue;
        };
        let oracle = float_slab(&bounds, &ray);
        let Some(hit) = take_ok(index.raycast(&ray)) else {
            return;
        };
        match (hit, oracle) {
            (None, None) => misses += 1,
            (Some(hit), Some(expected)) => {
                let exact = hit.t.numerator() as f64 / hit.t.denominator() as f64;
                assert!(
                    (exact - expected).abs() <= 1e-6 * (1.0 + expected.abs()),
                    "exact parameter {exact} disagreed with the float oracle {expected}"
                );
                compared += 1;
            }
            (reported, expected) => {
                assert_eq!(
                    reported.is_some(),
                    expected.is_some(),
                    "hit/miss disagreed with the float oracle"
                );
            }
        }
    }
    assert!(
        compared > 50,
        "the random rays must mostly hit the single box"
    );
    assert!(misses > 0, "some random rays must miss the single box");
}

#[test]
fn raycast_ties_resolve_by_instance_order() {
    let mut world = World::default();
    let scene = flat_template(2);
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let shared = aabb([0, 0, 0], [1_000, 1_000, 1_000]);
    let attached = attach_bounds(&mut world, &spawn, |_| shared);
    assert_eq!(attached, 2);
    let Some(mut index) = take_ok(build_instance_index(
        &world,
        &spawn,
        &BoundsSource,
        SpatialIndexLimits::default(),
    )) else {
        return;
    };
    assert_eq!(index.len(), 2);

    let Some(ray) = Ray3::new([-5_000, 500, 500], [MAX_RAY_DIRECTION, 0, 0]) else {
        return;
    };
    let Some(hit) = take_ok(index.raycast(&ray)) else {
        return;
    };
    let Some(hit) = hit else {
        return;
    };
    let smallest = index.instances().min();
    assert_eq!(
        Some(hit.instance),
        smallest,
        "equal parameters must be decided by InstanceRef order"
    );
    assert_eq!(hit.t.numerator(), 5_000);
    assert_eq!(hit.t.denominator(), i128::from(MAX_RAY_DIRECTION));
}

#[test]
fn insertion_order_does_not_change_the_index() {
    let mut world = World::default();
    let scene = flat_template(300);
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let mut rng = Rng::new(0x5eed_0005);
    let mut entries = Vec::new();
    for (local, entity) in spawn.remap().entities() {
        entries.push(InstanceEntry {
            path: SlotPath::root(),
            local,
            entity,
            bounds: random_box(&mut rng),
        });
    }

    let Some(mut first) = take_ok(SpatialIndex::build(
        SpatialIndexLimits::default(),
        entries.clone(),
    )) else {
        return;
    };
    let Some(second) = take_ok(SpatialIndex::build(
        SpatialIndexLimits::default(),
        entries.clone(),
    )) else {
        return;
    };
    assert!(
        first.same_index(&second),
        "building the same set twice must be structurally identical"
    );

    shuffle(&mut entries, &mut rng);
    let Some(mut shuffled) = take_ok(SpatialIndex::build(
        SpatialIndexLimits::default(),
        entries.clone(),
    )) else {
        return;
    };
    assert!(
        first.same_index(&shuffled),
        "insertion order must not change the tree"
    );

    entries.reverse();
    let Some(mut reversed) = take_ok(SpatialIndex::build(
        SpatialIndexLimits::default(),
        entries.clone(),
    )) else {
        return;
    };
    assert!(
        first.same_index(&reversed),
        "reverse insertion order must not change the tree"
    );

    for _ in 0..100 {
        let query = random_box(&mut rng);
        let reference = take_ok(first.query_aabb(&query)).map(<[InstanceRef]>::to_vec);
        let from_shuffled = take_ok(shuffled.query_aabb(&query)).map(<[InstanceRef]>::to_vec);
        let from_reversed = take_ok(reversed.query_aabb(&query)).map(<[InstanceRef]>::to_vec);
        assert_eq!(reference, from_shuffled, "query order must be identical");
        assert_eq!(reference, from_reversed, "query order must be identical");
    }
}

#[test]
fn refresh_matches_a_fresh_build_after_in_place_updates() {
    let mut world = World::default();
    let scene = flat_template(128);
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let mut rng = Rng::new(0x5eed_0006);
    let attached = attach_bounds(&mut world, &spawn, |index| grid_box(index as usize));
    assert_eq!(attached, 128);

    let Some(mut index) = take_ok(build_instance_index(
        &world,
        &spawn,
        &BoundsSource,
        SpatialIndexLimits::default(),
    )) else {
        return;
    };
    let before = index.len();

    let mut moved = 0;
    for (local, entity) in spawn.remap().entities() {
        if local.index() % 5 != 0 {
            continue;
        }
        world.insert(entity, Bounds(random_box(&mut rng)));
        moved += 1;
    }
    assert!(moved > 0, "the fixture must move something");

    let Some(report) = take_ok(index.refresh_instance(&world, &spawn, &BoundsSource)) else {
        return;
    };
    assert_eq!(report.mode, RefreshMode::Rebuild);
    assert_eq!(index.len(), before);
    assert_eq!(report.added, 0);
    assert_eq!(report.removed, 0);
    assert_eq!(report.moved, moved);
    assert_eq!(report.unchanged, before - moved);

    let Some(mut fresh) = take_ok(build_instance_index(
        &world,
        &spawn,
        &BoundsSource,
        SpatialIndexLimits::default(),
    )) else {
        return;
    };
    assert!(
        index.same_index(&fresh),
        "a refresh must land on the same structure as a fresh build"
    );

    for _ in 0..100 {
        let query = random_box(&mut rng);
        let refreshed = take_ok(index.query_aabb(&query)).map(<[InstanceRef]>::to_vec);
        let rebuilt = take_ok(fresh.query_aabb(&query)).map(<[InstanceRef]>::to_vec);
        assert_eq!(refreshed, rebuilt, "refresh and rebuild must answer alike");
    }
}

#[test]
fn incremental_refresh_refits_without_rebuilding() {
    let mut world = World::default();
    let scene = flat_template(96);
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let tree = as_tree(&spawn);
    let attached = attach_bounds(&mut world, &spawn, |index| grid_box(index as usize));
    assert_eq!(attached, 96);

    let limits = SpatialIndexLimits::default();
    let Some(mut index) = take_ok(build_tree_index(&world, &tree, &BoundsSource, limits)) else {
        return;
    };
    let nodes_before = index.node_count();
    let depth_before = index.depth();
    let mut rng = Rng::new(0x5eed_0007);

    let mut moved = 0;
    for (local, entity) in spawn.remap().entities() {
        if local.index() % 9 != 0 {
            continue;
        }
        world.insert(entity, Bounds(random_box(&mut rng)));
        moved += 1;
    }
    assert!(moved > 0, "the fixture must move something");

    let Some(report) = take_ok(index.refresh_incremental(&world, &tree, &BoundsSource)) else {
        return;
    };
    assert_eq!(report.mode, RefreshMode::Refit);
    assert_eq!(report.added, 0);
    assert_eq!(report.removed, 0);
    assert_eq!(report.moved, moved);
    assert_eq!(report.nodes, nodes_before, "a refit keeps the tree shape");
    assert_eq!(index.node_count(), nodes_before);
    assert_eq!(index.depth(), depth_before);
    assert_eq!(
        report.work, nodes_before,
        "a refit visits every node exactly once"
    );

    let Some(mut fresh) = take_ok(build_tree_index(&world, &tree, &BoundsSource, limits)) else {
        return;
    };
    for _ in 0..100 {
        let query = random_box(&mut rng);
        let refitted = take_ok(index.query_aabb(&query)).map(<[InstanceRef]>::to_vec);
        let rebuilt = take_ok(fresh.query_aabb(&query)).map(<[InstanceRef]>::to_vec);
        assert_eq!(refitted, rebuilt, "a refit must answer like a rebuild");
    }

    let Some(ray) = random_ray(&mut rng) else {
        return;
    };
    let refitted = take_ok(index.raycast(&ray)).map(|hit| hit.map(|hit| hit.instance));
    let rebuilt = take_ok(fresh.raycast(&ray)).map(|hit| hit.map(|hit| hit.instance));
    assert_eq!(refitted, rebuilt, "a refit must answer raycasts alike");
}

#[test]
fn incremental_refresh_falls_back_when_the_instance_set_changes() {
    let mut world = World::default();
    let scene = flat_template(32);
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let tree = as_tree(&spawn);
    let attached = attach_bounds(&mut world, &spawn, |index| grid_box(index as usize));
    assert_eq!(attached, 32);

    let limits = SpatialIndexLimits::default();
    let Some(mut index) = take_ok(build_tree_index(&world, &tree, &BoundsSource, limits)) else {
        return;
    };

    let Some((_, victim)) = spawn.remap().entities().last() else {
        return;
    };
    assert!(world.despawn(victim), "the fixture must despawn an entity");

    let Some(report) = take_ok(index.refresh_incremental(&world, &tree, &BoundsSource)) else {
        return;
    };
    assert_eq!(report.mode, RefreshMode::Rebuild);
    assert_eq!(report.removed, 1);
    assert_eq!(report.skipped, 1);
    assert_eq!(index.len(), 31);

    let Some(fresh) = take_ok(build_tree_index(&world, &tree, &BoundsSource, limits)) else {
        return;
    };
    assert!(
        index.same_index(&fresh),
        "the fallback must land on the same structure as a fresh build"
    );
}

#[test]
fn every_budget_refuses_the_work_just_beyond_it() {
    let mut world = World::default();
    let scene = flat_template(16);
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let attached = attach_bounds(&mut world, &spawn, |index| grid_box(index as usize));
    assert_eq!(attached, 16);

    let defaults = SpatialIndexLimits::default();
    let Some(base) = take_ok(build_instance_index(
        &world,
        &spawn,
        &BoundsSource,
        defaults,
    )) else {
        return;
    };
    let entries = entries_of(&base);
    let instances = base.len();
    let nodes = base.node_count();
    let work = base.build_work();
    assert!(instances > 1 && nodes > 1 && work > nodes);

    let mut limits = SpatialIndexLimits {
        max_instances: instances - 1,
        ..defaults
    };
    assert!(
        matches!(
            SpatialIndex::build(limits, entries.clone()),
            Err(SpatialIndexError::InstanceBudget { limit, count })
                if limit == limits.max_instances && count == instances
        ),
        "the instance budget must refuse the work just beyond it"
    );

    limits = SpatialIndexLimits {
        max_nodes: nodes - 1,
        ..defaults
    };
    assert!(
        matches!(
            SpatialIndex::build(limits, entries.clone()),
            Err(SpatialIndexError::NodeBudget { limit, count })
                if limit == limits.max_nodes && count == nodes
        ),
        "the node budget must refuse the work just beyond it"
    );

    limits = SpatialIndexLimits {
        max_build_work: work - 1,
        ..defaults
    };
    assert!(
        matches!(
            SpatialIndex::build(limits, entries.clone()),
            Err(SpatialIndexError::BuildWorkBudget { limit, work: reported })
                if limit == limits.max_build_work && reported == work
        ),
        "the build-work budget must refuse the work just beyond it"
    );

    let query = aabb([-10_000; 3], [10_000; 3]);
    let mut probe = base;
    let matched = match take_ok(probe.query_aabb(&query)) {
        Some(results) => results.len(),
        None => 0,
    };
    assert!(
        matched > 1,
        "the fixture query must match several instances"
    );

    limits = SpatialIndexLimits {
        max_query_results: matched - 1,
        ..defaults
    };
    let Some(mut tight) = take_ok(SpatialIndex::build(limits, entries.clone())) else {
        return;
    };
    assert!(
        matches!(
            tight.query_aabb(&query),
            Err(SpatialIndexError::QueryBudget { limit, count })
                if limit == limits.max_query_results && count == matched
        ),
        "the query budget must refuse the work just beyond it"
    );
    assert!(
        tight.results().is_empty(),
        "a refused query must leave no partial results"
    );
}

#[test]
fn a_failed_refresh_leaves_the_previous_index_intact() {
    let mut world = World::default();
    let scene = flat_template(12);
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let limits = SpatialIndexLimits {
        max_instances: 4,
        ..SpatialIndexLimits::default()
    };

    let mut attached = 0;
    for (position, (slot, entity)) in spawn.remap().entities().enumerate() {
        if position >= 4 {
            break;
        }
        world.insert(entity, Bounds(grid_box(slot.index() as usize)));
        attached += 1;
    }
    assert_eq!(attached, 4);

    let Some(mut index) = take_ok(build_instance_index(&world, &spawn, &BoundsSource, limits))
    else {
        return;
    };
    assert_eq!(index.len(), 4);
    let before = index.instances().collect::<Vec<_>>();
    let nodes_before = index.node_count();
    let query = aabb([-10_000; 3], [10_000; 3]);
    let hits_before = take_ok(index.query_aabb(&query)).map(<[InstanceRef]>::to_vec);

    for (position, (slot, entity)) in spawn.remap().entities().enumerate() {
        if position < 4 {
            continue;
        }
        world.insert(entity, Bounds(grid_box(slot.index() as usize)));
    }

    let failure = take_err(index.refresh_instance(&world, &spawn, &BoundsSource));
    assert!(
        matches!(
            failure,
            Some(SpatialIndexError::InstanceBudget { limit, .. }) if limit == 4
        ),
        "the refresh must be refused by the same limit as the build"
    );
    assert_eq!(index.len(), 4, "a refused refresh must not change the size");
    assert_eq!(
        index.node_count(),
        nodes_before,
        "a refused refresh must not change the tree"
    );
    assert_eq!(
        index.instances().collect::<Vec<_>>(),
        before,
        "a refused refresh must keep the instance order"
    );
    let hits_after = take_ok(index.query_aabb(&query)).map(<[InstanceRef]>::to_vec);
    assert_eq!(
        hits_after, hits_before,
        "a refused refresh must keep the answers"
    );
}

#[test]
fn tree_index_keys_instances_by_nested_scene_path() {
    let mut world = World::default();
    let fixture = nested_fixture();
    let Some(tree) = spawn_tree(&mut world, &fixture) else {
        return;
    };
    let mut rng = Rng::new(0x5eed_0008);
    let attached = attach_tree_bounds(&mut world, &tree, &mut rng);
    assert_eq!(attached, 7, "the fixture tree holds seven instances");

    let Some(mut index) = take_ok(build_tree_index(
        &world,
        &tree,
        &BoundsSource,
        SpatialIndexLimits::default(),
    )) else {
        return;
    };
    assert_eq!(index.len(), 7);
    assert_eq!(index.paths().len(), 3);
    assert_eq!(index.paths()[0], SlotPath::root());
    assert_eq!(index.paths()[1], SlotPath::new([local(1)]));
    assert_eq!(index.paths()[2], SlotPath::new([local(2)]));

    let mut counts = [0usize; 3];
    for instance in index.instances() {
        let path = index.path_of(instance);
        assert!(path.is_some(), "every instance must resolve its path");
        let Some(path) = path else {
            return;
        };
        assert_eq!(path, &index.paths()[instance.path_index() as usize]);
        counts[instance.path_index() as usize] += 1;
        assert!(index.bounds_of(instance).is_some());
    }
    assert_eq!(counts, [3, 2, 2], "paths must be keyed by slot root");

    let all = aabb([-1_000_000; 3], [1_000_000; 3]);
    let Some(results) = take_ok(index.query_aabb(&all)).map(<[InstanceRef]>::to_vec) else {
        return;
    };
    assert_eq!(results.len(), 7);
    assert_ascending(&results);

    let mut nested = 0;
    for instance in &results {
        let Some(path) = index.path_of(*instance) else {
            return;
        };
        if !path.is_root() {
            nested += 1;
        }
    }
    assert_eq!(nested, 4, "the two child paths hold four instances");
}

#[test]
fn degenerate_inputs_are_refused() {
    assert!(
        Aabb3::new([1, 0, 0], [0, 0, 0]).is_none(),
        "an inverted box must be refused"
    );
    assert!(
        Aabb3::new([0; 3], [MAX_COORD_MM + 1, 0, 0]).is_none(),
        "an out-of-range box must be refused"
    );
    assert!(
        Ray3::new([0; 3], [0; 3]).is_none(),
        "a zero direction must be refused"
    );
    assert!(
        Ray3::new([0; 3], [MAX_RAY_DIRECTION + 1, 0, 0]).is_none(),
        "an oversized direction must be refused"
    );
    assert!(
        Ray3::from_f64([0.0; 3], [f64::NAN, 0.0, 0.0]).is_none(),
        "a NaN direction must be refused"
    );
    assert!(
        Aabb3::from_f64_bounds([f64::INFINITY, 0.0, 0.0], [1.0, 1.0, 1.0]).is_none(),
        "an infinite bound must be refused"
    );

    let Some(mut index) = take_ok(SpatialIndex::build(
        SpatialIndexLimits::default(),
        Vec::new(),
    )) else {
        return;
    };
    assert!(matches!(
        index.query_sphere([0; 3], -1),
        Err(SpatialIndexError::InvalidSphere { radius_mm: -1 })
    ));
    assert!(matches!(
        index.query_sphere([0; 3], MAX_COORD_MM + 1),
        Err(SpatialIndexError::InvalidSphere { .. })
    ));

    let mut world = World::default();
    let scene = flat_template(2);
    let Some(spawn) = spawn_flat(&mut world, &scene) else {
        return;
    };
    let mut entries = Vec::new();
    for (_, entity) in spawn.remap().entities() {
        entries.push(InstanceEntry {
            path: SlotPath::root(),
            local: LocalEntityId::new(0),
            entity,
            bounds: grid_box(0),
        });
    }
    assert!(matches!(
        SpatialIndex::build(SpatialIndexLimits::default(), entries),
        Err(SpatialIndexError::DuplicateInstance { .. })
    ));
}

#[test]
fn query_cost_stays_far_below_brute_force() {
    let mut samples = Vec::new();
    for count in [64usize, 256, 1_024, 4_096] {
        let mut world = World::default();
        let scene = flat_template(count as u32);
        let Some(spawn) = spawn_flat(&mut world, &scene) else {
            return;
        };
        let attached = attach_bounds(&mut world, &spawn, |index| grid_box(index as usize));
        assert_eq!(attached, count);
        let Some(mut index) = take_ok(build_instance_index(
            &world,
            &spawn,
            &BoundsSource,
            SpatialIndexLimits::default(),
        )) else {
            return;
        };
        assert_eq!(index.len(), count);

        let queries = 50u64;
        index.reset_stats();
        let mut rng = Rng::new(0x5eed_0009);
        let mut matched = 0;
        for _ in 0..queries {
            let x = rng.range_i64(0, 32_000);
            let y = rng.range_i64(0, 32_000);
            let query = aabb([x, y, -100], [x + 800, y + 800, 500]);
            let Some(results) = take_ok(index.query_aabb(&query)) else {
                return;
            };
            matched += results.len();
        }
        let stats = index.stats();
        assert_eq!(stats.queries, queries);
        let touched = stats.node_tests + stats.instance_tests;
        assert!(matched > 0, "the probe boxes must hit instances");
        assert!(
            touched < queries * count as u64,
            "the hierarchy must touch fewer bounds than brute force at {count} instances"
        );
        samples.push((count, touched, queries * count as u64));
    }

    let (smallest, _, _) = samples[0];
    let (largest, touched, brute) = samples[3];
    let ratio = brute / touched;
    assert!(
        ratio >= 8,
        "at {largest} instances the index must be at least 8x cheaper, got {ratio}x ({touched} vs {brute} touches)"
    );
    let (small_touched, small_brute) = (samples[0].1, samples[0].2);
    assert!(
        small_brute / small_touched < ratio,
        "the advantage must grow with instance count: {smallest} instances saved {}x, {largest} saved {ratio}x",
        small_brute / small_touched
    );
}
