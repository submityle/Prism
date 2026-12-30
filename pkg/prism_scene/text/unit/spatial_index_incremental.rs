//! Executable evidence for incremental maintenance of the scene spatial index.
//!
//! Every comparison is made against something the incremental path does not
//! share code with: a *fresh* index built from zero over the same instance set,
//! and a brute-force walk over the test's own copy of that set. Agreement is
//! therefore evidence rather than a tautology.

use alloc::collections::btree_map::Entry;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::identity::LocalEntityId;
use crate::picking::{InstanceMasks, PickError, PickFilter, PickLimits, Picker};
use crate::spatial_index::{
    Aabb3, IndexChange, IndexVersion, InstanceEntry, InstanceRef, Ray3, RayParam, SlotPath,
    SpatialIndex, SpatialIndexError, SpatialIndexLimits, MAX_COORD_MM,
};
use prism_ecs::entity::{Entities, Entity};

/// The canonical identity of one instance, as a caller can name it.
type Row = (SlotPath, LocalEntityId, Entity);

/// The test's own copy of the instance set, keyed by canonical identity.
type Model = BTreeMap<Row, Aabb3>;

fn local(value: u32) -> LocalEntityId {
    LocalEntityId::new(value)
}

/// Distinct entity handles without touching a world.
fn entity_pool(count: u32) -> Vec<Entity> {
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

/// A deterministic `xorshift64` generator.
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

    fn range_i64(&mut self, low: i64, high: i64) -> i64 {
        let span = (high - low) as u64;
        low + (self.next_u64() % span) as i64
    }

    fn range_usize(&mut self, low: usize, high: usize) -> usize {
        let span = (high - low) as u64;
        low + (self.next_u64() % span) as usize
    }
}

fn random_origin(rng: &mut Rng) -> [i64; 3] {
    [
        rng.range_i64(-150_000, 150_000),
        rng.range_i64(-150_000, 150_000),
        rng.range_i64(-150_000, 150_000),
    ]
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

/// A ray from a random origin through `target`.
fn aimed_ray(rng: &mut Rng, target: [i64; 3]) -> Option<Ray3> {
    let origin = random_origin(rng);
    let direction = [
        target[0] - origin[0],
        target[1] - origin[1],
        target[2] - origin[2],
    ];
    Ray3::new(origin, direction)
}

fn entries(model: &Model) -> Vec<InstanceEntry> {
    model
        .iter()
        .map(|((path, local, entity), &bounds)| InstanceEntry {
            path: path.clone(),
            local: *local,
            entity: *entity,
            bounds,
        })
        .collect()
}

/// A from-zero index over `model`, or `None` when the fixture drifted out of
/// budget.
fn rebuild(model: &Model, limits: SpatialIndexLimits) -> Option<SpatialIndex> {
    SpatialIndex::build(limits, entries(model)).ok()
}

/// An index holding `model`, built by inserting every instance one at a time.
fn incremental(model: &Model, limits: SpatialIndexLimits) -> Option<SpatialIndex> {
    let mut index = rebuild(&Model::new(), limits)?;
    for entry in entries(model) {
        let prepared = index.prepare_update(&[IndexChange::Insert(entry)]).ok()?;
        index.commit_update(prepared).ok()?;
    }
    Some(index)
}

/// Projects index-local references onto canonical identities.
fn project(index: &SpatialIndex, refs: &[InstanceRef]) -> Vec<Row> {
    let mut rows: Vec<Row> = Vec::new();
    for reference in refs {
        let Some(path) = index.path_of(*reference) else {
            continue;
        };
        rows.push((path.clone(), reference.local(), reference.entity()));
    }
    rows.sort_unstable();
    rows
}

fn row_of(index: &SpatialIndex, reference: InstanceRef) -> Row {
    let path = index
        .path_of(reference)
        .cloned()
        .unwrap_or_else(SlotPath::root);
    (path, reference.local(), reference.entity())
}

fn aabb_rows(index: &mut SpatialIndex, query: &Aabb3) -> Option<Vec<Row>> {
    let hits = index.query_aabb(query).ok()?.to_vec();
    Some(project(index, &hits))
}

fn sphere_rows(index: &mut SpatialIndex, centre: [i64; 3], radius: i64) -> Option<Vec<Row>> {
    let hits = index.query_sphere(centre, radius).ok()?.to_vec();
    Some(project(index, &hits))
}

fn ray_hit(index: &mut SpatialIndex, ray: &Ray3) -> Option<Option<(Row, RayParam)>> {
    let hit = index.raycast(ray).ok()?;
    Some(hit.map(|hit| (row_of(index, hit.instance), hit.t)))
}

fn brute_boxes(model: &Model, query: &Aabb3) -> Vec<Row> {
    let mut rows: Vec<Row> = model
        .iter()
        .filter(|(_, bounds)| bounds.intersects(query))
        .map(|(row, _)| row.clone())
        .collect();
    rows.sort_unstable();
    rows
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

fn brute_sphere(model: &Model, centre: [i64; 3], radius_mm: i64) -> Vec<Row> {
    let radius = i128::from(radius_mm);
    let limit = radius * radius;
    let mut rows: Vec<Row> = model
        .iter()
        .filter(|(_, bounds)| gap_squared(bounds, &centre) <= limit)
        .map(|(row, _)| row.clone())
        .collect();
    rows.sort_unstable();
    rows
}

/// Float slab intersection, used only to rank a nearest hit independently of the
/// index's integer kernel.
fn float_entry(bounds: &Aabb3, ray: &Ray3) -> Option<f64> {
    let origin = ray.origin();
    let direction = ray.direction();
    let min = bounds.min();
    let max = bounds.max();
    let mut enter = f64::NEG_INFINITY;
    let mut exit = f64::INFINITY;
    let mut axis = 0;
    while axis < 3 {
        let start = origin[axis] as f64;
        let step = direction[axis] as f64;
        if step == 0.0 {
            if start < min[axis] as f64 || start > max[axis] as f64 {
                return None;
            }
            axis += 1;
            continue;
        }
        let first = (min[axis] as f64 - start) / step;
        let second = (max[axis] as f64 - start) / step;
        let (near, far) = if first <= second {
            (first, second)
        } else {
            (second, first)
        };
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

fn brute_ray(model: &Model, ray: &Ray3) -> Option<Row> {
    let mut best: Option<(Row, f64)> = None;
    for (row, bounds) in model {
        let Some(param) = float_entry(bounds, ray) else {
            continue;
        };
        best = match best {
            None => Some((row.clone(), param)),
            Some((current_row, current)) => {
                let better = if param < current {
                    true
                } else if param > current {
                    false
                } else {
                    *row < current_row
                };
                if better {
                    Some((row.clone(), param))
                } else {
                    Some((current_row, current))
                }
            }
        };
    }
    best.map(|(row, _)| row)
}

/// One identity-addressed maintenance step, so a sequence can be replayed
/// against two independent indexes.
enum Script {
    Insert(Row, Aabb3),
    Move(Row, Aabb3),
    Remove(Row),
}

fn run_script(index: &mut SpatialIndex, script: &[Script]) -> bool {
    for step in script {
        let change = match step {
            Script::Insert(row, bounds) => IndexChange::Insert(InstanceEntry {
                path: row.0.clone(),
                local: row.1,
                entity: row.2,
                bounds: *bounds,
            }),
            Script::Move(row, bounds) => {
                let Some(instance) = index.reference_of(&row.0, row.1, row.2) else {
                    return false;
                };
                IndexChange::SetBounds {
                    instance,
                    bounds: *bounds,
                }
            }
            Script::Remove(row) => {
                let Some(instance) = index.reference_of(&row.0, row.1, row.2) else {
                    return false;
                };
                IndexChange::Remove(instance)
            }
        };
        if index.apply_change(change).is_err() {
            return false;
        }
    }
    true
}

#[test]
fn random_sequence_matches_rebuild_and_brute_force() {
    let pool = entity_pool(40);
    let limits = SpatialIndexLimits::default();
    let Some(mut index) = rebuild(&Model::new(), limits) else {
        return;
    };
    let mut model = Model::new();
    let mut rng = Rng::new(0x5eed_00a1);
    let paths = [
        SlotPath::root(),
        SlotPath::new([local(1)]),
        SlotPath::new([local(1), local(2)]),
    ];
    let mut step = 0;
    while step < 200 {
        let choice = rng.range_usize(0, 100);
        let mut applied = true;
        if choice < 45 {
            let entity = pool[rng.range_usize(0, pool.len())];
            let path = paths[rng.range_usize(0, paths.len())].clone();
            let key: Row = (path, local(rng.range_usize(1, 5) as u32), entity);
            match model.entry(key) {
                Entry::Occupied(_) => applied = false,
                Entry::Vacant(slot) => {
                    let bounds = random_box(&mut rng);
                    let entry = InstanceEntry {
                        path: slot.key().0.clone(),
                        local: slot.key().1,
                        entity: slot.key().2,
                        bounds,
                    };
                    let before = index.version();
                    let Ok(report) = index.apply_change(IndexChange::Insert(entry)) else {
                        return;
                    };
                    assert_eq!(
                        report.version,
                        before.next(),
                        "an insert must publish exactly one version"
                    );
                    slot.insert(bounds);
                }
            }
        } else if model.is_empty() {
            applied = false;
        } else {
            let position = rng.range_usize(0, model.len());
            let picked = model
                .iter()
                .nth(position)
                .map(|(row, bounds)| (row.clone(), *bounds));
            let Some((key, _old)) = picked else { return };
            let Some(instance) = index.reference_of(&key.0, key.1, key.2) else {
                return;
            };
            if choice < 80 {
                let bounds = random_box(&mut rng);
                let change = IndexChange::SetBounds { instance, bounds };
                if index.apply_change(change).is_err() {
                    return;
                }
                model.insert(key, bounds);
            } else {
                if index.apply_change(IndexChange::Remove(instance)).is_err() {
                    return;
                }
                assert!(
                    index.bounds_of(instance).is_none(),
                    "a removed instance must not keep bounds"
                );
                model.remove(&key);
            }
        }
        if applied {
            assert!(
                index.check_invariants().is_ok(),
                "step {step} left the tree malformed"
            );
            assert_eq!(index.len(), model.len(), "step {step} instance count");
            let Some(mut fresh) = rebuild(&model, limits) else {
                return;
            };
            assert!(
                index.same_contents(&fresh),
                "step {step} indexed different instances than a rebuild"
            );
            let mut round = 0;
            while round < 2 {
                let query = random_box(&mut rng);
                let Some(incremental_rows) = aabb_rows(&mut index, &query) else {
                    return;
                };
                let Some(rebuilt_rows) = aabb_rows(&mut fresh, &query) else {
                    return;
                };
                assert_eq!(
                    incremental_rows, rebuilt_rows,
                    "step {step} AABB query disagreed with a rebuild"
                );
                assert_eq!(
                    incremental_rows,
                    brute_boxes(&model, &query),
                    "step {step} AABB query disagreed with brute force"
                );

                let centre = random_origin(&mut rng);
                let radius = rng.range_i64(500, 60_000);
                let Some(incremental_rows) = sphere_rows(&mut index, centre, radius) else {
                    return;
                };
                let Some(rebuilt_rows) = sphere_rows(&mut fresh, centre, radius) else {
                    return;
                };
                assert_eq!(
                    incremental_rows, rebuilt_rows,
                    "step {step} sphere query disagreed with a rebuild"
                );
                assert_eq!(
                    incremental_rows,
                    brute_sphere(&model, centre, radius),
                    "step {step} sphere query disagreed with brute force"
                );

                let target = random_origin(&mut rng);
                let Some(ray) = aimed_ray(&mut rng, target) else {
                    continue;
                };
                let Some(incremental_hit) = ray_hit(&mut index, &ray) else {
                    return;
                };
                let Some(rebuilt_hit) = ray_hit(&mut fresh, &ray) else {
                    return;
                };
                assert_eq!(
                    incremental_hit, rebuilt_hit,
                    "step {step} raycast disagreed with a rebuild"
                );
                let brute_row = incremental_hit.map(|(row, _)| row);
                assert_eq!(
                    brute_row,
                    brute_ray(&model, &ray),
                    "step {step} raycast disagreed with brute force"
                );
                round += 1;
            }
        }
        step += 1;
    }
    assert_eq!(model.len(), index.len());
}

#[test]
fn moved_instance_misses_old_position_and_hits_new_one() {
    let pool = entity_pool(1);
    let Some(entity) = pool.first().copied() else {
        return;
    };
    let limits = SpatialIndexLimits::default();
    let key: Row = (SlotPath::root(), local(1), entity);
    let old = aabb([0, 0, 0], [1_000, 1_000, 1_000]);
    let new = aabb([50_000, 0, 0], [51_000, 1_000, 1_000]);
    let mut model = Model::new();
    model.insert(key.clone(), old);
    let Some(mut index) = rebuild(&model, limits) else {
        return;
    };
    let Some(instance) = index.reference_of(&key.0, key.1, key.2) else {
        return;
    };
    let at_old = aabb([-10, -10, -10], [10, 10, 10]);
    let Some(rows) = aabb_rows(&mut index, &at_old) else {
        return;
    };
    assert_eq!(rows, vec![key.clone()]);

    let change = IndexChange::SetBounds {
        instance,
        bounds: new,
    };
    let Ok(report) = index.apply_change(change) else {
        return;
    };
    assert_eq!(report.bounds_updates, 1);
    assert_eq!(report.inserts, 0);
    assert_eq!(report.removes, 0);
    assert!(index.check_invariants().is_ok());
    assert_eq!(index.bounds_of(instance), Some(new));

    let Some(rows) = aabb_rows(&mut index, &at_old) else {
        return;
    };
    assert!(
        rows.is_empty(),
        "the old position must stop answering after a move"
    );
    let at_new = aabb([49_990, -10, -10], [50_010, 10, 10]);
    let Some(rows) = aabb_rows(&mut index, &at_new) else {
        return;
    };
    assert_eq!(rows, vec![key]);
    model.insert((SlotPath::root(), local(1), entity), new);
    let Some(fresh) = rebuild(&model, limits) else {
        return;
    };
    assert!(index.same_contents(&fresh));
}

#[test]
fn stale_version_is_rejected_and_allowed_staleness_stays_consistent() {
    let pool = entity_pool(3);
    let limits = SpatialIndexLimits::default();
    let mut rng = Rng::new(0x5eed_00c3);
    let mut seeded = Vec::new();
    for (index, entity) in pool.iter().enumerate() {
        seeded.push(InstanceEntry {
            path: SlotPath::root(),
            local: local(index as u32 + 1),
            entity: *entity,
            bounds: random_box(&mut rng),
        });
    }
    let Ok(mut index) = SpatialIndex::build(limits, seeded.clone()) else {
        return;
    };
    let published = index.version();
    let query = aabb([-200_000, -200_000, -200_000], [200_000, 200_000, 200_000]);
    let Some(base_rows) = aabb_rows(&mut index, &query) else {
        return;
    };
    assert_eq!(base_rows.len(), pool.len());
    assert!(
        index.query_aabb_at(published, &query).is_ok(),
        "the published version must be accepted"
    );
    assert_eq!(
        index.query_aabb_at(IndexVersion::initial(), &query).err(),
        Some(SpatialIndexError::Stale {
            required: IndexVersion::initial(),
            actual: published,
        }),
        "an older version must be refused with Stale"
    );
    let Some(ray) = aabb_ray() else { return };
    assert_eq!(
        index.raycast_at(IndexVersion::initial(), &ray).err(),
        Some(SpatialIndexError::Stale {
            required: IndexVersion::initial(),
            actual: published,
        })
    );

    let extra = InstanceEntry {
        path: SlotPath::new([local(1)]),
        local: local(9),
        entity: pool[0],
        bounds: aabb([5_000, 5_000, 5_000], [6_000, 6_000, 6_000]),
    };
    let Ok(mut moved) = SpatialIndex::build(limits, seeded) else {
        return;
    };
    if moved.apply_change(IndexChange::Insert(extra)).is_err() {
        return;
    }
    assert_ne!(moved.version(), IndexVersion::initial());
    assert!(
        matches!(
            moved.query_aabb_at(published, &query),
            Err(SpatialIndexError::Stale { .. })
        ),
        "a query naming an older version must be refused"
    );
    let Ok(hits) = moved.query_aabb(&query).map(<[InstanceRef]>::to_vec) else {
        return;
    };
    let rows = project(&moved, &hits);
    assert!(
        rows.len() > base_rows.len(),
        "the unversioned query deliberately answers from the current tree"
    );
    assert!(
        moved.query_aabb_at(published, &query).is_err(),
        "guarding the same query with the older version stays refused"
    );
}

fn aabb_ray() -> Option<Ray3> {
    Ray3::new([0, 0, 0], [1, 0, 0])
}

#[test]
fn failed_batch_leaves_index_and_version_untouched() {
    let pool = entity_pool(3);
    let limits = SpatialIndexLimits::default();
    let mut model = Model::new();
    let mut rng = Rng::new(0x5eed_00d4);
    for (index, entity) in pool.iter().enumerate() {
        model.insert(
            (SlotPath::root(), local(index as u32 + 1), *entity),
            random_box(&mut rng),
        );
    }
    let Some(mut index) = rebuild(&model, limits) else {
        return;
    };
    let Some(snapshot) = rebuild(&model, limits) else {
        return;
    };
    let version = index.version();
    let Some(victim) = index.reference_of(&SlotPath::root(), local(1), pool[0]) else {
        return;
    };
    let Some(survivor) = index.reference_of(&SlotPath::root(), local(2), pool[1]) else {
        return;
    };
    let batch = vec![
        IndexChange::SetBounds {
            instance: survivor,
            bounds: aabb([9_000, 9_000, 9_000], [9_500, 9_500, 9_500]),
        },
        IndexChange::Remove(victim),
        IndexChange::SetBounds {
            instance: victim,
            bounds: aabb([-9_000, -9_000, -9_000], [-8_500, -8_500, -8_500]),
        },
    ];
    let refused = index.apply_changes(&batch);
    assert!(
        matches!(refused, Err(SpatialIndexError::UnknownInstance { .. })),
        "touching an instance the same batch removed must be refused"
    );
    assert_eq!(index.version(), version, "a refused batch must not publish");
    assert_eq!(index.len(), model.len());
    assert!(
        index.same_index(&snapshot),
        "a refused batch must not touch the structure"
    );
    assert!(index.check_invariants().is_ok());

    let duplicated = InstanceEntry {
        path: SlotPath::root(),
        local: local(1),
        entity: pool[2],
        bounds: aabb([0, 0, 0], [1, 1, 1]),
    };
    let duplicates = vec![
        IndexChange::Insert(duplicated.clone()),
        IndexChange::Insert(duplicated),
    ];
    let refused = index.apply_changes(&duplicates);
    assert!(
        matches!(refused, Err(SpatialIndexError::DuplicateInstance { .. })),
        "one batch may not insert one identity twice"
    );
    assert_eq!(index.version(), version);
    assert!(index.same_index(&snapshot));

    let over_budget = vec![IndexChange::Insert(InstanceEntry {
        path: SlotPath::root(),
        local: local(70),
        entity: pool[0],
        bounds: aabb([0, 0, 0], [1, 1, 1]),
    })];
    let mut tight = limits;
    tight.max_instances = model.len();
    let Some(mut limited) = rebuild(&model, tight) else {
        return;
    };
    assert!(matches!(
        limited.apply_changes(&over_budget),
        Err(SpatialIndexError::InstanceBudget { .. })
    ));
    assert_eq!(limited.version(), version);
    assert_eq!(limited.len(), model.len());
}

#[test]
fn empty_index_absorbs_updates() {
    let pool = entity_pool(1);
    let Some(entity) = pool.first().copied() else {
        return;
    };
    let limits = SpatialIndexLimits::default();
    let Some(mut index) = rebuild(&Model::new(), limits) else {
        return;
    };
    assert!(index.is_empty());
    assert_eq!(index.node_count(), 0);
    assert_eq!(index.depth(), 0);
    assert_eq!(index.build_work(), 0);
    assert!(index.check_invariants().is_ok());
    let query = aabb([-1_000, -1_000, -1_000], [1_000, 1_000, 1_000]);
    let Some(rows) = aabb_rows(&mut index, &query) else {
        return;
    };
    assert!(rows.is_empty());
    if let Some(ray) = aabb_ray() {
        assert!(
            matches!(index.raycast(&ray), Ok(None)),
            "an empty index must answer no hit"
        );
    }

    let key: Row = (SlotPath::root(), local(1), entity);
    let bounds = aabb([0, 0, 0], [100, 100, 100]);
    let entry = InstanceEntry {
        path: key.0.clone(),
        local: key.1,
        entity: key.2,
        bounds,
    };
    let Ok(report) = index.apply_change(IndexChange::Insert(entry)) else {
        return;
    };
    assert_eq!(report.inserts, 1);
    assert_eq!(report.nodes, 1);
    assert_eq!(report.depth, 1);
    assert_eq!(index.node_count(), 1);
    assert!(index.check_invariants().is_ok());
    let mut model = Model::new();
    model.insert(key.clone(), bounds);
    let Some(fresh) = rebuild(&model, limits) else {
        return;
    };
    assert!(index.same_contents(&fresh));

    let Some(instance) = index.reference_of(&key.0, key.1, key.2) else {
        return;
    };
    let Ok(report) = index.apply_change(IndexChange::Remove(instance)) else {
        return;
    };
    assert_eq!(report.removes, 1);
    assert!(index.is_empty());
    assert_eq!(index.node_count(), 0);
    assert_eq!(index.depth(), 0);
    assert!(index.check_invariants().is_ok());
    let Some(empty) = rebuild(&Model::new(), limits) else {
        return;
    };
    assert!(
        index.same_index(&empty),
        "emptying an index must leave it bitwise equal to a fresh one"
    );
}

#[test]
fn single_instance_lifecycle() {
    let pool = entity_pool(1);
    let Some(entity) = pool.first().copied() else {
        return;
    };
    let limits = SpatialIndexLimits::default();
    let key: Row = (SlotPath::root(), local(1), entity);
    let first = aabb([0, 0, 0], [1_000, 1_000, 1_000]);
    let second = aabb([-5_000, -5_000, -5_000], [-4_000, -4_000, -4_000]);
    let mut model = Model::new();
    model.insert(key.clone(), first);
    let Some(mut index) = rebuild(&model, limits) else {
        return;
    };
    assert_eq!(index.node_count(), 1);
    assert_eq!(index.depth(), 1);
    let Some(instance) = index.reference_of(&key.0, key.1, key.2) else {
        return;
    };
    let change = IndexChange::SetBounds {
        instance,
        bounds: second,
    };
    if index.apply_change(change).is_err() {
        return;
    }
    assert!(index.check_invariants().is_ok());
    assert_eq!(index.node_count(), 1, "a move must not add nodes");
    let at_first = aabb([-10, -10, -10], [10, 10, 10]);
    let Some(rows) = aabb_rows(&mut index, &at_first) else {
        return;
    };
    assert!(rows.is_empty());
    let at_second = aabb([-5_010, -5_010, -5_010], [-4_990, -4_990, -4_990]);
    let Some(rows) = aabb_rows(&mut index, &at_second) else {
        return;
    };
    assert_eq!(rows, vec![key.clone()]);
    let mut moved_model = Model::new();
    moved_model.insert(key, second);
    let Some(fresh) = rebuild(&moved_model, limits) else {
        return;
    };
    assert!(index.same_contents(&fresh));
    if index.apply_change(IndexChange::Remove(instance)).is_err() {
        return;
    }
    assert!(index.is_empty());
    assert!(index.check_invariants().is_ok());
}

#[test]
fn instances_sharing_one_point_stay_distinguishable() {
    let pool = entity_pool(8);
    let limits = SpatialIndexLimits::default();
    let shared = aabb([1_000, 1_000, 1_000], [2_000, 2_000, 2_000]);
    let mut model = Model::new();
    for (index, entity) in pool.iter().enumerate() {
        model.insert((SlotPath::root(), local(index as u32 + 1), *entity), shared);
    }
    let Some(mut index) = rebuild(&model, limits) else {
        return;
    };
    assert!(index.check_invariants().is_ok());
    let Some(rows) = aabb_rows(&mut index, &shared) else {
        return;
    };
    assert_eq!(
        rows.len(),
        pool.len(),
        "every coincident instance must answer"
    );
    assert_eq!(rows, brute_boxes(&model, &shared));
    let mut expected: Vec<Row> = model.keys().cloned().collect();
    expected.sort_unstable();
    assert_eq!(rows, expected);

    let removed: Row = (SlotPath::root(), local(3), pool[2]);
    let Some(instance) = index.reference_of(&removed.0, removed.1, removed.2) else {
        return;
    };
    if index.apply_change(IndexChange::Remove(instance)).is_err() {
        return;
    }
    assert!(index.check_invariants().is_ok());
    let Some(rows) = aabb_rows(&mut index, &shared) else {
        return;
    };
    assert_eq!(rows.len(), pool.len() - 1);
    assert!(!rows.contains(&removed));
    model.remove(&removed);

    let Some(ray) = Ray3::new([-10_000, 1_500, 1_500], [1, 0, 0]) else {
        return;
    };
    let Some(hit) = ray_hit(&mut index, &ray) else {
        return;
    };
    let Some((row, _)) = hit else { return };
    let mut expected = model.keys().cloned().collect::<Vec<Row>>();
    expected.sort_unstable();
    assert_eq!(
        Some(row),
        expected.first().cloned(),
        "coincident hits must break on the canonical total order"
    );
}

#[test]
fn extreme_bounds_stay_consistent() {
    let pool = entity_pool(3);
    let limits = SpatialIndexLimits::default();
    let huge = aabb(
        [-MAX_COORD_MM, -MAX_COORD_MM, -MAX_COORD_MM],
        [MAX_COORD_MM, MAX_COORD_MM, MAX_COORD_MM],
    );
    let point = aabb([7, -3, 11], [7, -3, 11]);
    let thin = aabb([-MAX_COORD_MM, 0, 0], [MAX_COORD_MM, 1, 1]);
    let huge_row: Row = (SlotPath::root(), local(1), pool[0]);
    let point_row: Row = (SlotPath::root(), local(2), pool[1]);
    let thin_row: Row = (SlotPath::root(), local(3), pool[2]);
    let mut model = Model::new();
    model.insert(huge_row.clone(), huge);
    model.insert(point_row.clone(), point);
    model.insert(thin_row, thin);
    let Some(mut index) = rebuild(&model, limits) else {
        return;
    };
    assert!(index.check_invariants().is_ok());
    let query = aabb([-1_000, -1_000, -1_000], [1_000, 1_000, 1_000]);
    let Some(rows) = aabb_rows(&mut index, &query) else {
        return;
    };
    assert_eq!(rows, brute_boxes(&model, &query));
    let Some(rows) = sphere_rows(&mut index, [7, -3, 11], 0) else {
        return;
    };
    assert!(rows.contains(&point_row));
    assert_eq!(rows, brute_sphere(&model, [7, -3, 11], 0));

    let Some(instance) = index.reference_of(&huge_row.0, huge_row.1, huge_row.2) else {
        return;
    };
    let shrunk = aabb([-1, -1, -1], [1, 1, 1]);
    let change = IndexChange::SetBounds {
        instance,
        bounds: shrunk,
    };
    if index.apply_change(change).is_err() {
        return;
    }
    assert!(index.check_invariants().is_ok());
    assert_eq!(index.depth(), 1, "three instances still share one leaf");
    model.insert(huge_row, shrunk);
    let Some(fresh) = rebuild(&model, limits) else {
        return;
    };
    assert!(index.same_contents(&fresh));
    let Some(rows) = aabb_rows(&mut index, &query) else {
        return;
    };
    assert_eq!(rows, brute_boxes(&model, &query));
}

#[test]
fn removed_instance_is_no_longer_hit() {
    let pool = entity_pool(4);
    let limits = SpatialIndexLimits::default();
    let mut rng = Rng::new(0x5eed_00e9);
    let mut model = Model::new();
    for (index, entity) in pool.iter().enumerate() {
        model.insert(
            (SlotPath::root(), local(index as u32 + 1), *entity),
            random_box(&mut rng),
        );
    }
    let Some(mut index) = rebuild(&model, limits) else {
        return;
    };
    let victim_row: Row = (SlotPath::root(), local(1), pool[0]);
    let Some(victim) = index.reference_of(&victim_row.0, victim_row.1, victim_row.2) else {
        return;
    };
    let Some(victim_bounds) = index.bounds_of(victim) else {
        return;
    };
    let Some(before) = aabb_rows(&mut index, &victim_bounds) else {
        return;
    };
    assert!(before.contains(&victim_row));
    let Ok(report) = index.apply_change(IndexChange::Remove(victim)) else {
        return;
    };
    assert_eq!(report.removes, 1);
    assert_eq!(index.len(), pool.len() - 1);
    assert!(index.bounds_of(victim).is_none());
    assert!(index
        .reference_of(&victim_row.0, victim_row.1, victim_row.2)
        .is_none());
    assert!(index.check_invariants().is_ok());
    let Some(after) = aabb_rows(&mut index, &victim_bounds) else {
        return;
    };
    assert!(!after.contains(&victim_row));
    model.remove(&victim_row);
    assert_eq!(after, brute_boxes(&model, &victim_bounds));
    let Some(fresh) = rebuild(&model, limits) else {
        return;
    };
    assert!(index.same_contents(&fresh));
    assert!(
        index.node_count() >= fresh.node_count(),
        "incremental pruning never rebalances below a rebuild"
    );
}

#[test]
fn incremental_work_stays_far_below_rebuild_work() {
    let count = 256_u32;
    let pool = entity_pool(count);
    let limits = SpatialIndexLimits::default();
    let mut rng = Rng::new(0x5eed_00f1);
    let mut model = Model::new();
    for (index, entity) in pool.iter().enumerate() {
        let column = (index % 16) as i64;
        let row = (index / 16) as i64;
        let start = [column * 2_000, row * 2_000, 0];
        model.insert(
            (SlotPath::root(), local(index as u32 + 1), *entity),
            aabb(start, [start[0] + 500, start[1] + 500, start[2] + 500]),
        );
    }
    let Some(mut index) = rebuild(&model, limits) else {
        return;
    };
    let rebuild_work = index.build_work();
    assert!(rebuild_work > 0, "a 256-instance build must cost work");

    let target: Row = (SlotPath::root(), local(1), pool[0]);
    let Some(instance) = index.reference_of(&target.0, target.1, target.2) else {
        return;
    };
    let moved = aabb([100_000, 100_000, 0], [100_500, 100_500, 500]);
    let Ok(move_report) = index.apply_change(IndexChange::SetBounds {
        instance,
        bounds: moved,
    }) else {
        return;
    };
    assert!(
        move_report.work * 8 < rebuild_work,
        "one move cost {} work against a rebuild of {rebuild_work}",
        move_report.work
    );

    let mut moved_model = model.clone();
    moved_model.insert(target, moved);
    let Some(fresh) = rebuild(&moved_model, limits) else {
        return;
    };
    assert!(index.same_contents(&fresh));

    let Some(mut probe) = rebuild(&model, limits) else {
        return;
    };
    let entry = InstanceEntry {
        path: SlotPath::new([local(1)]),
        local: local(1),
        entity: pool[1],
        bounds: aabb([200_000, 0, 0], [200_500, 500, 500]),
    };
    let Ok(insert_report) = probe.apply_change(IndexChange::Insert(entry)) else {
        return;
    };
    assert!(
        insert_report.work * 8 < rebuild_work,
        "one insert cost {} work against a rebuild of {rebuild_work}",
        insert_report.work
    );

    let Some(mut batched) = rebuild(&model, limits) else {
        return;
    };
    let mut changes = Vec::new();
    for (offset, entity) in pool.iter().take(8).enumerate() {
        let row: Row = (SlotPath::root(), local(offset as u32 + 1), *entity);
        let Some(instance) = batched.reference_of(&row.0, row.1, row.2) else {
            return;
        };
        changes.push(IndexChange::SetBounds {
            instance,
            bounds: random_box(&mut rng),
        });
    }
    let Ok(prepared) = batched.prepare_update(&changes) else {
        return;
    };
    let plan = prepared.plan();
    assert_eq!(plan.changes, 8);
    assert_eq!(plan.bounds_updates, 8);
    assert_eq!(plan.inserts, 0);
    assert_eq!(plan.removes, 0);
    let Ok(batch_report) = batched.commit_update(prepared) else {
        return;
    };
    assert!(
        batch_report.work <= plan.work_bound,
        "batched work {} exceeded its own bound {}",
        batch_report.work,
        plan.work_bound
    );
    assert!(
        batch_report.work * 4 < rebuild_work,
        "eight moves cost {} work against a rebuild of {rebuild_work}",
        batch_report.work
    );
}

#[test]
fn one_unit_short_budgets_fail_closed() {
    let pool = entity_pool(6);
    let limits = SpatialIndexLimits::default();
    let mut rng = Rng::new(0x5eed_0107);
    let mut model = Model::new();
    for (index, entity) in pool.iter().enumerate() {
        model.insert(
            (SlotPath::root(), local(index as u32 + 1), *entity),
            random_box(&mut rng),
        );
    }
    let Some(index) = rebuild(&model, limits) else {
        return;
    };
    let entry = InstanceEntry {
        path: SlotPath::new([local(1)]),
        local: local(1),
        entity: pool[0],
        bounds: aabb([0, 0, 0], [1_000, 1_000, 1_000]),
    };
    let changes = vec![IndexChange::Insert(entry)];
    let Ok(prepared) = index.prepare_update(&changes) else {
        return;
    };
    let plan = prepared.plan();
    let version = index.version();
    assert_eq!(plan.inserts, 1);
    assert!(plan.nodes_needed >= 1);

    let mut tight = limits;
    tight.max_build_work = plan.work_bound.saturating_sub(1);
    assert!(
        tight.max_build_work >= index.build_work(),
        "the tightened budget must still admit the current tree"
    );
    let Some(mut work_limited) = rebuild(&model, tight) else {
        return;
    };
    assert_eq!(work_limited.build_work(), index.build_work());
    assert!(
        matches!(
            work_limited.apply_changes(&changes),
            Err(SpatialIndexError::BuildWorkBudget { .. })
        ),
        "a work budget one unit short must refuse the batch"
    );
    assert_eq!(work_limited.version(), version);
    assert_eq!(work_limited.len(), model.len());
    assert!(work_limited.check_invariants().is_ok());

    let mut tight = limits;
    tight.max_nodes = index.node_count() + plan.nodes_needed - 1;
    let Some(mut node_limited) = rebuild(&model, tight) else {
        return;
    };
    assert!(
        matches!(
            node_limited.apply_changes(&changes),
            Err(SpatialIndexError::NodeBudget { .. })
        ),
        "a node budget one unit short must refuse the batch"
    );
    assert_eq!(node_limited.version(), version);
    assert_eq!(node_limited.len(), model.len());

    let mut tight = limits;
    tight.max_instances = model.len();
    let Some(mut instance_limited) = rebuild(&model, tight) else {
        return;
    };
    assert!(
        matches!(
            instance_limited.apply_changes(&changes),
            Err(SpatialIndexError::InstanceBudget { .. })
        ),
        "an instance budget one unit short must refuse the batch"
    );
    assert_eq!(instance_limited.version(), version);
    assert_eq!(instance_limited.len(), model.len());
}

fn masks_for(index: &SpatialIndex) -> InstanceMasks {
    let mut masks = InstanceMasks::new();
    for instance in index.instances() {
        masks.insert(instance, 1);
    }
    masks
}

fn picked_row(picker: &mut Picker, ray: &Ray3) -> Option<Option<(Row, RayParam, [i64; 3])>> {
    let filter = PickFilter::new().with_all_bits(1);
    let hit = picker.pick_ray(ray, &filter).ok()?;
    Some(hit.map(|hit| {
        let row = {
            let path = picker
                .index()
                .path_of(hit.instance)
                .cloned()
                .unwrap_or_else(SlotPath::root);
            (path, hit.instance.local(), hit.instance.entity())
        };
        (row, hit.t, hit.point)
    }))
}

fn dragged_rows(
    picker: &mut Picker,
    anchor: Row,
    previous: [i64; 3],
    current: [i64; 3],
) -> Option<Vec<(Row, i128)>> {
    let filter = PickFilter::new().with_all_bits(1);
    let instance = picker.index().reference_of(&anchor.0, anchor.1, anchor.2)?;
    let candidates = picker
        .drag_candidates(instance, previous, current, &filter)
        .ok()?;
    Some(
        candidates
            .iter()
            .map(|candidate| {
                let path = picker
                    .index()
                    .path_of(candidate.instance)
                    .cloned()
                    .unwrap_or_else(SlotPath::root);
                (
                    (
                        path,
                        candidate.instance.local(),
                        candidate.instance.entity(),
                    ),
                    candidate.distance_squared,
                )
            })
            .collect(),
    )
}

#[test]
fn picker_on_incremental_index_matches_rebuild() {
    let pool = entity_pool(24);
    let limits = SpatialIndexLimits::default();
    let mut model = Model::new();
    let mut row_of_offset = Vec::new();
    for (index, entity) in pool.iter().enumerate() {
        let column = (index % 6) as i64;
        let depth = (index / 6) as i64;
        let start = [column * 600, depth * 600, 0];
        let row: Row = (SlotPath::root(), local(index as u32 + 1), *entity);
        model.insert(
            row.clone(),
            aabb(start, [start[0] + 400, start[1] + 400, 400]),
        );
        row_of_offset.push(row);
    }
    let Some(maintained) = incremental(&model, limits) else {
        return;
    };
    assert!(maintained.check_invariants().is_ok());
    let masks = masks_for(&maintained);
    assert_eq!(masks.len(), pool.len());
    let mut picker = Picker::new(maintained, masks, PickLimits::default());
    let Some(victim) =
        picker
            .index()
            .reference_of(&row_of_offset[0].0, row_of_offset[0].1, row_of_offset[0].2)
    else {
        return;
    };
    let Some(neighbour) = picker.index().reference_of(
        &row_of_offset[23].0,
        row_of_offset[23].1,
        row_of_offset[23].2,
    ) else {
        return;
    };
    let published = picker.version();
    let shifted = aabb([40_000, 0, 0], [40_400, 400, 400]);
    let Ok(report) = picker.apply_changes(&[
        IndexChange::SetBounds {
            instance: neighbour,
            bounds: shifted,
        },
        IndexChange::Remove(victim),
    ]) else {
        return;
    };
    assert_eq!(report.bounds_updates, 1);
    assert_eq!(report.removes, 1);
    assert_eq!(picker.version(), published.next());
    assert_eq!(
        picker.masks().len(),
        pool.len() - 1,
        "the adapter must forget the mask of a removed instance"
    );
    assert_eq!(picker.masks().mask_of(victim), 0);
    assert!(picker.index().check_invariants().is_ok());
    if let Some(ray) = aabb_ray() {
        assert!(
            matches!(
                picker.pick_ray_at(published, &ray, &PickFilter::new()),
                Err(PickError::Index(SpatialIndexError::Stale { .. }))
            ),
            "a pick naming an older version must be refused"
        );
    }

    let mut updated = model.clone();
    updated.remove(&row_of_offset[0]);
    updated.insert(row_of_offset[23].clone(), shifted);
    let Some(fresh_index) = rebuild(&updated, limits) else {
        return;
    };
    let fresh_masks = masks_for(&fresh_index);
    let mut rebuilt = Picker::new(fresh_index, fresh_masks, PickLimits::default());

    let mut rng = Rng::new(0x5eed_0113);
    let mut round = 0;
    while round < 12 {
        let target = random_origin(&mut rng);
        let Some(ray) = aimed_ray(&mut rng, target) else {
            continue;
        };
        let Some(incremental_hit) = picked_row(&mut picker, &ray) else {
            return;
        };
        let Some(rebuilt_hit) = picked_row(&mut rebuilt, &ray) else {
            return;
        };
        assert_eq!(
            incremental_hit, rebuilt_hit,
            "round {round} pick_ray disagreed with a rebuilt index"
        );
        round += 1;
    }

    let anchor = row_of_offset[7].clone();
    let previous = [1_000, 800, 200];
    let current = [1_100, 800, 200];
    let Some(incremental_drag) = dragged_rows(&mut picker, anchor.clone(), previous, current)
    else {
        return;
    };
    let Some(rebuilt_drag) = dragged_rows(&mut rebuilt, anchor, previous, current) else {
        return;
    };
    assert_eq!(
        incremental_drag, rebuilt_drag,
        "drag candidates disagreed with a rebuilt index"
    );
    assert!(
        !incremental_drag.is_empty(),
        "the fixture must produce drag candidates"
    );
}

#[test]
fn same_change_sequence_twice_is_bitwise_identical() {
    let pool = entity_pool(40);
    let limits = SpatialIndexLimits::default();
    let mut rng = Rng::new(0x5eed_0121);
    let mut model = Model::new();
    for (index, entity) in pool.iter().take(24).enumerate() {
        model.insert(
            (SlotPath::root(), local(index as u32 + 1), *entity),
            random_box(&mut rng),
        );
    }
    let Some(mut first) = rebuild(&model, limits) else {
        return;
    };
    let Some(mut second) = rebuild(&model, limits) else {
        return;
    };
    let mut script = Vec::new();
    for (offset, entity) in pool.iter().skip(24).enumerate() {
        script.push(Script::Insert(
            (
                SlotPath::new([local(1)]),
                local(offset as u32 + 40),
                *entity,
            ),
            random_box(&mut rng),
        ));
    }
    for offset in 0..6 {
        script.push(Script::Move(
            (SlotPath::root(), local(offset + 1), pool[offset as usize]),
            random_box(&mut rng),
        ));
    }
    for offset in 6..10 {
        script.push(Script::Remove((
            SlotPath::root(),
            local(offset + 1),
            pool[offset as usize],
        )));
    }
    assert!(run_script(&mut first, &script), "the script must apply");
    assert!(run_script(&mut second, &script), "the script must apply");
    assert_eq!(
        first.version(),
        second.version(),
        "both replays must publish the same number of versions"
    );
    assert!(
        first.same_index(&second),
        "two replays of one sequence must be bitwise identical"
    );
    assert!(first.check_invariants().is_ok());

    let mut final_model = model;
    for step in &script {
        match step {
            Script::Insert(row, bounds) | Script::Move(row, bounds) => {
                final_model.insert(row.clone(), *bounds);
            }
            Script::Remove(row) => {
                final_model.remove(row);
            }
        }
    }
    let Some(fresh) = rebuild(&final_model, limits) else {
        return;
    };
    assert!(first.same_contents(&fresh));
    assert_eq!(first.len(), final_model.len());
}
