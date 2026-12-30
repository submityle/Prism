//! Executable evidence for the deterministic interactive picking layer.
//!
//! Every reference implementation here is written from scratch. The ray
//! reference re-derives the entry parameter with its own exact rational slab
//! test, the rectangle reference compares world boxes against the selection box
//! per axis (and against wedge planes corner by corner), and the drag reference
//! recomputes the point-to-box distance term by term. Agreement is therefore
//! evidence rather than a tautology.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::identity::LocalEntityId;
use crate::picking::{
    DragCandidate, InstanceMasks, PickError, PickFace, PickFilter, PickFrustum, PickHit,
    PickLimits, Picker, Plane3, RectCoverage, RectHit,
};
use crate::spatial_index::{
    Aabb3, InstanceEntry, InstanceRef, Ray3, SlotPath, SpatialIndex, SpatialIndexError,
    SpatialIndexLimits,
};
use prism_ecs::entity::Entity;
use prism_ecs::world::World;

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
}

fn local(value: u32) -> LocalEntityId {
    LocalEntityId::new(value)
}

/// Distinct live entity handles: no two instances share an identity.
fn entity_pool(count: usize) -> Vec<Entity> {
    let mut world = World::default();
    let mut pool = Vec::with_capacity(count);
    for _ in 0..count {
        pool.push(world.spawn(()));
    }
    pool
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

/// Root-path entries, one per box, with distinct locals and entities.
fn tree_entries(boxes: &[([i64; 3], [i64; 3])]) -> Vec<InstanceEntry> {
    let pool = entity_pool(boxes.len());
    let mut entries = Vec::with_capacity(boxes.len());
    for (index, &(min, max)) in boxes.iter().enumerate() {
        entries.push(InstanceEntry {
            path: SlotPath::root(),
            local: local(index as u32),
            entity: pool[index],
            bounds: aabb(min, max),
        });
    }
    entries
}

/// One path-qualified entry, for the nested filter fixtures.
fn nested_entry(
    entity: Entity,
    path: &[u32],
    id: u32,
    min: [i64; 3],
    max: [i64; 3],
) -> InstanceEntry {
    let locals: Vec<LocalEntityId> = path.iter().map(|&value| local(value)).collect();
    InstanceEntry {
        path: SlotPath::from_slice(&locals),
        local: local(id),
        entity,
        bounds: aabb(min, max),
    }
}

fn take_ok<T, E: core::fmt::Debug>(result: Result<T, E>) -> Option<T> {
    assert!(result.is_ok(), "expected Ok, got {:?}", result.err());
    result.ok()
}

fn take_err<T, E: core::fmt::Debug>(result: Result<T, E>) -> Option<E> {
    assert!(result.is_err(), "expected Err, got Ok");
    result.err()
}

fn index_of(entries: Vec<InstanceEntry>) -> Option<SpatialIndex> {
    take_ok(SpatialIndex::build(SpatialIndexLimits::default(), entries))
}

fn index_with(entries: Vec<InstanceEntry>, limits: SpatialIndexLimits) -> Option<SpatialIndex> {
    take_ok(SpatialIndex::build(limits, entries))
}

/// A picker over a freshly built index for `boxes`, so each budget case in a
/// fixture starts from an owned index.
fn picker_for(boxes: &[([i64; 3], [i64; 3])], limits: PickLimits) -> Option<Picker> {
    let index = index_of(tree_entries(boxes))?;
    Some(Picker::new(index, InstanceMasks::new(), limits))
}

/// A read-only snapshot of one indexed instance: everything a reference
/// implementation needs without touching the hierarchy.
struct Probe {
    instance: InstanceRef,
    bounds: Aabb3,
}

fn probes_of(index: &SpatialIndex) -> Vec<Probe> {
    let mut probes = Vec::with_capacity(index.len());
    for instance in index.instances() {
        let Some(bounds) = index.bounds_of(instance) else {
            continue;
        };
        probes.push(Probe { instance, bounds });
    }
    probes
}

/// Masks keyed by local id, so a fixture reads as one table per instance.
fn masks_by_local(index: &SpatialIndex, mask_of: impl Fn(u32) -> u32) -> InstanceMasks {
    InstanceMasks::from_pairs(
        index
            .instances()
            .map(|instance| (instance, mask_of(instance.local().index()))),
    )
}

/// Exact rational comparison of two non-negative-denominator parameters.
fn cmp_param(left: (i128, i128), right: (i128, i128)) -> Ordering {
    (left.0 * right.1).cmp(&(right.0 * left.1))
}

/// The entry parameter of `ray` into `bounds`, re-derived independently.
///
/// This is the reference slab test: per axis it keeps the larger entry and the
/// smaller exit by cross-multiplied comparison, then rejects an empty interval
/// and clamps a start inside the box to zero.
fn brute_slab(bounds: &Aabb3, ray: &Ray3) -> Option<(i128, i128)> {
    let origin = ray.origin();
    let direction = ray.direction();
    let min = bounds.min();
    let max = bounds.max();
    let mut enter: Option<(i128, i128)> = None;
    let mut exit: Option<(i128, i128)> = None;
    let mut axis = 0;
    while axis < 3 {
        let start = origin[axis];
        let step = direction[axis];
        let low = min[axis];
        let high = max[axis];
        if step == 0 {
            if start < low || start > high {
                return None;
            }
        } else {
            let mut near = i128::from(low) - i128::from(start);
            let mut far = i128::from(high) - i128::from(start);
            let mut denominator = i128::from(step);
            if denominator < 0 {
                near = -near;
                far = -far;
                denominator = -denominator;
            }
            let (near, far) = if near <= far {
                (near, far)
            } else {
                (far, near)
            };
            enter = Some(match enter {
                Some(current) if cmp_param(current, (near, denominator)) != Ordering::Less => {
                    current
                }
                _ => (near, denominator),
            });
            exit = Some(match exit {
                Some(current) if cmp_param(current, (far, denominator)) != Ordering::Greater => {
                    current
                }
                _ => (far, denominator),
            });
        }
        axis += 1;
    }
    match (enter, exit) {
        (Some(entry), Some(leave)) => {
            if cmp_param(entry, leave) == Ordering::Greater {
                return None;
            }
            if cmp_param(leave, (0, 1)) == Ordering::Less {
                return None;
            }
            if cmp_param(entry, (0, 1)) == Ordering::Less {
                Some((0, 1))
            } else {
                Some(entry)
            }
        }
        // Every direction component is zero, which `Ray3` cannot represent, so
        // the origin lies inside the box and the entry parameter is zero.
        _ => Some((0, 1)),
    }
}

#[derive(Clone, Copy, Debug)]
struct BruteHit {
    instance: InstanceRef,
    parameter: (i128, i128),
}

/// The nearest accepted hit, decided by exact parameter then instance order.
fn brute_pick(probes: &[Probe], ray: &Ray3, accept: impl Fn(&Probe) -> bool) -> Option<BruteHit> {
    let mut best: Option<BruteHit> = None;
    for probe in probes {
        if !accept(probe) {
            continue;
        }
        let Some(parameter) = brute_slab(&probe.bounds, ray) else {
            continue;
        };
        let candidate = BruteHit {
            instance: probe.instance,
            parameter,
        };
        best = Some(match best {
            None => candidate,
            Some(current) => {
                let order = cmp_param(parameter, current.parameter);
                let wins = order == Ordering::Less
                    || (order == Ordering::Equal && candidate.instance < current.instance);
                if wins {
                    candidate
                } else {
                    current
                }
            }
        });
    }
    best
}

/// Closed axis-aligned overlap, matching the index's inclusive box test.
fn overlaps(left: &Aabb3, right: &Aabb3) -> bool {
    let left_min = left.min();
    let left_max = left.max();
    let right_min = right.min();
    let right_max = right.max();
    let mut axis = 0;
    while axis < 3 {
        if left_max[axis] < right_min[axis] || left_min[axis] > right_max[axis] {
            return false;
        }
        axis += 1;
    }
    true
}

/// Whether `bounds` lies entirely inside the axis-aligned `volume`.
fn enclosed_by(volume: &Aabb3, bounds: &Aabb3) -> bool {
    let volume_min = volume.min();
    let volume_max = volume.max();
    let min = bounds.min();
    let max = bounds.max();
    let mut axis = 0;
    while axis < 3 {
        if min[axis] < volume_min[axis] || max[axis] > volume_max[axis] {
            return false;
        }
        axis += 1;
    }
    true
}

/// The reference rectangle pick for an axis-aligned selection volume.
///
/// A box volume makes the per-plane conjunction exactly the true
/// box-versus-volume test, so this oracle is exact for these fixtures.
fn brute_rect(
    probes: &[Probe],
    volume: &Aabb3,
    accept: impl Fn(&Probe) -> bool,
) -> Vec<(InstanceRef, RectCoverage)> {
    let mut hits = Vec::new();
    for probe in probes {
        if !accept(probe) || !overlaps(&probe.bounds, volume) {
            continue;
        }
        let coverage = if enclosed_by(volume, &probe.bounds) {
            RectCoverage::FullyInside
        } else {
            RectCoverage::Partial
        };
        hits.push((probe.instance, coverage));
    }
    hits.sort_unstable_by_key(|hit| hit.0);
    hits
}

/// The eight corners of `bounds`.
fn corners(bounds: &Aabb3) -> [[i64; 3]; 8] {
    let min = bounds.min();
    let max = bounds.max();
    [
        [min[0], min[1], min[2]],
        [max[0], min[1], min[2]],
        [min[0], max[1], min[2]],
        [max[0], max[1], min[2]],
        [min[0], min[1], max[2]],
        [max[0], min[1], max[2]],
        [min[0], max[1], max[2]],
        [max[0], max[1], max[2]],
    ]
}

/// The half-space function re-evaluated in the test, not through `Plane3`.
fn plane_value(plane: &Plane3, point: [i64; 3]) -> i128 {
    let normal = plane.normal();
    let mut total = i128::from(plane.offset());
    let mut axis = 0;
    while axis < 3 {
        total += i128::from(normal[axis]) * i128::from(point[axis]);
        axis += 1;
    }
    total
}

fn corner_inside(frustum: &PickFrustum, corner: [i64; 3]) -> bool {
    frustum
        .planes()
        .iter()
        .all(|plane| plane_value(plane, corner) <= 0)
}

/// Whether any corner of `bounds` satisfies every plane.
fn any_corner_inside(frustum: &PickFrustum, bounds: &Aabb3) -> bool {
    corners(bounds)
        .iter()
        .any(|&corner| corner_inside(frustum, corner))
}

/// Whether every corner of `bounds` satisfies every plane.
fn all_corners_inside(frustum: &PickFrustum, bounds: &Aabb3) -> bool {
    corners(bounds)
        .iter()
        .all(|&corner| corner_inside(frustum, corner))
}

/// A selection volume that is exactly an axis-aligned box.
fn box_frustum(min: [i64; 3], max: [i64; 3]) -> Option<PickFrustum> {
    let planes = [
        Plane3::new([-1, 0, 0], min[0])?,
        Plane3::new([1, 0, 0], -max[0])?,
        Plane3::new([0, -1, 0], min[1])?,
        Plane3::new([0, 1, 0], -max[1])?,
        Plane3::new([0, 0, -1], min[2])?,
        Plane3::new([0, 0, 1], -max[2])?,
    ];
    PickFrustum::from_planes(planes)
}

/// The exact squared distance from `point` to `bounds`, recomputed per axis.
fn exact_distance_squared(bounds: &Aabb3, point: &[i64; 3]) -> i128 {
    let min = bounds.min();
    let max = bounds.max();
    let mut total = 0i128;
    let mut axis = 0;
    while axis < 3 {
        let value = i128::from(point[axis]);
        let delta = if value < i128::from(min[axis]) {
            i128::from(min[axis]) - value
        } else if value > i128::from(max[axis]) {
            value - i128::from(max[axis])
        } else {
            0
        };
        total += delta * delta;
        axis += 1;
    }
    total
}

/// Picks a rectangle and returns the selected local ids, in reported order.
fn picked_locals(
    picker: &mut Picker,
    frustum: &PickFrustum,
    bounds: &Aabb3,
    filter: &PickFilter,
) -> Vec<u32> {
    let outcome = picker.pick_rect(frustum, bounds, filter);
    assert!(
        outcome.is_ok(),
        "pick_rect must succeed: {:?}",
        outcome.err()
    );
    let hits = outcome.unwrap_or_default();
    hits.iter()
        .map(|hit| hit.instance.local().index())
        .collect()
}

/// The selected local ids in ascending order.
///
/// Path indices are assigned by the builder, so filter fixtures assert the
/// selected *set* here; the canonical ascending order of results is asserted
/// separately by the rectangle fixtures, whose instances all share one path.
fn sorted_locals(
    picker: &mut Picker,
    frustum: &PickFrustum,
    bounds: &Aabb3,
    filter: &PickFilter,
) -> Vec<u32> {
    let mut locals = picked_locals(picker, frustum, bounds, filter);
    locals.sort_unstable();
    locals
}

/// The flattened ray pick: `None` means a miss, an error fails the test.
fn ray_hit(picker: &mut Picker, ray: &Ray3, filter: &PickFilter) -> Option<PickHit> {
    let outcome = picker.pick_ray(ray, filter);
    assert!(
        outcome.is_ok(),
        "pick_ray must succeed for {ray:?}: {:?}",
        outcome.err()
    );
    outcome.unwrap_or_default()
}

/// The twelve boxes of the ray fixture: a three by two by two grid, 800 mm
/// wide, one instance per cell.
fn grid_boxes() -> Vec<([i64; 3], [i64; 3])> {
    let mut boxes = Vec::new();
    let mut column = 0;
    while column < 3 {
        let mut row = 0;
        while row < 2 {
            let mut layer = 0;
            while layer < 2 {
                let start = [column * 3_000, row * 3_000, layer * 3_000];
                boxes.push((start, [start[0] + 800, start[1] + 800, start[2] + 800]));
                layer += 1;
            }
            row += 1;
        }
        column += 1;
    }
    boxes
}

/// The hand-written probe rays: front, oblique, grazing, reversed, missing and
/// one that starts inside a box.
fn probe_rays() -> Vec<Ray3> {
    let specs = [
        ([-2_000, 400, 400], [1, 0, 0]),
        ([-2_000, -2_000, 400], [1, 1, 0]),
        ([-2_000, 0, 400], [1, 0, 0]),
        ([-2_000, 400, 400], [-1, 0, 0]),
        ([-2_000, 400, 10_000], [1, 0, 0]),
        ([400, 400, 400], [1, 0, 0]),
    ];
    let mut rays = Vec::new();
    for (origin, direction) in specs {
        if let Some(ray) = Ray3::new(origin, direction) {
            rays.push(ray);
        }
    }
    assert!(rays.len() == specs.len(), "every probe ray must be valid");
    rays
}

/// Seeded probe rays, so a hit set is never trivially empty.
fn random_rays(count: usize) -> Vec<Ray3> {
    let mut rng = Rng::new(0x5eed_1234);
    let mut rays = Vec::with_capacity(count);
    while rays.len() < count {
        let origin = [
            rng.range_i64(-4_000, 7_000),
            rng.range_i64(-4_000, 7_000),
            rng.range_i64(-4_000, 7_000),
        ];
        let mut direction = [
            rng.range_i64(-5, 6),
            rng.range_i64(-5, 6),
            rng.range_i64(-5, 6),
        ];
        if direction == [0, 0, 0] {
            direction[0] = 1;
        }
        if let Some(ray) = Ray3::new(origin, direction) {
            rays.push(ray);
        }
    }
    rays
}

/// Seeded rays aimed at a point strictly inside a fixture box.
///
/// A random direction almost never meets a small box, so these rays point at a
/// target inside the box; the reference implementation still decides the hit,
/// which keeps the comparison meaningful while guaranteeing hit coverage.
fn aimed_rays(boxes: &[([i64; 3], [i64; 3])], count: usize) -> Vec<Ray3> {
    let mut rng = Rng::new(0x0dd_c0de);
    let mut rays = Vec::with_capacity(count);
    while rays.len() < count {
        let Some(&(min, max)) = boxes.get((rng.next_u64() as usize) % boxes.len()) else {
            return rays;
        };
        let target = [
            rng.range_i64(min[0] + 50, max[0] - 50),
            rng.range_i64(min[1] + 50, max[1] - 50),
            rng.range_i64(min[2] + 50, max[2] - 50),
        ];
        let offset = [
            rng.range_i64(-6_000, 6_000),
            rng.range_i64(-6_000, 6_000),
            rng.range_i64(-6_000, 6_000),
        ];
        if offset == [0, 0, 0] {
            continue;
        }
        let origin = [
            target[0] - offset[0],
            target[1] - offset[1],
            target[2] - offset[2],
        ];
        if let Some(ray) = Ray3::new(origin, offset) {
            rays.push(ray);
        }
    }
    rays
}

#[test]
fn ray_pick_matches_brute_force_for_every_probe_ray() {
    let entries = tree_entries(&grid_boxes());
    let Some(index) = index_of(entries) else {
        return;
    };
    let masks = InstanceMasks::new();
    let probes = probes_of(&index);
    assert!(probes.len() == 12, "twelve grid instances are indexed");
    let mut picker = Picker::new(index, masks, PickLimits::default());

    let mut rays = probe_rays();
    rays.extend(random_rays(30));
    rays.extend(aimed_rays(&grid_boxes(), 24));
    let mut hits = 0;
    let mut misses = 0;
    for ray in &rays {
        let brute = brute_pick(&probes, ray, |_| true);
        let outcome = picker.pick_ray(ray, &PickFilter::new());
        assert!(
            outcome.is_ok(),
            "pick_ray must succeed for {ray:?}: {:?}",
            outcome.err()
        );
        let picked = outcome.unwrap_or_default();
        assert!(
            brute.is_some() == picked.is_some(),
            "ray {ray:?} presence differs: brute {brute:?}, pick {picked:?}"
        );
        if let (Some(expected), Some(actual)) = (brute, picked) {
            assert!(
                actual.instance == expected.instance,
                "ray {ray:?} picked {:?}, brute force says {:?}",
                actual.instance,
                expected.instance
            );
            assert!(
                actual.t.numerator() * expected.parameter.1
                    == expected.parameter.0 * actual.t.denominator(),
                "ray {ray:?} parameter {:?}/{:?} differs from {}/{}",
                actual.t.numerator(),
                actual.t.denominator(),
                expected.parameter.0,
                expected.parameter.1
            );
            hits += 1;
        } else {
            misses += 1;
        }
    }
    assert!(
        hits == 28 && misses == 32,
        "the sixty-ray fixture splits into 28 hits and 32 misses, saw {hits} and {misses}"
    );
    assert!(
        misses >= 3,
        "the fixture must exercise misses, saw {misses}"
    );
    assert!(hits + misses == rays.len(), "every ray is accounted for");
}

#[test]
fn ray_pick_tie_breaks_on_instance_order() {
    // Two instances share one box, so both entry parameters are identical and
    // only the total order of `InstanceRef` can decide.
    let boxes = [([0, 0, 0], [800, 800, 800]), ([0, 0, 0], [800, 800, 800])];
    let entries = tree_entries(&boxes);
    let Some(index) = index_of(entries.clone()) else {
        return;
    };
    let Some(reversed) = index_of(entries.into_iter().rev().collect()) else {
        return;
    };
    let Some(ray) = Ray3::new([-2_000, 400, 400], [1, 0, 0]) else {
        return;
    };
    let filter = PickFilter::new();

    let mut picker = Picker::new(index, InstanceMasks::new(), PickLimits::default());
    let Some(hit) = ray_hit(&mut picker, &ray, &filter) else {
        return;
    };
    assert!(
        hit.instance.local().index() == 0,
        "the lower local id wins the tie, got {:?}",
        hit.instance.local()
    );
    assert!(
        hit.t.numerator() == 2_000 && hit.t.denominator() == 1,
        "the entry parameter is exact: {:?}/{:?}",
        hit.t.numerator(),
        hit.t.denominator()
    );

    let mut other = Picker::new(reversed, InstanceMasks::new(), PickLimits::default());
    let again = ray_hit(&mut other, &ray, &filter);
    assert!(
        again == Some(hit),
        "insertion order must not change the answer"
    );
}

#[test]
fn ray_pick_reports_entry_face_and_point() {
    let boxes = [([0, 0, 0], [800, 800, 800])];
    let Some(index) = index_of(tree_entries(&boxes)) else {
        return;
    };
    let mut picker = Picker::new(index, InstanceMasks::new(), PickLimits::default());
    let filter = PickFilter::new();

    let Some(front) = Ray3::new([-2_000, 400, 400], [1, 0, 0]) else {
        return;
    };
    let Some(hit) = ray_hit(&mut picker, &front, &filter) else {
        return;
    };
    assert!(hit.face == Some(PickFace::MinX), "front entry is x = min");
    assert!(hit.normal() == Some([-1, 0, 0]), "normal faces the ray");
    assert!(
        hit.point == [0, 400, 400],
        "entry point is exact millimetres"
    );
    assert!(
        hit.local_point() == [0, 400, 400],
        "local point is relative to the box minimum"
    );
    assert!(hit.bounds == aabb([0, 0, 0], [800, 800, 800]));

    // An origin strictly inside the box enters at t = 0 with no face.
    let Some(inside) = Ray3::new([400, 400, 400], [1, 0, 0]) else {
        return;
    };
    let Some(hit) = ray_hit(&mut picker, &inside, &filter) else {
        return;
    };
    assert!(hit.face.is_none(), "an interior start has no entry face");
    assert!(hit.normal().is_none(), "an interior start has no normal");
    assert!(
        hit.t.numerator() == 0 && hit.t.denominator() == 1,
        "the interior parameter is zero"
    );
    assert!(hit.point == [400, 400, 400], "the point is the origin");

    // A ray through an edge reports the lowest axis, then the minimum face.
    let Some(edge) = Ray3::new([-2_000, 0, 400], [1, 0, 0]) else {
        return;
    };
    let Some(hit) = ray_hit(&mut picker, &edge, &filter) else {
        return;
    };
    assert!(
        hit.face == Some(PickFace::MinX),
        "an edge entry resolves to the lowest axis"
    );
}

#[test]
fn rect_pick_classifies_and_matches_brute_force() {
    // A 10 m cube selection volume.
    let volume_min = [-5_000, -5_000, -5_000];
    let volume_max = [5_000, 5_000, 5_000];
    let mut boxes = Vec::new();
    // Five boxes entirely inside.
    for step in 0..5i64 {
        let start = -4_000 + step * 1_800;
        boxes.push((
            [start, start, start],
            [start + 800, start + 800, start + 800],
        ));
    }
    // Five boxes straddling one or two faces.
    boxes.push(([-6_000, -450, -450], [-4_500, -350, -350]));
    boxes.push(([4_500, -450, -450], [6_000, -350, -350]));
    boxes.push(([-450, -6_000, -450], [-350, -4_500, -350]));
    boxes.push(([-450, -450, 4_500], [-350, -350, 6_000]));
    boxes.push(([-6_000, 4_500, -450], [-4_500, 6_000, -350]));
    // Five boxes entirely outside.
    boxes.push(([20_000, 0, 0], [21_000, 1_000, 1_000]));
    boxes.push(([-30_000, 0, 0], [-29_000, 1_000, 1_000]));
    boxes.push(([6_000, 0, 0], [7_000, 1_000, 1_000]));
    boxes.push(([0, -7_000, 0], [1_000, -6_000, 1_000]));
    boxes.push(([0, 0, -9_000], [1_000, 1_000, -8_000]));

    let Some(index) = index_of(tree_entries(&boxes)) else {
        return;
    };
    let masks = InstanceMasks::new();
    let probes = probes_of(&index);
    let mut picker = Picker::new(index, masks, PickLimits::default());

    let Some(frustum) = box_frustum(volume_min, volume_max) else {
        return;
    };
    assert!(frustum.plane_count() == 6, "a box volume uses six planes");
    let volume = aabb(volume_min, volume_max);
    let filter = PickFilter::new();

    let outcome = picker.pick_rect(&frustum, &volume, &filter);
    assert!(
        outcome.is_ok(),
        "pick_rect must succeed: {:?}",
        outcome.err()
    );
    let hits = outcome.unwrap_or_default();
    assert!(hits.len() == 10, "ten of fifteen boxes are selected");
    for (position, hit) in hits.iter().enumerate() {
        assert!(
            hit.instance.local().index() == position as u32,
            "results ascend, position {position} is {:?}",
            hit.instance.local()
        );
        let expected = if position < 5 {
            RectCoverage::FullyInside
        } else {
            RectCoverage::Partial
        };
        assert!(
            hit.coverage == expected,
            "box {position} coverage is {:?}, expected {expected:?}",
            hit.coverage
        );
    }
    for window in hits.windows(2) {
        assert!(
            window[0].instance < window[1].instance,
            "the result contains no duplicate"
        );
    }

    let brute = brute_rect(&probes, &volume, |_| true);
    let observed: Vec<(InstanceRef, RectCoverage)> = hits
        .iter()
        .map(|hit| (hit.instance, hit.coverage))
        .collect();
    assert!(observed == brute, "the pick equals the brute-force set");

    // Seeded boxes: the set must still agree box by box.
    let mut rng = Rng::new(0x9e37_79b9);
    let mut extra = boxes.clone();
    for _ in 0..16 {
        let origin = [
            rng.range_i64(-12_000, 12_000),
            rng.range_i64(-12_000, 12_000),
            rng.range_i64(-12_000, 12_000),
        ];
        let size = rng.range_i64(1, 4_000);
        extra.push((
            origin,
            [origin[0] + size, origin[1] + size, origin[2] + size],
        ));
    }
    let Some(index) = index_of(tree_entries(&extra)) else {
        return;
    };
    let masks = InstanceMasks::new();
    let probes = probes_of(&index);
    let mut picker = Picker::new(index, masks, PickLimits::default());
    let outcome = picker.pick_rect(&frustum, &volume, &filter);
    assert!(outcome.is_ok(), "the seeded pick must succeed");
    let hits = outcome.unwrap_or_default();
    let brute = brute_rect(&probes, &volume, |_| true);
    let observed: Vec<(InstanceRef, RectCoverage)> = hits
        .iter()
        .map(|hit| (hit.instance, hit.coverage))
        .collect();
    assert!(
        observed == brute,
        "the seeded pick equals the brute-force set: {} versus {}",
        observed.len(),
        brute.len()
    );

    // Plane-count limits are enforced on input.
    let mut too_many = Vec::new();
    for _ in 0..7 {
        if let Some(plane) = Plane3::new([-1, 0, 0], 0) {
            too_many.push(plane);
        }
    }
    assert!(
        PickFrustum::from_planes(too_many).is_none(),
        "seven planes exceed the maximum"
    );
    let mut too_few = Vec::new();
    for _ in 0..3 {
        if let Some(plane) = Plane3::new([-1, 0, 0], 0) {
            too_few.push(plane);
        }
    }
    assert!(
        PickFrustum::from_planes(too_few).is_none(),
        "three planes are below the minimum"
    );
}

#[test]
fn rect_pick_is_a_conservative_superset_on_wedges() {
    // A narrow cone around +x: interior is x >= 2|y| and x >= 2|z|.
    let (Some(side_a), Some(side_b), Some(side_c), Some(side_d)) = (
        Plane3::new([-1, 2, 0], 0),
        Plane3::new([-1, -2, 0], 0),
        Plane3::new([-1, 0, 2], 0),
        Plane3::new([-1, 0, -2], 0),
    ) else {
        return;
    };
    let frustum = PickFrustum::from_sides([side_a, side_b, side_c, side_d]);
    let bounds = aabb([-1_000, -1_000, -1_000], [1_000, 1_000, 1_000]);
    assert!(
        !frustum.contains_aabb(&bounds),
        "the box is not entirely inside the cone"
    );
    assert!(
        !any_corner_inside(&frustum, &bounds),
        "no corner lies inside the cone, so a corner oracle would drop the box"
    );

    let Some(index) = index_of(tree_entries(&[(
        [-1_000, -1_000, -1_000],
        [1_000, 1_000, 1_000],
    )])) else {
        return;
    };
    let mut picker = Picker::new(index, InstanceMasks::new(), PickLimits::default());
    let outcome = picker.pick_rect(&frustum, &bounds, &PickFilter::new());
    assert!(outcome.is_ok(), "the wedge pick must succeed");
    let hits = outcome.unwrap_or_default();
    assert!(
        hits.len() == 1,
        "the box touching every plane is reported, got {}",
        hits.len()
    );
    assert!(
        hits[0].coverage == RectCoverage::Partial,
        "the report is partial, and documented as a superset"
    );
    assert!(
        !all_corners_inside(&frustum, &bounds),
        "coverage stays partial because the corners leave the cone"
    );

    // Caps bring the volume to the six-plane maximum and no further.
    let Some(near) = Plane3::new([1, 0, 0], 10_000) else {
        return;
    };
    let Some(far) = Plane3::new([-1, 0, 0], 10_000) else {
        return;
    };
    let capped = frustum.with_caps([near, far]);
    assert!(capped.is_some(), "two caps fit in the six-plane budget");
    let Some(capped) = capped else {
        return;
    };
    assert!(
        capped.plane_count() == 6,
        "the capped volume has six planes"
    );
    let overflow = capped.with_caps([near, far]);
    assert!(overflow.is_none(), "a seventh plane is refused");
}

#[test]
fn drag_candidates_order_matches_exact_distance() {
    // The anchor sits behind the drag point and must never be its own snap.
    let mut boxes = vec![([-2_000, -2_000, -2_000], [-1_500, -1_500, -1_500])];
    boxes.push(([200, 0, 0], [300, 100, 100]));
    boxes.push(([400, 0, 0], [500, 100, 100]));
    boxes.push(([500, 0, 0], [600, 100, 100]));
    boxes.push(([-600, 0, 0], [-500, 100, 100]));

    let Some(index) = index_of(tree_entries(&boxes)) else {
        return;
    };
    let masks = InstanceMasks::new();
    let probes = probes_of(&index);
    let mut picker = Picker::new(index, masks, PickLimits::default());
    let Some(anchor) = probes
        .iter()
        .find(|probe| probe.instance.local().index() == 0)
        .map(|probe| probe.instance)
    else {
        return;
    };

    let current = [0, 0, 0];
    let previous = [-500, 0, 0];
    let outcome = picker.drag_candidates(anchor, previous, current, &PickFilter::new());
    assert!(
        outcome.is_ok(),
        "drag_candidates must succeed: {:?}",
        outcome.err()
    );
    let candidates = outcome.unwrap_or_default();
    let locals: Vec<u32> = candidates
        .iter()
        .map(|candidate| candidate.instance.local().index())
        .collect();
    assert!(
        locals == vec![1, 2, 3],
        "forward boxes order as 200, 400 and 500 mm, got {locals:?}"
    );

    for candidate in &candidates {
        let Some(bounds) = picker.index().bounds_of(candidate.instance) else {
            continue;
        };
        let expected = exact_distance_squared(&bounds, &current);
        assert!(
            candidate.distance_squared == expected,
            "distance of {:?} is {}, expected {expected}",
            candidate.instance.local(),
            candidate.distance_squared
        );
        let root = candidate.distance_mm;
        let squared = i128::from(root) * i128::from(root);
        let above = i128::from(root + 1) * i128::from(root + 1);
        assert!(
            squared <= candidate.distance_squared && candidate.distance_squared < above,
            "distance_mm is the truncated root"
        );
        let min = bounds.min();
        let max = bounds.max();
        assert!(
            candidate.snap
                == [
                    current[0].clamp(min[0], max[0]),
                    current[1].clamp(min[1], max[1]),
                    current[2].clamp(min[2], max[2]),
                ],
            "the snap point is the clamped closest point"
        );
    }
    for window in candidates.windows(2) {
        assert!(
            window[0].distance_squared <= window[1].distance_squared,
            "candidates ascend by exact distance"
        );
    }
}

#[test]
fn drag_candidates_break_ties_and_skip_the_anchor() {
    let mut boxes = vec![([-2_000, -2_000, -2_000], [-1_500, -1_500, -1_500])];
    boxes.push(([300, 0, 0], [400, 100, 100]));
    boxes.push(([300, 400, 0], [400, 500, 100]));
    boxes.push(([500, 0, 0], [600, 100, 100]));
    boxes.push(([-600, 0, 0], [-500, 100, 100]));
    boxes.push(([501, 0, 0], [600, 100, 100]));

    let Some(index) = index_of(tree_entries(&boxes)) else {
        return;
    };
    let masks = InstanceMasks::new();
    let probes = probes_of(&index);
    let Some(anchor) = probes
        .iter()
        .find(|probe| probe.instance.local().index() == 0)
        .map(|probe| probe.instance)
    else {
        return;
    };
    let mut picker = Picker::new(index, masks, PickLimits::default());
    let current = [0, 0, 0];
    let previous = [-500, 0, 0];
    let outcome = picker.drag_candidates(anchor, previous, current, &PickFilter::new());
    assert!(outcome.is_ok(), "the tie fixture must succeed");
    let candidates = outcome.unwrap_or_default();
    let locals: Vec<u32> = candidates
        .iter()
        .map(|candidate| candidate.instance.local().index())
        .collect();
    // Local 1 is 300 mm away. Locals 2 and 3 are both exactly 500 mm away and
    // tie, so the instance order decides. Local 4 is behind the drag direction,
    // local 5 is 501 mm away and outside the closed radius, and the anchor is
    // itself.
    assert!(
        locals == vec![1, 2, 3],
        "ties order by instance and the radius is closed, got {locals:?}"
    );
    assert!(
        candidates[1].distance_squared == candidates[2].distance_squared,
        "the tied pair shares one exact distance"
    );
    assert!(
        candidates[1].instance < candidates[2].instance,
        "the tie is decided by the total instance order"
    );
    assert!(
        !locals.contains(&0),
        "the anchor is never its own snap candidate"
    );
    assert!(
        !locals.contains(&4),
        "a box behind the drag plane is dropped"
    );
    assert!(
        !locals.contains(&5),
        "a box 501 mm away is outside the closed radius"
    );

    // With no movement the direction test cannot reject anything.
    let outcome = picker.drag_candidates(anchor, current, current, &PickFilter::new());
    assert!(outcome.is_ok(), "the static drag must succeed");
    let candidates = outcome.unwrap_or_default();
    let locals: Vec<u32> = candidates
        .iter()
        .map(|candidate| candidate.instance.local().index())
        .collect();
    assert!(
        locals.contains(&4),
        "a zero drag direction keeps the box that was behind"
    );
    assert!(!locals.contains(&0), "the anchor stays excluded");
}

#[test]
fn filter_path_prefix_selects_subtree() {
    let pool = entity_pool(4);
    let entries = vec![
        nested_entry(pool[0], &[], 0, [0, 0, 0], [1_000, 1_000, 1_000]),
        nested_entry(pool[1], &[1], 1, [2_000, 0, 0], [3_000, 1_000, 1_000]),
        nested_entry(pool[2], &[2], 2, [4_000, 0, 0], [5_000, 1_000, 1_000]),
        nested_entry(pool[3], &[1, 3], 3, [6_000, 0, 0], [7_000, 1_000, 1_000]),
    ];
    let Some(index) = index_of(entries) else {
        return;
    };
    let masks = masks_by_local(&index, |id| match id {
        0 => 0b0001,
        1 => 0b0010,
        2 => 0b0011,
        3 => 0b0100,
        _ => 0,
    });
    let mut picker = Picker::new(index, masks, PickLimits::default());
    let Some(frustum) = box_frustum([-50_000, -50_000, -50_000], [50_000, 50_000, 50_000]) else {
        return;
    };
    let volume = aabb([-50_000, -50_000, -50_000], [50_000, 50_000, 50_000]);

    // The empty prefix is the root path, so it selects every instance.
    let all = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new().with_path_prefix(SlotPath::root()),
    );
    assert!(
        all == vec![0, 1, 2, 3],
        "the root prefix selects every instance, got {all:?}"
    );

    let subtree = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new().with_path_prefix(SlotPath::from_slice(&[local(1)])),
    );
    assert!(
        subtree == vec![1, 3],
        "prefix [1] selects the child and its grandchild, got {subtree:?}"
    );

    let leaf = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new().with_path_prefix(SlotPath::from_slice(&[local(1), local(3)])),
    );
    assert!(
        leaf == vec![3],
        "the grandchild prefix is exact, got {leaf:?}"
    );

    let sibling = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new().with_path_prefix(SlotPath::from_slice(&[local(2)])),
    );
    assert!(
        sibling == vec![2],
        "a sibling prefix does not match the other subtree, got {sibling:?}"
    );

    let absent = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new().with_path_prefix(SlotPath::from_slice(&[local(9)])),
    );
    assert!(absent.is_empty(), "a missing prefix selects nothing");
}

#[test]
fn filter_mask_clauses_intersect() {
    let pool = entity_pool(4);
    let entries = vec![
        nested_entry(pool[0], &[], 0, [0, 0, 0], [1_000, 1_000, 1_000]),
        nested_entry(pool[1], &[1], 1, [2_000, 0, 0], [3_000, 1_000, 1_000]),
        nested_entry(pool[2], &[2], 2, [4_000, 0, 0], [5_000, 1_000, 1_000]),
        nested_entry(pool[3], &[1, 3], 3, [6_000, 0, 0], [7_000, 1_000, 1_000]),
    ];
    let Some(index) = index_of(entries) else {
        return;
    };
    // Local 0: bit 0. Local 1: bit 1. Local 2: bits 0 and 1. Local 3: bit 2.
    let masks = masks_by_local(&index, |id| match id {
        0 => 0b0001,
        1 => 0b0010,
        2 => 0b0011,
        3 => 0b0100,
        _ => 0,
    });
    assert!(masks.len() == 4, "every instance carries a mask");
    let mut picker = Picker::new(index, masks, PickLimits::default());
    let Some(frustum) = box_frustum([-50_000, -50_000, -50_000], [50_000, 50_000, 50_000]) else {
        return;
    };
    let volume = aabb([-50_000, -50_000, -50_000], [50_000, 50_000, 50_000]);

    let required = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new().with_all_bits(0b0001),
    );
    assert!(
        required == vec![0, 2],
        "bit 0 is set on locals 0 and 2, got {required:?}"
    );

    let both = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new().with_all_bits(0b0011),
    );
    assert!(
        both == vec![2],
        "bits 0 and 1 together select only local 2, got {both:?}"
    );

    let either = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new().with_any_bits(0b0110),
    );
    assert!(
        either == vec![1, 2, 3],
        "bit 1 or 2 selects locals 1, 2 and 3, got {either:?}"
    );

    let forbidden = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new().without_bits(0b0001),
    );
    assert!(
        forbidden == vec![1, 3],
        "rejecting bit 0 leaves locals 1 and 3, got {forbidden:?}"
    );

    let open = sorted_locals(&mut picker, &frustum, &volume, &PickFilter::new());
    assert!(
        open == vec![0, 1, 2, 3],
        "an empty filter selects everything"
    );
}

#[test]
fn filter_combines_prefix_and_mask() {
    let pool = entity_pool(4);
    let entries = vec![
        nested_entry(pool[0], &[], 0, [0, 0, 0], [1_000, 1_000, 1_000]),
        nested_entry(pool[1], &[1], 1, [2_000, 0, 0], [3_000, 1_000, 1_000]),
        nested_entry(pool[2], &[2], 2, [4_000, 0, 0], [5_000, 1_000, 1_000]),
        nested_entry(pool[3], &[1, 3], 3, [6_000, 0, 0], [7_000, 1_000, 1_000]),
    ];
    let Some(index) = index_of(entries) else {
        return;
    };
    let masks = masks_by_local(&index, |id| match id {
        0 => 0b0001,
        1 => 0b0010,
        2 => 0b0011,
        3 => 0b0100,
        _ => 0,
    });
    let mut picker = Picker::new(index, masks, PickLimits::default());
    let Some(frustum) = box_frustum([-50_000, -50_000, -50_000], [50_000, 50_000, 50_000]) else {
        return;
    };
    let volume = aabb([-50_000, -50_000, -50_000], [50_000, 50_000, 50_000]);
    let prefix = SlotPath::from_slice(&[local(1)]);

    // Subtree {1, 3} intersected with "has bit 0 or bit 2" leaves local 3.
    let combined = PickFilter::new()
        .with_path_prefix(prefix.clone())
        .with_any_bits(0b0101);
    let picked = sorted_locals(&mut picker, &frustum, &volume, &combined);
    assert!(
        picked == vec![3],
        "the prefix and the mask intersect, got {picked:?}"
    );

    // Subtree {1, 3} intersected with "no bit 3" leaves both.
    let picked = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new()
            .with_path_prefix(prefix.clone())
            .without_bits(0b1000),
    );
    assert!(picked == vec![1, 3], "an irrelevant exclusion keeps both");

    // Subtree {1, 3} intersected with "must have bit 1" leaves local 1.
    let picked = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new()
            .with_path_prefix(prefix.clone())
            .with_all_bits(0b0010),
    );
    assert!(picked == vec![1], "the required bit narrows to local 1");

    // The mask clause alone would also match local 2, which the prefix drops.
    let picked = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new().with_any_bits(0b0001),
    );
    assert!(
        picked == vec![0, 2],
        "the mask alone reaches outside the subtree"
    );

    let picked = sorted_locals(
        &mut picker,
        &frustum,
        &volume,
        &PickFilter::new()
            .with_path_prefix(prefix)
            .with_any_bits(0b0001),
    );
    assert!(
        picked.is_empty(),
        "two clauses with no common instance intersect to nothing"
    );
}

#[test]
fn budgets_fail_closed() {
    let mut boxes = Vec::new();
    for step in 0..5i64 {
        let start = step * 1_000;
        boxes.push(([start, 0, 0], [start + 500, 500, 500]));
    }
    let volume = aabb([-10_000, -10_000, -10_000], [10_000, 10_000, 10_000]);
    let Some(frustum) = box_frustum([-10_000, -10_000, -10_000], [10_000, 10_000, 10_000]) else {
        return;
    };

    // A candidate budget below the match count refuses the whole pick.
    let tight = PickLimits {
        max_candidates: 2,
        ..PickLimits::default()
    };
    let Some(mut picker) = picker_for(&boxes, tight) else {
        return;
    };
    let outcome = picker.pick_rect(&frustum, &volume, &PickFilter::new());
    let error = take_err(outcome);
    let shape = match &error {
        Some(PickError::CandidateBudget { limit, count }) => Some((*limit, *count)),
        _ => None,
    };
    assert!(shape.is_some(), "expected CandidateBudget, got {error:?}");
    assert!(
        shape == Some((2, 5)),
        "the first exceeding count is reported, got {shape:?}"
    );

    // A result budget below the selected count also refuses.
    let tight = PickLimits {
        max_results: 1,
        ..PickLimits::default()
    };
    let Some(mut picker) = picker_for(&boxes, tight) else {
        return;
    };
    let outcome = picker.pick_rect(&frustum, &volume, &PickFilter::new());
    let error = take_err(outcome);
    let shape = match &error {
        Some(PickError::ResultBudget { limit, count }) => Some((*limit, *count)),
        _ => None,
    };
    assert!(shape.is_some(), "expected ResultBudget, got {error:?}");
    assert!(
        shape == Some((1, 2)),
        "the first exceeding count is reported, got {shape:?}"
    );

    // A zero result budget refuses even a single hit.
    let tight = PickLimits {
        max_results: 0,
        ..PickLimits::default()
    };
    let Some(mut picker) = picker_for(&boxes, tight) else {
        return;
    };
    let outcome = picker.pick_rect(&frustum, &volume, &PickFilter::new());
    let error = take_err(outcome);
    let shape = match &error {
        Some(PickError::ResultBudget { limit, count }) => Some((*limit, *count)),
        _ => None,
    };
    assert!(
        shape == Some((0, 1)),
        "a zero budget refuses the first result, got {shape:?}"
    );

    // Work is metered from the index counters plus the candidates classified.
    let tight = PickLimits {
        max_work: 0,
        ..PickLimits::default()
    };
    let Some(mut picker) = picker_for(&boxes, tight) else {
        return;
    };
    let outcome = picker.pick_rect(&frustum, &volume, &PickFilter::new());
    let error = take_err(outcome);
    let shape = match &error {
        Some(PickError::WorkBudget { limit, work }) => Some((*limit, *work)),
        _ => None,
    };
    assert!(shape.is_some(), "expected WorkBudget, got {error:?}");
    let work = match shape {
        Some((_, work)) => work,
        None => 0,
    };
    assert!(work > 0, "a real pick spends work, got {work}");

    // The ray path is metered the same way.
    let Some(mut picker) = picker_for(&boxes, tight) else {
        return;
    };
    let Some(ray) = Ray3::new([-2_000, 250, 250], [1, 0, 0]) else {
        return;
    };
    let outcome = picker.pick_ray(&ray, &PickFilter::new());
    let error = take_err(outcome);
    let matched = matches!(error, Some(PickError::WorkBudget { limit: 0, .. }));
    assert!(matched, "the ray pick is also work screened, got {error:?}");

    // The drag path refuses through the result budget as well.
    let tight = PickLimits {
        max_results: 1,
        snap_radius_mm: 50_000,
        ..PickLimits::default()
    };
    let Some(index) = index_of(tree_entries(&boxes)) else {
        return;
    };
    let masks = InstanceMasks::new();
    let probes = probes_of(&index);
    let Some(anchor) = probes.first().map(|probe| probe.instance) else {
        return;
    };
    let mut picker = Picker::new(index, masks, tight);
    let outcome = picker.drag_candidates(anchor, [-500, 0, 0], [0, 0, 0], &PickFilter::new());
    let error = take_err(outcome);
    let shape = match &error {
        Some(PickError::ResultBudget { limit, count }) => Some((*limit, *count)),
        _ => None,
    };
    assert!(
        shape == Some((1, 2)),
        "the drag candidate list is also budgeted, got {shape:?}"
    );

    // The index budget is surfaced unchanged, never silently truncated.
    let Some(index) = index_with(
        tree_entries(&boxes),
        SpatialIndexLimits {
            max_query_results: 1,
            ..SpatialIndexLimits::default()
        },
    ) else {
        return;
    };
    let mut picker = Picker::new(index, InstanceMasks::new(), PickLimits::default());
    let outcome = picker.pick_rect(&frustum, &volume, &PickFilter::new());
    let error = take_err(outcome);
    let shape = match &error {
        Some(PickError::Index(SpatialIndexError::QueryBudget { limit, count })) => {
            Some((*limit, *count))
        }
        _ => None,
    };
    assert!(
        shape == Some((1, 2)),
        "the index query budget is reported through PickError::Index, got {error:?}"
    );
}

#[test]
fn picks_are_bitwise_repeatable() {
    let mut boxes = vec![([-2_000, -2_000, -2_000], [-1_500, -1_500, -1_500])];
    boxes.push(([200, 0, 0], [300, 100, 100]));
    boxes.push(([500, 0, 0], [600, 100, 100]));
    boxes.push(([1_200, -300, 0], [1_300, -200, 100]));
    let Some(first) = index_of(tree_entries(&boxes)) else {
        return;
    };
    let Some(second) = index_of(tree_entries(&boxes)) else {
        return;
    };
    let masks = masks_by_local(&first, |id| (id + 1) & 0b111);
    let rotated = InstanceMasks::from_pairs(masks.iter().collect::<Vec<_>>().into_iter().rev());
    assert!(
        rotated == masks,
        "the mask table is independent of insertion order"
    );
    let mut left = Picker::new(first, masks.clone(), PickLimits::default());
    let mut right = Picker::new(second, masks, PickLimits::default());

    let Some(ray) = Ray3::new([-4_000, 50, 50], [1, 0, 0]) else {
        return;
    };
    let filter = PickFilter::new().with_any_bits(0b1110);
    let left_ray = ray_hit(&mut left, &ray, &filter);
    let right_ray = ray_hit(&mut right, &ray, &filter);
    assert!(left_ray == right_ray, "two picks agree bit for bit");
    let Some(hit) = left_ray else {
        return;
    };
    assert!(
        hit.instance.local().index() == 1,
        "the filter skips the anchor"
    );
    assert!(hit.face == Some(PickFace::MinX), "the face is stable");
    assert!(hit.point == [200, 50, 50], "the rounded point is stable");
    assert!(
        hit.local_point() == [0, 50, 50],
        "the local point is stable"
    );

    let volume = aabb([-10_000, -10_000, -10_000], [10_000, 10_000, 10_000]);
    let Some(frustum) = box_frustum([-10_000, -10_000, -10_000], [10_000, 10_000, 10_000]) else {
        return;
    };
    let left_rect: Vec<RectHit> =
        take_ok(left.pick_rect(&frustum, &volume, &filter)).unwrap_or_default();
    let right_rect: Vec<RectHit> =
        take_ok(right.pick_rect(&frustum, &volume, &filter)).unwrap_or_default();
    assert!(left_rect == right_rect, "rectangle picks agree bit for bit");
    assert!(left_rect.len() == 3, "three boxes carry an accepted mask");

    let Some(anchor) = left_rect.first().map(|hit| hit.instance) else {
        return;
    };
    let left_drag: Vec<DragCandidate> =
        take_ok(left.drag_candidates(anchor, [-500, 0, 0], [0, 0, 0], &filter)).unwrap_or_default();
    let right_drag: Vec<DragCandidate> =
        take_ok(right.drag_candidates(anchor, [-500, 0, 0], [0, 0, 0], &filter))
            .unwrap_or_default();
    assert!(left_drag == right_drag, "drag candidates agree bit for bit");
    for window in left_drag.windows(2) {
        assert!(
            window[0].distance_squared < window[1].distance_squared
                || (window[0].distance_squared == window[1].distance_squared
                    && window[0].instance < window[1].instance),
            "the order is distance then instance"
        );
    }
}
