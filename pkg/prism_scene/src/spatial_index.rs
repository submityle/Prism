//! Deterministic spatial index over scene-instance world bounds (design §28).
//!
//! The index answers visibility, interaction-picking and wind-field reach
//! questions for **one scene tree** (or one scene instance) at a time. It owns
//! no transform truth: world `Aabb3` values are supplied by the caller through
//! [`WorldBounds`] or through explicit [`InstanceEntry`] values, so the world
//! broad phase in `prism_transform_ecs` stays the single source of truth for
//! per-entity bounds.
//!
//! # Structure
//!
//! A flat-array bounding-volume hierarchy: nodes live in one `Vec`, children are
//! addressed by index, and leaves store a contiguous range of the instance
//! array. The choice over a uniform grid is deliberate:
//!
//! - scene instances are sparse and their world extent is unknown up front, so a
//!   grid needs a cell size the index cannot know;
//! - a ray query descends instead of marching cells;
//! - one large instance occupies one leaf instead of being duplicated across
//!   cells;
//! - memory is `O(instances)` regardless of the spread of the tree.
//!
//! # Determinism
//!
//! Every decision is integer. Coordinates are millimetres (`i64`), ray
//! parameters are exact rationals (`i128` numerator over a positive
//! denominator), and ties are broken by the total order of [`InstanceRef`]. The
//! build sorts the instances into a canonical `(scene path, local id)` order
//! before it partitions, so two builds over the same set — in any insertion
//! order — produce a bitwise identical index; [`SpatialIndex::same_index`]
//! asserts that property.
//!
//! Floating point appears only at the boundary: [`Aabb3::from_f64_bounds`] and
//! [`Ray3::from_f64`] quantize metres once, and nothing afterwards compares
//! floats.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::identity::LocalEntityId;
use prism_ecs::entity::Entity;

/// Largest coordinate magnitude the index accepts, in millimetres.
///
/// `1 << 40` millimetres is about 1.1 million kilometres, which exceeds any
/// scene extent while keeping every slab product well inside `i128`.
pub const MAX_COORD_MM: i64 = 1 << 40;

/// Largest accepted ray-direction component, in millimetres per step.
pub const MAX_RAY_DIRECTION: i64 = 1 << 31;

/// Scale applied to a normalized direction by [`Ray3::from_f64`].
pub const RAY_DIRECTION_SCALE: i64 = 1 << 30;

/// Maximum number of instances stored in one leaf node.
pub const LEAF_CAPACITY: usize = 4;

/// Hard structural ceiling on the number of indexed instances.
///
/// Node payloads use `u32` indices, so a [`SpatialIndexLimits`] value can only
/// tighten this ceiling, never raise it.
pub const MAX_INDEXED_INSTANCES: usize = 1 << 22;

/// Converts metres to whole millimetres, rounding halves away from zero.
///
/// Returns `None` for a non-finite value or for one outside
/// `[-`[`MAX_COORD_MM`]`, `[`MAX_COORD_MM`]`]`. This is the only place floating
/// point values enter the index.
#[must_use]
pub fn quantize_metres_to_mm(metres: f64) -> Option<i64> {
    if !metres.is_finite() {
        return None;
    }
    let millimetres = metres * 1000.0;
    let limit = MAX_COORD_MM as f64;
    if !(-limit..=limit).contains(&millimetres) {
        return None;
    }
    let rounded = if millimetres < 0.0 {
        (millimetres - 0.5).ceil()
    } else {
        (millimetres + 0.5).floor()
    };
    Some(rounded as i64)
}

const fn lower(left: i64, right: i64) -> i64 {
    if left < right {
        left
    } else {
        right
    }
}

const fn upper(left: i64, right: i64) -> i64 {
    if left > right {
        left
    } else {
        right
    }
}

const fn within_coord(value: i64) -> bool {
    value >= -MAX_COORD_MM && value <= MAX_COORD_MM
}

/// An axis-aligned bounding box in millimetres with inclusive bounds.
///
/// Construction validates the invariant `min <= max` and the coordinate range,
/// so a live value can be used for exact integer comparison without further
/// checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aabb3 {
    min: [i64; 3],
    max: [i64; 3],
}

impl Aabb3 {
    /// The degenerate box at the world origin.
    #[must_use]
    pub const fn origin() -> Self {
        Self {
            min: [0; 3],
            max: [0; 3],
        }
    }

    /// Builds a box from inclusive millimetre bounds.
    ///
    /// Returns `None` when an axis has `min > max` or when a coordinate is
    /// outside `±`[`MAX_COORD_MM`].
    #[must_use]
    pub const fn new(min: [i64; 3], max: [i64; 3]) -> Option<Self> {
        if !within_coord(min[0])
            || !within_coord(min[1])
            || !within_coord(min[2])
            || !within_coord(max[0])
            || !within_coord(max[1])
            || !within_coord(max[2])
        {
            return None;
        }
        if min[0] > max[0] || min[1] > max[1] || min[2] > max[2] {
            return None;
        }
        Some(Self { min, max })
    }

    /// Builds a box by quantizing metre bounds; see [`Aabb3::new`] for the
    /// rejection rules.
    #[must_use]
    pub fn from_f64_bounds(min: [f64; 3], max: [f64; 3]) -> Option<Self> {
        let min = [
            quantize_metres_to_mm(min[0])?,
            quantize_metres_to_mm(min[1])?,
            quantize_metres_to_mm(min[2])?,
        ];
        let max = [
            quantize_metres_to_mm(max[0])?,
            quantize_metres_to_mm(max[1])?,
            quantize_metres_to_mm(max[2])?,
        ];
        Self::new(min, max)
    }

    /// Inclusive minimum corner in millimetres.
    #[must_use]
    pub const fn min(&self) -> [i64; 3] {
        self.min
    }

    /// Inclusive maximum corner in millimetres.
    #[must_use]
    pub const fn max(&self) -> [i64; 3] {
        self.max
    }

    /// Size per axis in millimetres; always non-negative.
    #[must_use]
    pub const fn extent(&self) -> [i64; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    /// Integer midpoint per axis, truncated towards `min`.
    #[must_use]
    pub const fn centre(&self) -> [i64; 3] {
        [
            self.min[0] + (self.max[0] - self.min[0]) / 2,
            self.min[1] + (self.max[1] - self.min[1]) / 2,
            self.min[2] + (self.max[2] - self.min[2]) / 2,
        ]
    }

    /// Smallest box containing both inputs.
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: [
                lower(self.min[0], other.min[0]),
                lower(self.min[1], other.min[1]),
                lower(self.min[2], other.min[2]),
            ],
            max: [
                upper(self.max[0], other.max[0]),
                upper(self.max[1], other.max[1]),
                upper(self.max[2], other.max[2]),
            ],
        }
    }

    /// Whether the two closed boxes share at least one point.
    #[must_use]
    pub const fn intersects(&self, other: &Self) -> bool {
        self.min[0] <= other.max[0]
            && other.min[0] <= self.max[0]
            && self.min[1] <= other.max[1]
            && other.min[1] <= self.max[1]
            && self.min[2] <= other.max[2]
            && other.min[2] <= self.max[2]
    }

    /// Whether `point` lies inside the closed box.
    #[must_use]
    pub const fn contains_point(&self, point: &[i64; 3]) -> bool {
        self.min[0] <= point[0]
            && point[0] <= self.max[0]
            && self.min[1] <= point[1]
            && point[1] <= self.max[1]
            && self.min[2] <= point[2]
            && point[2] <= self.max[2]
    }

    /// Squared distance from `point` to the box, zero when it is inside.
    ///
    /// Returned as `i128` because a corner-to-corner delta can reach `2^41`.
    #[must_use]
    pub fn squared_distance_to_point(&self, point: &[i64; 3]) -> i128 {
        let dx = Self::axis_gap(self.min[0], self.max[0], point[0]);
        let dy = Self::axis_gap(self.min[1], self.max[1], point[1]);
        let dz = Self::axis_gap(self.min[2], self.max[2], point[2]);
        dx * dx + dy * dy + dz * dz
    }

    fn axis_gap(min: i64, max: i64, value: i64) -> i128 {
        let gap = if value < min {
            min - value
        } else if value > max {
            value - max
        } else {
            0
        };
        i128::from(gap)
    }
}

/// An integer ray in millimetres: `origin + t * direction` for `t >= 0`.
///
/// `direction` is a millimetre step, not a unit vector, so the ray parameter
/// `t` is only comparable within one ray. Use [`Ray3::from_f64`] for a
/// normalized direction whose parameter is close to travelled millimetres.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ray3 {
    origin: [i64; 3],
    direction: [i64; 3],
}

impl Ray3 {
    /// Builds a ray from integer millimetre values.
    ///
    /// Returns `None` when the origin is outside the coordinate range, when a
    /// direction component exceeds `±`[`MAX_RAY_DIRECTION`], or when the
    /// direction is the zero vector.
    #[must_use]
    pub const fn new(origin: [i64; 3], direction: [i64; 3]) -> Option<Self> {
        if !within_coord(origin[0]) || !within_coord(origin[1]) || !within_coord(origin[2]) {
            return None;
        }
        let mut nonzero = false;
        let mut axis = 0;
        while axis < 3 {
            let component = direction[axis];
            if component > MAX_RAY_DIRECTION || component < -MAX_RAY_DIRECTION {
                return None;
            }
            if component != 0 {
                nonzero = true;
            }
            axis += 1;
        }
        if !nonzero {
            return None;
        }
        Some(Self { origin, direction })
    }

    /// Quantizes a metre origin and a normalized float direction.
    ///
    /// The direction is normalized once, scaled by [`RAY_DIRECTION_SCALE`] and
    /// rounded half away from zero; every later comparison is integer.
    #[must_use]
    pub fn from_f64(origin_metres: [f64; 3], direction_metres: [f64; 3]) -> Option<Self> {
        let mut origin = [0_i64; 3];
        let mut length_squared = 0.0_f64;
        for axis in 0..3 {
            origin[axis] = quantize_metres_to_mm(origin_metres[axis])?;
            let component = direction_metres[axis];
            if !component.is_finite() {
                return None;
            }
            length_squared += component * component;
        }
        if !length_squared.is_finite() || length_squared <= 0.0 {
            return None;
        }
        let scale = RAY_DIRECTION_SCALE as f64 / length_squared.sqrt();
        let mut direction = [0_i64; 3];
        for axis in 0..3 {
            direction[axis] = (direction_metres[axis] * scale).round() as i64;
        }
        Self::new(origin, direction)
    }

    /// Ray origin in millimetres.
    #[must_use]
    pub const fn origin(&self) -> [i64; 3] {
        self.origin
    }

    /// Ray direction step in millimetres.
    #[must_use]
    pub const fn direction(&self) -> [i64; 3] {
        self.direction
    }
}

/// An exact ray parameter: `numerator / denominator` with a positive
/// denominator.
///
/// All comparisons cross-multiply in `i128`; the coordinate and direction limits
/// bound a numerator by `2^41` and a denominator by `2^31`, so a product stays
/// below `2^72`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RayParam {
    num: i128,
    den: i128,
}

impl RayParam {
    /// The parameter at the ray origin.
    #[must_use]
    pub const fn zero() -> Self {
        Self { num: 0, den: 1 }
    }

    /// Builds a parameter from an exact rational; `denominator` must be
    /// positive.
    #[must_use]
    pub const fn new(numerator: i128, denominator: i128) -> Option<Self> {
        if denominator <= 0 {
            return None;
        }
        Some(Self {
            num: numerator,
            den: denominator,
        })
    }

    /// Rational numerator.
    #[must_use]
    pub const fn numerator(&self) -> i128 {
        self.num
    }

    /// Rational denominator, always positive.
    #[must_use]
    pub const fn denominator(&self) -> i128 {
        self.den
    }

    /// Exact comparison of two parameters.
    #[must_use]
    pub fn compare(&self, other: &Self) -> Ordering {
        compare_ratios(self.num, self.den, other.num, other.den)
    }

    /// Truncated travelled distance in millimetres, for rays built by
    /// [`Ray3::from_f64`].
    ///
    /// This is reporting only; every adjudication uses [`RayParam::compare`].
    #[must_use]
    pub fn distance_millimetres(&self) -> i128 {
        self.num.saturating_mul(i128::from(RAY_DIRECTION_SCALE)) / self.den
    }
}

fn compare_ratios(a_num: i128, a_den: i128, b_num: i128, b_den: i128) -> Ordering {
    (a_num * b_den).cmp(&(b_num * a_den))
}

/// The exact entry parameter of `ray` into `bounds`, if it hits at all.
///
/// A hit counts from `t = 0`, so a ray starting inside the box reports
/// [`RayParam::zero`].
fn slab_entry(bounds: &Aabb3, ray: &Ray3) -> Option<RayParam> {
    let origin = ray.origin();
    let direction = ray.direction();
    let min = bounds.min();
    let max = bounds.max();
    let mut enter: Option<RayParam> = None;
    let mut exit: Option<RayParam> = None;
    if !axis_slab(
        origin[0],
        direction[0],
        min[0],
        max[0],
        &mut enter,
        &mut exit,
    ) {
        return None;
    }
    if !axis_slab(
        origin[1],
        direction[1],
        min[1],
        max[1],
        &mut enter,
        &mut exit,
    ) {
        return None;
    }
    if !axis_slab(
        origin[2],
        direction[2],
        min[2],
        max[2],
        &mut enter,
        &mut exit,
    ) {
        return None;
    }
    match (enter, exit) {
        (Some(entry), Some(leave)) => {
            if entry.compare(&leave) == Ordering::Greater {
                return None;
            }
            if leave.compare(&RayParam::zero()) == Ordering::Less {
                return None;
            }
            if entry.compare(&RayParam::zero()) == Ordering::Less {
                Some(RayParam::zero())
            } else {
                Some(entry)
            }
        }
        // Every direction component is zero, which `Ray3` cannot represent; the
        // origin is therefore inside the box and the entry parameter is zero.
        _ => Some(RayParam::zero()),
    }
}

fn axis_slab(
    origin: i64,
    direction: i64,
    min: i64,
    max: i64,
    enter: &mut Option<RayParam>,
    exit: &mut Option<RayParam>,
) -> bool {
    if direction == 0 {
        return origin >= min && origin <= max;
    }
    let mut low = i128::from(min) - i128::from(origin);
    let mut high = i128::from(max) - i128::from(origin);
    let mut denominator = i128::from(direction);
    if denominator < 0 {
        low = -low;
        high = -high;
        denominator = -denominator;
    }
    let (axis_enter, axis_exit) = if low <= high {
        (low, high)
    } else {
        (high, low)
    };
    let candidate_enter = RayParam {
        num: axis_enter,
        den: denominator,
    };
    let candidate_exit = RayParam {
        num: axis_exit,
        den: denominator,
    };
    *enter = Some(match *enter {
        Some(current) if current.compare(&candidate_enter) != Ordering::Less => current,
        _ => candidate_enter,
    });
    *exit = Some(match *exit {
        Some(current) if current.compare(&candidate_exit) != Ordering::Greater => current,
        _ => candidate_exit,
    });
    true
}

/// The scene path of one instance: the nested-slot chain from the tree root.
///
/// The empty path is the root instance. Paths order lexicographically, which is
/// the order the canonical instance table uses.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotPath(Box<[LocalEntityId]>);

impl SlotPath {
    /// The root path.
    #[must_use]
    pub fn root() -> Self {
        Self(Box::default())
    }

    /// Builds a path from an iterator of nested slot roots.
    #[must_use]
    pub fn new(locals: impl IntoIterator<Item = LocalEntityId>) -> Self {
        Self(locals.into_iter().collect::<Vec<_>>().into_boxed_slice())
    }

    /// Borrows a path from a slice.
    #[must_use]
    pub fn from_slice(locals: &[LocalEntityId]) -> Self {
        Self(Box::from(locals))
    }

    /// The path of a nested child of this instance.
    #[must_use]
    pub fn child(&self, slot_root: LocalEntityId) -> Self {
        let mut locals = Vec::with_capacity(self.0.len() + 1);
        locals.extend_from_slice(&self.0);
        locals.push(slot_root);
        Self(locals.into_boxed_slice())
    }

    /// The nested slot chain, root first.
    #[must_use]
    pub fn as_slice(&self) -> &[LocalEntityId] {
        &self.0
    }

    /// Whether this is the root instance path.
    #[must_use]
    pub fn is_root(&self) -> bool {
        self.0.is_empty()
    }

    /// Number of nested slots in the path.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the path has no nested slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// One indexed instance, in the total order the index reports.
///
/// The fields are the canonical scene-path index, the template-local id and the
/// live entity. `Ord` compares them in that order, so the reported result order
/// depends only on the instance set, never on insertion or traversal order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstanceRef {
    path: u32,
    local: LocalEntityId,
    entity: Entity,
}

impl InstanceRef {
    /// Index into [`SpatialIndex::paths`] of this instance's scene path.
    #[must_use]
    pub const fn path_index(&self) -> u32 {
        self.path
    }

    /// Template-local id of the instance root.
    #[must_use]
    pub const fn local(&self) -> LocalEntityId {
        self.local
    }

    /// Live entity that owns the instance.
    #[must_use]
    pub const fn entity(&self) -> Entity {
        self.entity
    }
}

/// One instance offered to the index builder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstanceEntry {
    /// Scene path of the instance; [`SlotPath::root`] for a flat instance.
    pub path: SlotPath,
    /// Template-local id of the instance root.
    pub local: LocalEntityId,
    /// Live entity that owns the instance.
    pub entity: Entity,
    /// World-space bounds in millimetres.
    pub bounds: Aabb3,
}

/// The four budgets a [`SpatialIndex`] enforces.
///
/// A value of zero is legal and fails closed: a build that needs one instance,
/// node, work unit or result is refused instead of producing a partial index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpatialIndexLimits {
    /// Maximum number of indexed instances.
    pub max_instances: usize,
    /// Maximum number of `BVH` nodes.
    pub max_nodes: usize,
    /// Maximum build work, counted as instances visited plus nodes created.
    pub max_build_work: usize,
    /// Maximum number of instances one query may return.
    pub max_query_results: usize,
}

impl Default for SpatialIndexLimits {
    fn default() -> Self {
        Self {
            max_instances: 65_536,
            max_nodes: 131_072,
            max_build_work: 4_194_304,
            max_query_results: 4_096,
        }
    }
}

/// A fail-closed index error; a failed build yields no index at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpatialIndexError {
    /// The instance count exceeds the budget.
    InstanceBudget {
        /// Effective limit (the tighter of the caller limit and
        /// [`MAX_INDEXED_INSTANCES`]).
        limit: usize,
        /// First count that exceeded the limit.
        count: usize,
    },
    /// The node count exceeds the budget.
    NodeBudget {
        /// Configured limit.
        limit: usize,
        /// First node count that exceeded the limit.
        count: usize,
    },
    /// The build work exceeds the budget.
    BuildWorkBudget {
        /// Configured limit.
        limit: usize,
        /// First work count that exceeded the limit.
        work: usize,
    },
    /// One query would return more instances than the budget allows.
    QueryBudget {
        /// Configured limit.
        limit: usize,
        /// First result count that exceeded the limit.
        count: usize,
    },
    /// Two entries name the same scene path and local id.
    DuplicateInstance {
        /// Duplicated scene path.
        path: SlotPath,
        /// Duplicated template-local id.
        local: LocalEntityId,
    },
    /// A sphere query used a negative radius or an out-of-range centre.
    InvalidSphere {
        /// Rejected radius in millimetres.
        radius_mm: i64,
    },
}

/// Counters for the queries run against one index.
///
/// They are the performance evidence: a brute-force reference touches every
/// instance per query, so `node_tests + instance_tests` measures what the
/// hierarchy saved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueryStats {
    /// Number of queries issued.
    pub queries: u64,
    /// Number of nodes whose bounds were tested.
    pub node_tests: u64,
    /// Number of instance bounds tested.
    pub instance_tests: u64,
}

/// Which refresh strategy ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RefreshMode {
    /// The whole set was rebuilt from scratch.
    #[default]
    Rebuild,
    /// The instance set was unchanged and only node bounds were refitted.
    Refit,
}

/// The outcome of one build.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BuildReport {
    /// Number of indexed instances.
    pub instances: usize,
    /// Number of instances whose source reported no bounds.
    pub skipped: usize,
    /// Number of `BVH` nodes.
    pub nodes: usize,
    /// Number of leaf nodes.
    pub leaves: usize,
    /// Tree depth in nodes; zero for an empty index.
    pub depth: usize,
    /// Build work, counted as instances visited plus nodes created.
    pub work: usize,
}

/// The outcome of one refresh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RefreshReport {
    /// Instances present after the refresh but not before.
    pub added: usize,
    /// Instances present before the refresh but not after.
    pub removed: usize,
    /// Instances whose local id survived but whose entity changed.
    pub replaced: usize,
    /// Instances that kept identity but changed bounds.
    pub moved: usize,
    /// Instances that kept identity and bounds.
    pub unchanged: usize,
    /// Instances whose source reported no bounds.
    pub skipped: usize,
    /// Number of `BVH` nodes after the refresh.
    pub nodes: usize,
    /// Tree depth after the refresh.
    pub depth: usize,
    /// Work spent by this refresh.
    pub work: usize,
    /// Which strategy ran.
    pub mode: RefreshMode,
}

/// A nearest ray hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RayHit {
    /// The hit instance.
    pub instance: InstanceRef,
    /// Exact parameter of the hit.
    pub t: RayParam,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeKind {
    Leaf { start: u32, len: u32 },
    Branch { left: u32, right: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BvhNode {
    bounds: Aabb3,
    kind: NodeKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndexedInstance {
    reference: InstanceRef,
    bounds: Aabb3,
}

#[derive(Debug, Default)]
struct IndexData {
    /// Canonical path table; path indices are positions in this table.
    paths: Vec<SlotPath>,
    /// Instances spatially ordered by the `BVH` build (leaf payload order).
    entries: Vec<IndexedInstance>,
    /// Instances in canonical key order.
    keys: Vec<InstanceRef>,
    /// Entry slot of each key, so `keys[i]` is `entries[key_slots[i]]`.
    key_slots: Vec<u32>,
    nodes: Vec<BvhNode>,
}

impl IndexData {
    fn clear(&mut self) {
        self.paths.clear();
        self.entries.clear();
        self.keys.clear();
        self.key_slots.clear();
        self.nodes.clear();
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DiffCounts {
    added: usize,
    removed: usize,
    replaced: usize,
    moved: usize,
    unchanged: usize,
}

/// A deterministic `BVH` over the world bounds of one scene tree's instances.
///
/// Build with [`SpatialIndex::build`] from explicit entries, or with
/// [`build_tree_index`] / [`build_instance_index`] to walk a live
/// [`crate::nested_runtime::SceneTreeSpawn`] or [`crate::instantiate::SceneSpawn`]
/// through a [`WorldBounds`] source.
#[derive(Debug)]
pub struct SpatialIndex {
    limits: SpatialIndexLimits,
    data: IndexData,
    spare: IndexData,
    results: Vec<InstanceRef>,
    stack: Vec<u32>,
    stats: QueryStats,
    depth: usize,
    build_work: usize,
}

impl SpatialIndex {
    /// Creates an empty index that enforces `limits`.
    #[must_use]
    pub fn new(limits: SpatialIndexLimits) -> Self {
        Self {
            limits,
            data: IndexData::default(),
            spare: IndexData::default(),
            results: Vec::new(),
            stack: Vec::new(),
            stats: QueryStats::default(),
            depth: 0,
            build_work: 0,
        }
    }

    /// Builds an index over `entries`.
    ///
    /// The result depends only on the entry set: duplicates of one scene path
    /// and local id are rejected, and insertion order is erased by the
    /// canonical sort. A budget failure returns the error and no index.
    pub fn build(
        limits: SpatialIndexLimits,
        entries: impl IntoIterator<Item = InstanceEntry>,
    ) -> Result<Self, SpatialIndexError> {
        let mut index = Self::new(limits);
        index.rebuild(entries.into_iter().collect(), 0)?;
        Ok(index)
    }

    /// Number of indexed instances.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.entries.len()
    }

    /// Whether the index holds no instance.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.entries.is_empty()
    }

    /// Number of `BVH` nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.data.nodes.len()
    }

    /// Tree depth in nodes; zero for an empty index.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Work spent by the last build or rebuild.
    #[must_use]
    pub fn build_work(&self) -> usize {
        self.build_work
    }

    /// The budgets this index enforces.
    #[must_use]
    pub fn limits(&self) -> SpatialIndexLimits {
        self.limits
    }

    /// The canonical path table; [`InstanceRef::path_index`] indexes into it.
    #[must_use]
    pub fn paths(&self) -> &[SlotPath] {
        &self.data.paths
    }

    /// The indexed instances in canonical order.
    pub fn instances(&self) -> impl Iterator<Item = InstanceRef> + '_ {
        self.data.keys.iter().copied()
    }

    /// The scene path of `instance`, or `None` when it is not indexed.
    #[must_use]
    pub fn path_of(&self, instance: InstanceRef) -> Option<&SlotPath> {
        self.data.paths.get(instance.path_index() as usize)
    }

    /// The bounds `instance` was last indexed with.
    #[must_use]
    pub fn bounds_of(&self, instance: InstanceRef) -> Option<Aabb3> {
        self.data
            .keys
            .binary_search(&instance)
            .ok()
            .map(|key| self.data.entries[self.data.key_slots[key] as usize].bounds)
    }

    /// Whether both indexes hold the same path table, keys, bounds and node
    /// layout.
    ///
    /// Query buffers and statistics are excluded, so this is the "bitwise
    /// identical structure" assertion.
    #[must_use]
    pub fn same_index(&self, other: &Self) -> bool {
        self.limits == other.limits
            && self.data.paths == other.data.paths
            && self.data.entries == other.data.entries
            && self.data.keys == other.data.keys
            && self.data.key_slots == other.data.key_slots
            && self.data.nodes == other.data.nodes
    }

    /// The result buffer of the last successful query.
    #[must_use]
    pub fn results(&self) -> &[InstanceRef] {
        &self.results
    }

    /// The counters accumulated since the last [`SpatialIndex::reset_stats`].
    #[must_use]
    pub fn stats(&self) -> QueryStats {
        self.stats
    }

    /// Clears the query counters.
    pub fn reset_stats(&mut self) {
        self.stats = QueryStats::default();
    }

    /// Returns, in ascending [`InstanceRef`] order, every instance whose world
    /// bounds intersect `query`.
    ///
    /// Fails closed with [`SpatialIndexError::QueryBudget`] when more than
    /// `max_query_results` instances match; the buffer is empty in that case.
    pub fn query_aabb(&mut self, query: &Aabb3) -> Result<&[InstanceRef], SpatialIndexError> {
        self.stats.queries = self.stats.queries.saturating_add(1);
        self.results.clear();
        let outcome = self.collect_aabb(query);
        self.stack.clear();
        outcome?;
        self.results.sort_unstable();
        Ok(self.results.as_slice())
    }

    /// Returns every instance whose bounds come within `radius_mm` of `centre`,
    /// in ascending [`InstanceRef`] order.
    ///
    /// The test is exact: the squared distance from the centre to the instance
    /// box is compared against `radius_mm * radius_mm` in integers.
    pub fn query_sphere(
        &mut self,
        centre: [i64; 3],
        radius_mm: i64,
    ) -> Result<&[InstanceRef], SpatialIndexError> {
        let radius_squared = validate_sphere(centre, radius_mm)?;
        self.stats.queries = self.stats.queries.saturating_add(1);
        self.results.clear();
        let outcome = self.collect_sphere(centre, radius_squared);
        self.stack.clear();
        outcome?;
        self.results.sort_unstable();
        Ok(self.results.as_slice())
    }

    /// The influence set of a wind field or physics sphere at `centre`.
    ///
    /// Identical semantics to [`SpatialIndex::query_sphere`], named for the
    /// caller that consumes it.
    pub fn interaction_range(
        &mut self,
        centre: [i64; 3],
        radius_mm: i64,
    ) -> Result<&[InstanceRef], SpatialIndexError> {
        self.query_sphere(centre, radius_mm)
    }

    /// The nearest instance hit by `ray`.
    ///
    /// A hit at the ray origin reports [`RayParam::zero`]. Equal parameters are
    /// decided by the total order of [`InstanceRef`], so the answer never
    /// depends on traversal order.
    pub fn raycast(&mut self, ray: &Ray3) -> Result<Option<RayHit>, SpatialIndexError> {
        self.raycast_where(ray, |_, _| true)
    }

    /// The nearest instance hit by `ray` whose path `filter` accepts.
    ///
    /// Ranking is identical to [`SpatialIndex::raycast`]: the exact parameter
    /// first, the total order of [`InstanceRef`] on ties. `filter` receives the
    /// candidate's reference and scene path and is consulted *before* the hit is
    /// ranked, so a rejected near instance never hides a farther accepted one.
    /// The parameter stays exact; no hit is widened or approximated. A picker
    /// that selects by mask or prefix is built on this without touching the
    /// hierarchy.
    pub fn raycast_where<F>(
        &mut self,
        ray: &Ray3,
        filter: F,
    ) -> Result<Option<RayHit>, SpatialIndexError>
    where
        F: FnMut(InstanceRef, &SlotPath) -> bool,
    {
        self.stats.queries = self.stats.queries.saturating_add(1);
        let outcome = self.collect_raycast_where(ray, filter);
        self.stack.clear();
        outcome
    }

    fn collect_aabb(&mut self, query: &Aabb3) -> Result<(), SpatialIndexError> {
        if self.data.nodes.is_empty() {
            return Ok(());
        }
        self.stack.push(0);
        while let Some(index) = self.stack.pop() {
            let node = self.data.nodes[index as usize];
            self.stats.node_tests = self.stats.node_tests.saturating_add(1);
            if !node.bounds.intersects(query) {
                continue;
            }
            match node.kind {
                NodeKind::Leaf { start, len } => {
                    let end = start as usize + len as usize;
                    for slot in start as usize..end {
                        let instance = self.data.entries[slot];
                        self.stats.instance_tests = self.stats.instance_tests.saturating_add(1);
                        if instance.bounds.intersects(query) {
                            self.push_result(instance.reference)?;
                        }
                    }
                }
                NodeKind::Branch { left, right } => {
                    self.stack.push(right);
                    self.stack.push(left);
                }
            }
        }
        Ok(())
    }

    fn collect_sphere(
        &mut self,
        centre: [i64; 3],
        radius_squared: i128,
    ) -> Result<(), SpatialIndexError> {
        if self.data.nodes.is_empty() {
            return Ok(());
        }
        self.stack.push(0);
        while let Some(index) = self.stack.pop() {
            let node = self.data.nodes[index as usize];
            self.stats.node_tests = self.stats.node_tests.saturating_add(1);
            if node.bounds.squared_distance_to_point(&centre) > radius_squared {
                continue;
            }
            match node.kind {
                NodeKind::Leaf { start, len } => {
                    let end = start as usize + len as usize;
                    for slot in start as usize..end {
                        let instance = self.data.entries[slot];
                        self.stats.instance_tests = self.stats.instance_tests.saturating_add(1);
                        if instance.bounds.squared_distance_to_point(&centre) <= radius_squared {
                            self.push_result(instance.reference)?;
                        }
                    }
                }
                NodeKind::Branch { left, right } => {
                    self.stack.push(right);
                    self.stack.push(left);
                }
            }
        }
        Ok(())
    }

    fn collect_raycast_where<F>(
        &mut self,
        ray: &Ray3,
        mut filter: F,
    ) -> Result<Option<RayHit>, SpatialIndexError>
    where
        F: FnMut(InstanceRef, &SlotPath) -> bool,
    {
        let mut best: Option<RayHit> = None;
        if self.data.nodes.is_empty() {
            return Ok(None);
        }
        self.stack.push(0);
        while let Some(index) = self.stack.pop() {
            let node = self.data.nodes[index as usize];
            self.stats.node_tests = self.stats.node_tests.saturating_add(1);
            let Some(node_entry) = slab_entry(&node.bounds, ray) else {
                continue;
            };
            if let Some(current) = best
                && node_entry.compare(&current.t) == Ordering::Greater
            {
                continue;
            }
            match node.kind {
                NodeKind::Leaf { start, len } => {
                    let end = start as usize + len as usize;
                    for slot in start as usize..end {
                        let instance = self.data.entries[slot];
                        self.stats.instance_tests = self.stats.instance_tests.saturating_add(1);
                        let Some(parameter) = slab_entry(&instance.bounds, ray) else {
                            continue;
                        };
                        if !filter(
                            instance.reference,
                            &self.data.paths[instance.reference.path_index() as usize],
                        ) {
                            continue;
                        }
                        consider_hit(
                            &mut best,
                            RayHit {
                                instance: instance.reference,
                                t: parameter,
                            },
                        );
                    }
                }
                NodeKind::Branch { left, right } => {
                    self.stack.push(right);
                    self.stack.push(left);
                }
            }
        }
        Ok(best)
    }

    fn push_result(&mut self, reference: InstanceRef) -> Result<(), SpatialIndexError> {
        if self.results.len() >= self.limits.max_query_results {
            self.results.clear();
            return Err(SpatialIndexError::QueryBudget {
                limit: self.limits.max_query_results,
                count: self.limits.max_query_results.saturating_add(1),
            });
        }
        self.results.push(reference);
        Ok(())
    }

    fn rebuild(
        &mut self,
        entries: Vec<InstanceEntry>,
        skipped: usize,
    ) -> Result<BuildReport, SpatialIndexError> {
        let mut candidate = core::mem::take(&mut self.spare);
        let outcome = build_into(&mut candidate, &self.limits, &entries);
        match outcome {
            Ok(report) => {
                core::mem::swap(&mut self.data, &mut candidate);
                self.spare = candidate;
                self.depth = report.depth;
                self.build_work = report.work;
                Ok(BuildReport { skipped, ..report })
            }
            Err(error) => {
                self.spare = candidate;
                Err(error)
            }
        }
    }

    fn diff_counts(&self, entries: &[InstanceEntry]) -> DiffCounts {
        let mut counts = DiffCounts::default();
        let mut old_index = 0;
        let mut new_index = 0;
        while old_index < self.data.keys.len() && new_index < entries.len() {
            let key = self.data.keys[old_index];
            let old_path = &self.data.paths[key.path_index() as usize];
            let entry = &entries[new_index];
            let order = old_path
                .cmp(&entry.path)
                .then_with(|| key.local().cmp(&entry.local));
            match order {
                Ordering::Less => {
                    counts.removed += 1;
                    old_index += 1;
                }
                Ordering::Greater => {
                    counts.added += 1;
                    new_index += 1;
                }
                Ordering::Equal => {
                    if key.entity() == entry.entity {
                        let old_bounds =
                            self.data.entries[self.data.key_slots[old_index] as usize].bounds;
                        if old_bounds == entry.bounds {
                            counts.unchanged += 1;
                        } else {
                            counts.moved += 1;
                        }
                    } else {
                        counts.replaced += 1;
                    }
                    old_index += 1;
                    new_index += 1;
                }
            }
        }
        counts.removed += self.data.keys.len() - old_index;
        counts.added += entries.len() - new_index;
        counts
    }

    fn key_sequence_matches(&self, entries: &[InstanceEntry]) -> bool {
        if entries.len() != self.data.keys.len() {
            return false;
        }
        entries
            .iter()
            .zip(self.data.keys.iter())
            .all(|(entry, key)| {
                let path = &self.data.paths[key.path_index() as usize];
                entry.path == *path && entry.local == key.local() && entry.entity == key.entity()
            })
    }

    /// Refits every node from the leaf payload upwards.
    ///
    /// Children are always created after their parent, so a reverse scan is a
    /// valid bottom-up order. Returns the number of nodes visited.
    fn refit(&mut self) -> usize {
        let mut work = 0;
        for index in (0..self.data.nodes.len()).rev() {
            let node = self.data.nodes[index];
            let bounds = match node.kind {
                NodeKind::Leaf { start, len } => {
                    union_slice(&self.data.entries[start as usize..start as usize + len as usize])
                }
                NodeKind::Branch { left, right } => self.data.nodes[left as usize]
                    .bounds
                    .union(&self.data.nodes[right as usize].bounds),
            };
            self.data.nodes[index].bounds = bounds;
            work += 1;
        }
        work
    }
}

fn validate_sphere(centre: [i64; 3], radius_mm: i64) -> Result<i128, SpatialIndexError> {
    let mut axis = 0;
    while axis < 3 {
        if !within_coord(centre[axis]) {
            return Err(SpatialIndexError::InvalidSphere { radius_mm });
        }
        axis += 1;
    }
    if !(0..=MAX_COORD_MM).contains(&radius_mm) {
        return Err(SpatialIndexError::InvalidSphere { radius_mm });
    }
    let radius = i128::from(radius_mm);
    Ok(radius * radius)
}

fn consider_hit(best: &mut Option<RayHit>, candidate: RayHit) {
    let replace = match best {
        None => true,
        Some(current) => match candidate.t.compare(&current.t) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => candidate.instance < current.instance,
        },
    };
    if replace {
        *best = Some(candidate);
    }
}

fn effective_instance_limit(limits: &SpatialIndexLimits) -> usize {
    limits.max_instances.min(MAX_INDEXED_INSTANCES)
}

fn add_work(
    work: &mut usize,
    amount: usize,
    limits: &SpatialIndexLimits,
) -> Result<(), SpatialIndexError> {
    *work = work.saturating_add(amount);
    if *work > limits.max_build_work {
        return Err(SpatialIndexError::BuildWorkBudget {
            limit: limits.max_build_work,
            work: *work,
        });
    }
    Ok(())
}

/// The union of a non-empty slice.
fn union_slice(entries: &[IndexedInstance]) -> Aabb3 {
    let mut bounds = entries[0].bounds;
    for entry in &entries[1..] {
        bounds = bounds.union(&entry.bounds);
    }
    bounds
}

fn build_into(
    data: &mut IndexData,
    limits: &SpatialIndexLimits,
    entries: &[InstanceEntry],
) -> Result<BuildReport, SpatialIndexError> {
    data.clear();
    let instance_limit = effective_instance_limit(limits);
    if entries.len() > instance_limit {
        return Err(SpatialIndexError::InstanceBudget {
            limit: instance_limit,
            count: entries.len(),
        });
    }
    let mut ordered: Vec<InstanceEntry> = Vec::with_capacity(entries.len());
    ordered.extend(entries.iter().cloned());
    ordered.sort_unstable_by(|left, right| {
        left.path
            .cmp(&right.path)
            .then_with(|| left.local.cmp(&right.local))
    });
    for pair in ordered.windows(2) {
        if pair[0].path == pair[1].path && pair[0].local == pair[1].local {
            return Err(SpatialIndexError::DuplicateInstance {
                path: pair[0].path.clone(),
                local: pair[0].local,
            });
        }
    }
    data.paths.reserve(ordered.len());
    for entry in &ordered {
        let same_as_last = data.paths.last().is_some_and(|last| last == &entry.path);
        if !same_as_last {
            data.paths.push(entry.path.clone());
        }
        let path_index = data.paths.len() - 1;
        data.entries.push(IndexedInstance {
            reference: InstanceRef {
                path: path_index as u32,
                local: entry.local,
                entity: entry.entity,
            },
            bounds: entry.bounds,
        });
    }
    let mut work = 0;
    let mut depth = 0;
    if !data.entries.is_empty() {
        let IndexData { entries, nodes, .. } = data;
        let (_, built_depth) = build_nodes(entries.as_mut_slice(), 0, nodes, limits, &mut work)?;
        depth = built_depth;
    }
    let mut slots: Vec<u32> = (0..data.entries.len() as u32).collect();
    slots.sort_unstable_by(|&left, &right| {
        data.entries[left as usize]
            .reference
            .cmp(&data.entries[right as usize].reference)
    });
    data.keys.extend(
        slots
            .iter()
            .map(|&slot| data.entries[slot as usize].reference),
    );
    data.key_slots.extend_from_slice(&slots);
    let leaves = data
        .nodes
        .iter()
        .filter(|node| matches!(node.kind, NodeKind::Leaf { .. }))
        .count();
    Ok(BuildReport {
        instances: data.entries.len(),
        skipped: 0,
        nodes: data.nodes.len(),
        leaves,
        depth,
        work,
    })
}

fn build_nodes(
    entries: &mut [IndexedInstance],
    offset: usize,
    nodes: &mut Vec<BvhNode>,
    limits: &SpatialIndexLimits,
    work: &mut usize,
) -> Result<(u32, usize), SpatialIndexError> {
    let bounds = union_slice(entries);
    let index = nodes.len();
    if index >= limits.max_nodes {
        return Err(SpatialIndexError::NodeBudget {
            limit: limits.max_nodes,
            count: index.saturating_add(1),
        });
    }
    add_work(work, entries.len().saturating_add(1), limits)?;
    if entries.len() <= LEAF_CAPACITY {
        nodes.push(BvhNode {
            bounds,
            kind: NodeKind::Leaf {
                start: offset as u32,
                len: entries.len() as u32,
            },
        });
        return Ok((index as u32, 1));
    }
    nodes.push(BvhNode {
        bounds,
        kind: NodeKind::Branch { left: 0, right: 0 },
    });
    let axis = widest_centroid_axis(entries);
    entries.sort_unstable_by(|left, right| {
        left.bounds.centre()[axis]
            .cmp(&right.bounds.centre()[axis])
            .then_with(|| left.reference.cmp(&right.reference))
    });
    let mid = entries.len() / 2;
    let (left_entries, right_entries) = entries.split_at_mut(mid);
    let (left, left_depth) = build_nodes(left_entries, offset, nodes, limits, work)?;
    let (right, right_depth) = build_nodes(right_entries, offset + mid, nodes, limits, work)?;
    nodes[index] = BvhNode {
        bounds,
        kind: NodeKind::Branch { left, right },
    };
    Ok((index as u32, left_depth.max(right_depth) + 1))
}

/// The axis with the widest centroid spread; ties pick the lowest axis.
fn widest_centroid_axis(entries: &[IndexedInstance]) -> usize {
    let first = entries[0].bounds.centre();
    let mut min = first;
    let mut max = first;
    for entry in &entries[1..] {
        let centre = entry.bounds.centre();
        for axis in 0..3 {
            min[axis] = min[axis].min(centre[axis]);
            max[axis] = max[axis].max(centre[axis]);
        }
    }
    let mut best = 0;
    let mut best_extent = max[0] - min[0];
    if max[1] - min[1] > best_extent {
        best = 1;
        best_extent = max[1] - min[1];
    }
    if max[2] - min[2] > best_extent {
        best = 2;
    }
    best
}

/// The world bounds of one live entity, as the index sees them.
///
/// Implement this over the world's transform component to feed the index; an
/// entity that reports `None` is skipped and never indexed, so an instance
/// without a transform cannot silently occupy the origin.
#[cfg(feature = "materialize")]
pub trait WorldBounds {
    /// Returns the world-space bounds of `entity` in millimetres.
    fn world_aabb(&self, world: &prism_ecs::world::World, entity: Entity) -> Option<Aabb3>;
}

#[cfg(feature = "materialize")]
impl<F> WorldBounds for F
where
    F: Fn(&prism_ecs::world::World, Entity) -> Option<Aabb3>,
{
    fn world_aabb(&self, world: &prism_ecs::world::World, entity: Entity) -> Option<Aabb3> {
        self(world, entity)
    }
}

#[cfg(feature = "materialize")]
fn collect_instance_entries<B: WorldBounds + ?Sized>(
    world: &prism_ecs::world::World,
    spawn: &crate::instantiate::SceneSpawn,
    path: &SlotPath,
    source: &B,
    limits: &SpatialIndexLimits,
    entries: &mut Vec<InstanceEntry>,
    skipped: &mut usize,
) -> Result<(), SpatialIndexError> {
    let instance_limit = effective_instance_limit(limits);
    for (local, entity) in spawn.remap().entities() {
        if spawn.resolve(local).is_none() {
            continue;
        }
        let Some(bounds) = source.world_aabb(world, entity) else {
            *skipped += 1;
            continue;
        };
        if entries.len() >= instance_limit {
            return Err(SpatialIndexError::InstanceBudget {
                limit: instance_limit,
                count: instance_limit.saturating_add(1),
            });
        }
        entries.push(InstanceEntry {
            path: path.clone(),
            local,
            entity,
            bounds,
        });
    }
    Ok(())
}

#[cfg(feature = "materialize")]
fn collect_tree_entries<B: WorldBounds + ?Sized>(
    world: &prism_ecs::world::World,
    tree: &crate::nested_runtime::SceneTreeSpawn,
    path: &mut Vec<LocalEntityId>,
    source: &B,
    limits: &SpatialIndexLimits,
    entries: &mut Vec<InstanceEntry>,
    skipped: &mut usize,
) -> Result<(), SpatialIndexError> {
    let slot_path = SlotPath::from_slice(path);
    collect_instance_entries(
        world, &tree.root, &slot_path, source, limits, entries, skipped,
    )?;
    for child in &tree.children {
        path.push(child.slot_root);
        collect_tree_entries(world, &child.tree, path, source, limits, entries, skipped)?;
        path.pop();
    }
    Ok(())
}

#[cfg(feature = "materialize")]
fn sort_entries(entries: &mut [InstanceEntry]) {
    entries.sort_unstable_by(|left, right| {
        left.path
            .cmp(&right.path)
            .then_with(|| left.local.cmp(&right.local))
    });
}

/// Builds an index over every instance of `tree` reachable through `source`.
#[cfg(feature = "materialize")]
pub fn build_tree_index<B: WorldBounds + ?Sized>(
    world: &prism_ecs::world::World,
    tree: &crate::nested_runtime::SceneTreeSpawn,
    source: &B,
    limits: SpatialIndexLimits,
) -> Result<SpatialIndex, SpatialIndexError> {
    let mut entries = Vec::new();
    let mut skipped = 0;
    let mut path = Vec::new();
    collect_tree_entries(
        world,
        tree,
        &mut path,
        source,
        &limits,
        &mut entries,
        &mut skipped,
    )?;
    let mut index = SpatialIndex::new(limits);
    index.rebuild(entries, skipped)?;
    Ok(index)
}

/// Builds an index over the instances of one flat spawn.
///
/// Every entry uses the root scene path; use [`build_tree_index`] when the
/// scope contains nested instances.
#[cfg(feature = "materialize")]
pub fn build_instance_index<B: WorldBounds + ?Sized>(
    world: &prism_ecs::world::World,
    spawn: &crate::instantiate::SceneSpawn,
    source: &B,
    limits: SpatialIndexLimits,
) -> Result<SpatialIndex, SpatialIndexError> {
    let mut entries = Vec::new();
    let mut skipped = 0;
    collect_instance_entries(
        world,
        spawn,
        &SlotPath::root(),
        source,
        &limits,
        &mut entries,
        &mut skipped,
    )?;
    let mut index = SpatialIndex::new(limits);
    index.rebuild(entries, skipped)?;
    Ok(index)
}

#[cfg(feature = "materialize")]
impl SpatialIndex {
    /// Rebuilds the index from the current world bounds of `tree`.
    ///
    /// This is the canonical refresh: the rebuild re-sorts the entry set, so the
    /// result is bitwise identical to a fresh [`build_tree_index`] over the same
    /// world. Cost is `O(n log n)` plus the build work. On failure the previous
    /// index is left untouched.
    pub fn refresh<B: WorldBounds + ?Sized>(
        &mut self,
        world: &prism_ecs::world::World,
        tree: &crate::nested_runtime::SceneTreeSpawn,
        source: &B,
    ) -> Result<RefreshReport, SpatialIndexError> {
        let limits = self.limits;
        let mut entries = Vec::new();
        let mut skipped = 0;
        let mut path = Vec::new();
        collect_tree_entries(
            world,
            tree,
            &mut path,
            source,
            &limits,
            &mut entries,
            &mut skipped,
        )?;
        self.refresh_entries(entries, skipped)
    }

    /// Rebuilds the index from the current world bounds of one flat spawn.
    ///
    /// The scope must match the one the index was built from; nested instances
    /// need [`SpatialIndex::refresh`].
    pub fn refresh_instance<B: WorldBounds + ?Sized>(
        &mut self,
        world: &prism_ecs::world::World,
        spawn: &crate::instantiate::SceneSpawn,
        source: &B,
    ) -> Result<RefreshReport, SpatialIndexError> {
        let limits = self.limits;
        let mut entries = Vec::new();
        let mut skipped = 0;
        collect_instance_entries(
            world,
            spawn,
            &SlotPath::root(),
            source,
            &limits,
            &mut entries,
            &mut skipped,
        )?;
        self.refresh_entries(entries, skipped)
    }

    /// Refreshes without rebuilding when the instance set is unchanged.
    ///
    /// When every `(scene path, local id, entity)` triple still matches, only
    /// the leaf bounds and the node bounds above them are rewritten
    /// ([`RefreshMode::Refit`], `O(nodes)` with no allocation); the previous
    /// tree shape is kept, which is correct but can degrade after large motion.
    /// Any other change falls back to the canonical rebuild
    /// ([`RefreshMode::Rebuild`]) at `O(n log n)`.
    pub fn refresh_incremental<B: WorldBounds + ?Sized>(
        &mut self,
        world: &prism_ecs::world::World,
        tree: &crate::nested_runtime::SceneTreeSpawn,
        source: &B,
    ) -> Result<RefreshReport, SpatialIndexError> {
        let limits = self.limits;
        let mut entries = Vec::new();
        let mut skipped = 0;
        let mut path = Vec::new();
        collect_tree_entries(
            world,
            tree,
            &mut path,
            source,
            &limits,
            &mut entries,
            &mut skipped,
        )?;
        sort_entries(&mut entries);
        if self.data.nodes.is_empty() || !self.key_sequence_matches(&entries) {
            return self.refresh_entries(entries, skipped);
        }
        let counts = self.diff_counts(&entries);
        for (key_index, entry) in entries.iter().enumerate() {
            let slot = self.data.key_slots[key_index] as usize;
            self.data.entries[slot].bounds = entry.bounds;
        }
        let work = self.refit();
        let report = RefreshReport {
            added: counts.added,
            removed: counts.removed,
            replaced: counts.replaced,
            moved: counts.moved,
            unchanged: counts.unchanged,
            skipped,
            nodes: self.data.nodes.len(),
            depth: self.depth,
            work,
            mode: RefreshMode::Refit,
        };
        Ok(report)
    }

    fn refresh_entries(
        &mut self,
        mut entries: Vec<InstanceEntry>,
        skipped: usize,
    ) -> Result<RefreshReport, SpatialIndexError> {
        sort_entries(&mut entries);
        let counts = self.diff_counts(&entries);
        let report = self.rebuild(entries, skipped)?;
        Ok(RefreshReport {
            added: counts.added,
            removed: counts.removed,
            replaced: counts.replaced,
            moved: counts.moved,
            unchanged: counts.unchanged,
            skipped,
            nodes: report.nodes,
            depth: report.depth,
            work: report.work,
            mode: RefreshMode::Rebuild,
        })
    }
}
