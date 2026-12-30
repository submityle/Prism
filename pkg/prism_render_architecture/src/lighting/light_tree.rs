//! Deterministic light hierarchy ("light tree") and unbiased many-light sampling.
//!
//! [`super::stochastic`] bounds the *shading* cost of a cluster by drawing a few
//! lights out of the ones that overlap it, but it still needs the overlapping
//! set, so it scales linearly with the number of lights near the cluster.
//! Beyond a few hundred lights that list is the bottleneck: every GI candidate
//! query would have to test every light. This module builds a hierarchy over
//! the lights once per scene change so a query can reject whole groups at
//! once (an AABB that does not contain the shaded point, or that lies entirely
//! behind the surface plane) and only descend where a light can actually
//! contribute.
//!
//! The hierarchy is deliberately boring so it can act as the CPU oracle for a
//! future GPU twin:
//!
//! - **Determinism.** No RNG state, no transcendental math, no hashing of
//!   pointers. Splits are the longest AABB axis and a power-weighted median,
//!   snapped to a multiple of [`LIGHT_TREE_LEAF_SIZE`] so leaf blocks pack
//!   tightly instead of the up-to-2× leaf-count blowup of naive halving.
//!   Identical input produces bit-identical `nodes`/`leaves`.
//! - **Memory.** A node is 36 B (`12 + 12 + 4 + 4 + 4`) and a leaf record is
//!   24 B, all owned by the tree, so a query costs nothing extra regardless of
//!   how many points ask. 3072 lights give 191 nodes (6876 B of hierarchy
//!   overhead, 96 leaf blocks of 32) plus 3072 leaf records (73728 B) = 80604 B
//!   ≈ 26 B per light.
//! - **Sound culling.** A node's AABB is the tight union of its lights'
//!   influence boxes (`center ± (radius + influence_range)`), and a sphere is
//!   contained in its own box, so a point outside the node AABB is outside
//!   every sphere below it. Likewise the plane test only rejects a subtree
//!   when *every* corner is behind the shading plane, which no sphere in the
//!   subtree can then cross. Culling therefore never drops a light with a
//!   positive contribution, which is what keeps the exact fallback bit-exact
//!   and the sampled estimate unbiased.
//! - **Area emitters.** [`LightTreeSource::for_area`] reduces a
//!   [`AreaLightShape`] to the same four scalars: the bounding sphere covers the
//!   whole emitter, `power` becomes the emitter's per-channel *emitted power*
//!   (`max(r, g, b) * area`, the area-measured form of the punctual contract on
//!   [`LightTreeSource::power`]), and the reach is [`UNBOUNDED_REACH`] because an
//!   area emitter attenuates as `1/d²` with no cutoff. Neither alternative is
//!   allowed: a finite window would let the traversal prune a light that still
//!   contributes, and `influence_range == 0` would shrink the leaf to a point and
//!   drop the light silently.
//! - **Exact fallback.** The traversal collects the culled candidates first.
//!   When at most `budget` survive, every light is returned once with weight
//!   `1` — the many-light sum with zero variance, bit-for-bit the brute-force
//!   result. Only above the budget does it draw.
//! - **Sampling semantics.** Draws reuse [`super::stochastic`]'s conventions
//!   exactly: the same `splitmix64`/`unit_f32` mapping, probability
//!   `power / max(d², 1e-4)` (times the normal-facing factor here), unbiased
//!   weight `S / (K · importance)`, duplicate draws merged by summing weight,
//!   samples ordered by light index. The helpers below are byte-for-byte
//!   copies of that module's private ones (that file is not ours to edit);
//!   `sampled_weights_match_stochastic_tile_selection` pins the equivalence.
//!
//! Traversal cost is bounded by an explicit `visit_budget`. Exceeding it
//! returns [`LightTreeOutcome::SkippedBudget`] with no samples rather than
//! silently truncating the candidate set — a truncated list would bias the
//! estimate.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;

use super::shadow_area::AreaLightShape;

/// Maximum number of lights stored in one leaf block.
///
/// This is the hierarchy's fan-out/leaf constant: splitting stops when a subset
/// fits in one leaf. It is also the quantum the power-weighted median is
/// snapped to, so `n` lights form about `n / 32` leaf blocks.
pub const LIGHT_TREE_LEAF_SIZE: u32 = 32;

/// Total reach recorded for a source that has no distance window at all.
///
/// An area emitter attenuates as `1/d²` with no cutoff, so there is no finite
/// distance past which it stops contributing; [`LightTreeSource::for_area`]
/// records this value as its `influence_range` instead of inventing one.
///
/// It is a finite sentinel rather than `f32::INFINITY` because everything the
/// rest of the pipeline derives from a reach must stay finite: an AABB of
/// `center ± UNBOUNDED_REACH` is still a finite box (the GPU twin rejects
/// non-finite records), and the reach test `distance² > reach²` never fires
/// because `UNBOUNDED_REACH²` overflows to `f32::INFINITY`. `f32` also drops the
/// emitter radius when it is added to this value (`1e30 + 64 == 1e30`), which is
/// exactly what [`LightTreeSource::has_bounded_reach`] tests for.
///
/// The one case this sentinel does not cover is a receiver further than
/// `UNBOUNDED_REACH` from every light: there the AABB test culls again. That is
/// not reachable for geometry a renderer holds in `f32` (eye space spans well
/// under `1e15`), so the box is unbounded for every coordinate a scene can
/// actually produce.
pub const UNBOUNDED_REACH: f32 = 1.0e30;

/// Floor on squared distance so a light (or a point on it) does not divide by
/// zero. Same constant as [`super::stochastic`].
const MIN_DISTANCE_SQ: f32 = 1.0e-4;

/// Floor on the normal-facing factor.
///
/// A light that is not fully behind the surface keeps a *nonzero* selection
/// probability even when it grazes the horizon, so the estimator stays
/// unbiased (any distribution with full support yields an unbiased `1/(K·p)`
/// weight); a higher floor would trivially lower variance at the cost of never
/// sampling grazing lights at all.
const MIN_FACING: f32 = 1.0e-3;

/// One input light, addressed by its index in the source slice.
///
/// `radius` is the light's own extent and `influence_range` how far past that
/// extent it can still illuminate; their sum is the total reach stored in a
/// [`LightTreeLeaf::radius`] and used for the AABB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightTreeSource {
    /// Light center in world space.
    pub center: [f32; 3],
    /// Light extent (e.g. emitter radius) in world units, `>= 0`.
    pub radius: f32,
    /// Scalar power driving importance, `> 0`.
    ///
    /// A producer feeding the GPU light tree from punctual lights must pass
    /// `max(r, g, b)` of the emitter's radiance, **not** its luminance.
    ///
    /// Why the maximum channel: the GI material evaluator sums a punctual
    /// light's contribution as
    ///
    /// ```text
    /// intensity * 1 / max(d², 1e-4) * window(range) * cone(spot) * visibility
    /// ```
    ///
    /// and every factor after `intensity` is `<= 1`. With `power` set to the
    /// maximum channel and the consumer querying with an unoriented normal
    /// (`importance == power / max(d², 1e-4)` inside the reach), the tree's
    /// importance is then a strict upper bound of what the light can add to any
    /// channel — which is exactly what makes pruning a subtree safe. A
    /// luminance power (`0.2126 r + 0.7152 g + 0.0722 b`) is at most the
    /// maximum channel but can be less than a saturated blue emitter needs, so
    /// a pruned node could drop real radiance.
    ///
    /// The orientation factor inside [`light_importance`] is a *sampling
    /// density*, not an upper bound: `max(cos, MIN_FACING) <= 1` can make the
    /// importance of a grazing light smaller than its un-attenuated
    /// contribution. A consumer that needs the bound must therefore query with
    /// a zero normal, which skips that factor (and the back-facing prune).
    ///
    /// **Area emitters.** An area emitter contributes an integral over its
    /// surface, not a single `intensity / d²`, so the scalar that bounds any
    /// channel's contribution is its per-channel *emitted power*:
    /// `max(r, g, b) * area` ([`LightTreeSource::for_area`]). Multiplying by the
    /// emitter's area is what keeps the contract: a delta emitter is the
    /// area-1 case, and the evaluator's remaining factors (`cos_surface`,
    /// `cos_source`, `visibility`, and the `1/N` sample weight summed over `N`
    /// samples) are all `<= 1` per unit area. What the area form does *not*
    /// preserve is the centre-distance form of the bound: with an extended
    /// emitter the inverse square belongs to the distance to the *nearest point
    /// of the emitter*, so [`LightTreeSource::radiance_bound`] subtracts the
    /// emitter radius before dividing. [`light_importance`] keeps the centre
    /// distance (a leaf cannot store two radii), which makes it a sampling
    /// density for an area light rather than a bound; pruning stays sound
    /// because an area source's reach is [`UNBOUNDED_REACH`].
    pub power: f32,
    /// Falloff reach beyond `radius` in world units, `>= 0`.
    ///
    /// `0` means "no falloff window beyond the light's own volume", i.e. the
    /// reach *is* `radius` — the punctual case the app feeds in as
    /// `light.range.max(0.0)`. [`UNBOUNDED_REACH`] means the opposite: the
    /// light has no distance window at all and must never be pruned by
    /// reachability ([`LightTreeSource::for_area`], and
    /// [`LightTreeSource::has_bounded_reach`] to tell them apart).
    pub influence_range: f32,
}

impl LightTreeSource {
    /// Source for an area emitter (`rect`, `disk` or `capsule`) that radiates
    /// `radiance` per channel.
    ///
    /// The hierarchy stores one bounding sphere and one scalar per light, so an
    /// area emitter has to be reduced to those without losing the upper-bound
    /// property the punctual contract relies on:
    ///
    /// - **Sphere.** `center` is the midpoint of [`AreaLightShape::bounds`] and
    ///   `radius` its half diagonal, so the sphere contains every point of the
    ///   emitter (the box does, and a box fits in its own half-diagonal
    ///   sphere). [`Self::radiance_bound`] subtracts that radius from the
    ///   receiver's distance and is only sound because the sphere really
    ///   contains the emitter.
    /// - **Measure.** `power = max(r, g, b) * area`: the emitter's own
    ///   per-channel emitted power, i.e. the punctual `max(r, g, b)` extended
    ///   from a delta emitter (area 1) to an extended one. The evaluator
    ///   accumulates `radiance * cos_surface * cos_source / d² * area / N` over
    ///   `N` emitter samples, so `power / d_near²` bounds any channel.
    /// - **Reach.** [`UNBOUNDED_REACH`]: an area emitter has no distance
    ///   window, so a finite reach would let the traversal prune a light that
    ///   still illuminates the point, and `influence_range == 0` would make the
    ///   leaf reach exactly its centre and drop the light silently — the
    ///   failure mode the app currently papers over by refusing a budget for any
    ///   light with `range == 0`.
    ///
    /// Returns `None` when the shape is degenerate
    /// ([`AreaLightShape::orthonormal`] rejects it), when `radiance` is
    /// non-finite, or when the derived centre, radius or power would not be
    /// finite — a build-time rejection the caller can report instead of a
    /// hierarchy that silently mis-bounds a light. A fully dark emitter is
    /// accepted with `f32::MIN_POSITIVE` power (the app's `source_for` does the
    /// same for punctual lights) so a black light stays selectable rather than
    /// disappearing from the tree.
    ///
    /// A capsule is measured as its axis segment: [`AreaLightShape`] has no tube
    /// radius field, so both its bounds and its area ignore the tube (see
    /// [`AreaLightShape::bounds`]). A caller whose capsule does carry a tube has
    /// to expand the shape before handing it in; this type cannot express the
    /// larger sphere.
    #[must_use]
    pub fn for_area(shape: &AreaLightShape, radiance: [f32; 3]) -> Option<Self> {
        let shape = shape.orthonormal()?;
        if !radiance.iter().all(|channel| channel.is_finite()) {
            return None;
        }
        let (min, max) = shape.bounds();
        let center = [
            midpoint(min[0], max[0]),
            midpoint(min[1], max[1]),
            midpoint(min[2], max[2]),
        ];
        let half = [
            (max[0] - min[0]) * 0.5,
            (max[1] - min[1]) * 0.5,
            (max[2] - min[2]) * 0.5,
        ];
        let radius = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
        let peak = radiance[0].max(radiance[1]).max(radiance[2]).max(0.0);
        let power = if peak > 0.0 {
            peak * shape.area()
        } else {
            f32::MIN_POSITIVE
        };
        let finite = radius.is_finite()
            && power.is_finite()
            && center.iter().all(|value| value.is_finite());
        if !finite {
            return None;
        }
        Some(Self {
            center,
            radius,
            power,
            influence_range: UNBOUNDED_REACH,
        })
    }

    /// Total reach: the radius of the sphere this source can illuminate.
    ///
    /// `radius + influence_range`, so a source with no distance window reads
    /// back as [`UNBOUNDED_REACH`] (`f32` drops the emitter radius when it is
    /// added to that value, which [`Self::has_bounded_reach`] relies on).
    #[must_use]
    pub fn light_extent(&self) -> f32 {
        self.radius + self.influence_range
    }

    /// Whether this source stops illuminating at a finite distance.
    ///
    /// `false` means "no distance window": a traversal must not reject this
    /// light by reachability and a consumer must not treat "outside the reach"
    /// as "contributes nothing", because there is no outside.
    #[must_use]
    pub fn has_bounded_reach(&self) -> bool {
        self.light_extent() < UNBOUNDED_REACH
    }

    /// Strict upper bound on any single channel's contribution at `point`,
    /// for any receiver orientation.
    ///
    /// `power / max(d_near², 1e-4)` with `d_near = max(|p - center| - radius, 0)`,
    /// the distance to the source's spherically bounded volume. For a punctual
    /// source (`radius == 0`) this is exactly
    /// `light_importance(point, [0, 0, 0], leaf)`, so the area contract is an
    /// extension of the punctual one rather than a second rule.
    ///
    /// The `d_near` form is required, not cosmetic. An area emitter's
    /// contribution is an integral over its surface, and near that surface the
    /// inverse square diverges: no finite scalar `power` can bound
    /// `power / d_centre²` there, because `d_centre / d_near` is unbounded. So
    /// [`light_importance`] — which only knows the centre distance — is a
    /// *sampling density* for an area light (positive everywhere the
    /// contribution is, which is all an unbiased estimator needs) and this
    /// method is the bound. Reachability pruning never needs the bound: an area
    /// source's reach is [`UNBOUNDED_REACH`], so it is never culled, and the
    /// bound only matters to a consumer that prunes on radiance instead.
    #[must_use]
    pub fn radiance_bound(&self, point: [f32; 3]) -> f32 {
        let dx = point[0] - self.center[0];
        let dy = point[1] - self.center[1];
        let dz = point[2] - self.center[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        let gap = (distance - self.radius).max(0.0);
        self.power / (gap * gap).max(MIN_DISTANCE_SQ)
    }
}

/// A light as stored in a leaf block.
///
/// `radius` is the **total** influence radius (`source.radius +
/// source.influence_range`), i.e. the reach used by both the AABB and the
/// importance's reach test.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightTreeLeaf {
    /// Index into the source slice the tree was built from.
    pub light: u32,
    /// Light center in world space.
    pub center: [f32; 3],
    /// Total influence radius (`radius + influence_range` of the source).
    ///
    /// [`UNBOUNDED_REACH`] when the source has no distance window
    /// ([`LightTreeSource::has_bounded_reach`] is `false`), so a leaf alone
    /// cannot tell the emitter radius back; the source is the record that can.
    pub radius: f32,
    /// Scalar power driving importance, `> 0`; `max(r, g, b)` of the emitter's
    /// radiance for a consumer that treats importance as a radiance bound (see
    /// [`LightTreeSource::power`]).
    pub power: f32,
}

/// One hierarchy node: either an internal node over two children or a leaf
/// block over `count` consecutive [`LightTree::leaves`].
///
/// `count > 0` marks a leaf block starting at `first_child`; `count == 0`
/// marks an internal node whose two children are `first_child` and
/// `first_child + 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightTreeNode {
    /// Minimum corner of the subtree's influence AABB.
    pub min: [f32; 3],
    /// Maximum corner of the subtree's influence AABB.
    pub max: [f32; 3],
    /// Sum of the subtree's light powers (aggregate importance numerator).
    pub importance: f32,
    /// First leaf (leaf block) or left child (internal node).
    pub first_child: u32,
    /// Number of lights in this leaf block; `0` for an internal node.
    pub count: u32,
}

/// Build-time statistics, useful for budgets and GPU-parity assertions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LightTreeStats {
    /// Number of nodes (`internal + leaf blocks`).
    pub node_count: u32,
    /// Number of leaf blocks (each holds at most [`LIGHT_TREE_LEAF_SIZE`]
    /// lights), i.e. how many nodes have a nonzero `count`.
    pub leaf_count: u32,
    /// Number of source lights covered by the tree.
    pub light_count: u32,
    /// Maximum leaf depth, root = `0`.
    pub depth: u32,
    /// Bytes held by `nodes` and `leaves` (excluding `Vec` spare capacity).
    pub bytes: usize,
}

/// A built light hierarchy.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LightTree {
    /// Nodes in depth-first pre-order; node `0` is the root.
    pub nodes: Vec<LightTreeNode>,
    /// Leaf records, grouped into blocks of at most [`LIGHT_TREE_LEAF_SIZE`].
    pub leaves: Vec<LightTreeLeaf>,
    /// Build statistics.
    pub stats: LightTreeStats,
}

impl LightTree {
    /// Whether the tree covers no lights (an empty source slice).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Number of source lights covered.
    #[must_use]
    pub fn light_count(&self) -> u32 {
        self.stats.light_count
    }

    /// Bytes held by the node and leaf arrays.
    #[must_use]
    pub fn byte_size(&self) -> usize {
        self.stats.bytes
    }
}

/// Why a query returned no samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightTreeSkipReason {
    /// The traversal would have visited more nodes than `visit_budget`.
    VisitBudget,
    /// No candidate light survived culling, or the draw budget was `0`.
    NoLights,
}

/// Which path a [`LightSelection`] came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightTreeOutcome {
    /// Every culled candidate was included exactly once with weight `1`.
    Exact,
    /// `budget` importance-weighted draws with unbiased weights.
    Sampled,
    /// Nothing was produced; see [`LightTreeSkipReason`].
    SkippedBudget(LightTreeSkipReason),
}

/// One selected light with its (unbiased) weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightSampleSelection {
    /// Index into the source slice the tree was built from.
    pub light: u32,
    /// Weight to multiply this light's contribution by; `1` on the exact path.
    pub weight: f32,
}

/// The lights chosen for one shaded point, plus how they were chosen.
#[derive(Clone, Debug, PartialEq)]
pub struct LightSelection {
    /// Selected lights, ordered by [`LightSampleSelection::light`].
    pub samples: Vec<LightSampleSelection>,
    /// Exact, sampled, or skipped.
    pub outcome: LightTreeOutcome,
}

impl LightSelection {
    /// Number of distinct returned lights.
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Whether no light was returned.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Unbiased estimate of `Σ_i contribution(light_i)` over the culled
    /// candidate lights.
    ///
    /// On [`LightTreeOutcome::Exact`] this is the exact sum. On
    /// [`LightTreeOutcome::Sampled`] the expectation over `seed` equals the
    /// same sum, using [`LightSelection::len`] shading evaluations instead of
    /// the full candidate list.
    #[must_use]
    pub fn estimate<F: FnMut(u32) -> f32>(&self, mut contribution: F) -> f32 {
        let mut sum = 0.0_f32;
        for sample in &self.samples {
            sum += contribution(sample.light) * sample.weight;
        }
        sum
    }
}

/// Why [`build_light_tree`] rejected its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightTreeError {
    /// A center, radius, power, influence range, or total reach is not finite.
    NonFiniteValue {
        /// Offending source index.
        light: u32,
    },
    /// A radius or influence range is negative.
    NegativeExtent {
        /// Offending source index.
        light: u32,
    },
    /// A power is zero or negative.
    NonPositivePower {
        /// Offending source index.
        light: u32,
    },
    /// More sources than the `u32` light-index space can address.
    TooManyLights {
        /// Number of sources supplied.
        count: usize,
    },
}

impl fmt::Display for LightTreeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteValue { light } => {
                write!(formatter, "light {light} has a non-finite value")
            }
            Self::NegativeExtent { light } => {
                write!(
                    formatter,
                    "light {light} has a negative radius or influence range"
                )
            }
            Self::NonPositivePower { light } => {
                write!(formatter, "light {light} has non-positive power")
            }
            Self::TooManyLights { count } => {
                write!(formatter, "{count} lights exceed the u32 light-index space")
            }
        }
    }
}

impl core::error::Error for LightTreeError {}

/// Total reach of a source: its own radius plus its falloff range.
fn light_extent(source: &LightTreeSource) -> f32 {
    source.light_extent()
}

/// Midpoint that cannot overflow for finite endpoints.
///
/// `(min + max) * 0.5` can reach `f32::INFINITY` for two large same-sign
/// corners; halving first keeps the result the same for every value the tree
/// accepts.
fn midpoint(min: f32, max: f32) -> f32 {
    min * 0.5 + max * 0.5
}

fn validate_source(source: &LightTreeSource, light: u32) -> Result<(), LightTreeError> {
    let finite = source.power.is_finite()
        && source.radius.is_finite()
        && source.influence_range.is_finite()
        && light_extent(source).is_finite()
        && source.center.iter().all(|value| value.is_finite());
    if !finite {
        return Err(LightTreeError::NonFiniteValue { light });
    }
    if source.power <= 0.0 {
        return Err(LightTreeError::NonPositivePower { light });
    }
    if source.radius < 0.0 || source.influence_range < 0.0 {
        return Err(LightTreeError::NegativeExtent { light });
    }
    Ok(())
}

/// Placeholder written into a reserved node slot before its subtree is built.
const PLACEHOLDER_NODE: LightTreeNode = LightTreeNode {
    min: [0.0; 3],
    max: [0.0; 3],
    importance: 0.0,
    first_child: 0,
    count: 0,
};

/// Builds the light hierarchy over `sources`; source indices are light ids.
///
/// The build is deterministic: the same sources give bit-identical nodes and
/// leaves. Invalid input (non-finite values, negative extents, non-positive
/// powers) is rejected before any node is created. An empty slice builds an
/// empty tree rather than an error.
pub fn build_light_tree(sources: &[LightTreeSource]) -> Result<LightTree, LightTreeError> {
    if sources.len() > u32::MAX as usize {
        return Err(LightTreeError::TooManyLights {
            count: sources.len(),
        });
    }
    let mut order: Vec<u32> = Vec::with_capacity(sources.len());
    for (index, source) in sources.iter().enumerate() {
        validate_source(source, index as u32)?;
        order.push(index as u32);
    }

    let mut builder = Builder {
        nodes: Vec::new(),
        leaves: Vec::new(),
        depth: 0,
    };
    if !order.is_empty() {
        builder.nodes.push(PLACEHOLDER_NODE);
        builder.build_at(0, sources, &mut order, 0);
    }

    let leaf_blocks = builder.nodes.iter().filter(|node| node.count > 0).count();
    let bytes = builder.nodes.len() * size_of::<LightTreeNode>()
        + builder.leaves.len() * size_of::<LightTreeLeaf>();
    let stats = LightTreeStats {
        node_count: builder.nodes.len() as u32,
        leaf_count: leaf_blocks as u32,
        light_count: sources.len() as u32,
        depth: builder.depth,
        bytes,
    };
    Ok(LightTree {
        nodes: builder.nodes,
        leaves: builder.leaves,
        stats,
    })
}

struct Builder {
    nodes: Vec<LightTreeNode>,
    leaves: Vec<LightTreeLeaf>,
    depth: u32,
}

impl Builder {
    /// Builds the subtree rooted at the already-reserved `slot`.
    fn build_at(&mut self, slot: u32, sources: &[LightTreeSource], order: &mut [u32], depth: u32) {
        self.depth = self.depth.max(depth);
        let (min, max, power) = subset_bounds(sources, order);
        let count = order.len();
        if count <= LIGHT_TREE_LEAF_SIZE as usize {
            // Leaf block: ascending light index inside the block, so the leaf
            // array is a deterministic function of the source set.
            order.sort_unstable();
            let first_child = self.leaves.len() as u32;
            for &index in order.iter() {
                let source = sources[index as usize];
                self.leaves.push(LightTreeLeaf {
                    light: index,
                    center: source.center,
                    radius: light_extent(&source),
                    power: source.power,
                });
            }
            self.nodes[slot as usize] = LightTreeNode {
                min,
                max,
                importance: power,
                first_child,
                count: count as u32,
            };
            return;
        }

        // Longest axis, then power-weighted median snapped to a leaf-size
        // multiple (see the module docs for why the snap keeps memory at ~1
        // node per 32 lights).
        let axis = longest_axis(min, max);
        order.sort_unstable_by(|&left, &right| {
            sources[left as usize].center[axis]
                .total_cmp(&sources[right as usize].center[axis])
                .then(left.cmp(&right))
        });
        let split = split_index(sources, order, power);

        let first_child = self.nodes.len() as u32;
        self.nodes.push(PLACEHOLDER_NODE);
        self.nodes.push(PLACEHOLDER_NODE);
        self.nodes[slot as usize] = LightTreeNode {
            min,
            max,
            importance: power,
            first_child,
            count: 0,
        };
        let (left, right) = order.split_at_mut(split);
        self.build_at(first_child, sources, left, depth + 1);
        self.build_at(first_child + 1, sources, right, depth + 1);
    }
}

/// Tight union of the subset's influence boxes, plus the summed power.
fn subset_bounds(sources: &[LightTreeSource], order: &[u32]) -> ([f32; 3], [f32; 3], f32) {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut power = 0.0_f32;
    for &index in order {
        let source = sources[index as usize];
        let extent = light_extent(&source);
        let mut axis = 0;
        while axis < 3 {
            let low = source.center[axis] - extent;
            let high = source.center[axis] + extent;
            if low < min[axis] {
                min[axis] = low;
            }
            if high > max[axis] {
                max[axis] = high;
            }
            axis += 1;
        }
        power += source.power;
    }
    (min, max, power)
}

/// Index of the longest AABB axis; ties keep the lowest axis.
fn longest_axis(min: [f32; 3], max: [f32; 3]) -> usize {
    let mut axis = 0;
    let mut best = max[0] - min[0];
    let mut candidate = 1;
    while candidate < 3 {
        let extent = max[candidate] - min[candidate];
        if extent > best {
            best = extent;
            axis = candidate;
        }
        candidate += 1;
    }
    axis
}

/// Power-weighted median split of an already axis-sorted `order`, snapped to a
/// multiple of [`LIGHT_TREE_LEAF_SIZE`] and clamped to a non-degenerate range.
fn split_index(sources: &[LightTreeSource], order: &[u32], total_power: f32) -> usize {
    let half = total_power * 0.5;
    let mut accumulated = 0.0_f32;
    let mut median = 1;
    for (position, &index) in order.iter().enumerate() {
        accumulated += sources[index as usize].power;
        if accumulated >= half {
            median = position + 1;
            break;
        }
    }
    let quantum = LIGHT_TREE_LEAF_SIZE as usize;
    let snapped = (median + quantum / 2) / quantum * quantum;
    snapped.clamp(1, order.len() - 1)
}

/// Squared distance from a point to an AABB, `0` when inside.
fn distance_sq_point_aabb(point: [f32; 3], min: [f32; 3], max: [f32; 3]) -> f32 {
    let mut total = 0.0_f32;
    let mut axis = 0;
    while axis < 3 {
        let p = point[axis];
        if p < min[axis] {
            let d = min[axis] - p;
            total += d * d;
        } else if p > max[axis] {
            let d = p - max[axis];
            total += d * d;
        }
        axis += 1;
    }
    total
}

/// Whether the normal carries a usable orientation.
fn has_orientation(normal: [f32; 3]) -> bool {
    let mut length_sq = 0.0_f32;
    let mut axis = 0;
    while axis < 3 {
        length_sq += normal[axis] * normal[axis];
        axis += 1;
    }
    length_sq > 0.0 && length_sq.is_finite()
}

/// Largest `dot(normal, corner - point)` over the AABB's corners.
///
/// `dot` is linear per axis, so its maximum over a box is reached at a corner
/// and equals the per-axis maximum of the two endpoint products.
fn max_plane_dot(min: [f32; 3], max: [f32; 3], point: [f32; 3], normal: [f32; 3]) -> f32 {
    let mut peak = 0.0_f32;
    let mut axis = 0;
    while axis < 3 {
        let low = normal[axis] * (min[axis] - point[axis]);
        let high = normal[axis] * (max[axis] - point[axis]);
        peak += low.max(high);
        axis += 1;
    }
    peak
}

/// Importance of one light for a shaded point: `0` when the light cannot reach
/// the point or lies entirely behind its surface plane, else
/// `power · max(cos θ, 1e-3) / max(d², 1e-4)` with `d` the center distance.
///
/// This is the oracle's sampling density. It only has to be positive wherever
/// the true contribution is positive for the `1/(K·p)` estimate to be unbiased;
/// matching the real inverse-square falloff only lowers variance.
#[must_use]
pub fn light_importance(point: [f32; 3], normal: [f32; 3], leaf: LightTreeLeaf) -> f32 {
    let mut delta = [0.0_f32; 3];
    let mut distance_sq = 0.0_f32;
    let mut axis = 0;
    while axis < 3 {
        let d = leaf.center[axis] - point[axis];
        delta[axis] = d;
        distance_sq += d * d;
        axis += 1;
    }
    if distance_sq > leaf.radius * leaf.radius {
        return 0.0;
    }
    let falloff = distance_sq.max(MIN_DISTANCE_SQ);
    if !has_orientation(normal) {
        return leaf.power / falloff;
    }

    // A sphere does not cross a plane when its center's signed distance plus
    // `radius · |normal|` stays on the back side; then every direction toward
    // the light has a negative cosine and the contribution is zero.
    let mut abs_normal = 0.0_f32;
    let mut center_dot = 0.0_f32;
    let mut axis = 0;
    while axis < 3 {
        abs_normal += normal[axis].abs();
        center_dot += normal[axis] * delta[axis];
        axis += 1;
    }
    if center_dot + leaf.radius * abs_normal <= 0.0 {
        return 0.0;
    }

    let distance = distance_sq.sqrt();
    let mut facing = 1.0_f32;
    if distance > 0.0 {
        let mut cosine = 0.0_f32;
        let mut axis = 0;
        while axis < 3 {
            cosine += normal[axis] * (delta[axis] / distance);
            axis += 1;
        }
        facing = cosine.max(MIN_FACING);
    }
    leaf.power * facing / falloff
}

/// Whether a node can contribute at the shaded point.
///
/// Both tests are conservative: a point outside the subtree AABB is outside
/// every influence sphere below it, and a subtree with all corners behind the
/// surface plane has no sphere crossing that plane.
fn node_relevant(node: &LightTreeNode, point: [f32; 3], normal: [f32; 3], oriented: bool) -> bool {
    if distance_sq_point_aabb(point, node.min, node.max) > 0.0 {
        return false;
    }
    if oriented && max_plane_dot(node.min, node.max, point, normal) <= 0.0 {
        return false;
    }
    true
}

/// `splitmix64` finalizer — a strong integer hash with no retained state.
///
/// Copied verbatim from [`super::stochastic`] so both samplers map seeds to
/// draws identically; that module's helpers are private and the file is shared
/// with other work, so the duplication is deliberate and pinned by a test.
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic hash of three mixing inputs into a 64-bit value.
fn hash3(a: u64, b: u64, c: u64) -> u64 {
    splitmix64(a ^ splitmix64(b ^ splitmix64(c)))
}

/// Maps a hashed `u64` to a uniform `f32` in `[0, 1)` using 24 mantissa bits.
fn unit_f32(bits: u64) -> f32 {
    ((bits >> 40) as u32) as f32 * (1.0 / 16_777_216.0)
}

/// Index of the first element in `prefix` strictly greater than `target`.
fn lower_bound(prefix: &[f32], target: f32) -> usize {
    let mut lo = 0usize;
    let mut hi = prefix.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if prefix[mid] > target {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Deterministic draw salt for a shaded point and orientation.
///
/// This is the `cluster_id` argument [`super::stochastic::select_tile_lights`]
/// receives, so neighbouring points do not share one draw sequence while a
/// repeated query of the same point reproduces its draws bit-for-bit. It is
/// public so a GPU twin and cross-checks can replay the exact draws.
#[must_use]
pub fn light_selection_salt(point: [f32; 3], normal: [f32; 3]) -> u32 {
    let mut hash = splitmix64(u64::from(point[0].to_bits()));
    hash = splitmix64(hash ^ u64::from(point[1].to_bits()));
    hash = splitmix64(hash ^ u64::from(point[2].to_bits()));
    hash = splitmix64(hash ^ u64::from(normal[0].to_bits()));
    hash = splitmix64(hash ^ u64::from(normal[1].to_bits()));
    hash = splitmix64(hash ^ u64::from(normal[2].to_bits()));
    hash as u32
}

fn skipped(reason: LightTreeSkipReason) -> LightSelection {
    LightSelection {
        samples: Vec::new(),
        outcome: LightTreeOutcome::SkippedBudget(reason),
    }
}

/// Selects lights for the shaded point `point` with surface orientation
/// `normal`.
///
/// The traversal descends the hierarchy, culling subtrees that cannot reach
/// the point or lie behind its plane, and collects the surviving lights with
/// their [`light_importance`]. Then:
///
/// - no candidate (or `budget == 0`) → [`LightTreeOutcome::SkippedBudget`]
///   with [`LightTreeSkipReason::NoLights`];
/// - at most `budget` candidates → [`LightTreeOutcome::Exact`], every light
///   once with weight `1` (bit-exact with brute force over the candidates);
/// - otherwise `budget` draws with probability proportional to importance and
///   unbiased weight `S / (K · importance)`, duplicates merged by summing
///   weight → [`LightTreeOutcome::Sampled`].
///
/// `seed` and the point/orientation salt make the draws deterministic. If the
/// traversal would visit more than `visit_budget` nodes the query returns
/// [`LightTreeSkipReason::VisitBudget`] instead of truncating the candidate
/// list, because a truncated list would bias the estimate.
#[must_use]
pub fn sample_light(
    tree: &LightTree,
    point: [f32; 3],
    normal: [f32; 3],
    budget: u32,
    seed: u64,
    visit_budget: u32,
) -> LightSelection {
    if tree.nodes.is_empty() || budget == 0 {
        return skipped(LightTreeSkipReason::NoLights);
    }

    let oriented = has_orientation(normal);
    let mut candidates: Vec<(u32, f32)> = Vec::new();
    let mut stack: Vec<u32> = Vec::new();
    stack.push(0);
    let mut visited = 0_u32;
    while let Some(index) = stack.pop() {
        visited += 1;
        if visited > visit_budget {
            return skipped(LightTreeSkipReason::VisitBudget);
        }
        let node = tree.nodes[index as usize];
        if !node_relevant(&node, point, normal, oriented) {
            continue;
        }
        if node.count > 0 {
            let start = node.first_child as usize;
            let end = start + node.count as usize;
            for leaf in &tree.leaves[start..end] {
                let importance = light_importance(point, normal, *leaf);
                if importance > 0.0 {
                    candidates.push((leaf.light, importance));
                }
            }
        } else {
            // Push right before left so the left subtree pops first: a
            // deterministic depth-first, index-ascending-adjacent order.
            stack.push(node.first_child + 1);
            stack.push(node.first_child);
        }
    }

    if candidates.is_empty() {
        return skipped(LightTreeSkipReason::NoLights);
    }
    candidates.sort_unstable_by_key(|entry| entry.0);

    if candidates.len() <= budget as usize {
        let samples = candidates
            .iter()
            .map(|&(light, _)| LightSampleSelection { light, weight: 1.0 })
            .collect();
        return LightSelection {
            samples,
            outcome: LightTreeOutcome::Exact,
        };
    }

    let mut prefix: Vec<f32> = Vec::with_capacity(candidates.len());
    let mut total = 0.0_f32;
    for &(_, importance) in &candidates {
        total += importance;
        prefix.push(total);
    }

    // Same draw mapping and weight formula as `stochastic::select_tile_lights`:
    // probability ∝ importance, weight S / (K · importance) per draw, merged.
    let k = budget as f32;
    let salt = u64::from(light_selection_salt(point, normal));
    let mut merged: BTreeMap<u32, f32> = BTreeMap::new();
    let mut draw = 0_u32;
    while draw < budget {
        let u = unit_f32(hash3(seed, salt, u64::from(draw)));
        let slot = lower_bound(&prefix, u * total).min(candidates.len() - 1);
        let importance = prefix[slot] - if slot == 0 { 0.0 } else { prefix[slot - 1] };
        let weight = total / (k * importance);
        *merged.entry(candidates[slot].0).or_insert(0.0) += weight;
        draw += 1;
    }

    LightSelection {
        samples: merged
            .into_iter()
            .map(|(light, weight)| LightSampleSelection { light, weight })
            .collect(),
        outcome: LightTreeOutcome::Sampled,
    }
}

#[cfg(test)]
#[path = "../../text/unit/light_tree.rs"]
mod light_tree_tests;
