//! 2D blend spaces: Delaunay triangulation with barycentric weights.
//!
//! Design §8.4 asks for a 2D blend space that is authored as sample points and
//! triangulated once at import time, so that runtime weight computation is a
//! fixed-cost lookup rather than a search. This module implements exactly that:
//! [`BlendSpace2D`] owns a triangulated, hull-ordered mesh built from the
//! authored samples, and [`BlendSpace2D::evaluate`] turns a runtime `Vec2`
//! parameter into at most three weighted samples.
//!
//! # Why Delaunay plus barycentric
//!
//! Three schemes were on the table: gradient-band (planar interpolation per
//! triangle), inverse-distance weighting (Shepard), and a triangulated set with
//! barycentric coordinates. The triangulated scheme wins for four reasons.
//!
//! 1. **Partition of unity is structural.** Barycentric coordinates of a point
//!    inside a triangle sum to exactly one by definition, so no per-query
//!    normalization accident can de-normalise the blend.
//! 2. **C0 and *linear* inside each cell.** Moving the parameter across a cell
//!    boundary moves the weights continuously, because a shared edge has one
//!    parameterization on both sides. Inverse-distance weighting is continuous
//!    too, but it is not linear and it weights *every* sample, so a 12-sample
//!    space costs 12 pose blends per character per frame; barycentric costs at
//!    most three. That matters on the crowd path, where the budget is
//!    per-character.
//! 3. **It is the authored behaviour.** A designer placing samples expects the
//!    result at a sample point to be that sample exactly, and the result halfway
//!    between two samples to be halfway. Both hold bit-exactly here.
//! 4. **It matches the design doc.** §8.4 names Delaunay plus barycentric, so
//!    the engine and the document agree, and the triangulation cost is paid once
//!    at import instead of every frame.
//!
//! A gradient-band scheme produces the same numbers but needs a per-band
//! "nearest sample" search with tie-breaks, which the triangulation removes.
//! Shepard falloff was rejected because its weights depend on every sample (no
//! fixed fan-out) and it flattens towards the centroid.
//!
//! # Outside the hull
//!
//! A parameter that leaves the convex hull is projected onto the *nearest hull
//! edge*, and the projection is clamped to that edge's extent. The result is a
//! blend of at most two hull samples with weights in `[0, 1]`, and the mapping is
//! continuous everywhere on the boundary: the closest point on a closed polygon
//! is a continuous function of the query, and clamping only saturates it at the
//! hull corners. Extrapolating along the nearest edge means "hold the nearest
//! boundary blend" rather than continuing linearly outwards, which is what an
//! animation blend space wants: a parameter far outside the authored area should
//! saturate at the authored edge instead of amplifying.
//!
//! # Determinism and cost
//!
//! Construction allocates (it is an import-time step) and never depends on
//! hashing, so the mesh is a pure function of the sample order.
//! [`BlendSpace2D::evaluate`] allocates nothing: it walks the triangles and the
//! hull ring through slices the blend space already owns.
//!
//! Coordinates are promoted to `f64` for the predicate arithmetic (orientation,
//! in-circle, the barycentric division) and narrowed back to `f32` only for the
//! weights that reach the pose kernels. That keeps the geometric predicates
//! well-conditioned at the sub-millimetre spacings designers use.

use prism_anim_core::{AnimError, AnimResult};
use prism_math::Vec2;

/// Maximum number of authored sample points in one 2D blend space.
///
/// The cap keeps the per-query cost bounded: a triangulation of `n` points has
/// at most `2n - 2 - hull` triangles, so 32 samples bound the containment scan
/// to 60 triangles and the hull walk to 32 edges.
pub const MAX_SAMPLES: usize = 32;

/// Maximum number of weighted samples a query can produce.
///
/// A point inside a triangle yields three barycentric weights; a point outside
/// the hull yields the two endpoints of the nearest hull edge. Zero weights are
/// dropped, so the real count is often smaller.
pub const MAX_WEIGHTED_SAMPLES: usize = 3;

/// One authored sample of a 2D blend space.
///
/// `input` is the index of the graph input (or plan operand) that supplies the
/// pose, not the sample index itself: several positions may share one input,
/// which is how a 2D space expresses "this clip covers this whole region".
/// `threshold_scale` is the authored scale of the sample's threshold band, kept
/// for the caller's own bookkeeping (for example to scale a sync group's
/// playback rate by how close the parameter sits to that sample); the pose
/// blending itself only uses the position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendSpace2DSample {
    position: Vec2,
    input: u16,
    threshold_scale: f32,
}

impl BlendSpace2DSample {
    /// Builds a sample at `position` that reads input `input`.
    ///
    /// `threshold_scale` must be positive and finite; [`BlendSpace2D::new`]
    /// validates it.
    #[must_use]
    pub const fn new(position: Vec2, input: u16, threshold_scale: f32) -> Self {
        Self {
            position,
            input,
            threshold_scale,
        }
    }

    /// Where the sample sits in the 2D parameter plane.
    #[must_use]
    pub const fn position(self) -> Vec2 {
        self.position
    }

    /// Index of the input pose this sample drives.
    #[must_use]
    pub const fn input(self) -> u16 {
        self.input
    }

    /// Authored threshold-band scale of this sample.
    #[must_use]
    pub const fn threshold_scale(self) -> f32 {
        self.threshold_scale
    }
}

/// One triangle of the mesh, wound counter-clockwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlendTriangle {
    /// First vertex, as a sample index.
    pub a: u16,
    /// Second vertex, as a sample index.
    pub b: u16,
    /// Third vertex, as a sample index.
    pub c: u16,
}

impl BlendTriangle {
    /// Builds a triangle from three sample indices.
    #[must_use]
    pub const fn new(a: u16, b: u16, c: u16) -> Self {
        Self { a, b, c }
    }

    /// The three indices, in winding order.
    #[must_use]
    pub const fn indices(self) -> [u16; 3] {
        [self.a, self.b, self.c]
    }

    /// The index at position `slot` (`0`, `1` or `2`), or `None`.
    #[must_use]
    pub const fn get(self, slot: usize) -> Option<u16> {
        match slot {
            0 => Some(self.a),
            1 => Some(self.b),
            2 => Some(self.c),
            _ => None,
        }
    }
}

/// One weighted sample produced by a query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleWeight {
    sample: u16,
    weight: f32,
}

impl SampleWeight {
    /// Builds a weighted sample.
    #[must_use]
    pub const fn new(sample: u16, weight: f32) -> Self {
        Self { sample, weight }
    }

    /// Index of the sample in [`BlendSpace2D::samples`].
    #[must_use]
    pub const fn sample(self) -> u16 {
        self.sample
    }

    /// Blend weight of the sample, in `(0, 1]`.
    #[must_use]
    pub const fn weight(self) -> f32 {
        self.weight
    }
}

/// The weights a 2D parameter selects: at most three, summing to one.
///
/// Fixed size, so the evaluator can hold one on the stack and never allocates.
/// Entries are stored densely: `len()` weights are meaningful and the rest are
/// zero placeholders, and no entry ever carries a zero weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendSpace2DWeights {
    entries: [SampleWeight; MAX_WEIGHTED_SAMPLES],
    len: u8,
}

impl BlendSpace2DWeights {
    /// No contributions at all.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            entries: [SampleWeight {
                sample: 0,
                weight: 0.0,
            }; MAX_WEIGHTED_SAMPLES],
            len: 0,
        }
    }

    /// Number of weighted samples.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Reports whether no sample contributed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The weighted samples, densely packed.
    #[must_use]
    pub fn entries(&self) -> &[SampleWeight] {
        self.entries.get(..usize::from(self.len)).unwrap_or(&[])
    }

    /// Iterates the weighted samples.
    pub fn iter(&self) -> impl Iterator<Item = SampleWeight> + '_ {
        self.entries().iter().copied()
    }

    /// The weighted sample at `index`, if it exists.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<SampleWeight> {
        self.entries().get(index).copied()
    }

    /// Sum of the weights: one for a valid query, zero when empty.
    #[must_use]
    pub fn sum(&self) -> f32 {
        self.iter().map(|entry| entry.weight).sum()
    }

    fn push(&mut self, sample: u16, weight: f32) {
        if !weight.is_finite() || weight <= 0.0 {
            return;
        }
        let slot = usize::from(self.len);
        if let Some(entry) = self.entries.get_mut(slot) {
            *entry = SampleWeight { sample, weight };
            self.len = self.len.saturating_add(1);
        }
    }

    /// Renormalises so the stored weights sum to exactly one.
    fn normalize(&mut self) {
        let sum = self.sum();
        if !sum.is_finite() || sum <= 0.0 {
            *self = Self::empty();
            return;
        }
        let inverse = 1.0 / sum;
        for entry in &mut self.entries[..usize::from(self.len)] {
            entry.weight *= inverse;
        }
    }
}

/// A triangulated 2D blend space.
///
/// Build it once from the authored samples ([`BlendSpace2D::new`] triangulates
/// and validates the mesh), then query it per frame with
/// [`BlendSpace2D::evaluate`].
#[derive(Clone, Debug, PartialEq)]
pub struct BlendSpace2D {
    samples: Box<[BlendSpace2DSample]>,
    triangles: Box<[BlendTriangle]>,
    hull: Box<[u16]>,
}

impl BlendSpace2D {
    /// The largest mesh this type will build; see [`MAX_SAMPLES`].
    pub const MAX_SAMPLES: usize = MAX_SAMPLES;

    /// Triangulates `samples`.
    ///
    /// The mesh is the Delaunay triangulation of the sample positions, wound
    /// counter-clockwise, plus the convex hull in counter-clockwise order.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::Malformed`] when `samples` is empty or larger than
    /// [`MAX_SAMPLES`], when a position is not finite or repeats another, when a
    /// threshold scale is not positive and finite, when three or more samples
    /// are collinear (such a region should be authored as a 1D blend space), or
    /// when the computed mesh fails its consistency check.
    ///
    /// A one- or two-sample space is accepted and degenerates to a single sample
    /// or to a line segment.
    pub fn new(samples: &[BlendSpace2DSample]) -> AnimResult<Self> {
        if samples.is_empty() {
            return Err(AnimError::malformed("blend space has no samples"));
        }
        if samples.len() > MAX_SAMPLES {
            return Err(AnimError::malformed(
                "blend space has more samples than the maximum",
            ));
        }
        for (index, sample) in samples.iter().enumerate() {
            if !sample.position.is_finite() {
                return Err(AnimError::malformed("blend space position is not finite"));
            }
            if !(sample.threshold_scale.is_finite() && sample.threshold_scale > 0.0) {
                return Err(AnimError::malformed(
                    "blend space threshold scale is not positive",
                ));
            }
            if samples
                .iter()
                .take(index)
                .any(|other| other.position == sample.position)
            {
                return Err(AnimError::malformed(
                    "blend space has duplicate sample positions",
                ));
            }
        }

        let positions: Vec<Vec2> = samples.iter().map(|sample| sample.position).collect();
        let (triangles, hull) = match samples.len() {
            1 => (Vec::new(), vec![0]),
            2 => (Vec::new(), vec![0, 1]),
            _ => triangulate(&positions)?,
        };

        Ok(Self {
            samples: samples.to_vec().into_boxed_slice(),
            triangles: triangles.into_boxed_slice(),
            hull: hull.into_boxed_slice(),
        })
    }

    /// The authored samples, in authoring order.
    #[must_use]
    pub fn samples(&self) -> &[BlendSpace2DSample] {
        &self.samples
    }

    /// The mesh triangles, wound counter-clockwise.
    ///
    /// Empty for a one- or two-sample space.
    #[must_use]
    pub fn triangles(&self) -> &[BlendTriangle] {
        &self.triangles
    }

    /// Convex-hull sample indices in counter-clockwise order.
    #[must_use]
    pub fn hull(&self) -> &[u16] {
        &self.hull
    }

    /// Largest index referenced by any sample's `input`.
    #[must_use]
    pub fn max_input(&self) -> u16 {
        self.samples
            .iter()
            .map(|sample| sample.input)
            .max()
            .unwrap_or(0)
    }

    /// Computes the weights `parameter` selects.
    ///
    /// The returned weights are non-negative, sum to one, and contain one entry
    /// per sample that actually contributes: a sample the query does not touch
    /// contributes exactly zero and is absent. The mapping is continuous over
    /// the whole plane — inside the hull it is the piecewise-linear barycentric
    /// interpolation of the mesh, outside it is the closest point on the nearest
    /// hull edge. A non-finite parameter selects the first sample, so a corrupt
    /// value cannot poison the pose.
    #[must_use]
    pub fn evaluate(&self, parameter: Vec2) -> BlendSpace2DWeights {
        let count = self.samples.len();
        let point_at = |index: usize| {
            self.samples
                .get(index)
                .map_or(Vec2::ZERO, |sample| sample.position)
        };
        weights_with(
            parameter,
            count,
            point_at,
            self.triangles.len(),
            |index| self.triangles.get(index).map(|triangle| triangle.indices()),
            |index| self.hull.get(index).copied(),
            self.hull.len(),
        )
    }
}

/// Weights for a mesh stored as interleaved `f32` arrays.
///
/// The plan keeps a compiled blend space in its static-scalar pool as
/// `[x0, y0, x1, y1, ...]`, then the triangle corners (`3` per triangle) and the
/// hull ring (`1` per vertex), so the evaluator needs the same arithmetic
/// without materialising a [`BlendSpace2D`]. Both entry points funnel into
/// [`weights_with`], so the compiled path and the authored path cannot drift
/// apart.
pub(crate) fn weights_from_points(
    parameter: Vec2,
    points: &[f32],
    triangles: &[f32],
    hull: &[f32],
) -> BlendSpace2DWeights {
    let count = points.len() / 2;
    let point_at = |index: usize| {
        let x = points.get(index.saturating_mul(2)).copied().unwrap_or(0.0);
        let y = points
            .get(index.saturating_mul(2).saturating_add(1))
            .copied()
            .unwrap_or(0.0);
        Vec2::new(x, y)
    };
    weights_with(
        parameter,
        count,
        point_at,
        triangles.len() / 3,
        |index| {
            let base = index.checked_mul(3)?;
            let a = index_of(*triangles.get(base)?)?;
            let b = index_of(*triangles.get(base.checked_add(1)?)?)?;
            let c = index_of(*triangles.get(base.checked_add(2)?)?)?;
            Some([a, b, c])
        },
        |index| index_of(*hull.get(index)?),
        hull.len(),
    )
}

/// The shared weight computation.
///
/// `point_at` maps a sample index to its parameter-plane position and
/// `triangle_at` / `hull_at` expose the mesh topology; all three are closures so
/// the compiled path can read from the scalar pool and the authored path from
/// the sample array without either allocating.
fn weights_with(
    parameter: Vec2,
    count: usize,
    point_at: impl Fn(usize) -> Vec2,
    triangle_count: usize,
    triangle_at: impl Fn(usize) -> Option<[u16; 3]>,
    hull_at: impl Fn(usize) -> Option<u16>,
    hull_len: usize,
) -> BlendSpace2DWeights {
    if count == 0 {
        return BlendSpace2DWeights::empty();
    }
    if !parameter.is_finite() || count == 1 {
        let mut weights = BlendSpace2DWeights::empty();
        weights.push(0, 1.0);
        return weights;
    }

    for slot in 0..triangle_count {
        let Some([a, b, c]) = triangle_at(slot) else {
            continue;
        };
        let (Some(pa), Some(pb), Some(pc)) = (
            index_point(&point_at, a, count),
            index_point(&point_at, b, count),
            index_point(&point_at, c, count),
        ) else {
            continue;
        };
        let Some(lambdas) = barycentric(parameter, pa, pb, pc) else {
            continue;
        };
        let mut weights = BlendSpace2DWeights::empty();
        for (sample, weight) in [(a, lambdas[0]), (b, lambdas[1]), (c, lambdas[2])] {
            weights.push(sample, weight);
        }
        if weights.is_empty() {
            continue;
        }
        weights.normalize();
        return weights;
    }

    nearest_edge(parameter, count, &point_at, hull_len, &hull_at)
}

/// The weights of the closest point on the hull ring.
fn nearest_edge(
    parameter: Vec2,
    count: usize,
    point_at: &impl Fn(usize) -> Vec2,
    hull_len: usize,
    hull_at: &impl Fn(usize) -> Option<u16>,
) -> BlendSpace2DWeights {
    let mut best: Option<(f64, u16, u16, f64)> = None;
    if hull_len > 0 {
        for slot in 0..hull_len {
            let (Some(first), Some(second)) =
                (hull_at(slot), hull_at(slot.saturating_add(1) % hull_len))
            else {
                continue;
            };
            let (Some(pa), Some(pb)) = (
                index_point(point_at, first, count),
                index_point(point_at, second, count),
            ) else {
                continue;
            };
            let (distance_squared, t) = project_on_segment(parameter, pa, pb);
            if best.is_none_or(|(best_distance, ..)| distance_squared < best_distance) {
                best = Some((distance_squared, first, second, t));
            }
        }
    }

    let mut weights = BlendSpace2DWeights::empty();
    match best {
        Some((_, first, second, t)) => {
            if first == second || t <= 0.0 {
                weights.push(first, 1.0);
            } else if t >= 1.0 {
                weights.push(second, 1.0);
            } else {
                let t = t as f32;
                weights.push(first, 1.0 - t);
                weights.push(second, t);
            }
            weights.normalize();
        }
        None => weights.push(0, 1.0),
    }
    weights
}

/// Reads a pool entry as a sample index, or `None` when it is not one.
fn index_of(value: f32) -> Option<u16> {
    let rounded = value.round();
    if !rounded.is_finite()
        || rounded < 0.0
        || rounded > f32::from(u16::MAX)
        || (rounded - value).abs() > 0.5
    {
        return None;
    }
    u16::try_from(rounded as i64).ok()
}

fn index_point(point_at: &impl Fn(usize) -> Vec2, index: u16, count: usize) -> Option<Vec2> {
    let index = usize::from(index);
    if index >= count {
        return None;
    }
    let point = point_at(index);
    point.is_finite().then_some(point)
}

/// Barycentric coordinates of `p` in the triangle `(a, b, c)`, or `None` when
/// `p` is outside it or the triangle is degenerate.
///
/// A point within [`CONTAINMENT_EPSILON`] outside an edge still counts as
/// inside, so a parameter sliding along a shared edge is not rejected by both
/// neighbouring triangles.
fn barycentric(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> Option<[f32; 3]> {
    let (px, py) = (f64::from(p.x), f64::from(p.y));
    let (ax, ay) = (f64::from(a.x), f64::from(a.y));
    let (bx, by) = (f64::from(b.x), f64::from(b.y));
    let (cx, cy) = (f64::from(c.x), f64::from(c.y));

    let denominator = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
    if denominator.abs() <= AREA_EPSILON {
        return None;
    }

    let l0 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / denominator;
    let l1 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / denominator;
    let l2 = 1.0 - l0 - l1;

    if l0 < -CONTAINMENT_EPSILON || l1 < -CONTAINMENT_EPSILON || l2 < -CONTAINMENT_EPSILON {
        return None;
    }

    Some([clamp_unit(l0), clamp_unit(l1), clamp_unit(l2)])
}

/// Parameter of the closest point on segment `(a, b)`, plus its squared distance.
///
/// The parameter is clamped to `[0, 1]`, which is what makes an outside-hull
/// query saturate at the hull instead of extrapolating.
fn project_on_segment(p: Vec2, a: Vec2, b: Vec2) -> (f64, f64) {
    let (px, py) = (f64::from(p.x), f64::from(p.y));
    let (ax, ay) = (f64::from(a.x), f64::from(a.y));
    let (bx, by) = (f64::from(b.x), f64::from(b.y));

    let dx = bx - ax;
    let dy = by - ay;
    let length_squared = dx * dx + dy * dy;
    let t = if length_squared <= AREA_EPSILON {
        0.0
    } else {
        (((px - ax) * dx + (py - ay) * dy) / length_squared).clamp(0.0, 1.0)
    };
    let qx = ax + dx * t;
    let qy = ay + dy * t;
    ((px - qx) * (px - qx) + (py - qy) * (py - qy), t)
}

fn clamp_unit(value: f64) -> f32 {
    value.clamp(0.0, 1.0) as f32
}

/// Area below which a triangle is treated as degenerate.
const AREA_EPSILON: f64 = 1.0e-12;

/// How far outside an edge a query may sit and still count as inside.
///
/// Barycentric coordinates are dimensionless, so this is a fraction of the
/// triangle's own area: it absorbs the round-off of a parameter computed in
/// `f32`, and it never biases a query that is genuinely outside.
const CONTAINMENT_EPSILON: f64 = 1.0e-6;

/// Builds the Delaunay triangulation and the counter-clockwise hull ring.
fn triangulate(positions: &[Vec2]) -> AnimResult<(Vec<BlendTriangle>, Vec<u16>)> {
    let count = positions.len();
    if count < 3 {
        return Err(AnimError::malformed(
            "blend space needs at least three samples",
        ));
    }

    // Normalise into a unit box: the predicates then work on values of order
    // one, whatever the authored units are.
    let normalized = normalize(positions);

    // Bowyer–Watson with a super-triangle that contains every point.
    let scale = 1_000.0;
    let mut points = normalized.clone();
    points.push((-scale, -scale));
    points.push((scale * 2.0, -scale));
    points.push((-scale, scale * 2.0));
    let s0 = count;
    let s1 = count + 1;
    let s2 = count + 2;

    let mut triangles: Vec<[usize; 3]> = vec![[s0, s1, s2]];
    let mut polygon: Vec<(usize, usize)> = Vec::new();

    for index in 0..count {
        polygon.clear();
        let mut kept: Vec<[usize; 3]> = Vec::with_capacity(triangles.len());
        for triangle in &triangles {
            if !in_circumcircle(&points, *triangle, index) {
                kept.push(*triangle);
                continue;
            }
            for edge in [
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ] {
                match polygon
                    .iter()
                    .position(|candidate| *candidate == (edge.1, edge.0))
                {
                    Some(slot) => {
                        polygon.remove(slot);
                    }
                    None => polygon.push(edge),
                }
            }
        }
        for (first, second) in &polygon {
            let triangle = [*first, *second, index];
            // A point lying exactly on an edge produces a zero-area sliver;
            // dropping it leaves the two neighbours to split around the point.
            if orientation(&points, triangle).abs() <= AREA_EPSILON {
                continue;
            }
            kept.push(ccw(&points, triangle));
        }
        triangles = kept;
    }

    let mut mesh: Vec<BlendTriangle> = Vec::with_capacity(triangles.len());
    for triangle in &triangles {
        if triangle.iter().any(|vertex| *vertex >= count) {
            continue;
        }
        let mut indices = [0u16; 3];
        for (slot, vertex) in triangle.iter().enumerate() {
            indices[slot] = u16::try_from(*vertex)
                .map_err(|_| AnimError::malformed("blend space sample index overflow"))?;
        }
        mesh.push(BlendTriangle::new(indices[0], indices[1], indices[2]));
    }
    if mesh.is_empty() {
        return Err(AnimError::malformed(
            "blend space samples are collinear or coincident",
        ));
    }

    let hull = hull_ring(&mesh, count, &normalized)?;
    validate_mesh(&mesh, count, hull.len())?;
    Ok((mesh, hull))
}

/// Maps the positions into `[0, 1]²` so the predicates are scale independent.
fn normalize(positions: &[Vec2]) -> Vec<(f64, f64)> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for position in positions {
        let (x, y) = (f64::from(position.x), f64::from(position.y));
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let extent = (max_x - min_x).max(max_y - min_y).max(AREA_EPSILON);
    positions
        .iter()
        .map(|position| {
            (
                (f64::from(position.x) - min_x) / extent,
                (f64::from(position.y) - min_y) / extent,
            )
        })
        .collect()
}

fn orientation(points: &[(f64, f64)], triangle: [usize; 3]) -> f64 {
    let (ax, ay) = points[triangle[0]];
    let (bx, by) = points[triangle[1]];
    let (cx, cy) = points[triangle[2]];
    (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
}

fn ccw(points: &[(f64, f64)], triangle: [usize; 3]) -> [usize; 3] {
    if orientation(points, triangle) < 0.0 {
        [triangle[0], triangle[2], triangle[1]]
    } else {
        triangle
    }
}

/// Whether `point` lies inside the circumcircle of `triangle`.
fn in_circumcircle(points: &[(f64, f64)], triangle: [usize; 3], point: usize) -> bool {
    let triangle = ccw(points, triangle);
    let (ax, ay) = points[triangle[0]];
    let (bx, by) = points[triangle[1]];
    let (cx, cy) = points[triangle[2]];
    let (px, py) = points[point];

    let (adx, ady) = (ax - px, ay - py);
    let (bdx, bdy) = (bx - px, by - py);
    let (cdx, cdy) = (cx - px, cy - py);

    let ad = adx * adx + ady * ady;
    let bd = bdx * bdx + bdy * bdy;
    let cd = cdx * cdx + cdy * cdy;

    let determinant =
        adx * (bdy * cd - bd * cdy) - ady * (bdx * cd - bd * cdx) + ad * (bdx * cdy - bdy * cdx);
    determinant > 0.0
}

/// Extracts the convex hull ring, counter-clockwise, from the mesh boundary.
fn hull_ring(mesh: &[BlendTriangle], count: usize, points: &[(f64, f64)]) -> AnimResult<Vec<u16>> {
    // Every directed edge appears once per adjacent triangle. An edge whose
    // reverse is absent is a boundary edge, and the boundary of a triangulation
    // is its convex hull.
    let mut directed: Vec<(u16, u16)> = Vec::with_capacity(mesh.len() * 3);
    for triangle in mesh {
        for (first, second) in [
            (triangle.a, triangle.b),
            (triangle.b, triangle.c),
            (triangle.c, triangle.a),
        ] {
            directed.push((first, second));
        }
    }

    let mut boundary: Vec<(u16, u16)> = Vec::with_capacity(directed.len());
    for edge in &directed {
        if directed
            .iter()
            .any(|other| other.0 == edge.1 && other.1 == edge.0)
        {
            continue;
        }
        boundary.push(*edge);
    }
    if boundary.len() < 3 {
        return Err(AnimError::malformed("blend space hull is degenerate"));
    }

    let start = boundary
        .iter()
        .enumerate()
        .min_by_key(|(_, edge)| edge.0)
        .map_or(0, |(index, _)| index);
    let Some(first_edge) = boundary.get(start).copied() else {
        return Err(AnimError::malformed("blend space hull is degenerate"));
    };

    let mut ring: Vec<u16> = Vec::with_capacity(boundary.len());
    let mut cursor = first_edge;
    loop {
        if ring.len() >= boundary.len() {
            return Err(AnimError::malformed("blend space hull is not a ring"));
        }
        ring.push(cursor.0);
        let next = boundary
            .iter()
            .find(|edge| edge.0 == cursor.1)
            .copied()
            .ok_or(AnimError::malformed("blend space hull is not a ring"))?;
        if next.0 == first_edge.0 {
            break;
        }
        cursor = next;
    }
    if ring.len() != boundary.len() {
        return Err(AnimError::malformed("blend space hull is not a ring"));
    }
    if ring.iter().any(|vertex| usize::from(*vertex) >= count) {
        return Err(AnimError::malformed(
            "blend space hull names an unknown sample",
        ));
    }
    if signed_area(&ring, points).is_some_and(|area| area < 0.0) {
        ring.reverse();
    }
    Ok(ring)
}

/// Twice the signed area of the hull ring, in the normalized plane.
fn signed_area(ring: &[u16], points: &[(f64, f64)]) -> Option<f64> {
    let mut area = 0.0;
    for (slot, &vertex) in ring.iter().enumerate() {
        let next = *ring.get((slot.saturating_add(1)) % ring.len())?;
        let (x0, y0) = *points.get(usize::from(vertex))?;
        let (x1, y1) = *points.get(usize::from(next))?;
        area += x0 * y1 - x1 * y0;
    }
    Some(area)
}

/// Rejects meshes that cannot partition the plane: non-manifold edges, an
/// impossible triangle count, or a sample the mesh never uses.
fn validate_mesh(mesh: &[BlendTriangle], count: usize, hull_len: usize) -> AnimResult<()> {
    let mut edges: Vec<(u16, u16)> = Vec::with_capacity(mesh.len() * 3);
    for triangle in mesh {
        for (first, second) in [
            (triangle.a, triangle.b),
            (triangle.b, triangle.c),
            (triangle.c, triangle.a),
        ] {
            edges.push((first.min(second), first.max(second)));
        }
    }
    for key in &edges {
        // One occurrence is a hull edge; two are shared by the two triangles
        // that straddle it. Three would mean the mesh is not a manifold.
        if edges.iter().filter(|other| *other == key).count() > 2 {
            return Err(AnimError::malformed(
                "blend space mesh has a non-manifold edge",
            ));
        }
    }

    // Euler's formula for a triangulation of `count` points with `hull_len`
    // points on the hull: T = 2n - 2 - h.
    let expected = 2usize.saturating_mul(count).checked_sub(2 + hull_len);
    if expected != Some(mesh.len()) {
        return Err(AnimError::malformed(
            "blend space mesh has the wrong triangle count",
        ));
    }

    for index in 0..count {
        let sample = u16::try_from(index)
            .map_err(|_| AnimError::malformed("blend space sample index overflow"))?;
        if !mesh
            .iter()
            .any(|triangle| triangle.indices().contains(&sample))
        {
            return Err(AnimError::malformed(
                "blend space sample is not in the mesh",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(x: f32, y: f32, input: u16) -> BlendSpace2DSample {
        BlendSpace2DSample::new(Vec2::new(x, y), input, 1.0)
    }

    fn triangle_mesh() -> BlendSpace2D {
        BlendSpace2D::new(&[
            sample(0.0, 0.0, 0),
            sample(1.0, 0.0, 1),
            sample(0.0, 1.0, 2),
        ])
        .expect("mesh")
    }

    fn weight_of(weights: BlendSpace2DWeights, index: u16) -> f32 {
        weights
            .iter()
            .find(|entry| entry.sample() == index)
            .map_or(0.0, SampleWeight::weight)
    }

    #[test]
    fn single_sample_is_a_constant() {
        let mesh = BlendSpace2D::new(&[sample(0.25, 0.75, 0)]).expect("mesh");
        assert!(mesh.triangles().is_empty());
        for parameter in [Vec2::ZERO, Vec2::new(0.25, 0.75), Vec2::new(-5.0, 3.0)] {
            let weights = mesh.evaluate(parameter);
            assert_eq!(weights.len(), 1);
            assert!((weights.sum() - 1.0).abs() < 1.0e-6);
            assert!((weight_of(weights, 0) - 1.0).abs() < 1.0e-6);
        }
    }

    #[test]
    fn two_samples_interpolate_along_the_segment() {
        let mesh = BlendSpace2D::new(&[sample(0.0, 0.0, 0), sample(1.0, 0.0, 1)]).expect("mesh");
        assert!(mesh.triangles().is_empty());
        assert_eq!(mesh.hull(), &[0, 1]);
        let weights = mesh.evaluate(Vec2::new(0.25, 0.0));
        assert!((weight_of(weights, 0) - 0.75).abs() < 1.0e-6);
        assert!((weight_of(weights, 1) - 0.25).abs() < 1.0e-6);
        // Beyond the end the closest point is the end sample itself.
        let outside = mesh.evaluate(Vec2::new(3.0, -2.0));
        assert!((weight_of(outside, 1) - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn corners_select_their_own_sample() {
        let mesh = triangle_mesh();
        for (index, parameter) in [
            (0, Vec2::new(0.0, 0.0)),
            (1, Vec2::new(1.0, 0.0)),
            (2, Vec2::new(0.0, 1.0)),
        ] {
            let weights = mesh.evaluate(parameter);
            assert_eq!(weights.len(), 1, "corner {index}");
            assert!((weight_of(weights, index) - 1.0).abs() < 1.0e-5);
        }
    }

    #[test]
    fn inside_is_barycentric() {
        let mesh = triangle_mesh();
        let weights = mesh.evaluate(Vec2::new(0.25, 0.25));
        assert_eq!(weights.len(), 3);
        assert!((weight_of(weights, 0) - 0.5).abs() < 1.0e-5);
        assert!((weight_of(weights, 1) - 0.25).abs() < 1.0e-5);
        assert!((weight_of(weights, 2) - 0.25).abs() < 1.0e-5);
        assert!((weights.sum() - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn an_edge_splits_between_its_endpoints() {
        let mesh = triangle_mesh();
        let weights = mesh.evaluate(Vec2::new(0.5, 0.0));
        assert_eq!(weights.len(), 2);
        assert!((weight_of(weights, 0) - 0.5).abs() < 1.0e-5);
        assert!((weight_of(weights, 1) - 0.5).abs() < 1.0e-5);
    }

    #[test]
    fn outside_projects_onto_the_nearest_hull_edge() {
        let mesh = triangle_mesh();
        let weights = mesh.evaluate(Vec2::new(2.0, 2.0));
        assert_eq!(weights.len(), 2);
        assert!((weight_of(weights, 1) - 0.5).abs() < 1.0e-5);
        assert!((weight_of(weights, 2) - 0.5).abs() < 1.0e-5);
    }

    #[test]
    fn a_non_finite_parameter_selects_the_first_sample() {
        let mesh = triangle_mesh();
        let weights = mesh.evaluate(Vec2::new(f32::NAN, 0.0));
        assert_eq!(weights.len(), 1);
        assert!((weight_of(weights, 0) - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn the_mesh_is_counter_clockwise() {
        let mesh = BlendSpace2D::new(&[
            sample(0.0, 0.0, 0),
            sample(1.0, 0.0, 1),
            sample(0.0, 1.0, 2),
            sample(1.0, 1.0, 3),
        ])
        .expect("mesh");
        assert_eq!(mesh.triangles().len(), 2);
        assert_eq!(mesh.hull().len(), 4);
        for triangle in mesh.triangles() {
            let [a, b, c] = triangle.indices();
            let a = mesh.samples()[usize::from(a)].position();
            let b = mesh.samples()[usize::from(b)].position();
            let c = mesh.samples()[usize::from(c)].position();
            let cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
            assert!(cross > 0.0, "cross = {cross}");
        }
    }

    #[test]
    fn the_square_centre_is_the_shared_diagonal() {
        let mesh = BlendSpace2D::new(&[
            sample(0.0, 0.0, 0),
            sample(1.0, 0.0, 1),
            sample(0.0, 1.0, 2),
            sample(1.0, 1.0, 3),
        ])
        .expect("mesh");
        let weights = mesh.evaluate(Vec2::new(0.5, 0.5));
        assert_eq!(weights.len(), 2);
        assert!(
            (weight_of(weights, 0) - weight_of(weights, 3)).abs() < 1.0e-5
                || (weight_of(weights, 1) - weight_of(weights, 2)).abs() < 1.0e-5
        );
        for entry in weights.iter() {
            assert!((entry.weight() - 0.5).abs() < 1.0e-5);
        }
    }

    #[test]
    fn the_compiled_path_matches_the_authored_path() {
        let mesh = BlendSpace2D::new(&[
            sample(0.0, 0.0, 0),
            sample(1.0, 0.0, 1),
            sample(0.0, 1.0, 2),
            sample(1.0, 1.0, 3),
        ])
        .expect("mesh");
        let mut points = Vec::new();
        for entry in mesh.samples() {
            points.push(entry.position().x);
            points.push(entry.position().y);
        }
        let mut triangles = Vec::new();
        for triangle in mesh.triangles() {
            let [a, b, c] = triangle.indices();
            triangles.extend_from_slice(&[f32::from(a), f32::from(b), f32::from(c)]);
        }
        let hull: Vec<f32> = mesh.hull().iter().map(|index| f32::from(*index)).collect();
        for parameter in [
            Vec2::new(0.0, 0.0),
            Vec2::new(0.5, 0.5),
            Vec2::new(0.25, 0.75),
            Vec2::new(1.0, 1.0),
            Vec2::new(2.0, -1.0),
        ] {
            let authored = mesh.evaluate(parameter);
            let compiled = weights_from_points(parameter, &points, &triangles, &hull);
            assert_eq!(authored.len(), compiled.len(), "parameter {parameter:?}");
            for index in 0..authored.len() {
                let left = authored.get(index).expect("authored");
                let right = compiled.get(index).expect("compiled");
                assert_eq!(left.sample(), right.sample());
                assert!((left.weight() - right.weight()).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn build_rejects_bad_samples() {
        assert!(BlendSpace2D::new(&[]).is_err());
        assert!(BlendSpace2D::new(&[sample(0.0, 0.0, 0), sample(0.0, 0.0, 1)]).is_err());
        assert!(BlendSpace2D::new(&[sample(f32::NAN, 0.0, 0)]).is_err());
        assert!(
            BlendSpace2D::new(&[BlendSpace2DSample::new(Vec2::ZERO, 0, 0.0)]).is_err(),
            "threshold scale must be positive"
        );
        let mut many = Vec::new();
        for index in 0..=MAX_SAMPLES {
            let x = f32::from(u16::try_from(index).expect("index"));
            many.push(sample(x, 0.0, u16::try_from(index).expect("input")));
        }
        assert!(BlendSpace2D::new(&many).is_err(), "too many samples");
    }

    #[test]
    fn build_rejects_collinear_samples() {
        let error = BlendSpace2D::new(&[
            sample(0.0, 0.0, 0),
            sample(0.5, 0.0, 1),
            sample(1.0, 0.0, 2),
        ])
        .expect_err("collinear");
        assert!(matches!(error, AnimError::Malformed { .. }));
    }

    #[test]
    fn max_input_reports_the_largest_input() {
        let mesh = BlendSpace2D::new(&[sample(0.0, 0.0, 4), sample(1.0, 0.0, 9)]).expect("mesh");
        assert_eq!(mesh.max_input(), 9);
        assert_eq!(mesh.samples().len(), 2);
    }
}
