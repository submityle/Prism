//! The motion database: normalized feature frames plus the nearest-neighbour scan.
//!
//! # Invariants
//!
//! 1. **Layout.** Frames are stored row-major, `frames * dim` contiguous
//!    [`f32`]s; frame `i` occupies `[i * dim, (i + 1) * dim)`. No per-frame
//!    [`Vec`] exists, so a query walks one flat buffer.
//! 2. **Single normalization.** [`MotionDatabase::normalize`] runs at most once,
//!    after loading and before the first query. It turns every component into
//!    `(value - mean) / std_dev` using the population mean and variance of the
//!    loaded frames. A component whose variance is at or below
//!    [`CONSTANT_VARIANCE_EPSILON`] would divide by zero, so it is pinned to
//!    exactly `0.0` with a `std_dev` of `1.0`. After normalization no frame can
//!    be added, so the projection is a pure function of the loaded frames.
//! 3. **Weighted, tiled space.** Normalization also fills
//!    `normalized * sqrt(weight)` into a block-tiled structure-of-arrays buffer:
//!    [`BLOCK`] frames per tile, component-major inside the tile, so the scan's
//!    inner loop walks lanes with stride one and vectorizes. Squared L2 there
//!    equals the weighted squared L2 of normalized space, so folding the weight
//!    in costs no per-query multiply; a feature with weight `0.0` becomes an
//!    all-zero block and can never influence a cost. A query is multiplied by
//!    the same factors once per query, not once per candidate.
//! 4. **Query normalization.** Queries must be normalized with the same means
//!    and standard deviations, which is what makes weighted squared L2 in
//!    normalized space comparable across features of different units.
//! 5. **Contiguous segments.** A match covers `window` consecutive frames of a
//!    single clip whose ticks strictly increase. A segment that would span two
//!    clips, or repeat a tick, is never returned.
//! 6. **Tie-break.** Costs compare with [`f32::total_cmp`]; equal costs fall
//!    back to the smallest [`ClipId`], then the smallest [`Tick`], then the
//!    smallest frame index, so a query is reproducible frame-for-frame.
//! 7. **Early abandon.** A candidate stops being evaluated as soon as its
//!    partial sum passes the worst sum already accepted, because every later
//!    term is a square and therefore non-negative. Abandonment is exact: a
//!    candidate that merely ties the threshold is still evaluated, so the
//!    ranking matches a full scan.
//! 8. **No panics.** Short databases, unnormalized databases, mismatched
//!    dimensions and non-finite inputs are typed [`MatchError`]s.
//! 9. **Allocation.** [`MotionDatabase::query`] allocates nothing; it
//!    normalizes and weights the query into a fixed stack buffer and keeps the
//!    scan's candidate segments in fixed arrays. Only
//!    [`MotionDatabase::query_top_k`] and debug mode allocate. Normalization
//!    keeps two normalized views (row-major and tiled) for twice the frame
//!    bytes; [`MotionDatabase::clear`] releases both.
//! 10. **Candidate selection.** `window == 1` candidates cannot overlap, so one
//!     scan fills the exact `k + 1` best segments and visits every frame once.
//!     For `window > 1` one scan keeps the [`MAX_CANDIDATES`] cheapest segments
//!     and overlap filtering then walks that pool in cost order, so a cheaper
//!     segment is never blocked by an overlapping neighbour that merely appeared
//!     earlier in scan order.

use core::cmp::Ordering;

use prism_anim_core::{ClipId, Tick};

use crate::error::MatchError;
use crate::feature::{FeatureSchema, FeatureVector, MAX_FEATURE_DIM};
use crate::query::{CostBreakdown, MatchResult, QueryOptions, MAX_NEIGHBOURS};

/// Variance threshold below which a component counts as constant.
///
/// Frames whose component varies less than this are pinned to exactly `0.0`
/// after normalization instead of dividing by a near-zero deviation.
pub const CONSTANT_VARIANCE_EPSILON: f32 = 1.0e-12;

/// Frames per tile of the tiled, component-major buffer the scan walks.
///
/// Sixteen frames per tile give the lane loop four four-wide vector groups per
/// component, which amortizes the per-component loop overhead over enough
/// frames to stay compute bound, while still being narrow enough that a tile is
/// only skipped once every lane in it has lost. Each tile holds `BLOCK * dim`
/// floats, component-major.
pub const BLOCK: usize = 16;

/// Number of cheapest candidate segments one scan keeps before overlap
/// filtering.
///
/// Keeping a bounded pool keeps the query allocation-free while leaving enough
/// candidates that a `k`-match query still finds `k` non-overlapping segments
/// when the cheapest frames cluster next to each other.
pub const MAX_CANDIDATES: usize = 32;

/// Per-component `sqrt(weight)` used to fold weights into the stored frames.
fn weight_factors(schema: &FeatureSchema) -> Vec<f32> {
    let mut factors = Vec::with_capacity(schema.dim());
    for descriptor in schema.descriptors() {
        let factor = descriptor.weight().sqrt();
        for _ in 0..descriptor.dimension() {
            factors.push(factor);
        }
    }
    factors
}

/// An append-only store of feature frames with a normalized k-NN query.
#[derive(Clone, Debug)]
pub struct MotionDatabase {
    schema: FeatureSchema,
    /// Normalized `z`-scores, row-major, the public view of a frame.
    values: Vec<f32>,
    /// `values * sqrt(weight)` in [`BLOCK`]-frame tiles, component-major, the
    /// only buffer the hot scan reads.
    tiles: Vec<f32>,
    /// `sqrt(weight)` per component, applied once to a query.
    factors: Vec<f32>,
    clip_ids: Vec<ClipId>,
    frame_ticks: Vec<Tick>,
    means: Vec<f32>,
    std_devs: Vec<f32>,
    normalized: bool,
}

impl MotionDatabase {
    /// Creates an empty database that stores frames of `schema`'s layout.
    pub fn new(schema: FeatureSchema) -> Self {
        Self::with_capacity(schema, 0)
    }

    /// Creates an empty database with room for `frames` frames.
    pub fn with_capacity(schema: FeatureSchema, frames: usize) -> Self {
        let dim = schema.dim();
        let factors = weight_factors(&schema);
        Self {
            schema,
            values: Vec::with_capacity(frames * dim),
            tiles: Vec::with_capacity(frames * dim),
            factors,
            clip_ids: Vec::with_capacity(frames),
            frame_ticks: Vec::with_capacity(frames),
            means: vec![0.0; dim],
            std_devs: vec![1.0; dim],
            normalized: false,
        }
    }

    /// The feature layout every stored frame follows.
    pub fn schema(&self) -> &FeatureSchema {
        &self.schema
    }

    /// Number of stored frames.
    pub fn len(&self) -> usize {
        self.clip_ids.len()
    }

    /// Returns `true` when no frame is stored.
    pub fn is_empty(&self) -> bool {
        self.clip_ids.is_empty()
    }

    /// Number of stored frames, spelled out for callers that read it as a count.
    pub fn frame_count(&self) -> usize {
        self.clip_ids.len()
    }

    /// Feature dimension of every stored frame.
    pub fn dim(&self) -> usize {
        self.schema.dim()
    }

    /// Returns `true` once [`MotionDatabase::normalize`] succeeded.
    pub fn is_normalized(&self) -> bool {
        self.normalized
    }

    /// Drops every frame and returns the database to its un-normalized state,
    /// keeping the allocated capacity for the next load.
    pub fn clear(&mut self) {
        self.values.clear();
        self.tiles.clear();
        self.clip_ids.clear();
        self.frame_ticks.clear();
        for value in &mut self.means {
            *value = 0.0;
        }
        for value in &mut self.std_devs {
            *value = 1.0;
        }
        self.normalized = false;
    }

    /// Appends one frame of `clip_id` at `frame_tick`.
    ///
    /// # Errors
    ///
    /// - [`MatchError::AlreadyNormalized`] when the database is already
    ///   normalized; the projection must cover every frame.
    /// - [`MatchError::DimensionMismatch`] when `features` does not match the
    ///   schema dimension.
    /// - [`MatchError::NonFiniteFeature`] for a NaN or infinite component.
    pub fn push_frame(
        &mut self,
        features: FeatureVector,
        clip_id: ClipId,
        frame_tick: Tick,
    ) -> Result<(), MatchError> {
        if self.normalized {
            return Err(MatchError::AlreadyNormalized);
        }
        let dim = self.schema.dim();
        if features.dim() != dim {
            return Err(MatchError::DimensionMismatch {
                expected: dim,
                found: features.dim(),
            });
        }
        let values = features.into_vec();
        for (index, value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(MatchError::NonFiniteFeature { index });
            }
        }
        self.values.extend_from_slice(&values);
        self.clip_ids.push(clip_id);
        self.frame_ticks.push(frame_tick);
        Ok(())
    }

    /// Computes the per-component mean and standard deviation and rewrites every
    /// stored frame into normalized space.
    ///
    /// # Errors
    ///
    /// - [`MatchError::EmptyDatabase`] when there is nothing to normalize.
    /// - [`MatchError::AlreadyNormalized`] when called a second time.
    pub fn normalize(&mut self) -> Result<(), MatchError> {
        if self.normalized {
            return Err(MatchError::AlreadyNormalized);
        }
        let frames = self.len();
        if frames == 0 {
            return Err(MatchError::EmptyDatabase);
        }
        let dim = self.schema.dim();
        let scale = 1.0 / frames as f32;
        for (component, mean) in self.means.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for frame in 0..frames {
                sum += self.values[frame * dim + component];
            }
            *mean = sum * scale;
        }
        for (component, std_dev) in self.std_devs.iter_mut().enumerate() {
            let mean = self.means[component];
            let mut sum = 0.0f32;
            for frame in 0..frames {
                let delta = self.values[frame * dim + component] - mean;
                sum += delta * delta;
            }
            let variance = sum * scale;
            if variance <= CONSTANT_VARIANCE_EPSILON {
                *std_dev = 1.0;
                for frame in 0..frames {
                    self.values[frame * dim + component] = 0.0;
                }
            } else {
                *std_dev = variance.sqrt();
                let inverse = 1.0 / *std_dev;
                for frame in 0..frames {
                    let offset = frame * dim + component;
                    self.values[offset] = (self.values[offset] - mean) * inverse;
                }
            }
        }
        let stride = BLOCK * dim;
        self.tiles.clear();
        self.tiles.reserve(frames.div_ceil(BLOCK) * stride);
        for block in 0..frames.div_ceil(BLOCK) {
            let first = block * BLOCK;
            for component in 0..dim {
                for lane in 0..BLOCK {
                    let value = if first + lane < frames {
                        let offset = (first + lane) * dim + component;
                        self.values[offset] * self.factors[component]
                    } else {
                        0.0
                    };
                    self.tiles.push(value);
                }
            }
        }
        self.normalized = true;
        Ok(())
    }

    /// Per-component means used by normalization; all zeros before it runs.
    pub fn means(&self) -> &[f32] {
        &self.means
    }

    /// Per-component standard deviations used by normalization; all ones before
    /// it runs, and `1.0` for every component pinned as constant.
    pub fn std_devs(&self) -> &[f32] {
        &self.std_devs
    }

    /// The stored feature row of frame `index`, still in raw space before
    /// normalization and in normalized space afterwards.
    pub fn frame_values(&self, index: usize) -> Option<&[f32]> {
        if index >= self.len() {
            return None;
        }
        let dim = self.schema.dim();
        self.values.get(index * dim..(index + 1) * dim)
    }

    /// Clip owning frame `index`.
    pub fn clip_id(&self, index: usize) -> Option<ClipId> {
        self.clip_ids.get(index).copied()
    }

    /// Tick of frame `index`.
    pub fn frame_tick(&self, index: usize) -> Option<Tick> {
        self.frame_ticks.get(index).copied()
    }

    /// Normalizes `query` into `out`, reusing the caller's buffer.
    ///
    /// `out` must be exactly [`MotionDatabase::dim`] long.
    ///
    /// # Errors
    ///
    /// - [`MatchError::NotNormalized`] before [`MotionDatabase::normalize`].
    /// - [`MatchError::DimensionMismatch`] when lengths disagree.
    /// - [`MatchError::NonFiniteQuery`] for a NaN or infinite component.
    pub fn normalize_query_into(
        &self,
        query: &FeatureVector,
        out: &mut [f32],
    ) -> Result<(), MatchError> {
        if !self.normalized {
            return Err(MatchError::NotNormalized);
        }
        let dim = self.schema.dim();
        if query.dim() != dim || out.len() != dim {
            return Err(MatchError::DimensionMismatch {
                expected: dim,
                found: query.dim().min(out.len()),
            });
        }
        for (component, slot) in out.iter_mut().enumerate() {
            let value = query.as_slice()[component];
            if !value.is_finite() {
                return Err(MatchError::NonFiniteQuery { index: component });
            }
            *slot = (value - self.means[component]) / self.std_devs[component];
        }
        Ok(())
    }

    /// Allocates and normalizes a copy of `query`.
    ///
    /// # Errors
    ///
    /// Same as [`MotionDatabase::normalize_query_into`].
    pub fn normalize_query(&self, query: &FeatureVector) -> Result<FeatureVector, MatchError> {
        let mut normalized = FeatureVector::zeros(self.schema.dim());
        self.normalize_query_into(query, normalized.as_mut_slice())?;
        Ok(normalized)
    }

    /// Queries an already normalized vector and returns the single best match.
    ///
    /// This is the allocation-free hot path: the caller keeps one `[f32; 48]`
    /// scratch buffer, refreshes it with
    /// [`MotionDatabase::normalize_query_into`], and calls this.
    ///
    /// # Errors
    ///
    /// - [`MatchError::NotNormalized`] before [`MotionDatabase::normalize`].
    /// - [`MatchError::EmptyDatabase`] with no frames.
    /// - [`MatchError::DimensionMismatch`] when `normalized_query` is not
    ///   [`MotionDatabase::dim`] long.
    /// - [`MatchError::NonFiniteQuery`] for a NaN or infinite component.
    /// - [`MatchError::ZeroNeighbours`], [`MatchError::TooManyNeighbours`],
    ///   [`MatchError::ZeroWindow`], [`MatchError::WindowTooLong`],
    ///   [`MatchError::InvalidAvoidIndex`] for invalid options.
    /// - [`MatchError::NoCandidate`] when every segment is filtered out.
    pub fn query_normalized(
        &self,
        normalized_query: &[f32],
        options: QueryOptions,
    ) -> Result<MatchResult, MatchError> {
        let ranked = self.rank(normalized_query, options)?;
        let single = QueryOptions { k: 1, ..options };
        let results = self.build_results(&ranked, normalized_query, single);
        results.into_iter().next().ok_or(MatchError::NoCandidate)
    }

    /// Normalizes `query`, then returns the single best match.
    ///
    /// # Errors
    ///
    /// Same as [`MotionDatabase::query_normalized`], plus the normalization
    /// errors of [`MotionDatabase::normalize_query_into`].
    pub fn query(
        &self,
        query: &FeatureVector,
        options: QueryOptions,
    ) -> Result<MatchResult, MatchError> {
        if self.is_empty() {
            return Err(MatchError::EmptyDatabase);
        }
        let dim = self.schema.dim();
        let mut scratch = [0.0f32; MAX_FEATURE_DIM];
        let (normalized, _) = scratch.split_at_mut(dim.min(MAX_FEATURE_DIM));
        self.normalize_query_into(query, normalized)?;
        self.query_normalized(normalized, options)
    }

    /// Returns up to `options.k` ranked, non-overlapping matches.
    ///
    /// The `i`-th result's `runner_up_cost` is the `(i + 1)`-th result's cost, so
    /// the last result has `runner_up_cost == None` when the ranking is
    /// exhausted. This allocates one [`Vec`] of results.
    ///
    /// # Errors
    ///
    /// Same as [`MotionDatabase::query`].
    pub fn query_top_k(
        &self,
        query: &FeatureVector,
        options: QueryOptions,
    ) -> Result<Vec<MatchResult>, MatchError> {
        if self.is_empty() {
            return Err(MatchError::EmptyDatabase);
        }
        let dim = self.schema.dim();
        let mut scratch = [0.0f32; MAX_FEATURE_DIM];
        let (normalized, _) = scratch.split_at_mut(dim.min(MAX_FEATURE_DIM));
        self.normalize_query_into(query, normalized)?;
        self.query_top_k_normalized(normalized, options)
    }

    /// Returns up to `options.k` ranked matches for an already normalized query.
    ///
    /// # Errors
    ///
    /// Same as [`MotionDatabase::query_normalized`].
    pub fn query_top_k_normalized(
        &self,
        normalized_query: &[f32],
        options: QueryOptions,
    ) -> Result<Vec<MatchResult>, MatchError> {
        let ranked = self.rank(normalized_query, options)?;
        Ok(self.build_results(&ranked, normalized_query, options))
    }

    /// Validates the inputs, folds the weights into the query and starts the
    /// scan.
    ///
    /// Holding one extra segment is what lets the best result report a
    /// `runner_up_cost` without a second pass.
    fn rank(
        &self,
        normalized_query: &[f32],
        options: QueryOptions,
    ) -> Result<BoundedList<MAX_NEIGHBOURS>, MatchError> {
        let frames = self.len();
        if frames == 0 {
            return Err(MatchError::EmptyDatabase);
        }
        if !self.normalized {
            return Err(MatchError::NotNormalized);
        }
        let dim = self.schema.dim();
        if normalized_query.len() != dim {
            return Err(MatchError::DimensionMismatch {
                expected: dim,
                found: normalized_query.len(),
            });
        }
        for (index, value) in normalized_query.iter().enumerate() {
            if !value.is_finite() {
                return Err(MatchError::NonFiniteQuery { index });
            }
        }
        options.validate(frames)?;
        let mut buffer = [0.0f32; MAX_FEATURE_DIM];
        let (weighted_query, _) = buffer.split_at_mut(dim.min(MAX_FEATURE_DIM));
        self.weight_query_into(normalized_query, weighted_query);
        self.rank_weighted(weighted_query, options)
    }

    /// Multiplies a normalized query by the per-component weight factors.
    fn weight_query_into(&self, normalized_query: &[f32], out: &mut [f32]) {
        for (component, slot) in out.iter_mut().enumerate() {
            *slot = normalized_query[component] * self.factors[component];
        }
    }

    /// Scans the weighted frames once, abandoning candidates as soon as they
    /// cannot beat the accepted worst.
    ///
    /// For `window == 1` overlapping is impossible, so the accepted list is the
    /// exact `k + 1` best segments and every frame is visited once. For longer
    /// windows the scan fills the bounded [`MAX_CANDIDATES`] pool and the
    /// overlap filter runs afterwards.
    fn rank_weighted(
        &self,
        weighted_query: &[f32],
        options: QueryOptions,
    ) -> Result<BoundedList<MAX_NEIGHBOURS>, MatchError> {
        let frames = self.len();
        let window = options.window;
        let wanted = options.k.saturating_add(1).min(MAX_NEIGHBOURS);
        if window == 1 {
            let mut pool: BoundedList<MAX_NEIGHBOURS> = BoundedList::with_limit(wanted);
            self.scan_blocks(weighted_query, options, &mut pool);
            if pool.is_empty() {
                return Err(MatchError::NoCandidate);
            }
            return Ok(pool);
        }
        let mut pool: BoundedList<MAX_CANDIDATES> = BoundedList::with_limit(MAX_CANDIDATES);
        for start in 0..=frames - window {
            if !self.segment_is_contiguous(start, window) {
                continue;
            }
            if let Some(avoid) = options.avoid_index
                && start <= avoid
                && avoid < start + window
            {
                continue;
            }
            let Some(raw) = self.segment_sum(start, window, weighted_query, pool.threshold())
            else {
                continue;
            };
            pool.push_sorted(self.segment_key(start, window, raw));
        }
        let mut ranked: BoundedList<MAX_NEIGHBOURS> = BoundedList::with_limit(wanted);
        for slot in 0..pool.len() {
            if ranked.len() >= wanted {
                break;
            }
            let Some(key) = pool.get(slot) else {
                break;
            };
            if !ranked.overlaps(key.start, key.len) {
                ranked.push_sorted(key);
            }
        }
        if ranked.is_empty() {
            return Err(MatchError::NoCandidate);
        }
        Ok(ranked)
    }

    /// Sum of squared differences over `start..start + len` in weighted space,
    /// or `None` as soon as the running sum passes `threshold`.
    ///
    /// Every term is a square, so a sum that already passed the threshold can
    /// only grow: abandoning cannot skip a candidate that would have ranked.
    fn segment_sum(
        &self,
        start: usize,
        len: usize,
        weighted_query: &[f32],
        threshold: f32,
    ) -> Option<f32> {
        if len == 1 {
            return self.frame_sum(start, weighted_query, threshold);
        }
        let mut total = 0.0f32;
        for index in start..start + len {
            let sum = self.frame_sum(index, weighted_query, threshold - total)?;
            total += sum;
        }
        Some(total)
    }

    /// Scans the tiled frames block by block, abandoning a tile as soon as no
    /// lane in it can still beat the accepted worst.
    ///
    /// This is the `window == 1` hot path. Every frame is visited exactly once
    /// and a frame is never dropped early, so the pool ends up holding the exact
    /// `k + 1` cheapest frames; only a whole tile whose every lane already
    /// exceeds the threshold is skipped, which cannot hide a cheaper frame
    /// because the running sums only grow.
    ///
    /// The lane loop is elementwise (`partial[lane] += delta * delta` over a
    /// stride-one slice of one component), which is the shape LLVM can vectorize
    /// into [`BLOCK`] wide lane arithmetic; a single reduction chain over the
    /// components is not. Components are walked in groups of eight between
    /// threshold checks so the sixteen lane accumulators stay in registers
    /// across a group, and only a group boundary can drop the whole tile.
    fn scan_blocks(
        &self,
        weighted_query: &[f32],
        options: QueryOptions,
        pool: &mut BoundedList<MAX_NEIGHBOURS>,
    ) {
        let dim = self.schema.dim();
        let frames = self.len();
        let stride = BLOCK * dim;
        let avoid = options.avoid_index;
        for block in 0..frames.div_ceil(BLOCK) {
            let first = block * BLOCK;
            let lanes = (frames - first).min(BLOCK);
            let threshold = pool.threshold();
            let base = block * stride;
            let tile = &self.tiles[base..base + stride];
            let mut partial = [0.0f32; BLOCK];
            let mut chunks = tile.chunks_exact(BLOCK);
            let mut component = 0usize;
            // `ChunksExact::is_empty` is still unstable, so compare the length.
            'scan: while component < dim && chunks.len() > 0 {
                for chunk in chunks.by_ref().take(8) {
                    let query = weighted_query[component];
                    for lane in 0..BLOCK {
                        let delta = query - chunk[lane];
                        partial[lane] += delta * delta;
                    }
                    component += 1;
                }
                if threshold.is_finite() && !partial.iter().any(|value| *value <= threshold) {
                    break 'scan;
                }
            }
            for (lane, value) in partial.iter().take(lanes).enumerate() {
                let index = first + lane;
                if avoid == Some(index) || *value > threshold {
                    continue;
                }
                pool.push_sorted(self.segment_key(index, 1, *value));
            }
        }
    }

    /// Sum of squared differences for one frame, reading the row-major
    /// `z`-scores and applying `sqrt(weight)` per component.
    ///
    /// Only the long-window and debug paths use this; the `window == 1` hot path
    /// reads the pre-weighted tiles instead.
    #[inline]
    fn frame_sum(&self, index: usize, weighted_query: &[f32], budget: f32) -> Option<f32> {
        let dim = self.schema.dim();
        let row = &self.values[index * dim..(index + 1) * dim];
        let mut total = 0.0f32;
        let mut offset = 0usize;
        while offset < dim {
            let end = (offset + 4).min(dim);
            for component in offset..end {
                let frame = row[component] * self.factors[component];
                let delta = weighted_query[component] - frame;
                total += delta * delta;
            }
            if total > budget {
                return None;
            }
            offset = end;
        }
        Some(total)
    }

    /// Builds the ranked entry for a segment from its raw weighted sum.
    fn segment_key(&self, start: usize, len: usize, raw: f32) -> SegmentKey {
        SegmentKey {
            start,
            len,
            clip_id: self.clip_ids[start],
            frame_tick: self.frame_ticks[start],
            cost: raw / len as f32,
            raw,
        }
    }

    /// Turns the ranking into results, recomputing the breakdown for debug mode.
    fn build_results(
        &self,
        ranked: &BoundedList<MAX_NEIGHBOURS>,
        normalized_query: &[f32],
        options: QueryOptions,
    ) -> Vec<MatchResult> {
        let count = ranked.len().min(options.k);
        let mut results = Vec::with_capacity(count);
        let mut buffer = [0.0f32; MAX_FEATURE_DIM];
        let dim = self.schema.dim();
        let (weighted_query, _) = buffer.split_at_mut(dim.min(MAX_FEATURE_DIM));
        self.weight_query_into(normalized_query, weighted_query);
        for slot in 0..count {
            let Some(key) = ranked.get(slot) else {
                break;
            };
            let breakdown = if options.debug {
                Some(self.breakdown(key.start, key.len, weighted_query))
            } else {
                None
            };
            let runner_up_cost = ranked.get(slot + 1).map(|next| next.cost);
            results.push(MatchResult {
                clip_id: key.clip_id,
                frame_tick: key.frame_tick,
                frame_index: key.start,
                window: key.len,
                cost: key.cost,
                runner_up_cost,
                breakdown,
            });
        }
        results
    }

    /// Per-feature split of the cost of `start..start + len`, in weighted space.
    fn breakdown(&self, start: usize, len: usize, weighted_query: &[f32]) -> CostBreakdown {
        let mut scratch = [0.0f32; MAX_FEATURE_DIM];
        let features = self.schema.len().min(MAX_FEATURE_DIM);
        let (slot, _) = scratch.split_at_mut(features);
        let total = self.segment_cost(start, len, weighted_query, slot);
        CostBreakdown::new(slot.to_vec(), total)
    }

    /// Returns `true` when `start..start + len` never leaves one clip and its
    /// ticks strictly increase.
    fn segment_is_contiguous(&self, start: usize, len: usize) -> bool {
        let clip = self.clip_ids[start];
        let mut previous = self.frame_ticks[start].raw();
        for index in start + 1..start + len {
            if self.clip_ids[index] != clip {
                return false;
            }
            let tick = self.frame_ticks[index].raw();
            if tick <= previous {
                return false;
            }
            previous = tick;
        }
        true
    }

    /// Mean per-frame cost of `start..start + len`, without early abandoning.
    ///
    /// `out` receives the per-feature contributions, averaged over the segment.
    /// This is the debug path; the hot path uses [`MotionDatabase::frame_sum`].
    fn segment_cost(
        &self,
        start: usize,
        len: usize,
        weighted_query: &[f32],
        out: &mut [f32],
    ) -> f32 {
        out.fill(0.0);
        let mut total = 0.0f32;
        for index in start..start + len {
            total += self.frame_cost(index, weighted_query, out);
        }
        let inverse = 1.0 / len as f32;
        for value in out.iter_mut() {
            *value *= inverse;
        }
        total * inverse
    }

    /// Weighted squared L2 cost of one frame, adding each feature's
    /// contribution into `out`.
    ///
    /// A feature with weight `0.0` has a zero factor, so it contributes exactly
    /// `0.0` and cannot influence the ranking. This debug path reads the
    /// row-major `z`-scores and applies `sqrt(weight)` per component; the hot
    /// scan reads the pre-weighted tiles instead.
    fn frame_cost(&self, index: usize, weighted_query: &[f32], out: &mut [f32]) -> f32 {
        let dim = self.schema.dim();
        let row = &self.values[index * dim..(index + 1) * dim];
        let mut total = 0.0f32;
        let mut offset = 0usize;
        for (feature, descriptor) in self.schema.descriptors().iter().enumerate() {
            let width = descriptor.dimension();
            let query_part = &weighted_query[offset..offset + width];
            let row_part = &row[offset..offset + width];
            let factor_part = &self.factors[offset..offset + width];
            let mut contribution = 0.0f32;
            for ((query_value, frame_value), factor) in query_part
                .iter()
                .zip(row_part.iter())
                .zip(factor_part.iter())
            {
                let delta = query_value - frame_value * factor;
                contribution += delta * delta;
            }
            total += contribution;
            if let Some(slot) = out.get_mut(feature) {
                *slot += contribution;
            }
            offset += width;
        }
        total
    }
}

/// One ranked candidate segment.
#[derive(Clone, Copy, Debug)]
struct SegmentKey {
    start: usize,
    len: usize,
    clip_id: ClipId,
    frame_tick: Tick,
    cost: f32,
    /// Un-divided weighted sum, used as the exact early-abandon threshold.
    raw: f32,
}

impl SegmentKey {
    /// The documented order: cost, then smallest clip, then smallest tick, then
    /// smallest index.
    fn is_better_than(&self, other: &Self) -> bool {
        match self.cost.total_cmp(&other.cost) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => {
                let clip = self.clip_id.get();
                let other_clip = other.clip_id.get();
                if clip != other_clip {
                    return clip < other_clip;
                }
                let tick = self.frame_tick.raw();
                let other_tick = other.frame_tick.raw();
                if tick != other_tick {
                    return tick < other_tick;
                }
                self.start < other.start
            }
        }
    }
}

/// A fixed-capacity list of candidate segments kept in rank order.
///
/// `limit` is the number of entries actually kept, which is `k + 1` for the
/// heap-like `window == 1` scan and [`MAX_CANDIDATES`] for the overlap pool.
#[derive(Clone, Copy, Debug)]
struct BoundedList<const N: usize> {
    keys: [Option<SegmentKey>; N],
    len: usize,
    limit: usize,
}

impl<const N: usize> BoundedList<N> {
    fn with_limit(limit: usize) -> Self {
        Self {
            keys: [None; N],
            len: 0,
            limit: limit.min(N),
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn get(&self, slot: usize) -> Option<SegmentKey> {
        if slot >= self.len {
            return None;
        }
        self.keys[slot]
    }

    /// The raw sum a candidate must beat to enter the list.
    ///
    /// Infinite until the list is full, which makes the first `limit`
    /// candidates free of any comparison overhead.
    fn threshold(&self) -> f32 {
        if self.len < self.limit {
            return f32::INFINITY;
        }
        match self.keys[self.limit - 1] {
            Some(key) => key.raw,
            None => f32::INFINITY,
        }
    }

    /// Inserts `key` in rank order, dropping the worst entry at capacity.
    ///
    /// The full list is checked against its worst entry first: most candidates
    /// lose that comparison, so they cost one compare instead of a shift.
    fn push_sorted(&mut self, key: SegmentKey) {
        if self.limit == 0 {
            return;
        }
        if self.len == self.limit
            && let Some(worst) = self.keys[self.limit - 1]
            && !key.is_better_than(&worst)
        {
            return;
        }
        let mut position = 0usize;
        while position < self.len {
            let Some(existing) = self.keys[position] else {
                break;
            };
            if key.is_better_than(&existing) {
                break;
            }
            position += 1;
        }
        if position >= self.limit {
            return;
        }
        let mut index = self.limit - 1;
        while index > position {
            self.keys[index] = self.keys[index - 1];
            index -= 1;
        }
        self.keys[position] = Some(key);
        self.len = (self.len + 1).min(self.limit);
    }

    /// Returns `true` when `start..start + len` intersects an already listed
    /// segment. Non-overlap is what makes the ranking usable as a set of
    /// distinct candidates rather than copies of one frame.
    fn overlaps(&self, start: usize, len: usize) -> bool {
        for slot in 0..self.len {
            if let Some(key) = self.keys[slot]
                && start < key.start + key.len
                && key.start < start + len
            {
                return true;
            }
        }
        false
    }
}
