//! Query options, match results and per-feature cost breakdowns.

use prism_anim_core::{ClipId, Tick};

use crate::error::MatchError;

/// Largest number of ranked neighbours one query may return.
///
/// The design budget is `k = 8` for a `0.15 ms` per-character query (§15.5).
/// A larger `k` is rejected instead of silently truncated, because a truncated
/// neighbour list changes the tie-break set.
pub const MAX_NEIGHBOURS: usize = 8;

/// Tuning knobs for [`MotionDatabase::query`](crate::MotionDatabase::query).
///
/// The defaults are the plain motion-matching lookup: the single best frame,
/// no avoided frame, no debug breakdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryOptions {
    /// Number of ranked, non-overlapping matches to return; at least `1`.
    pub k: usize,
    /// Segment length in database frames that a match must cover; at least `1`.
    pub window: usize,
    /// Frame index to exclude, normally the frame that is playing right now.
    pub avoid_index: Option<usize>,
    /// Also compute a [`CostBreakdown`] for every returned match.
    pub debug: bool,
}

impl Default for QueryOptions {
    fn default() -> Self {
        Self {
            k: 1,
            window: 1,
            avoid_index: None,
            debug: false,
        }
    }
}

impl QueryOptions {
    /// The default options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the number of ranked matches.
    #[must_use]
    pub const fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Sets the contiguous segment length a match must cover.
    #[must_use]
    pub const fn with_window(mut self, window: usize) -> Self {
        self.window = window;
        self
    }

    /// Excludes one frame index from matching.
    #[must_use]
    pub const fn with_avoid_index(mut self, index: usize) -> Self {
        self.avoid_index = Some(index);
        self
    }

    /// Enables the per-feature [`CostBreakdown`] on results.
    #[must_use]
    pub const fn with_debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
    }

    /// Validates the options against a database holding `frames` frames.
    ///
    /// # Errors
    ///
    /// - [`MatchError::ZeroNeighbours`] when `k == 0`.
    /// - [`MatchError::TooManyNeighbours`] when `k > `[`MAX_NEIGHBOURS`].
    /// - [`MatchError::ZeroWindow`] when `window == 0`.
    /// - [`MatchError::WindowTooLong`] when `window > frames`.
    /// - [`MatchError::InvalidAvoidIndex`] when `avoid_index >= frames`.
    pub fn validate(self, frames: usize) -> Result<(), MatchError> {
        if self.k == 0 {
            return Err(MatchError::ZeroNeighbours);
        }
        if self.k > MAX_NEIGHBOURS {
            return Err(MatchError::TooManyNeighbours {
                requested: self.k,
                max: MAX_NEIGHBOURS,
            });
        }
        if self.window == 0 {
            return Err(MatchError::ZeroWindow);
        }
        if self.window > frames {
            return Err(MatchError::WindowTooLong {
                window: self.window,
                frames,
            });
        }
        if let Some(index) = self.avoid_index
            && index >= frames
        {
            return Err(MatchError::InvalidAvoidIndex { index, frames });
        }
        Ok(())
    }
}

/// One match: the clip frame to play and what it cost.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchResult {
    /// Clip owning the matched segment.
    pub clip_id: ClipId,
    /// Tick of the segment's first frame.
    pub frame_tick: Tick,
    /// Database index of the segment's first frame.
    pub frame_index: usize,
    /// Segment length in frames, equal to the requested window.
    pub window: usize,
    /// Mean per-frame cost of the segment, in normalized space.
    pub cost: f32,
    /// Cost of the next-ranked non-overlapping match, when one exists.
    pub runner_up_cost: Option<f32>,
    /// Per-feature cost split, present only in debug mode.
    pub breakdown: Option<CostBreakdown>,
}

/// Per-feature split of a match's cost.
///
/// `per_feature[i]` is feature `i`'s weighted contribution, averaged over the
/// match's frames. The entries sum to [`CostBreakdown::total`] (up to `f32`
/// rounding), which is how a test can prove which feature drove a decision.
#[derive(Clone, Debug, PartialEq)]
pub struct CostBreakdown {
    per_feature: Vec<f32>,
    total: f32,
}

impl CostBreakdown {
    /// Builds a breakdown from per-feature contributions and its total.
    pub fn new(per_feature: Vec<f32>, total: f32) -> Self {
        Self { per_feature, total }
    }

    /// Contributions in schema declaration order.
    pub fn per_feature(&self) -> &[f32] {
        &self.per_feature
    }

    /// Contribution of feature `index`.
    pub fn contribution(&self, index: usize) -> Option<f32> {
        self.per_feature.get(index).copied()
    }

    /// Number of features in the breakdown.
    pub fn len(&self) -> usize {
        self.per_feature.len()
    }

    /// Returns `true` when the breakdown names no feature.
    pub fn is_empty(&self) -> bool {
        self.per_feature.is_empty()
    }

    /// Total cost, which equals the owning match's cost.
    pub fn total(&self) -> f32 {
        self.total
    }

    /// Index of the largest contribution; ties go to the smaller index.
    ///
    /// Returns `None` only for an empty breakdown. A weight-`0` feature
    /// contributes exactly `0.0`, so it can never be reported as dominant
    /// while another feature is positive.
    pub fn dominant_feature(&self) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (index, value) in self.per_feature.iter().enumerate() {
            match best {
                None => best = Some((index, *value)),
                Some((_, current)) if value.total_cmp(&current).is_gt() => {
                    best = Some((index, *value));
                }
                _ => {}
            }
        }
        best.map(|(index, _)| index)
    }

    /// Sum of the per-feature contributions.
    pub fn sum(&self) -> f32 {
        let mut total = 0.0f32;
        for value in &self.per_feature {
            total += *value;
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_the_plain_lookup() {
        let options = QueryOptions::default();
        assert_eq!(options.k, 1);
        assert_eq!(options.window, 1);
        assert_eq!(options.avoid_index, None);
        assert!(!options.debug);
        assert!(options.validate(1).is_ok());
    }

    #[test]
    fn dominant_feature_prefers_large_then_low_index() {
        let breakdown = CostBreakdown::new(vec![0.5, 2.0, 2.0], 4.5);
        assert_eq!(breakdown.dominant_feature(), Some(1));
        assert_eq!(breakdown.sum(), 4.5);
        assert_eq!(CostBreakdown::new(Vec::new(), 0.0).dominant_feature(), None);
    }

    #[test]
    fn builders_round_trip() {
        let options = QueryOptions::new()
            .with_k(4)
            .with_window(3)
            .with_avoid_index(7)
            .with_debug(true);
        assert_eq!(options.k, 4);
        assert_eq!(options.window, 3);
        assert_eq!(options.avoid_index, Some(7));
        assert!(options.debug);
        assert_eq!(options.validate(64), Ok(()));
    }
}
