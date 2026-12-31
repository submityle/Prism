//! Sampling, percentiles and the black-box wrapper every measurement uses.
//!
//! The report's contract is *median and p99 over at least 300 samples after
//! warm-up* (design §17 PERF-11), so this module owns exactly that shape:
//! [`sample_calls`] times one call at a time and returns the raw durations,
//! and [`summarize`] turns them into a [`Summary`].
//!
//! Timings are `f64` seconds. Keeping the unit explicit in the type name (and
//! converting only when formatting) is what stops a microsecond value from
//! being compared against a millisecond budget.

use std::time::Instant;

pub use std::hint::black_box;

/// Median and tail statistics of one measurement series, in seconds.
///
/// `p99` is the nearest-rank 99th percentile, not an interpolated one, so it
/// always names a sample that was actually taken.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    /// Number of samples the series held.
    pub count: usize,
    /// Middle sample (the lower of the two middles for an even count).
    pub median: f64,
    /// Nearest-rank 99th percentile.
    pub p99: f64,
    /// Smallest sample.
    pub min: f64,
    /// Largest sample.
    pub max: f64,
}

impl Summary {
    /// Median in microseconds.
    #[must_use]
    pub fn median_us(self) -> f64 {
        self.median * 1.0e6
    }

    /// 99th percentile in microseconds.
    #[must_use]
    pub fn p99_us(self) -> f64 {
        self.p99 * 1.0e6
    }

    /// Median in nanoseconds.
    #[must_use]
    pub fn median_ns(self) -> f64 {
        self.median * 1.0e9
    }

    /// 99th percentile in nanoseconds.
    #[must_use]
    pub fn p99_ns(self) -> f64 {
        self.p99 * 1.0e9
    }

    /// `p99 / median`, the spread ratio PERF-11 bounds at `1.5`.
    ///
    /// Returns `0.0` for an all-zero series instead of a `NaN`.
    #[must_use]
    pub fn spread(self) -> f64 {
        if self.median > 0.0 {
            self.p99 / self.median
        } else {
            0.0
        }
    }
}

/// Sorts `samples` in place and summarizes them.
///
/// # Panics
///
/// Panics when `samples` is empty: a summary of nothing is not a measurement,
/// and silently returning zeros would let a broken harness pass a budget.
#[must_use]
pub fn summarize(samples: &mut [f64]) -> Summary {
    assert!(!samples.is_empty(), "cannot summarize zero samples");
    samples.sort_by(f64::total_cmp);
    let count = samples.len();
    let median = samples[(count - 1) / 2];
    let rank = (count * 99).div_ceil(100).max(1);
    let p99 = samples[rank - 1];
    Summary {
        count,
        median,
        p99,
        min: samples[0],
        max: samples[count - 1],
    }
}

/// Warms up for `warmup` calls, then times `samples` calls one at a time.
///
/// Returns one duration in seconds per timed call, in call order. The closure
/// receives the call index (after the warm-up offset has been applied), which
/// is how the per-frame metrics advance their tick.
pub fn sample_calls<F>(warmup: usize, samples: usize, mut call: F) -> Vec<f64>
where
    F: FnMut(usize),
{
    assert!(samples > 0, "a measurement needs at least one sample");
    for index in 0..warmup {
        call(index);
    }
    let mut durations = Vec::with_capacity(samples);
    for index in 0..samples {
        let start = Instant::now();
        call(warmup + index);
        durations.push(start.elapsed().as_secs_f64());
    }
    durations
}

/// Times `iterations` back-to-back calls and returns the mean seconds per call.
///
/// Used for the nanosecond-scale solvers, where a single call is far below the
/// clock's resolution and per-call timing would measure the clock, not the
/// code.
///
/// The closure receives the call index so a caller can vary its inputs. That is
/// not cosmetic: a solver called with identical arguments in a loop is
/// loop-invariant, and the optimiser is entitled to hoist the whole of it out
/// and time an empty loop body. Varying an input makes every call real work.
pub fn sample_mean<F>(warmup: usize, iterations: usize, mut call: F) -> f64
where
    F: FnMut(usize),
{
    assert!(iterations > 0, "a measurement needs at least one iteration");
    for index in 0..warmup {
        call(index);
    }
    let start = Instant::now();
    for index in 0..iterations {
        call(warmup + index);
    }
    start.elapsed().as_secs_f64() / iterations as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_uses_nearest_rank() {
        let mut samples: Vec<f64> = (1..=100).map(f64::from).collect();
        let summary = summarize(&mut samples);
        assert_eq!(summary.count, 100);
        assert_eq!(summary.median, 50.0);
        assert_eq!(summary.p99, 99.0);
        assert_eq!(summary.min, 1.0);
        assert_eq!(summary.max, 100.0);
    }

    #[test]
    fn single_sample_series_is_its_own_percentiles() {
        let summary = summarize(&mut [0.5]);
        assert_eq!(summary.median, 0.5);
        assert_eq!(summary.p99, 0.5);
        assert!((summary.spread() - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn sample_calls_reports_call_order_indices() {
        let mut seen = Vec::new();
        let durations = sample_calls(2, 3, |index| seen.push(index));
        assert_eq!(seen, vec![0, 1, 2, 3, 4]);
        assert_eq!(durations.len(), 3);
    }

    #[test]
    fn sample_mean_is_a_mean() {
        let mut counter = 0_u32;
        let seen = std::cell::RefCell::new(Vec::new());
        let mean = sample_mean(1, 10, |index| {
            counter += 1;
            seen.borrow_mut().push(index);
        });
        assert_eq!(counter, 11);
        assert_eq!(seen.into_inner(), (0..11).collect::<Vec<_>>());
        assert!(mean >= 0.0);
    }
}
