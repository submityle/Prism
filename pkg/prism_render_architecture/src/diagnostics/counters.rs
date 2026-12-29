//! Sliding-window frame-pacing statistics.
//!
//! Frame pacing is judged over a *window*, not a single frame: one long frame
//! is noise, a rising `p95` over the last few hundred frames is a real
//! regression. This module keeps the most recent [`FrameCounters`] samples in a
//! fixed-capacity ring and folds them into average / peak / `p95` aggregates
//! for `CPU` frame time, `GPU` frame time, and `GPU` memory residency.
//!
//! The `p95` is computed with in-place selection (no external dependency),
//! taking the exact nearest-rank sample without fully sorting the window.
//! `f32` inputs are handled `NaN`-safely: non-finite timing samples are dropped
//! from the timing aggregates rather than poisoning them, and an all-non-finite
//! (or empty) window yields a zeroed aggregate.

use alloc::vec::Vec;
use core::time::Duration;

use super::FrameCounters;

/// Average / peak / `p95` aggregate of an `f32` quantity over the window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aggregate {
    /// Number of finite measurements included in this aggregate.
    pub sample_count: usize,
    /// Arithmetic mean of the finite samples.
    pub average: f32,
    /// Largest finite sample.
    pub peak: f32,
    /// Nearest-rank 95th-percentile finite sample.
    pub p95: f32,
}

impl Aggregate {
    /// The zeroed aggregate returned for an empty / all-non-finite input.
    pub const ZERO: Self = Self {
        sample_count: 0,
        average: 0.0,
        peak: 0.0,
        p95: 0.0,
    };
}

impl Default for Aggregate {
    fn default() -> Self {
        Self::ZERO
    }
}

/// Average / peak / `p95` aggregate of a `u64` quantity over the window.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MemoryAggregate {
    /// Number of measurements included in this aggregate.
    pub sample_count: usize,
    /// Arithmetic mean (integer, truncated toward zero).
    pub average: u64,
    /// Largest sample.
    pub peak: u64,
    /// Nearest-rank 95th-percentile sample.
    pub p95: u64,
}

impl MemoryAggregate {
    /// The zeroed aggregate returned for an empty window.
    pub const ZERO: Self = Self {
        sample_count: 0,
        average: 0,
        peak: 0,
        p95: 0,
    };
}

/// One CPU-observed latency sample from a native render submission.
///
/// All latency values are measured by the CPU. `cpu_completion` is the
/// elapsed CPU-observed interval from queue submission until the backend's
/// completion notification; it is not GPU execution time. `None` means that
/// the corresponding measurement was not supplied and is excluded from its
/// percentile aggregate rather than treated as zero.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NativeLatencySample {
    /// Monotonic frame or submission identifier supplied by the caller.
    pub frame_index: u64,
    /// CPU wall-clock interval for the native render attempt.
    pub cpu_wall: Option<Duration>,
    /// CPU time spent recording the native graph or command buffers.
    pub cpu_record: Option<Duration>,
    /// CPU time spent in the native queue submission call.
    pub cpu_submit: Option<Duration>,
    /// CPU-observed interval from submission until completion notification.
    pub cpu_completion: Option<Duration>,
}

impl NativeLatencySample {
    /// Creates a sample while preserving unavailable measurements as `None`.
    #[must_use]
    pub const fn new(
        frame_index: u64,
        cpu_wall: Option<Duration>,
        cpu_record: Option<Duration>,
        cpu_submit: Option<Duration>,
        cpu_completion: Option<Duration>,
    ) -> Self {
        Self {
            frame_index,
            cpu_wall,
            cpu_record,
            cpu_submit,
            cpu_completion,
        }
    }
}

/// Exact nearest-rank P50/P95/P99 values for one latency stream.
///
/// Values retain [`Duration`] precision so percentile selection does not
/// depend on floating-point conversion or platform formatting. An empty
/// aggregate has a zero sample count and zero durations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LatencyAggregate {
    /// Number of supplied measurements in this stream.
    pub sample_count: usize,
    /// Nearest-rank 50th-percentile latency.
    pub p50: Duration,
    /// Nearest-rank 95th-percentile latency.
    pub p95: Duration,
    /// Nearest-rank 99th-percentile latency.
    pub p99: Duration,
}

impl LatencyAggregate {
    /// The zeroed aggregate returned when a stream has no measurements.
    pub const ZERO: Self = Self {
        sample_count: 0,
        p50: Duration::ZERO,
        p95: Duration::ZERO,
        p99: Duration::ZERO,
    };

    /// Returns the P50 value in milliseconds for diagnostics presentation.
    #[must_use]
    pub fn p50_ms(self) -> f64 {
        self.p50.as_secs_f64() * 1_000.0
    }

    /// Returns the P95 value in milliseconds for diagnostics presentation.
    #[must_use]
    pub fn p95_ms(self) -> f64 {
        self.p95.as_secs_f64() * 1_000.0
    }

    /// Returns the P99 value in milliseconds for diagnostics presentation.
    #[must_use]
    pub fn p99_ms(self) -> f64 {
        self.p99.as_secs_f64() * 1_000.0
    }
}

impl Default for LatencyAggregate {
    fn default() -> Self {
        Self::ZERO
    }
}

/// CPU latency percentiles for the native render submission path.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NativeLatencyStats {
    /// End-to-end CPU wall interval supplied for the native render attempt.
    pub cpu_wall: LatencyAggregate,
    /// CPU command recording latency.
    pub cpu_record: LatencyAggregate,
    /// CPU queue submission latency.
    pub cpu_submit: LatencyAggregate,
    /// CPU-observed submission-to-completion latency.
    pub cpu_completion: LatencyAggregate,
}

impl NativeLatencyStats {
    /// The empty native latency result.
    pub const EMPTY: Self = Self {
        cpu_wall: LatencyAggregate::ZERO,
        cpu_record: LatencyAggregate::ZERO,
        cpu_submit: LatencyAggregate::ZERO,
        cpu_completion: LatencyAggregate::ZERO,
    };
}

const fn nearest_rank_index(n: usize, percentile: u8) -> usize {
    // Nearest-rank uses rank=ceil(percentile*n/100), converted to zero-based.
    if n == 0 {
        return 0;
    }
    let mut rank = ((n as u128 * percentile as u128) + 99) / 100;
    if rank == 0 {
        rank = 1;
    }
    (rank - 1) as usize
}

fn aggregate_latency(mut values: Vec<Duration>) -> LatencyAggregate {
    let n = values.len();
    if n == 0 {
        return LatencyAggregate::ZERO;
    }

    let p50_index = nearest_rank_index(n, 50);
    let (_, p50, _) = values.select_nth_unstable(p50_index);
    let p50 = *p50;
    let p95_index = nearest_rank_index(n, 95);
    let (_, p95, _) = values.select_nth_unstable(p95_index);
    let p95 = *p95;
    let p99_index = nearest_rank_index(n, 99);
    let (_, p99, _) = values.select_nth_unstable(p99_index);

    LatencyAggregate {
        sample_count: n,
        p50,
        p95,
        p99: *p99,
    }
}

/// Fixed-capacity sliding window for native CPU submission/completion samples.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeLatencyWindow {
    capacity: usize,
    samples: Vec<NativeLatencySample>,
    head: usize,
    recorded: u64,
}

impl Default for NativeLatencyWindow {
    fn default() -> Self {
        Self::new(240)
    }
}

impl NativeLatencyWindow {
    /// Creates an empty window retaining up to `capacity` samples.
    ///
    /// A zero capacity is clamped to one so a caller cannot accidentally
    /// disable evidence collection by passing an uninitialized setting.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            samples: Vec::with_capacity(capacity),
            head: 0,
            recorded: 0,
        }
    }

    /// Maximum number of samples retained.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of samples currently retained.
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` when the window has no samples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Lifetime number of pushed samples, including samples evicted by overflow.
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.recorded
    }

    /// Pushes a sample, evicting the oldest sample when the window is full.
    pub fn push(&mut self, sample: NativeLatencySample) {
        if self.samples.len() < self.capacity {
            self.samples.push(sample);
        } else {
            self.samples[self.head] = sample;
            self.head = (self.head + 1) % self.capacity;
        }
        self.recorded = self.recorded.saturating_add(1);
    }

    /// Iterates retained samples oldest-first.
    pub fn iter(&self) -> impl Iterator<Item = &NativeLatencySample> + '_ {
        let len = self.samples.len();
        let head = self.head;
        let capacity = self.capacity;
        (0..len).map(move |i| &self.samples[(head + i) % capacity])
    }

    /// Attaches a completion latency to the newest retained sample with the
    /// supplied frame index. Returns `false` when that sample is no longer in
    /// the window or was never submitted.
    pub fn record_completion(&mut self, frame_index: u64, latency: Duration) -> bool {
        let len = self.samples.len();
        for offset in (0..len).rev() {
            let index = (self.head + offset) % self.capacity;
            if self.samples[index].frame_index == frame_index {
                self.samples[index].cpu_completion = Some(latency);
                return true;
            }
        }
        false
    }

    /// Attaches CPU record and submit timings to the newest retained sample.
    ///
    /// The render app publishes these timings after the native schedule
    /// returns, so they belong to the same sample as the measured CPU wall
    /// interval. Missing values remain unavailable.
    pub fn record_latest_cpu_phases(
        &mut self,
        cpu_record: Option<Duration>,
        cpu_submit: Option<Duration>,
    ) -> bool {
        let len = self.samples.len();
        let Some(offset) = len.checked_sub(1) else {
            return false;
        };
        let index = (self.head + offset) % self.capacity;
        if cpu_record.is_some() {
            self.samples[index].cpu_record = cpu_record;
        }
        if cpu_submit.is_some() {
            self.samples[index].cpu_submit = cpu_submit;
        }
        true
    }

    /// Folds retained samples into exact nearest-rank latency percentiles.
    #[must_use]
    pub fn stats(&self) -> NativeLatencyStats {
        let mut cpu_wall = Vec::new();
        let mut cpu_record = Vec::new();
        let mut cpu_submit = Vec::new();
        let mut cpu_completion = Vec::new();
        for sample in self.iter() {
            if let Some(value) = sample.cpu_wall {
                cpu_wall.push(value);
            }
            if let Some(value) = sample.cpu_record {
                cpu_record.push(value);
            }
            if let Some(value) = sample.cpu_submit {
                cpu_submit.push(value);
            }
            if let Some(value) = sample.cpu_completion {
                cpu_completion.push(value);
            }
        }
        NativeLatencyStats {
            cpu_wall: aggregate_latency(cpu_wall),
            cpu_record: aggregate_latency(cpu_record),
            cpu_submit: aggregate_latency(cpu_submit),
            cpu_completion: aggregate_latency(cpu_completion),
        }
    }

    /// Removes retained samples while preserving the lifetime counter.
    pub fn clear(&mut self) {
        self.samples.clear();
        self.head = 0;
    }
}

/// The folded statistics of a [`FrameWindow`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameStats {
    /// Number of samples the window held when folded.
    pub sample_count: usize,
    /// `CPU` frame-time aggregate in milliseconds.
    pub cpu_frame_ms: Aggregate,
    /// `GPU` frame-time aggregate in milliseconds.
    pub gpu_frame_ms: Aggregate,
    /// `GPU` resident-memory aggregate in bytes.
    pub gpu_memory_bytes: MemoryAggregate,
}

impl FrameStats {
    /// The stats of an empty window: zero samples, zeroed aggregates.
    pub const EMPTY: Self = Self {
        sample_count: 0,
        cpu_frame_ms: Aggregate::ZERO,
        gpu_frame_ms: Aggregate::ZERO,
        gpu_memory_bytes: MemoryAggregate::ZERO,
    };
}

impl Default for FrameStats {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Nearest-rank index for the 95th percentile of `n` sorted samples.
///
/// Uses the exact nearest-rank definition `ceil(0.95 * n) - 1` after converting
/// the one-based rank to a zero-based index. For `n == 1` this is `0`.
#[must_use]
const fn p95_index(n: usize) -> usize {
    nearest_rank_index(n, 95)
}

/// Folds a set of finite `f32` samples into an [`Aggregate`].
///
/// The caller passes only finite values (non-finite samples are dropped
/// upstream); an empty slice yields [`Aggregate::ZERO`].
fn aggregate_f32(mut values: Vec<f32>) -> Aggregate {
    let n = values.len();
    if n == 0 {
        return Aggregate::ZERO;
    }
    let sum: f32 = values.iter().copied().sum();
    let average = sum / n as f32;
    // `total_cmp` gives a total order; values are finite. Selection avoids
    // sorting samples that are not needed for the result.
    let peak = values.iter().copied().max_by(f32::total_cmp).unwrap_or(0.0);
    let (_, p95, _) = values.select_nth_unstable_by(p95_index(n), f32::total_cmp);
    Aggregate {
        sample_count: n,
        average,
        peak,
        p95: *p95,
    }
}

/// Folds `u64` samples into a [`MemoryAggregate`]; empty yields
/// [`MemoryAggregate::ZERO`].
fn aggregate_u64(mut values: Vec<u64>) -> MemoryAggregate {
    let n = values.len();
    if n == 0 {
        return MemoryAggregate::ZERO;
    }
    // Accumulate in `u128` so a long window of large residencies cannot overflow.
    let sum: u128 = values.iter().map(|&v| v as u128).sum();
    let average = (sum / n as u128) as u64;
    let peak = values.iter().copied().max().unwrap_or(0);
    let (_, p95, _) = values.select_nth_unstable(p95_index(n));
    MemoryAggregate {
        sample_count: n,
        average,
        peak,
        p95: *p95,
    }
}

/// A fixed-capacity sliding window of [`FrameCounters`] samples.
///
/// Holds at most `capacity` of the most recent samples; pushing into a full
/// window drops the oldest. [`FrameWindow::stats`] folds the current contents
/// into a [`FrameStats`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameWindow {
    capacity: usize,
    samples: Vec<FrameCounters>,
    head: usize,
    recorded: u64,
}

impl FrameWindow {
    /// Creates an empty window retaining up to `capacity` samples.
    ///
    /// A `capacity` of `0` is clamped up to `1`.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            samples: Vec::with_capacity(capacity),
            head: 0,
            recorded: 0,
        }
    }

    /// Maximum number of samples retained.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of samples currently stored (`<= capacity`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` when no samples are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Returns `true` when the window is at capacity.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.samples.len() == self.capacity
    }

    /// Lifetime count of pushes, including those that dropped older samples.
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.recorded
    }

    /// Records `sample`, dropping the oldest when the window is full.
    pub fn push(&mut self, sample: FrameCounters) {
        if self.samples.len() < self.capacity {
            self.samples.push(sample);
        } else {
            self.samples[self.head] = sample;
            self.head = (self.head + 1) % self.capacity;
        }
        self.recorded = self.recorded.saturating_add(1);
    }

    /// Iterates stored samples oldest-first.
    pub fn iter(&self) -> impl Iterator<Item = &FrameCounters> + '_ {
        let len = self.samples.len();
        let head = self.head;
        let capacity = self.capacity;
        (0..len).map(move |i| &self.samples[(head + i) % capacity])
    }

    /// Folds the current window into average / peak / `p95` statistics.
    ///
    /// Non-finite `cpu_frame_ms` / `gpu_frame_ms` samples are excluded from the
    /// timing aggregates. `sample_count` still reflects the raw number of
    /// stored samples. An empty window yields [`FrameStats::EMPTY`].
    #[must_use]
    pub fn stats(&self) -> FrameStats {
        let mut cpu = Vec::new();
        let mut gpu = Vec::new();
        let mut mem = Vec::new();
        for c in self.iter() {
            if c.cpu_frame_ms.is_finite() {
                cpu.push(c.cpu_frame_ms);
            }
            if let Some(gpu_frame_ms) = c.gpu_frame_ms.filter(|value| value.is_finite()) {
                gpu.push(gpu_frame_ms);
            }
            if let Some(gpu_memory_bytes) = c.gpu_memory_bytes {
                mem.push(gpu_memory_bytes);
            }
        }
        FrameStats {
            sample_count: self.samples.len(),
            cpu_frame_ms: aggregate_f32(cpu),
            gpu_frame_ms: aggregate_f32(gpu),
            gpu_memory_bytes: aggregate_u64(mem),
        }
    }

    /// Removes all stored samples, preserving the lifetime counter.
    pub fn clear(&mut self) {
        self.samples.clear();
        self.head = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::EPS;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= EPS
    }

    fn sample(idx: u64, cpu: f32, gpu: f32, mem: u64) -> FrameCounters {
        FrameCounters::new(idx, cpu, Some(gpu), Some(mem))
    }

    #[test]
    fn empty_window_yields_empty_stats() {
        let w = FrameWindow::new(8);
        assert!(w.is_empty());
        let s = w.stats();
        assert_eq!(s, FrameStats::EMPTY);
        assert_eq!(s.sample_count, 0);
        assert!(approx(s.cpu_frame_ms.average, 0.0));
        assert_eq!(s.gpu_memory_bytes, MemoryAggregate::ZERO);
    }

    #[test]
    fn p95_index_boundaries() {
        assert_eq!(p95_index(1), 0);
        assert_eq!(p95_index(2), 1);
        assert_eq!(p95_index(20), 18);
        assert_eq!(p95_index(100), 94);
        assert_eq!(nearest_rank_index(1, 50), 0);
        assert_eq!(nearest_rank_index(100, 50), 49);
        assert_eq!(nearest_rank_index(100, 99), 98);
    }

    #[test]
    fn single_sample_aggregates_to_itself() {
        let mut w = FrameWindow::new(4);
        w.push(sample(0, 12.5, 9.0, 2048));
        let s = w.stats();
        assert_eq!(s.sample_count, 1);
        assert_eq!(s.gpu_frame_ms.sample_count, 1);
        assert_eq!(s.gpu_memory_bytes.sample_count, 1);
        assert!(approx(s.cpu_frame_ms.average, 12.5));
        assert!(approx(s.cpu_frame_ms.peak, 12.5));
        assert!(approx(s.cpu_frame_ms.p95, 12.5));
        assert_eq!(s.gpu_memory_bytes.average, 2048);
        assert_eq!(s.gpu_memory_bytes.peak, 2048);
        assert_eq!(s.gpu_memory_bytes.p95, 2048);
    }

    #[test]
    fn averages_peaks_and_p95_over_window() {
        let mut w = FrameWindow::new(100);
        // 1..=100 ms on CPU, doubled on GPU, memory = idx * 1000.
        for i in 1..=100u64 {
            w.push(sample(i, i as f32, (i as f32) * 2.0, i * 1000));
        }
        let s = w.stats();
        assert_eq!(s.sample_count, 100);
        // mean of 1..=100 is 50.5.
        assert!(approx(s.cpu_frame_ms.average, 50.5));
        assert!(approx(s.cpu_frame_ms.peak, 100.0));
        // p95 nearest-rank index for n=100 is 94 -> the 95th value (95.0).
        assert!(approx(s.cpu_frame_ms.p95, 95.0));
        assert!(approx(s.gpu_frame_ms.peak, 200.0));
        assert!(approx(s.gpu_frame_ms.p95, 190.0));
        assert_eq!(s.gpu_memory_bytes.peak, 100_000);
        assert_eq!(s.gpu_memory_bytes.p95, 95_000);
        // mean of idx*1000 for 1..=100 is 50_500.
        assert_eq!(s.gpu_memory_bytes.average, 50_500);
    }

    #[test]
    fn window_overflow_keeps_recent_samples() {
        let mut w = FrameWindow::new(3);
        for i in 0..6u64 {
            w.push(sample(i, i as f32, 0.0, 0));
        }
        assert_eq!(w.len(), 3);
        assert_eq!(w.total_recorded(), 6);
        // Only frames 3,4,5 remain.
        assert_eq!(
            w.iter().map(|c| c.frame_index).collect::<Vec<_>>(),
            [3, 4, 5]
        );
        let s = w.stats();
        assert!(approx(s.cpu_frame_ms.average, 4.0)); // (3+4+5)/3
        assert!(approx(s.cpu_frame_ms.peak, 5.0));
    }

    #[test]
    fn peak_is_order_independent() {
        let mut ascending = FrameWindow::new(8);
        let mut descending = FrameWindow::new(8);
        for i in 0..8u64 {
            ascending.push(sample(i, i as f32, 0.0, 0));
        }
        for i in (0..8u64).rev() {
            descending.push(sample(i, i as f32, 0.0, 0));
        }
        assert!(approx(
            ascending.stats().cpu_frame_ms.peak,
            descending.stats().cpu_frame_ms.peak
        ));
        assert!(approx(
            ascending.stats().cpu_frame_ms.p95,
            descending.stats().cpu_frame_ms.p95
        ));
    }

    #[test]
    fn nan_and_infinite_timings_are_dropped() {
        let mut w = FrameWindow::new(8);
        w.push(sample(0, 10.0, 10.0, 100));
        w.push(sample(1, f32::NAN, f32::INFINITY, 200));
        w.push(sample(2, 20.0, 30.0, 300));
        let s = w.stats();
        // Raw sample count still 3.
        assert_eq!(s.sample_count, 3);
        // CPU aggregate over the two finite values 10 and 20.
        assert!(approx(s.cpu_frame_ms.average, 15.0));
        assert!(approx(s.cpu_frame_ms.peak, 20.0));
        // Memory has no NaN concept; all three counted.
        assert_eq!(s.gpu_memory_bytes.peak, 300);
        assert_eq!(s.gpu_memory_bytes.average, 200); // (100+200+300)/3
    }

    #[test]
    fn all_nonfinite_timings_yield_zero_aggregate() {
        let mut w = FrameWindow::new(4);
        w.push(sample(0, f32::NAN, f32::NEG_INFINITY, 10));
        w.push(sample(1, f32::INFINITY, f32::NAN, 20));
        let s = w.stats();
        assert_eq!(s.cpu_frame_ms, Aggregate::ZERO);
        assert_eq!(s.gpu_frame_ms, Aggregate::ZERO);
        // Memory still aggregates.
        assert_eq!(s.gpu_memory_bytes.peak, 20);
    }

    #[test]
    fn unavailable_gpu_telemetry_is_not_aggregated_as_zero() {
        let mut w = FrameWindow::new(4);
        w.push(FrameCounters::new(0, 8.0, None, None));
        w.push(sample(1, 10.0, 0.0, 0));

        let stats = w.stats();
        assert_eq!(stats.sample_count, 2);
        assert_eq!(stats.cpu_frame_ms.sample_count, 2);
        assert_eq!(stats.gpu_frame_ms.sample_count, 1);
        assert_eq!(stats.gpu_frame_ms.average, 0.0);
        assert_eq!(stats.gpu_frame_ms.peak, 0.0);
        assert_eq!(stats.gpu_frame_ms.p95, 0.0);
        assert_eq!(stats.gpu_memory_bytes.sample_count, 1);
        assert_eq!(stats.gpu_memory_bytes.average, 0);
        assert_eq!(stats.gpu_memory_bytes.peak, 0);
        assert_eq!(stats.gpu_memory_bytes.p95, 0);
    }

    #[test]
    fn stats_are_deterministic() {
        let build = || {
            let mut w = FrameWindow::new(16);
            for i in 0..40u64 {
                w.push(sample(i, (i % 7) as f32, (i % 5) as f32, i * 8));
            }
            w.stats()
        };
        assert_eq!(build(), build());
    }

    #[test]
    fn memory_average_uses_wide_accumulator() {
        let mut w = FrameWindow::new(4);
        // Values near u64::MAX would overflow a u64 sum; u128 accumulation is safe.
        let big = u64::MAX / 2;
        for i in 0..4u64 {
            w.push(sample(i, 0.0, 0.0, big));
        }
        let s = w.stats();
        assert_eq!(s.gpu_memory_bytes.average, big);
        assert_eq!(s.gpu_memory_bytes.peak, big);
    }

    #[test]
    fn clear_resets_contents_only() {
        let mut w = FrameWindow::new(4);
        w.push(sample(0, 1.0, 1.0, 1));
        w.push(sample(1, 2.0, 2.0, 2));
        w.clear();
        assert!(w.is_empty());
        assert_eq!(w.total_recorded(), 2);
        assert_eq!(w.stats(), FrameStats::EMPTY);
    }

    #[test]
    fn zero_capacity_clamped() {
        let mut w = FrameWindow::new(0);
        assert_eq!(w.capacity(), 1);
        w.push(sample(0, 5.0, 5.0, 5));
        w.push(sample(1, 7.0, 7.0, 7));
        assert_eq!(w.len(), 1);
        assert!(approx(w.stats().cpu_frame_ms.average, 7.0));
    }

    #[test]
    fn native_latency_uses_exact_nearest_rank_for_each_percentile() {
        let mut window = NativeLatencyWindow::new(100);
        for milliseconds in 1..=100u64 {
            let latency = Duration::from_millis(milliseconds);
            window.push(NativeLatencySample::new(
                milliseconds,
                Some(latency),
                Some(latency),
                Some(latency),
                Some(latency),
            ));
        }

        let stats = window.stats();
        for aggregate in [
            stats.cpu_wall,
            stats.cpu_record,
            stats.cpu_submit,
            stats.cpu_completion,
        ] {
            assert_eq!(aggregate.sample_count, 100);
            assert_eq!(aggregate.p50, Duration::from_millis(50));
            assert_eq!(aggregate.p95, Duration::from_millis(95));
            assert_eq!(aggregate.p99, Duration::from_millis(99));
        }
    }

    #[test]
    fn native_latency_keeps_missing_measurements_absent_and_attaches_completion() {
        let mut window = NativeLatencyWindow::new(2);
        window.push(NativeLatencySample::new(
            41,
            Some(Duration::from_millis(4)),
            Some(Duration::from_millis(1)),
            Some(Duration::from_millis(1)),
            None,
        ));
        window.push(NativeLatencySample::new(
            42,
            Some(Duration::from_millis(8)),
            None,
            Some(Duration::from_millis(2)),
            None,
        ));

        assert!(window.record_completion(41, Duration::from_millis(7)));
        assert!(!window.record_completion(99, Duration::from_millis(7)));
        let stats = window.stats();
        assert_eq!(stats.cpu_wall.sample_count, 2);
        assert_eq!(stats.cpu_record.sample_count, 1);
        assert_eq!(stats.cpu_submit.sample_count, 2);
        assert_eq!(stats.cpu_completion.sample_count, 1);
        assert_eq!(stats.cpu_completion.p50, Duration::from_millis(7));
    }
}
