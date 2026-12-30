//! Deterministic execution reports: what ran, in which wave, at what cost.
//!
//! The report is a scheduling artifact, not telemetry. It contains no wall-clock
//! time, no thread identity, and no sampling order: every field is derived from
//! the graph, the bounds, and the measured payload sizes, so two executions of
//! the same input produce equal reports at any parallelism. Cost is reported as
//! an integer byte count plus its logarithmic bucket, which is what a later
//! scheduler needs to reason about wave shape without depending on machine
//! speed.

use crate::job::JobId;
use crate::resources::ExecutionBounds;
use crate::types::BuildRevision;
use alloc::collections::BTreeMap;

/// Published outcome of the reported build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReportOutcome {
    /// The build failed or was rejected; no revision was published.
    Failed,
    /// The build published its revision.
    Published,
}

/// How one reported job ended.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JobOutcome {
    /// Never dispatched because the build stopped in an earlier wave.
    NotRun,
    /// Dispatched and finished, then discarded because a canonically earlier job
    /// in the same wave failed.
    Abandoned,
    /// The canonical failure of its wave.
    Failed,
    /// Accepted; its artifact is part of the published manifest.
    Accepted,
}

/// One dispatched wave. Jobs are listed in ascending job order, which is also
/// the order their results were applied in.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WaveReport {
    /// Zero-based wave index in dispatch order.
    pub index: usize,
    /// Dispatched jobs, ascending.
    pub jobs: Vec<JobId>,
    /// Payload bytes (read inputs plus written outputs) held simultaneously by
    /// this wave.
    pub resident_bytes: u64,
    /// Staged CAS temporary files open simultaneously during this wave.
    pub temp_files: usize,
}

/// One job's scheduling outcome.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JobReport {
    /// Wave this job was dispatched in.
    pub wave: usize,
    /// Full dependency list, ascending.
    pub dependencies: Vec<JobId>,
    /// Dependencies which completed in the immediately preceding wave. These are
    /// the edges that set this job's earliest possible wave; a root job, or one
    /// held back by parallelism rather than by a dependency, has none.
    pub blocked_by: Vec<JobId>,
    /// Whether the job was satisfied from a verified derived-data cache entry.
    pub cache_hit: bool,
    /// Payload bytes this job touched. Zero for a cache hit.
    pub cost_units: u64,
    /// `floor(log2(cost_units)) + 1`, or zero for a cache hit. A logical cost
    /// class, never a measured duration.
    pub cost_bucket: u8,
    /// Published artifact length, when the job produced or reused an artifact.
    pub output_bytes: u64,
    /// Terminal scheduler outcome.
    pub outcome: JobOutcome,
}

impl JobReport {
    /// Cost bucket for a payload of `cost_units` bytes.
    pub fn bucket(cost_units: u64) -> u8 {
        if cost_units == 0 {
            0
        } else {
            u64::BITS
                .wrapping_sub(cost_units.leading_zeros())
                .try_into()
                .unwrap_or(u8::MAX)
        }
    }
}

/// Deterministic report for one build execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutionReport {
    /// Revision this execution targeted.
    pub revision: BuildRevision,
    /// Bounds the execution ran under.
    pub bounds: ExecutionBounds,
    /// Waves in dispatch order.
    pub waves: Vec<WaveReport>,
    /// Per-job outcomes, keyed by job for stable comparison.
    pub jobs: BTreeMap<JobId, JobReport>,
    /// Largest wave size observed.
    pub peak_in_flight_jobs: usize,
    /// Largest per-wave resident payload observed.
    pub peak_resident_bytes: u64,
    /// Largest number of simultaneously staged temporary files observed.
    pub peak_temp_files: usize,
    /// Graph jobs never dispatched, ascending, for instance because an earlier
    /// wave failed. Dispatched jobs are listed in `jobs` instead.
    pub not_dispatched: Vec<JobId>,
    /// Whether this execution published.
    pub outcome: ReportOutcome,
}

impl ExecutionReport {
    /// True when no wave was dispatched, for instance because admission or graph
    /// validation rejected the build first.
    pub fn is_empty(&self) -> bool {
        self.waves.is_empty()
    }
}

/// Accumulates a report while the engine runs. A disabled builder discards
/// everything, so the engine records unconditionally.
#[derive(Debug)]
pub(crate) struct ReportBuilder {
    active: bool,
    revision: BuildRevision,
    bounds: ExecutionBounds,
    order: Vec<JobId>,
    waves: Vec<WaveReport>,
    jobs: BTreeMap<JobId, JobReport>,
    outcome: ReportOutcome,
}

impl ReportBuilder {
    pub(crate) fn disabled() -> Self {
        Self {
            active: false,
            revision: BuildRevision(0),
            bounds: ExecutionBounds::SERIAL,
            order: Vec::new(),
            waves: Vec::new(),
            jobs: BTreeMap::new(),
            outcome: ReportOutcome::Failed,
        }
    }

    pub(crate) fn enabled(revision: BuildRevision, bounds: ExecutionBounds) -> Self {
        Self {
            active: true,
            revision,
            bounds,
            order: Vec::new(),
            waves: Vec::new(),
            jobs: BTreeMap::new(),
            outcome: ReportOutcome::Failed,
        }
    }

    /// Records the validated execution order, so undispatched jobs stay
    /// distinguishable from jobs outside the graph.
    pub(crate) fn graph(&mut self, order: &[JobId]) {
        if !self.active {
            return;
        }
        self.order.clear();
        self.order.extend_from_slice(order);
    }

    /// Records one dispatched wave and returns its index. `jobs` must already be
    /// in dispatch order.
    pub(crate) fn wave(&mut self, jobs: &[JobId], resident_bytes: u64, temp_files: usize) -> usize {
        let index = self.waves.len();
        if !self.active {
            return index;
        }
        self.waves.push(WaveReport {
            index,
            jobs: jobs.to_vec(),
            resident_bytes,
            temp_files,
        });
        index
    }

    /// Records one job's terminal state. `wave` is the wave index recorded by
    /// [`Self::wave`].
    pub(crate) fn job(
        &mut self,
        id: JobId,
        wave: usize,
        dependencies: &[JobId],
        cache_hit: bool,
        cost_units: u64,
        output_bytes: u64,
        outcome: JobOutcome,
    ) {
        if !self.active {
            return;
        }
        self.jobs.insert(
            id,
            JobReport {
                wave,
                dependencies: dependencies.to_vec(),
                blocked_by: Vec::new(),
                cache_hit,
                cost_units,
                cost_bucket: JobReport::bucket(cost_units),
                output_bytes,
                outcome,
            },
        );
    }

    /// Marks the build as published.
    pub(crate) fn published(&mut self) {
        self.outcome = ReportOutcome::Published;
    }

    /// Seals the report. `blocked_by` is derived here because it needs the wave
    /// of every dependency, and peak fields are derived from the recorded waves.
    pub(crate) fn finish(mut self) -> ExecutionReport {
        let mut wave_of = BTreeMap::new();
        for (id, job) in &self.jobs {
            wave_of.insert(*id, job.wave);
        }
        for job in self.jobs.values_mut() {
            if job.wave == 0 {
                job.blocked_by = Vec::new();
                continue;
            }
            let previous = job.wave - 1;
            let mut blocked_by: Vec<JobId> = job
                .dependencies
                .iter()
                .copied()
                .filter(|dependency| wave_of.get(dependency) == Some(&previous))
                .collect();
            blocked_by.sort_unstable();
            job.blocked_by = blocked_by;
            job.dependencies.sort_unstable();
        }
        let mut peak_in_flight_jobs = 0usize;
        let mut peak_resident_bytes = 0u64;
        let mut peak_temp_files = 0usize;
        for wave in &self.waves {
            peak_in_flight_jobs = peak_in_flight_jobs.max(wave.jobs.len());
            peak_resident_bytes = peak_resident_bytes.max(wave.resident_bytes);
            peak_temp_files = peak_temp_files.max(wave.temp_files);
        }
        let not_dispatched = self
            .order
            .iter()
            .copied()
            .filter(|id| !self.jobs.contains_key(id))
            .collect();
        ExecutionReport {
            revision: self.revision,
            bounds: self.bounds,
            waves: self.waves,
            jobs: self.jobs,
            peak_in_flight_jobs,
            peak_resident_bytes,
            peak_temp_files,
            not_dispatched,
            outcome: self.outcome,
        }
    }
}
