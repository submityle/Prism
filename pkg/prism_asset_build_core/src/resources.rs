//! Admission control for declared processor working sets and scarce devices.
//!
//! Tokens bound concurrent declared demand. They do not sandbox a processor
//! which allocates more than it declares, or account for retained DAG outputs.

use crate::JobId;
use std::fmt;

/// Simultaneously reserved resources. Byte counts represent peak working
/// memory and I/O in flight, rather than a bandwidth promise.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BuildResources {
    pub cpu_threads: u64,
    pub memory_bytes: u64,
    pub disk_read_bytes: u64,
    pub disk_write_bytes: u64,
    pub network_bytes: u64,
    pub external_processes: u64,
    pub gpu_slots: u64,
    pub gpu_memory_bytes: u64,
    pub tool_seats: u64,
}

impl Default for BuildResources {
    fn default() -> Self {
        Self {
            cpu_threads: 1,
            memory_bytes: 0,
            disk_read_bytes: 0,
            disk_write_bytes: 0,
            network_bytes: 0,
            external_processes: 0,
            gpu_slots: 0,
            gpu_memory_bytes: 0,
            tool_seats: 0,
        }
    }
}

impl BuildResources {
    /// Compatibility budget for callers which only limit worker count.
    pub const UNLIMITED: Self = Self {
        cpu_threads: u64::MAX,
        memory_bytes: u64::MAX,
        disk_read_bytes: u64::MAX,
        disk_write_bytes: u64::MAX,
        network_bytes: u64::MAX,
        external_processes: u64::MAX,
        gpu_slots: u64::MAX,
        gpu_memory_bytes: u64::MAX,
        tool_seats: u64::MAX,
    };

    fn components(self) -> [u64; 9] {
        [
            self.cpu_threads,
            self.memory_bytes,
            self.disk_read_bytes,
            self.disk_write_bytes,
            self.network_bytes,
            self.external_processes,
            self.gpu_slots,
            self.gpu_memory_bytes,
            self.tool_seats,
        ]
    }

    pub(crate) fn fits(self, budget: Self) -> bool {
        self.components()
            .into_iter()
            .zip(budget.components())
            .all(|(a, b)| a <= b)
    }

    pub(crate) fn reserve(self, remaining: &mut Self) -> bool {
        if !self.fits(*remaining) {
            return false;
        }
        remaining.cpu_threads -= self.cpu_threads;
        remaining.memory_bytes -= self.memory_bytes;
        remaining.disk_read_bytes -= self.disk_read_bytes;
        remaining.disk_write_bytes -= self.disk_write_bytes;
        remaining.network_bytes -= self.network_bytes;
        remaining.external_processes -= self.external_processes;
        remaining.gpu_slots -= self.gpu_slots;
        remaining.gpu_memory_bytes -= self.gpu_memory_bytes;
        remaining.tool_seats -= self.tool_seats;
        true
    }
}

/// The four explicit execution budgets of one build wave.
///
/// These bound the *shape* of concurrent execution rather than the demand a
/// processor declares:
///
/// * [`max_parallelism`](Self::max_parallelism) caps worker threads per wave.
/// * [`max_in_flight_jobs`](Self::max_in_flight_jobs) caps jobs per wave.
/// * [`max_resident_bytes`](Self::max_resident_bytes) caps the payload bytes
///   (read inputs plus written outputs) held simultaneously by one wave.
/// * [`max_temp_files`](Self::max_temp_files) caps the staged CAS temporary
///   files open simultaneously across one wave.
///
/// Every field must be positive. Following the same convention as
/// [`BuildResources::cpu_threads`], a zero bound is a misconfiguration rather
/// than a request for zero resources, so it is rejected before any processor,
/// cache, or CAS mutation.
///
/// [`Default`] is the serial shape ([`Self::SERIAL`]); [`Self::UNLIMITED`]
/// reproduces the behavior of entry points which predate explicit bounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExecutionBounds {
    /// Maximum worker threads a single wave may dispatch.
    pub max_parallelism: usize,
    /// Maximum jobs in flight within a single wave.
    pub max_in_flight_jobs: usize,
    /// Maximum payload bytes resident across one wave.
    pub max_resident_bytes: u64,
    /// Maximum staged CAS temporary files open across one wave.
    pub max_temp_files: usize,
}

impl ExecutionBounds {
    /// One worker, one job in flight, unbounded bytes and temporary files.
    pub const SERIAL: Self = Self {
        max_parallelism: 1,
        max_in_flight_jobs: 1,
        max_resident_bytes: u64::MAX,
        max_temp_files: usize::MAX,
    };

    /// No bound of any kind: exactly the behavior of entry points which take
    /// only a concurrency limit.
    pub const UNLIMITED: Self = Self {
        max_parallelism: usize::MAX,
        max_in_flight_jobs: usize::MAX,
        max_resident_bytes: u64::MAX,
        max_temp_files: usize::MAX,
    };

    /// Rejects a degenerate (zero) bound. The first offending field in
    /// declaration order is reported, so the rejection is reproducible.
    // The engine error type is deliberately rich; boxing it here would move the
    // allocation into every caller for a rejection path that never runs.
    #[expect(
        clippy::result_large_err,
        reason = "the rejection is a diagnostic value, not a hot-path error"
    )]
    pub(crate) fn checked(self) -> Result<Self, ResourceError> {
        if self.max_parallelism == 0 {
            return Err(ResourceError::ZeroParallelism);
        }
        if self.max_in_flight_jobs == 0 {
            return Err(ResourceError::ZeroInFlightJobs);
        }
        if self.max_resident_bytes == 0 {
            return Err(ResourceError::ZeroResidentBytes);
        }
        if self.max_temp_files == 0 {
            return Err(ResourceError::ZeroTempFiles);
        }
        Ok(self)
    }

    /// Maximum jobs one wave may dispatch under these bounds.
    pub(crate) fn wave_limit(self, max_concurrency: usize) -> usize {
        max_concurrency
            .min(self.max_parallelism)
            .min(self.max_in_flight_jobs)
    }

    /// Staged temporary files one wave of `jobs` jobs needs. Each in-flight job
    /// stages exactly one CAS write; the two-run determinism gate holds a second
    /// stage open per job until both streams are compared.
    pub(crate) fn temp_files_for(self, jobs: usize, two_run_gate: bool) -> usize {
        jobs.saturating_mul(if two_run_gate { 2 } else { 1 })
    }
}

impl Default for ExecutionBounds {
    fn default() -> Self {
        Self::SERIAL
    }
}

/// A deterministic rejection before any processor or CAS mutation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResourceError {
    ZeroCpuBudget,
    ZeroCpuRequest(JobId),
    ExceedsBudget {
        job: JobId,
        requested: BuildResources,
        budget: BuildResources,
    },
    /// [`ExecutionBounds::max_parallelism`] was zero.
    ZeroParallelism,
    /// [`ExecutionBounds::max_in_flight_jobs`] was zero.
    ZeroInFlightJobs,
    /// [`ExecutionBounds::max_resident_bytes`] was zero.
    ZeroResidentBytes,
    /// [`ExecutionBounds::max_temp_files`] was zero.
    ZeroTempFiles,
    /// One wave cannot be dispatched inside the temporary-file bound. Stronger
    /// than the other bounds: it is checked before any job is dispatched, so no
    /// processor, cache, or CAS state can change.
    ExceedsTempFileBudget {
        /// Jobs the wave would have dispatched.
        jobs: usize,
        /// Staged temporary files those jobs need.
        temp_files: usize,
        /// Configured [`ExecutionBounds::max_temp_files`].
        budget: usize,
    },
    /// A completed wave held more payload bytes simultaneously than the
    /// resident-byte bound allows. Checked before that wave's cache writes and
    /// before publication, so no revision becomes visible.
    ExceedsResidentBytes {
        /// Payload bytes the completed wave held simultaneously.
        resident_bytes: u64,
        /// Configured [`ExecutionBounds::max_resident_bytes`].
        budget: u64,
    },
}

impl fmt::Display for ResourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroCpuBudget => f.write_str("build CPU budget must be positive"),
            Self::ZeroCpuRequest(id) => write!(f, "job {} must reserve a CPU thread", id.0),
            Self::ExceedsBudget {
                job,
                requested,
                budget,
            } => write!(
                f,
                "job {} resources {requested:?} exceed budget {budget:?}",
                job.0
            ),
            Self::ZeroParallelism => f.write_str("max_parallelism must be positive"),
            Self::ZeroInFlightJobs => f.write_str("max_in_flight_jobs must be positive"),
            Self::ZeroResidentBytes => f.write_str("max_resident_bytes must be positive"),
            Self::ZeroTempFiles => f.write_str("max_temp_files must be positive"),
            Self::ExceedsTempFileBudget {
                jobs,
                temp_files,
                budget,
            } => write!(
                f,
                "wave of {jobs} jobs stages {temp_files} temporary files, exceeding budget {budget}"
            ),
            Self::ExceedsResidentBytes {
                resident_bytes,
                budget,
            } => write!(
                f,
                "wave holds {resident_bytes} resident bytes, exceeding budget {budget}"
            ),
        }
    }
}
impl std::error::Error for ResourceError {}
