//! Execution telemetry produced at the render-graph submission boundary.
//!
//! The graph can prove recording and planning facts, while the current RHI has
//! no timestamp-query or memory-residency readback contract. Keep those two
//! classes of data separate so a null backend never looks like a GPU sample.

use std::time::Duration;

/// Cumulative and latest measurements from successful graph submissions.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExecutionTelemetry {
    /// Number of successfully submitted graphs.
    pub submitted_graphs: u64,
    /// Number of command-buffer passes submitted to a real GPU backend.
    /// `None` means the selected backend is not a GPU backend.
    pub gpu_passes_submitted: Option<u64>,
    /// Logical graph dependency waits admitted across submitted graphs.
    pub logical_queue_waits: u64,
    /// Largest transient graph heap planned by a submitted graph.
    /// This is planner data, not a driver-reported residency measurement;
    /// zero is valid when the graph has no transient resources.
    pub peak_graph_resource_bytes: u64,
    /// CPU time spent recording the latest submitted graph.
    pub latest_record_cpu_ms: Option<f32>,
    /// CPU time spent in the latest queue submission call.
    pub latest_submit_cpu_ms: Option<f32>,
    /// CPU time spent waiting for the frame pacer before the latest graph.
    pub latest_queue_wait_cpu_ms: Option<f32>,
    /// Passes per second over recording plus submission for the latest graph.
    pub latest_pass_throughput_per_sec: Option<f32>,
    /// Planned graph-resource bytes per second over recording plus submission.
    pub latest_resource_throughput_bytes_per_sec: Option<f32>,
    /// GPU timestamp duration. `None` until the RHI exposes timestamp results.
    pub latest_gpu_time_ms: Option<f32>,
    /// GPU resident bytes. `None` until the backend exposes residency data.
    pub gpu_resident_bytes: Option<u64>,
}

impl ExecutionTelemetry {
    pub(crate) fn record_submission(
        &mut self,
        gpu_backend: bool,
        recorded_passes: u64,
        logical_queue_waits: u64,
        peak_graph_resource_bytes: u64,
        record_time: Duration,
        submit_time: Duration,
        queue_wait_time: Option<Duration>,
    ) {
        self.submitted_graphs = self.submitted_graphs.saturating_add(1);
        if gpu_backend {
            self.gpu_passes_submitted = Some(
                self.gpu_passes_submitted
                    .unwrap_or_default()
                    .saturating_add(recorded_passes),
            );
        }
        self.logical_queue_waits = self.logical_queue_waits.saturating_add(logical_queue_waits);
        self.peak_graph_resource_bytes = self
            .peak_graph_resource_bytes
            .max(peak_graph_resource_bytes);
        self.latest_record_cpu_ms = finite_millis(record_time);
        self.latest_submit_cpu_ms = finite_millis(submit_time);
        self.latest_queue_wait_cpu_ms = queue_wait_time.and_then(finite_millis);

        let total_seconds = record_time.saturating_add(submit_time).as_secs_f64();
        if total_seconds.is_finite() && total_seconds > 0.0 {
            self.latest_pass_throughput_per_sec =
                finite_rate(recorded_passes as f64, total_seconds);
            self.latest_resource_throughput_bytes_per_sec =
                finite_rate(peak_graph_resource_bytes as f64, total_seconds);
        } else {
            self.latest_pass_throughput_per_sec = None;
            self.latest_resource_throughput_bytes_per_sec = None;
        }
    }
}

fn finite_millis(duration: Duration) -> Option<f32> {
    let milliseconds = duration.as_secs_f64() * 1_000.0;
    milliseconds.is_finite().then_some(milliseconds as f32)
}

fn finite_rate(numerator: f64, seconds: f64) -> Option<f32> {
    let rate = numerator / seconds;
    rate.is_finite().then_some(rate as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_submission_keeps_gpu_measurements_unavailable() {
        let mut telemetry = ExecutionTelemetry::default();
        telemetry.record_submission(
            false,
            3,
            2,
            4096,
            Duration::from_millis(2),
            Duration::from_millis(1),
            Some(Duration::from_millis(4)),
        );

        assert_eq!(telemetry.submitted_graphs, 1);
        assert_eq!(telemetry.gpu_passes_submitted, None);
        assert_eq!(telemetry.gpu_resident_bytes, None);
        assert_eq!(telemetry.latest_gpu_time_ms, None);
        assert_eq!(telemetry.logical_queue_waits, 2);
        assert_eq!(telemetry.peak_graph_resource_bytes, 4096);
        assert!(telemetry.latest_pass_throughput_per_sec.is_some());
    }

    #[test]
    fn gpu_submission_counts_recorded_command_passes_without_inventing_gpu_time() {
        let mut telemetry = ExecutionTelemetry::default();
        telemetry.record_submission(
            true,
            5,
            1,
            8192,
            Duration::from_millis(1),
            Duration::from_millis(1),
            None,
        );

        assert_eq!(telemetry.gpu_passes_submitted, Some(5));
        assert_eq!(telemetry.latest_gpu_time_ms, None);
        assert_eq!(telemetry.gpu_resident_bytes, None);
    }
}
