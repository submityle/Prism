//! The typed failure a device raises when it stops completing host-observed work.
//!
//! # What is reliable in `wgpu` 30
//!
//! Only two surfaces here actually prove the device stopped working, and both
//! are *asynchronous*:
//!
//! | surface | reliable? | what it proves |
//! | --- | --- | --- |
//! | [`wgpu::BufferSlice::map_async`] callback error | yes | the copy never completed: adapter reset, `TDR`, or `eGPU` removal |
//! | validation error from a `push_error_scope` scope | yes, for rejection | the work was refused; the device may still be healthy |
//! | [`wgpu::PollError`] variants ([`Timeout`](wgpu::PollError) / [`WrongSubmissionIndex`](wgpu::PollError)) | **no** | only that the host wait did not observe the submission; it does not mean the device is lost |
//! | [`wgpu::Device::on_uncaptured_error`] callback | not used | a panic hook, not a fallible boundary |
//!
//! In this `wgpu` version `PollError` has no `DeviceLost` variant, so a failed
//! [`wgpu::Device::poll`] is reported as [`GpuFault::Internal`] — the wait
//! failed, which poisons the context, but the fault does not claim to know the
//! device is gone. The map callback is the only surface that raises
//! [`GpuFault::DeviceLost`].
//!
//! # What a caller does with a fault
//!
//! A [`GpuFault`] is *sticky*: it is recorded once in the owning
//! [`GpuContext`](super::GpuContext)'s latch and every later fallible entry
//! point returns that first fault instead of touching the device. Nothing is
//! re-created and no partially-solved frame is continued. The correct recovery
//! is to drop the context (and every world built on it) and rebuild from the
//! CPU-authoritative state; retrying the step on the same device is not a
//! recovery and cannot succeed.

use core::fmt;

/// A device-level failure, tagged with the pass that observed it.
///
/// The variants are deliberately coarse: the point of the type is that a log
/// says *which stage* died and a caller can tell "the device is gone" from "we
/// asked for too much memory". New variants may be added, so match with a
/// wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GpuFault {
    /// The device stopped completing submitted work while `stage` waited on it.
    ///
    /// Raised by a failed `map_async` callback — the only reliable loss signal
    /// in this `wgpu` version. Causes are an adapter reset, a driver `TDR`, or
    /// an external `GPU` being removed.
    DeviceLost {
        /// The pass that observed the loss, such as `"buffer.read_back"`.
        stage: &'static str,
    },
    /// The device refused an allocation of `requested_bytes` during `stage`.
    ///
    /// The context is poisoned even though the adapter may still be usable: a
    /// mid-frame allocation failure leaves the requesting world without the
    /// buffer it recorded work against, so continuing would read stale state.
    OutOfMemory {
        /// The pass that requested the allocation.
        stage: &'static str,
        /// The size of the allocation the device refused, in bytes.
        requested_bytes: u64,
    },
    /// The host could not complete a device interaction during `stage` for a
    /// reason that is not proof of loss.
    ///
    /// A failed [`wgpu::Device::poll`] lands here: `PollError` distinguishes only
    /// a timeout from a wrong submission index, so claiming [`Self::DeviceLost`]
    /// would be a guess. The context is still poisoned, because the submission
    /// state is unknowable from here on.
    Internal {
        /// The pass that failed.
        stage: &'static str,
    },
}

impl GpuFault {
    /// The pass that observed this fault.
    #[must_use]
    pub const fn stage(self) -> &'static str {
        match self {
            GpuFault::DeviceLost { stage }
            | GpuFault::OutOfMemory { stage, .. }
            | GpuFault::Internal { stage } => stage,
        }
    }

    /// Whether this fault is the loss-of-device signal specifically.
    ///
    /// [`GpuContext::is_device_lost`](super::GpuContext::is_device_lost) is
    /// broader: it reports any latched fault, because any of them leaves the
    /// context unusable.
    #[must_use]
    pub const fn is_device_lost(self) -> bool {
        matches!(self, GpuFault::DeviceLost { .. })
    }
}

impl fmt::Display for GpuFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuFault::DeviceLost { stage } => write!(
                f,
                "GPU device lost during {stage}: the device stopped completing \
                 submitted work (adapter reset, TDR, or eGPU removal); rebuild \
                 the world from CPU-authoritative state instead of retrying"
            ),
            GpuFault::OutOfMemory {
                stage,
                requested_bytes,
            } => write!(
                f,
                "GPU out of memory during {stage}: the device refused an \
                 allocation of {requested_bytes} bytes; the context is poisoned"
            ),
            GpuFault::Internal { stage } => write!(
                f,
                "GPU interaction failed during {stage}: the host wait did not \
                 observe the submitted work and the device state is unknowable"
            ),
        }
    }
}

impl std::error::Error for GpuFault {}

#[cfg(test)]
mod tests {
    use super::GpuFault;

    #[test]
    fn a_device_lost_fault_names_its_stage_and_reports_loss() {
        let fault = GpuFault::DeviceLost { stage: "test.read_back" };
        assert_eq!(fault.stage(), "test.read_back");
        assert!(fault.is_device_lost(), "an uncompleted map is device loss");
        let text = fault.to_string();
        assert!(
            text.contains("test.read_back") && text.contains("device lost"),
            "the message must name the pass that died, got {text:?}"
        );
    }

    #[test]
    fn a_poll_failure_is_internal_rather_than_claiming_device_loss() {
        let fault = GpuFault::Internal { stage: "test.poll" };
        assert!(
            !fault.is_device_lost(),
            "wgpu 30's PollError cannot prove loss, so the fault must not claim it"
        );
        assert_eq!(fault.stage(), "test.poll");
    }
}
