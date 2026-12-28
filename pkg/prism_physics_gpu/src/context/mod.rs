//! `GPU` device acquisition and submission helpers.
//!
//! [`GpuContext`] wraps the four long-lived `wgpu` handles (`Instance`,
//! `Adapter`, `Device`, `Queue`) that every kernel dispatch needs. Acquisition
//! is deliberately *best-effort*: [`GpuContext::try_headless`] returns [`None`]
//! on a host with no usable adapter (some `CI` images) so a test suite can skip
//! gracefully rather than fail, while still exercising the full dispatch on any
//! machine with a real device such as an Apple `M`-series `GPU`.
//!
//! Provenance: standard `wgpu` initialisation; no Unreal Engine source or
//! derived code.
//!
//! # Device failure is typed, latched, and terminal
//!
//! A device can stop completing work at any point — adapter reset, driver `TDR`,
//! an external `eGPU` being unplugged. That is a *recoverable* condition for the
//! host but not for this context, so it is reported as a typed [`GpuFault`] and
//! latched once, rather than appearing as a panic thrown from whatever code
//! happened to be waiting at the time.
//!
//! Trade-offs this module makes explicit:
//!
//! - The reliable signal is the [`wgpu::BufferSlice::map_async`] callback. A
//!   failed [`wgpu::Device::poll`] is *not* proof of loss: `wgpu` 30's
//!   [`wgpu::PollError`] has only `Timeout` and `WrongSubmissionIndex`, so a
//!   failed wait is latched as [`GpuFault::Internal`] and never as
//!   [`GpuFault::DeviceLost`]. See [`GpuFault`] for the full table.
//! - A latched fault is sticky and terminal. [`GpuContext::fault`] returns the
//!   first fault forever, [`GpuContext::is_device_lost`] stays true, and every
//!   fallible entry point in this crate (`try_wait`, `buffer::try_read_back`,
//!   `scan::GpuScan::try_exclusive_scan`, the resident rigid world's `step` and
//!   `read_bodies`) returns that fault without touching the device. Nothing is
//!   re-created and no partially-solved frame is continued.
//! - The response to a fault is to drop this context and every world built on
//!   it and rebuild from the `CPU`-authoritative state. Retrying the step on the
//!   same device cannot succeed; there is no in-place recovery here.

use std::sync::Arc;
use std::sync::OnceLock;
use wgpu::{
    Adapter, BackendOptions, Backends, Device, DeviceDescriptor, Instance, InstanceDescriptor,
    InstanceFlags, PollType, Queue, RequestAdapterOptions,
};

mod fault;

pub use fault::GpuFault;

/// Blocks the current thread until `future` resolves.
///
/// A thin re-export of [`futures_lite::future::block_on`] so callers do not
/// need a direct dependency on an async executor just to drive the handful of
/// `wgpu` setup futures.
pub fn block_on<F: Future>(future: F) -> F::Output {
    futures_lite::future::block_on(future)
}

/// The first [`GpuFault`] a device reported, shared by every clone of its owner.
///
/// `wgpu` reports device loss (adapter reset, `TDR`, `eGPU` removal) through the
/// asynchronous completion of a submission, not through [`Device::poll`]: in
/// this `wgpu` version [`wgpu::PollError`] only distinguishes a timeout from a
/// wrong submission index. The latch therefore lives beside the device, is
/// shared by every clone of a [`GpuContext`], and lets a consumer ask whether
/// the context is still healthy instead of inferring it from the panic that
/// eventually follows.
///
/// The latch is *sticky and first-wins*: a second fault never overwrites the
/// first one, so the reported stage is the pass that actually broke the device
/// rather than whatever ran afterwards on the poisoned context.
#[derive(Clone, Debug, Default)]
pub(crate) struct FaultLatch(Arc<OnceLock<GpuFault>>);

impl FaultLatch {
    /// Records `fault` unless an earlier fault was already recorded.
    pub(crate) fn trip(&self, fault: GpuFault) {
        // `set` fails only when the latch already holds a fault, which is the
        // first-wins behaviour this type promises.
        let _ = self.0.set(fault);
    }

    /// The first recorded fault, if any.
    pub(crate) fn fault(&self) -> Option<GpuFault> {
        self.0.get().copied()
    }

    /// Whether any asynchronous failure has been recorded.
    pub(crate) fn is_latched(&self) -> bool {
        self.0.get().is_some()
    }
}

/// The long-lived `wgpu` handles shared by every compute kernel in this crate.
#[derive(Clone)]
pub struct GpuContext {
    /// Host ownership identity, independent of backend instance-local IDs.
    identity: Arc<()>,
    /// Latched asynchronous failure state, shared by every clone.
    fault: FaultLatch,
    /// The `wgpu` instance the adapter was requested from.
    instance: Instance,
    /// The physical adapter backing [`GpuContext::device`].
    adapter: Adapter,
    /// The logical device used to allocate resources and pipelines.
    device: Device,
    /// The queue used to submit command buffers.
    queue: Queue,
}

impl GpuContext {
    /// Adopts an existing host's original instance/adapter/device/queue tuple.
    ///
    /// The caller must supply handles from the same host; wgpu cannot validate
    /// arbitrary tuples here. No device is requested and no callbacks are
    /// replaced. Clone this context to share its provenance token: adopting
    /// the same handles twice intentionally creates distinct identities.
    #[must_use]
    pub fn from_wgpu(instance: Instance, adapter: Adapter, device: Device, queue: Queue) -> Self {
        Self {
            identity: Arc::new(()),
            fault: FaultLatch::default(),
            instance,
            adapter,
            device,
            queue,
        }
    }

    /// Whether two contexts share the same host adoption, including clones.
    #[must_use]
    pub fn shares_device(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.identity, &other.identity)
    }

    /// Attempts to acquire a headless compute device across the native backends.
    ///
    /// Returns [`None`] when no adapter or device can be obtained so callers can
    /// skip `GPU` work instead of panicking on a host without a usable adapter.
    #[must_use]
    pub fn try_headless() -> Option<GpuContext> {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::METAL | Backends::VULKAN | Backends::DX12,
            flags: InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            display: None,
            backend_options: BackendOptions::default(),
        });
        let adapter = block_on(instance.request_adapter(&RequestAdapterOptions::default())).ok()?;
        let (device, queue) = block_on(adapter.request_device(&DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some(GpuContext {
            identity: Arc::new(()),
            fault: FaultLatch::default(),
            instance,
            adapter,
            device,
            queue,
        })
    }

    /// Returns the logical device.
    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Identifies this logical device even across independent wgpu instances.
    /// Retaining the token prevents address reuse while a consumer holds it.
    pub(crate) fn device_identity(&self) -> &Arc<()> {
        &self.identity
    }

    /// The first device fault this context latched, if any.
    ///
    /// This is the typed form of the tripwire: it names the pass that observed
    /// the failure and distinguishes a lost device from an allocation refusal or
    /// an unobservable wait. Once set it never changes.
    #[must_use]
    pub fn fault(&self) -> Option<GpuFault> {
        self.fault.fault()
    }

    /// Whether this context has observed a device failure.
    ///
    /// True for *any* latched [`GpuFault`] — including an out-of-memory refusal
    /// and an unobservable wait, which poison the context just as thoroughly as
    /// a lost adapter. Use [`GpuContext::fault`] to tell them apart.
    ///
    /// This is a tripwire, not recovery: no device state, buffer or pipeline is
    /// rebuilt, and a latched context is permanently unusable. The correct
    /// response is to drop the context and every world built on it and rebuild
    /// from the `CPU`-authoritative state.
    #[must_use]
    pub fn is_device_lost(&self) -> bool {
        self.fault.is_latched()
    }

    /// Cloneable handle to the failure latch, for capture into a `wgpu`
    /// completion callback.
    pub(crate) fn fault_latch(&self) -> FaultLatch {
        self.fault.clone()
    }

    /// Records `fault` as this context's failure, keeping any earlier one.
    pub(crate) fn latch_fault(&self, fault: GpuFault) {
        self.fault.trip(fault);
    }

    /// Injects a fault, bypassing the device.
    ///
    /// This exists **only** so tests can exercise the typed-loss path without a
    /// real adapter reset, which cannot be provoked on demand. It latches the
    /// context exactly as a genuine failure would, so every later fallible call
    /// on this (and every clone of this) context fails with `fault`. Production
    /// code must never call it.
    #[doc(hidden)]
    pub fn trip_fault_for_test(&self, fault: GpuFault) {
        self.fault.trip(fault);
    }

    /// Returns the submission queue.
    #[must_use]
    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    /// Returns the physical adapter.
    #[must_use]
    pub fn adapter(&self) -> &Adapter {
        &self.adapter
    }

    /// Returns the underlying `wgpu` instance.
    #[must_use]
    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    /// Blocks until all previously submitted work on this device completes.
    ///
    /// # Errors
    ///
    /// Returns the already-latched [`GpuFault`] without touching the device if
    /// this context is poisoned, or [`GpuFault::Internal`] if the poll fails.
    /// The failure is latched either way, so every later call returns the same
    /// fault.
    ///
    /// A failed poll is *not* reported as [`GpuFault::DeviceLost`]: in this
    /// `wgpu` version [`wgpu::PollError`] only distinguishes a timeout from a
    /// wrong submission index, neither of which proves the adapter is gone. The
    /// reliable loss signal is the `map_async` callback, which
    /// [`buffer::try_read_back`](crate::buffer::try_read_back) observes.
    pub fn try_wait(&self, stage: &'static str) -> Result<(), GpuFault> {
        if let Some(fault) = self.fault.fault() {
            return Err(fault);
        }
        self.device
            .poll(PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|_error| {
                let fault = GpuFault::Internal { stage };
                self.latch_fault(fault);
                fault
            })
    }

    /// Checks for completed work without waiting for any, and reports failure
    /// as a typed fault.
    ///
    /// This is the non-blocking sibling of [`GpuContext::try_wait`], for the
    /// frames that must not introduce a host synchronisation point. It observes
    /// a fault another clone latched — for example one raised by a `map_async`
    /// callback — so a ring of asynchronous readbacks can be polled on a later
    /// frame without ever mapping a failed one.
    ///
    /// # Errors
    ///
    /// Returns the already-latched [`GpuFault`] if the context is poisoned, or
    /// [`GpuFault::Internal`] tagged with `stage` if the poll itself fails.
    pub fn try_poll(&self, stage: &'static str) -> Result<(), GpuFault> {
        if let Some(fault) = self.fault.fault() {
            return Err(fault);
        }
        self.device
            .poll(PollType::Poll)
            .map(|_| ())
            .map_err(|_error| {
                let fault = GpuFault::Internal { stage };
                self.latch_fault(fault);
                fault
            })
    }

    /// Blocks until all previously submitted work on this device completes.
    ///
    /// # Panics
    ///
    /// Panics with the latched [`GpuFault`]'s [`Display`](core::fmt::Display) if
    /// [`GpuContext::try_wait`] fails. The signature stays infallible because
    /// every kernel calls this on its readback path and a lost device leaves no
    /// valid result to return; a caller that can act on the failure calls
    /// `try_wait` instead.
    ///
    /// Nothing is recovered here: a latched context needs a new device.
    pub fn wait(&self) {
        if let Err(fault) = self.try_wait("context.wait") {
            panic!("{fault}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FaultLatch, GpuFault};

    #[test]
    fn a_fault_latch_is_shared_by_every_clone_and_only_latches_forwards() {
        let latch = FaultLatch::default();
        let clone = latch.clone();
        assert!(!latch.is_latched(), "a fresh latch must not report a fault");
        assert!(!clone.is_latched(), "clones observe the same fresh state");
        assert_eq!(latch.fault(), None, "a fresh latch has no typed fault");

        clone.trip(GpuFault::DeviceLost { stage: "first" });

        assert!(
            latch.is_latched(),
            "latching a clone must be visible through the original, because every \
             clone of a context watches one device"
        );
        assert_eq!(
            latch.fault(),
            Some(GpuFault::DeviceLost { stage: "first" }),
            "the typed fault must be visible through the original"
        );
    }

    #[test]
    fn the_first_latched_fault_wins_so_the_reported_stage_is_the_real_one() {
        let latch = FaultLatch::default();
        latch.trip(GpuFault::DeviceLost { stage: "first" });
        latch.trip(GpuFault::Internal { stage: "second" });
        assert_eq!(
            latch.fault(),
            Some(GpuFault::DeviceLost { stage: "first" }),
            "a later fault must not overwrite the pass that actually broke the device"
        );
    }
}
