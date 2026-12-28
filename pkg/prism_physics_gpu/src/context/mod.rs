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

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use wgpu::{
    Adapter, BackendOptions, Backends, Device, DeviceDescriptor, Instance, InstanceDescriptor,
    InstanceFlags, PollType, Queue, RequestAdapterOptions,
};

/// Blocks the current thread until `future` resolves.
///
/// A thin re-export of [`futures_lite::future::block_on`] so callers do not
/// need a direct dependency on an async executor just to drive the handful of
/// `wgpu` setup futures.
pub fn block_on<F: Future>(future: F) -> F::Output {
    futures_lite::future::block_on(future)
}

/// A latched record that the device stopped completing asynchronous work.
///
/// `wgpu` reports device loss (adapter reset, `TDR`, `eGPU` removal) through the
/// asynchronous completion of a submission, not through [`Device::poll`]: in
/// this `wgpu` version [`wgpu::PollError`] only distinguishes a timeout from a
/// wrong submission index. The latch therefore lives beside the device, is
/// shared by every clone of a [`GpuContext`], and lets a consumer ask whether
/// the context is still healthy instead of inferring it from the panic that
/// eventually follows.
#[derive(Clone, Debug, Default)]
pub(crate) struct FaultLatch(Arc<AtomicBool>);

impl FaultLatch {
    /// Records that an asynchronous operation did not complete successfully.
    pub(crate) fn latch(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    /// Whether any asynchronous failure has been recorded.
    pub(crate) fn is_latched(&self) -> bool {
        self.0.load(Ordering::Relaxed)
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

    /// Whether this context has observed a device failure.
    ///
    /// The flag is latched by the first failed device poll or failed buffer map
    /// and is shared by every clone, so a caller that survives a panic (for
    /// example through `catch_unwind`) can tell a lost device apart from a
    /// rejection it caused itself.
    ///
    /// This is a tripwire, not recovery: no device state, buffer or pipeline is
    /// rebuilt, and a latched context is permanently unusable. The latch plus
    /// the panic are the only ways loss surfaces, so a caller that wants to
    /// survive it must check this before driving further work; the correct
    /// response is to tear the device down and re-adopt, which this crate does
    /// not implement.
    #[must_use]
    pub fn is_device_lost(&self) -> bool {
        self.fault.is_latched()
    }

    /// Cloneable handle to the failure latch, for capture into a `wgpu`
    /// completion callback.
    pub(crate) fn fault_latch(&self) -> FaultLatch {
        self.fault.clone()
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
    /// # Panics
    ///
    /// Panics if the device poll fails. In this `wgpu` version that is a wait
    /// timeout or a submission index the device never returned, both of which
    /// mean the context can no longer be trusted; the failure is latched so
    /// [`GpuContext::is_device_lost`] reports it afterwards. The signature
    /// stays infallible because every kernel calls this on its readback path
    /// and a lost device leaves no valid result to return.
    ///
    /// The latch and the panic are the only signals, so a caller that wants to
    /// survive loss must consult [`GpuContext::is_device_lost`] before driving
    /// further work. Nothing is recovered here: a latched context needs a new
    /// device, which this crate does not attempt.
    pub fn wait(&self) {
        if let Err(error) = self.device.poll(PollType::wait_indefinitely()) {
            self.fault.latch();
            panic!("device poll did not complete the submitted work: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::FaultLatch;

    #[test]
    fn a_fault_latch_is_shared_by_every_clone_and_only_latches_forwards() {
        let latch = FaultLatch::default();
        let clone = latch.clone();
        assert!(!latch.is_latched(), "a fresh latch must not report a fault");
        assert!(!clone.is_latched(), "clones observe the same fresh state");

        clone.latch();

        assert!(
            latch.is_latched(),
            "latching a clone must be visible through the original, because every \
             clone of a context watches one device"
        );
    }
}
