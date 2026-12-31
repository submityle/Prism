//! `GPU` device acquisition and submission helpers.
//!
//! [`GpuContext`] wraps the four long-lived `wgpu` handles (`Instance`,
//! `Adapter`, `Device`, `Queue`) every animation dispatch needs. Acquisition is
//! deliberately *best-effort*: [`GpuContext::try_headless`] returns [`None`] on a
//! host with no usable adapter so a test suite can skip gracefully rather than
//! fail, while still exercising the full dispatch on any machine with a real
//! device such as an Apple `M`-series `GPU`.
//!
//! The animation kernels evaluate only `f32` geometry and interpolation, so the
//! context requests no optional device feature: the portable core-`WGSL` subset
//! is enough and the device request never fails for want of an extension.
//!
//! Provenance: standard `wgpu` initialisation; no Unreal Engine source or
//! derived code.

use wgpu::{
    Adapter, BackendOptions, Backends, Device, DeviceDescriptor, Instance, InstanceDescriptor,
    InstanceFlags, PollType, Queue, RequestAdapterOptions,
};

/// Blocks the current thread until `future` resolves.
///
/// A thin re-export of [`futures_lite::future::block_on`] so callers do not need
/// a direct dependency on an async executor just to drive the handful of `wgpu`
/// setup futures.
pub fn block_on<F: Future>(future: F) -> F::Output {
    futures_lite::future::block_on(future)
}

/// The long-lived `wgpu` handles shared by every animation dispatch.
pub struct GpuContext {
    /// The `wgpu` instance the adapter was requested from.
    #[expect(
        dead_code,
        reason = "kept alive so the adapter it produced stays valid"
    )]
    instance: Instance,
    /// The physical adapter backing [`GpuContext::device`].
    adapter: Adapter,
    /// The logical device used to allocate resources and pipelines.
    device: Device,
    /// The queue used to submit command buffers.
    queue: Queue,
}

impl GpuContext {
    /// Attempts to acquire a headless compute device across the native backends.
    ///
    /// Returns [`None`] when no adapter or device can be obtained so callers can
    /// skip `GPU` work instead of panicking on a host without a usable adapter.
    /// The device is requested with no optional feature and the adapter's own
    /// limits, so acquisition succeeds on any Metal, Vulkan or DX12 backend.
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

    /// Returns the submission queue.
    #[must_use]
    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    /// Reports this context's adapter as `"<name> (<backend>)"`.
    ///
    /// The string is meant for diagnostics and test logs, so it names the model
    /// the driver reports and the `wgpu` backend serving the dispatch — the two
    /// facts needed to tell a real-device run apart from a software fallback.
    #[must_use]
    pub fn adapter_info(&self) -> String {
        describe(&self.adapter.get_info())
    }

    /// Blocks until all previously submitted work on this device completes.
    ///
    /// # Panics
    ///
    /// Panics if the device is lost while waiting, which indicates a broken
    /// adapter and cannot be recovered from within a single dispatch.
    pub fn wait(&self) {
        self.device
            .poll(PollType::wait_indefinitely())
            .expect("device poll should complete the submitted work");
    }
}

/// Returns the adapter this host would run animation kernels on, if any.
///
/// This is the diagnostic entry point a test or tool prints to record *which*
/// device executed a parity suite: `"<name> (<backend>)"`, for example
/// `"Apple M3 Pro (Metal)"`. It acquires (and immediately releases) its own
/// headless context, so it costs one adapter request and is not on the dispatch
/// hot path. [`None`] means the host has no usable `wgpu` adapter, in which case
/// every `GPU` test in this crate skips rather than fails.
#[must_use]
pub fn adapter_info() -> Option<String> {
    GpuContext::try_headless().map(|ctx| ctx.adapter_info())
}

/// Formats one [`wgpu::AdapterInfo`] as `"<name> (<backend>)"`.
fn describe(info: &wgpu::AdapterInfo) -> String {
    format!("{} ({:?})", info.name, info.backend)
}
