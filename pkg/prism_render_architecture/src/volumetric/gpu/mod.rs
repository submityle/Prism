//! `GPU`-driven volumetric cloud/atmosphere solve: the compute-dispatch
//! contract, the persistent device buffers, the async frame pipeline, and the
//! shared-service wiring (design section 17, milestone M8).
//!
//! The `CPU` volumetric modules ([`super::noise`], [`super::modeling`],
//! [`super::weather`], [`super::raymarch`], [`super::scatter`],
//! [`super::multiscatter`], [`super::shadow`], [`super::avsm`],
//! [`super::temporal`]) own the golden reference numerics and every per-frame
//! routing decision. This module owns the contract for running those same
//! passes as a persistent, `GPU`-driven pipeline authored in `WESL`:
//!
//! * [`kernels`] — the compute-kernel dispatch contract
//!   ([`kernels::VolumetricKernel`] and its per-kernel
//!   [`kernels::KernelDescriptor`]): bind-group shape, workgroup tiling,
//!   dispatch-domain shape and stable `WESL` entry-point name for each pass.
//! * [`buffers`] — the sizing of the device-resident buffers the solve reads
//!   and writes in place across frames (the density cache, weather map, low-res
//!   ray-march target, reprojection history, cloud-shadow map and
//!   multiple-scatter `LUT`), and the [`buffers::AsyncFrameState`]
//!   double-buffer state machine that sequences record -> submit -> retire so a
//!   history slot is never sampled while the `GPU` is still writing it.
//! * [`pipeline`] — the Extract -> Prepare -> Queue frame plan that expands the
//!   fixed producer-before-consumer chain into a flat, ordered, budget-able
//!   dispatch schedule.
//! * [`shared_services`] — the signature of how each kernel consumes or writes
//!   the shared advanced base (hybrid `GI`, `ReSTIR`, the virtual shadow map,
//!   the froxel volume, the atmosphere `LUT`, the path-traced reference and the
//!   temporal-upsampling history), which the volumetric subsystem consumes and
//!   never re-implements.
//!
//! Everything here is pure integer/enum bookkeeping with no `GPU` handles, no
//! floats and no wall clock, so the whole `GPU` schedule is deterministic and
//! `CPU`-testable. The numerical passes themselves are authored in `WESL` and
//! mirror the `CPU` golden reference.
//!
//! **Shader twin; tile capability policy is closed.** The numerical passes are
//! authored in `shaders/volumetric_clouds.wesl` and compile + type-check through
//! the render-world `ShaderCache` / `wesl` pipeline, and every kernel entry-point
//! name here is pinned against a live `@compute fn` in that twin. The
//! render-graph dispatch recording is wired in
//! `prism_render_scene::shading::volumetric_clouds`, with dedicated on-device
//! parity tests available for hardware runs. The workgroup tiles are the shader
//! ABI and are validated against live adapter limits before dispatch. This
//! closes the portability decision without claiming that the fixed ABI tile is
//! the fastest possible choice on every architecture. Any future performance
//! change must ship a new shader variant and a measured benchmark result rather
//! than silently changing dispatch math.

pub mod buffers;
pub mod kernels;
pub mod pipeline;
pub mod shared_services;

pub use buffers::{
    AsyncFrameState, BufferCounts, BufferParity, FrameSlot, PersistentBufferSet, PipelineError,
    SlotState,
};
pub use kernels::{
    linear_group_count, BindGroupLayout, ComputeWorkgroupLimits, DispatchDomain, KernelDescriptor,
    VolumetricKernel, WorkgroupSize, WorkgroupSupportError, WorkgroupSupportFailure,
};
pub use pipeline::{
    extract, plan_frame, prepare, queue, PassMask, PlannedDispatch, VolumetricGpuExtract,
    VolumetricGpuFramePlan, VolumetricGpuPrepare, VolumetricGpuQueue,
};
pub use shared_services::{
    produced_services, shared_service_bindings, touched_services, ServiceAccess,
    SharedServiceBinding,
};
