//! Small typed helpers over `wgpu` buffer creation and readback.
//!
//! These wrap the repetitive descriptor plumbing so kernel modules read as a
//! sequence of intent (`upload this slice as read-only storage`, `read this
//! storage buffer back into a Vec`) rather than raw usage flags. They are
//! deliberately minimal and allocation-explicit; nothing here hides a
//! synchronisation point.
//!
//! Provenance: standard `wgpu` buffer usage; no Unreal Engine source or derived
//! code.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::Pod;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, CommandEncoder, Device, MapMode};

use crate::context::{GpuContext, GpuFault};

/// Uploads `data` as a read-only `STORAGE` buffer.
#[must_use]
pub fn storage_read<T: Pod>(device: &Device, label: &str, data: &[T]) -> Buffer {
    device.create_buffer_init(&BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: BufferUsages::STORAGE,
    })
}

/// Uploads `data` as a read-write `STORAGE` buffer that can also be copied out.
#[must_use]
pub fn storage_rw_init<T: Pod>(device: &Device, label: &str, data: &[T]) -> Buffer {
    device.create_buffer_init(&BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })
}

/// Uploads `value` as a `UNIFORM` buffer.
#[must_use]
pub fn uniform<T: Pod>(device: &Device, label: &str, value: &T) -> Buffer {
    device.create_buffer_init(&BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(value),
        usage: BufferUsages::UNIFORM,
    })
}

/// Allocates a zero-initialised, copyable read-write `STORAGE` buffer of
/// `len_bytes` bytes.
#[must_use]
pub fn storage_rw_zeroed(device: &Device, label: &str, len_bytes: u64) -> Buffer {
    // `wgpu` zero-initialises buffers by default, so no explicit clear pass is
    // needed before the first atomic accumulation.
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: len_bytes.max(4),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Allocates a `MAP_READ | COPY_DST` staging buffer of `len_bytes` bytes.
#[must_use]
pub fn staging(device: &Device, label: &str, len_bytes: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: len_bytes.max(4),
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Records a `source` to `staging` copy on `encoder`.
pub fn copy(encoder: &mut CommandEncoder, source: &Buffer, staging: &Buffer, len_bytes: u64) {
    encoder.copy_buffer_to_buffer(source, 0, staging, 0, len_bytes);
}

/// Maps `staging`, waits for the device, and returns its contents as `Vec<T>`.
///
/// The buffer is unmapped before returning so it can be reused.
///
/// # Errors
///
/// Returns the latched [`GpuFault`] without touching the device if `ctx` is
/// already poisoned, [`GpuFault::DeviceLost`] tagged with `stage` if the
/// `map_async` callback fails, [`GpuFault::Internal`] tagged with `stage` if the
/// device poll fails, and [`GpuFault::Internal`] if the mapped range is
/// unavailable afterwards.
///
/// The `map_async` callback is the one reliable loss signal in this `wgpu`
/// version, so it is the only path that raises [`GpuFault::DeviceLost`]. Every
/// failure is latched on `ctx`, making it terminal for this and every clone of
/// the context: the staging contents after a failure are unknown and nothing is
/// re-created, so the caller must rebuild from `CPU`-authoritative state rather
/// than retry the pass.
pub fn try_read_back<T: Pod>(
    ctx: &GpuContext,
    staging: &Buffer,
    stage: &'static str,
) -> Result<Vec<T>, GpuFault> {
    // A poisoned context cannot produce meaningful bytes, and the mapped range
    // would fail anyway: refuse before submitting anything.
    if let Some(fault) = ctx.fault() {
        return Err(fault);
    }

    let latch = ctx.fault_latch();
    let callback_failed = Arc::new(AtomicBool::new(false));
    let failed = Arc::clone(&callback_failed);
    staging.slice(..).map_async(MapMode::Read, move |result| {
        if result.is_err() {
            failed.store(true, Ordering::Relaxed);
            latch.trip(GpuFault::DeviceLost { stage });
        }
    });

    // A failed poll latches `Internal`; a latched fault from the callback means
    // the copy never completed.
    ctx.try_wait(stage)?;
    if callback_failed.load(Ordering::Relaxed) {
        return Err(ctx.fault().unwrap_or(GpuFault::DeviceLost { stage }));
    }

    let view = match staging.slice(..).get_mapped_range() {
        Ok(view) => view,
        Err(_error) => {
            // The wait reported success but the range is not readable: the
            // mapping state is unknowable, so poison the context instead of
            // guessing which fault this is.
            let fault = ctx.fault().unwrap_or(GpuFault::Internal { stage });
            ctx.latch_fault(fault);
            return Err(fault);
        }
    };
    let values = bytemuck::cast_slice::<u8, T>(&view).to_vec();
    drop(view);
    staging.unmap();
    Ok(values)
}

/// Maps `staging`, waits for the device, and returns its contents as `Vec<T>`.
///
/// The buffer is unmapped before returning so it can be reused.
///
/// # Panics
///
/// Panics with the latched [`GpuFault`]'s [`Display`](core::fmt::Display) if
/// [`try_read_back`] fails. The signature stays infallible because the kernels
/// that read back here cannot act on a device failure — there is no bytes to
/// return — so the alternative would be an error variant on every kernel. A
/// caller that can act on loss calls [`try_read_back`] instead.
///
/// Nothing is rebuilt, and the correct response is to drop the context and
/// every world built on it and re-create from `CPU`-authoritative state, which
/// is the caller's decision, not this function's.
///
/// [`crate::context::GpuContext::is_device_lost`]: GpuContext::is_device_lost
#[must_use]
pub fn read_back<T: Pod>(ctx: &GpuContext, staging: &Buffer) -> Vec<T> {
    match try_read_back::<T>(ctx, staging, "buffer.read_back") {
        Ok(values) => values,
        Err(fault) => panic!("{fault}"),
    }
}
