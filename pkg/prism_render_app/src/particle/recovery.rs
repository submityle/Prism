//! Durable queue-position snapshots and nonblocking publication.

use super::*;
use prism_render_driver::{BufferReadback, BufferReadbackError};

pub(super) struct PendingParticleCheckpoint {
    ticket: Box<dyn BufferReadback>,
    lifecycle: Arc<ParticleSimulationLifecycle>,
    generation: u64,
    step: u64,
    // Retiring the RHI ids must not explicitly destroy buffers while the copy
    // is pending. The backend additionally owns the native source handles.
    _core: Arc<ParticleCoreLease>,
}

impl ParticleGpuState {
    /// Poll even when paused/disabled or no camera can draw. Durable state lives
    /// in extracted inputs, outside the device-owned ParticleGpuState.
    pub(super) fn poll_checkpoint(&mut self, inputs: &mut ParticleGpuSimulationInputs) {
        let Some(mut pending) = self.pending_checkpoint.take() else {
            return;
        };
        if pending.generation != self.device_generation
            || !pending._core.usable.load(Ordering::Acquire)
            || inputs
                .lifecycle
                .as_ref()
                .is_none_or(|current| !Arc::ptr_eq(current, &pending.lifecycle))
        {
            return;
        }
        match pending.ticket.try_complete() {
            Ok(None) => self.pending_checkpoint = Some(pending),
            Ok(Some(bytes)) => {
                match self
                    .gpu_simulation
                    .checkpoint_from_readback(pending.step, bytes)
                {
                    Ok(checkpoint) => match inputs.publish_checkpoint(checkpoint) {
                        Ok(()) => inputs.checkpoint_error = None,
                        Err(error) => {
                            inputs.checkpoint_error =
                                Some(format!("checkpoint publication rejected: {error:?}"))
                        }
                    },
                    Err(error) => {
                        inputs.checkpoint_error =
                            Some(format!("invalid checkpoint readback: {error:?}"))
                    }
                }
            }
            Err(error) => {
                inputs.checkpoint_error = Some(format!("checkpoint readback failed: {error:?}"))
            }
        }
    }

    /// At most one staging allocation is in flight. On failure retain the old
    /// checkpoint and journal; capture backpressure, not prefix eviction, bounds
    /// recovery work. Snapshot copies precede all next-frame simulation writes.
    pub(super) fn request_checkpoint<Q: RenderQueue>(
        &mut self,
        queue: &Q,
        inputs: &mut ParticleGpuSimulationInputs,
    ) {
        if self.pending_checkpoint.is_some() || self.checkpoint_unsupported || !self.gpu_initialized
        {
            return;
        }
        let durable = inputs
            .checkpoint
            .as_ref()
            .map_or(0, |checkpoint| checkpoint.step());
        if self.applied_steps <= durable {
            return;
        }
        let interval = inputs
            .checkpoint_interval_steps
            .max(1)
            .min((inputs.max_recovery_steps / 2).max(1));
        let history_pressure = inputs.segments.len() >= (inputs.max_history_segments / 2).max(1);
        if !history_pressure
            && !inputs.checkpoint_backpressure
            && self.applied_steps - durable < interval
        {
            return;
        }
        let Some(lifecycle) = self.lifecycle.clone() else {
            return;
        };
        match self
            .gpu_simulation
            .request_checkpoint_readback(queue, inputs.max_checkpoint_bytes)
        {
            Ok(ticket) => {
                self.pending_checkpoint = Some(PendingParticleCheckpoint {
                    ticket,
                    lifecycle,
                    generation: self.device_generation,
                    step: self.applied_steps,
                    _core: self.core_lease.clone(),
                })
            }
            Err(error) => {
                self.checkpoint_unsupported = error == BufferReadbackError::Unsupported;
                inputs.checkpoint_error = Some(format!("checkpoint request failed: {error:?}"));
            }
        }
    }
}
