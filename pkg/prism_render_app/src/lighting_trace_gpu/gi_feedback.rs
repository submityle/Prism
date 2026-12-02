//! Submission-qualified pre-coverage GI samples for the shared VT feedback batch.
//!
//! Samples occupy a checked tail of the existing hit allocation. One writer per
//! ray avoids global atomics and an extra storage binding on constrained GPUs.

use super::{TraceGpuError, TraceGraphBuffer, TraceGraphRecorder, HIT_WORDS};
use crate::material::MaterialBufferSnapshot;
use prism_render_driver::RenderDevice;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

/// Number of words in a raw material/UV/gradient feedback sample.
pub const GI_FEEDBACK_SAMPLE_WORDS: usize = 12;

/// Explicit opt-in to pre-coverage page demand during material-aware traversal.
#[derive(Clone, Copy, Debug)]
pub struct TraceGiFeedbackConfig {
    /// Changes the deterministic candidate selection every frame; never a fence.
    pub phase: u64,
}

/// Exact ancillary range written alongside hit records by covered traversal.
/// This does not change the 44-word Native hit ABI.
#[derive(Clone)]
pub struct TraceGiFeedbackRegion {
    /// Whole bound hit-plus-feedback allocation range, in bytes.
    pub buffer: TraceGraphBuffer,
    /// First raw sample word, immediately after the live hit records.
    pub offset_words: u32,
    /// One bounded sample slot per admitted ray, including invalid/empty slots.
    pub samples: u32,
    recorded: Arc<AtomicBool>,
}

impl TraceGiFeedbackRegion {
    pub(super) fn new(buffer: TraceGraphBuffer, rays: usize) -> Result<Self, TraceGpuError> {
        if rays == 0 {
            return Err(TraceGpuError::EmptyRays);
        }
        let required = super::byte_size(rays, (HIT_WORDS + GI_FEEDBACK_SAMPLE_WORDS) * 4)?;
        super::validate_output_size(buffer.size_bytes, required)?;
        let offset_words = rays
            .checked_mul(HIT_WORDS)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(TraceGpuError::BufferSizeOverflow)?;
        Ok(Self {
            buffer,
            offset_words,
            samples: u32::try_from(rays).map_err(|_| TraceGpuError::BufferSizeOverflow)?,
            recorded: Arc::new(AtomicBool::new(false)),
        })
    }

    pub(super) fn mark_recorded(&self) {
        self.recorded.store(true, Ordering::Release);
    }
}

/// Exact frame material and output owners held until the auxiliary copy ends.
pub(crate) struct GiFeedbackPublication {
    pub buffer: TraceGraphBuffer,
    pub offset_words: u32,
    pub samples: u32,
    pub frame_index: u64,
    pub device_generation: u64,
    creator: Arc<dyn RenderDevice + Send + Sync>,
    recorder: TraceGraphRecorder,
}

impl GiFeedbackPublication {
    pub(super) fn new(
        recorder: TraceGraphRecorder,
        creator: Arc<dyn RenderDevice + Send + Sync>,
        frame_index: u64,
        device_generation: u64,
    ) -> Option<Self> {
        let region = recorder.gi_feedback.as_ref()?;
        recorder.frame_owner.as_ref()?;
        Some(Self {
            buffer: region.buffer,
            offset_words: region.offset_words,
            samples: region.samples,
            frame_index,
            device_generation,
            creator,
            recorder,
        })
    }

    /// Capture also requires the current Native frame's successful submission
    /// receipt. Recorded commands alone never authorize a feedback readback.
    pub fn matches(
        &self,
        creator: &Arc<dyn RenderDevice + Send + Sync>,
        generation: u64,
        frame: u64,
        snapshot: &MaterialBufferSnapshot,
    ) -> bool {
        if self.frame_index != frame
            || self.device_generation != generation
            || !Arc::ptr_eq(&self.creator, creator)
            || !self
                .recorder
                .gi_feedback
                .as_ref()
                .is_some_and(|region| region.recorded.load(Ordering::Acquire))
        {
            return false;
        }
        let Some(bundle) = &self.recorder.frame_owner else {
            return false;
        };
        let material = bundle.material();
        material.headers() == snapshot.headers()
            && material.parameters() == snapshot.parameters()
            && material.textures() == snapshot.textures()
            && material.material_epoch() == snapshot.material_epoch()
            && material.execution_table_version() == snapshot.execution_table_version()
            && material.vt_publication_generation() == snapshot.vt_publication_generation()
            && Arc::ptr_eq(&snapshot.device_identity(), creator)
    }
}

#[cfg(test)]
#[path = "../../text/unit/lighting_trace_gi_lifetime.rs"]
mod tests;
