//! Opt-in, lossy gameplay feedback from the real simulation event output.
//!
//! Insert `ParticleGameplayFeedback` in the main world before extraction; a
//! clone is the same bounded mailbox, so gameplay may drain it without naming
//! a GPU device. No callback, GPU wait, or CPU simulation is used. These are
//! observational events, not authoritative collision/gameplay decisions.

use super::{ParticleCoreLease, ParticleGpuSimulationInputs, ParticleGpuState};
use prism_ecs::{prelude::Resource, world::World};
use prism_particle_app::ParticleSimulationLifecycle;
use prism_render_architecture::particle::events::EventKind;
use prism_render_driver::{BufferReadback, BufferReadbackError, BufferReadbackRange, RenderQueue};
use prism_render_gpudriven::gpu_simulation::{CONTROL_WORDS, GPU_EVENT_STRIDE};
use std::collections::VecDeque;
use std::sync::{atomic::Ordering, Arc, Mutex, MutexGuard, Weak};

const CONTROL_BYTES: u64 = CONTROL_WORDS as u64 * 4;

/// All limits are independent of particle capacity and render-camera count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParticleGameplayFeedbackConfig {
    pub max_events_per_tick: u32,
    pub max_pending_tickets: usize,
    /// Hard aggregate staging budget, including the control block per ticket.
    pub max_inflight_bytes: u64,
    pub max_captures_per_frame: usize,
    pub max_polls_per_frame: usize,
    pub max_ready_events: usize,
    /// Pending/ready data expires in render frames, even while simulation pauses.
    pub max_latency_frames: u64,
}

impl Default for ParticleGameplayFeedbackConfig {
    fn default() -> Self {
        Self {
            max_events_per_tick: 256,
            max_pending_tickets: 4,
            max_inflight_bytes: 4 * (CONTROL_BYTES + 256 * GPU_EVENT_STRIDE),
            max_captures_per_frame: 4,
            max_polls_per_frame: 4,
            max_ready_events: 1024,
            max_latency_frames: 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleGameplayFeedbackError {
    InvalidBudget,
    Readback(BufferReadbackError),
    InvalidPayload,
}

/// Identity is (lifecycle, fixed step, pool slot, kind), not a stable particle id.
/// Slot reuse MUST NOT be used to address a gameplay entity. Generic collision
/// events contain neither a hit entity nor a first-contact classification.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleGameplayEvent {
    pub lifecycle_serial: u64,
    pub device_generation: u64,
    pub fixed_step: u64,
    pub render_frame: u64,
    pub pool_slot: u32,
    pub kind: EventKind,
    pub position: [f32; 3],
    pub age_seconds: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParticleGameplayFeedbackStats {
    pub requested_snapshots: u64,
    pub completed_snapshots: u64,
    pub dropped_snapshots: u64,
    pub expired_snapshots: u64,
    pub replayed_steps_skipped: u64,
    /// Exact events excluded by the GPU source capacity or readback prefix.
    pub truncated_events: u64,
    pub ready_overflow_events: u64,
    pub expired_ready_events: u64,
    pub cancelled_snapshots: u64,
    pub delivered_events: u64,
    pub last_error: Option<ParticleGameplayFeedbackError>,
}

#[derive(Default)]
struct Mailbox {
    lifecycle: Weak<ParticleSimulationLifecycle>,
    generation: Option<u64>,
    // Survives GPU-state reconstruction; even dropped snapshots are not replayed.
    observed_step: u64,
    ready: VecDeque<ParticleGameplayEvent>,
    stats: ParticleGameplayFeedbackStats,
}

/// Cloneable main/render-world mailbox. Construction validates every bound.
/// Removing this resource at extraction disables capture and cancels tickets.
#[derive(Clone)]
pub struct ParticleGameplayFeedback {
    config: ParticleGameplayFeedbackConfig,
    mailbox: Arc<Mutex<Mailbox>>,
}

impl Resource for ParticleGameplayFeedback {}

impl Default for ParticleGameplayFeedback {
    fn default() -> Self {
        Self::new(ParticleGameplayFeedbackConfig::default()).expect("valid default feedback budget")
    }
}

impl ParticleGameplayFeedback {
    pub fn new(
        config: ParticleGameplayFeedbackConfig,
    ) -> Result<Self, ParticleGameplayFeedbackError> {
        let snapshot = CONTROL_BYTES + u64::from(config.max_events_per_tick) * GPU_EVENT_STRIDE;
        let worst = u64::try_from(config.max_pending_tickets)
            .ok()
            .and_then(|count| snapshot.checked_mul(count));
        if config.max_events_per_tick == 0
            || config.max_pending_tickets == 0
            || config.max_captures_per_frame == 0
            || config.max_polls_per_frame == 0
            || config.max_ready_events == 0
            || config.max_latency_frames == 0
            || config
                .max_ready_events
                .checked_mul(core::mem::size_of::<ParticleGameplayEvent>())
                .is_none()
            || worst.is_none_or(|bytes| bytes > config.max_inflight_bytes)
        {
            return Err(ParticleGameplayFeedbackError::InvalidBudget);
        }
        Ok(Self {
            config,
            mailbox: Arc::new(Mutex::new(Mailbox::default())),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Mailbox> {
        self.mailbox
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn config(&self) -> ParticleGameplayFeedbackConfig {
        self.config
    }

    /// Nonblocking with respect to GPU progress. At most `max_events` are drained.
    /// Call from gameplay, not a render callback; no GPU object escapes the mailbox.
    pub fn drain(&self, max_events: usize) -> Vec<ParticleGameplayEvent> {
        let mut mailbox = self.lock();
        let count = max_events.min(mailbox.ready.len());
        let events = mailbox.ready.drain(..count).collect();
        mailbox.stats.delivered_events =
            mailbox.stats.delivered_events.saturating_add(count as u64);
        events
    }

    pub fn stats(&self) -> ParticleGameplayFeedbackStats {
        self.lock().stats.clone()
    }
    pub fn ready_len(&self) -> usize {
        self.lock().ready.len()
    }

    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.mailbox, &other.mailbox)
    }

    fn synchronize(&self, lifecycle: Option<&Arc<ParticleSimulationLifecycle>>, generation: u64) {
        let mut mailbox = self.lock();
        let same_lifecycle = lifecycle.is_some_and(|current| {
            mailbox
                .lifecycle
                .upgrade()
                .is_some_and(|old| Arc::ptr_eq(&old, current))
        });
        if !same_lifecycle {
            mailbox.observed_step = 0;
            mailbox.lifecycle = lifecycle.map_or_else(Weak::new, Arc::downgrade);
        }
        if !same_lifecycle || mailbox.generation != Some(generation) {
            mailbox.ready.clear();
        }
        mailbox.generation = Some(generation);
    }
}

/// Preserve the existing extraction entrypoint and attach only the opt-in resource.
pub fn extract_particle_simulation_inputs(main: &mut World, render: &mut World) {
    prism_particle_app::extract_particle_simulation_inputs(main, render);
    if let Some(feedback) = main.get_resource::<ParticleGameplayFeedback>().cloned() {
        render.insert_resource(feedback);
    } else {
        render.remove_resource::<ParticleGameplayFeedback>();
    }
}

struct Pending {
    ticket: Box<dyn BufferReadback>,
    lifecycle: Arc<ParticleSimulationLifecycle>,
    core: Arc<ParticleCoreLease>,
    generation: u64,
    step: u64,
    frame: u64,
    particle_capacity: u32,
    source_capacity: u32,
    captured: u32,
    bytes: u64,
}

/// GPU-owned tickets are deliberately separate from the gameplay mailbox.
#[derive(Default)]
pub(super) struct GameplayReadbacks {
    feedback: Option<ParticleGameplayFeedback>,
    pending: VecDeque<Pending>,
    frame: Option<u64>,
    captures: usize,
    polls: usize,
    inflight_bytes: u64,
    unsupported_generation: Option<u64>,
}

impl GameplayReadbacks {
    fn cancel_all(&mut self) {
        if let Some(feedback) = &self.feedback {
            let mut mailbox = feedback.lock();
            mailbox.stats.cancelled_snapshots = mailbox
                .stats
                .cancelled_snapshots
                .saturating_add(self.pending.len() as u64);
        }
        self.pending.clear();
        self.inflight_bytes = 0;
    }

    pub(super) fn attach(&mut self, feedback: Option<ParticleGameplayFeedback>) {
        if self
            .feedback
            .as_ref()
            .zip(feedback.as_ref())
            .is_some_and(|(a, b)| a.same(b))
        {
            return;
        }
        self.cancel_all();
        self.feedback = feedback;
        self.unsupported_generation = None;
    }

    fn begin_frame(&mut self, frame: u64) {
        if self.frame != Some(frame) {
            self.frame = Some(frame);
            self.captures = 0;
            self.polls = 0;
        }
    }

    pub(super) fn poll(
        &mut self,
        lifecycle: Option<&Arc<ParticleSimulationLifecycle>>,
        generation: u64,
        frame: u64,
    ) {
        self.begin_frame(frame);
        let Some(feedback) = self.feedback.clone() else {
            return;
        };
        feedback.synchronize(lifecycle, generation);
        let config = feedback.config;
        {
            let mut mailbox = feedback.lock();
            let before = mailbox.ready.len();
            mailbox.ready.retain(|event| {
                frame.saturating_sub(event.render_frame) <= config.max_latency_frames
            });
            mailbox.stats.expired_ready_events = mailbox
                .stats
                .expired_ready_events
                .saturating_add((before - mailbox.ready.len()) as u64);
        }
        // Oldest first: keep fixed-step delivery order even if mappings finish
        // out of order. A stuck head expires; there is no unbounded retry loop.
        while self.polls < config.max_polls_per_frame {
            let Some(mut pending) = self.pending.pop_front() else {
                break;
            };
            self.polls += 1;
            let stale = pending.generation != generation
                || !pending.core.usable.load(Ordering::Acquire)
                || lifecycle.is_none_or(|current| !Arc::ptr_eq(current, &pending.lifecycle));
            let expired = frame.saturating_sub(pending.frame) > config.max_latency_frames;
            if stale || expired {
                self.inflight_bytes -= pending.bytes;
                let mut mailbox = feedback.lock();
                if stale {
                    mailbox.stats.cancelled_snapshots =
                        mailbox.stats.cancelled_snapshots.saturating_add(1);
                } else {
                    mailbox.stats.expired_snapshots =
                        mailbox.stats.expired_snapshots.saturating_add(1);
                }
                continue;
            }
            match pending.ticket.try_complete() {
                Ok(None) => {
                    self.pending.push_front(pending);
                    break;
                }
                result => {
                    self.inflight_bytes -= pending.bytes;
                    let decoded = match result {
                        Ok(Some(bytes)) => decode(&pending, bytes),
                        Err(error) => Err(ParticleGameplayFeedbackError::Readback(error)),
                        Ok(None) => unreachable!(),
                    };
                    let mut mailbox = feedback.lock();
                    match decoded {
                        Ok((events, truncated)) => {
                            mailbox.stats.completed_snapshots =
                                mailbox.stats.completed_snapshots.saturating_add(1);
                            mailbox.stats.truncated_events =
                                mailbox.stats.truncated_events.saturating_add(truncated);
                            let room = config.max_ready_events.saturating_sub(mailbox.ready.len());
                            mailbox.stats.ready_overflow_events = mailbox
                                .stats
                                .ready_overflow_events
                                .saturating_add(events.len().saturating_sub(room) as u64);
                            mailbox.ready.extend(events.into_iter().take(room));
                        }
                        Err(error) => {
                            mailbox.stats.dropped_snapshots =
                                mailbox.stats.dropped_snapshots.saturating_add(1);
                            mailbox.stats.last_error = Some(error);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn abandon(&self) {
        if let Some(feedback) = &self.feedback {
            feedback.lock().ready.clear();
        }
    }
}

impl Drop for GameplayReadbacks {
    fn drop(&mut self) {
        self.cancel_all();
    }
}

impl ParticleGpuState {
    /// For explicit/manual render drivers. Normal extraction attaches the main
    /// world's resource automatically. `None` cancels delivery, never waits.
    pub fn set_gameplay_feedback(&mut self, feedback: Option<ParticleGameplayFeedback>) {
        self.gameplay_readbacks.attach(feedback);
    }

    pub(super) fn capture_gameplay_feedback<Q: RenderQueue>(
        &mut self,
        queue: &Q,
        inputs: &ParticleGpuSimulationInputs,
        frame: u64,
    ) {
        let Some(feedback) = self.gameplay_readbacks.feedback.clone() else {
            return;
        };
        let Some(lifecycle) = self.lifecycle.clone() else {
            return;
        };
        let state = &mut self.gameplay_readbacks;
        state.begin_frame(frame);
        feedback.synchronize(Some(&lifecycle), self.device_generation);
        let mut mailbox = feedback.lock();
        if self.applied_steps <= inputs.committed_steps
            || self.applied_steps <= mailbox.observed_step
        {
            mailbox.stats.replayed_steps_skipped =
                mailbox.stats.replayed_steps_skipped.saturating_add(1);
            return;
        }
        mailbox.observed_step = self.applied_steps;
        let config = feedback.config;
        let captured = config
            .max_events_per_tick
            .min(self.gpu_simulation.event_capacity());
        let bytes = CONTROL_BYTES + u64::from(captured) * GPU_EVENT_STRIDE;
        if !self.core_lease.usable.load(Ordering::Acquire)
            || state.unsupported_generation == Some(self.device_generation)
            || state.pending.len() >= config.max_pending_tickets
            || state.captures >= config.max_captures_per_frame
            || bytes
                > config
                    .max_inflight_bytes
                    .saturating_sub(state.inflight_bytes)
        {
            mailbox.stats.dropped_snapshots = mailbox.stats.dropped_snapshots.saturating_add(1);
            return;
        }
        state.captures += 1;
        drop(mailbox);
        let ranges = [
            BufferReadbackRange {
                buffer: self.gpu_simulation.control(),
                offset: 0,
                size: CONTROL_BYTES,
            },
            BufferReadbackRange {
                buffer: self.gpu_simulation.source_events(),
                offset: 0,
                size: u64::from(captured) * GPU_EVENT_STRIDE,
            },
        ];
        match queue.request_buffer_readback(&ranges, bytes) {
            Ok(ticket) => {
                state.pending.push_back(Pending {
                    ticket,
                    lifecycle,
                    core: self.core_lease.clone(),
                    generation: self.device_generation,
                    step: self.applied_steps,
                    frame,
                    particle_capacity: self.gpu_simulation.capacity(),
                    source_capacity: self.gpu_simulation.event_capacity(),
                    captured,
                    bytes,
                });
                state.inflight_bytes += bytes;
                let mut mailbox = feedback.lock();
                mailbox.stats.requested_snapshots =
                    mailbox.stats.requested_snapshots.saturating_add(1);
            }
            Err(error) => {
                if error == BufferReadbackError::Unsupported {
                    state.unsupported_generation = Some(self.device_generation);
                }
                let mut mailbox = feedback.lock();
                mailbox.stats.dropped_snapshots = mailbox.stats.dropped_snapshots.saturating_add(1);
                mailbox.stats.last_error = Some(ParticleGameplayFeedbackError::Readback(error));
            }
        }
    }
}

fn decode(
    pending: &Pending,
    bytes: Vec<Vec<u8>>,
) -> Result<(Vec<ParticleGameplayEvent>, u64), ParticleGameplayFeedbackError> {
    let invalid = ParticleGameplayFeedbackError::InvalidPayload;
    if bytes.len() != 2
        || bytes[0].len() != CONTROL_BYTES as usize
        || bytes[1].len() as u64 != u64::from(pending.captured) * GPU_EVENT_STRIDE
    {
        return Err(invalid);
    }
    let word = |data: &[u8], offset: usize| {
        u32::from_le_bytes(
            data[offset..offset + 4]
                .try_into()
                .expect("checked ABI size"),
        )
    };
    let total = word(&bytes[0], 0);
    let retained = total.min(pending.source_capacity);
    let channels: u64 = (3..7).map(|i| u64::from(word(&bytes[0], i * 4))).sum();
    if u64::from(total) > u64::from(pending.particle_capacity) * 3
        || channels != u64::from(total)
        || word(&bytes[0], 28) != total - retained
        || word(&bytes[0], 32) != retained
    {
        return Err(invalid);
    }
    let count = retained.min(pending.captured);
    let mut events = Vec::with_capacity(count as usize);
    let mut previous = None;
    for record in bytes[1]
        .chunks_exact(GPU_EVENT_STRIDE as usize)
        .take(count as usize)
    {
        let raw_kind = word(record, 16);
        let kind = match raw_kind {
            0 => EventKind::OnSpawn,
            1 => EventKind::OnDeath,
            2 => EventKind::OnCollision,
            3 => EventKind::OnCondition,
            _ => return Err(invalid),
        };
        let slot = word(record, 20);
        let payload: [f32; 4] = core::array::from_fn(|i| f32::from_bits(word(record, i * 4)));
        if slot >= pending.particle_capacity
            || payload.iter().any(|value| !value.is_finite())
            || payload[3] < 0.0
            || previous.is_some_and(|key| key >= (slot, raw_kind))
        {
            return Err(invalid);
        }
        previous = Some((slot, raw_kind));
        events.push(ParticleGameplayEvent {
            lifecycle_serial: pending.lifecycle.serial,
            device_generation: pending.generation,
            fixed_step: pending.step,
            render_frame: pending.frame,
            pool_slot: slot,
            kind,
            position: [payload[0], payload[1], payload[2]],
            age_seconds: payload[3],
        });
    }
    Ok((events, u64::from(total - count)))
}

#[cfg(test)]
mod tests;
