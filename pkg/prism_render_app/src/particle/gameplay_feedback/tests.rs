//! Controlled tickets test ownership and scheduling, not GPU execution.

use super::*;
use crate::config::RenderAppConfig;
use crate::particle::simulation_input_tests::{particle_device, routed_simulation_app};
use prism_app::{App, FixedPreUpdate};
use prism_particle_app::ParticleSimulationConfig;
use prism_render_driver::{
    BufferId, CommandBuffer, CompletionToken, FrameSync, ImageDataLayout, Limits, TextureWrite,
};
use prism_render_driver_null::{NullDevice, NullQueue};
use std::sync::atomic::{AtomicUsize, Ordering};

#[path = "gpu.rs"]
mod gpu;

#[derive(Default)]
struct TicketState {
    completion: Option<Result<Vec<Vec<u8>>, BufferReadbackError>>,
    polls: usize,
    drops: usize,
}

struct Ticket(Arc<Mutex<TicketState>>);

impl BufferReadback for Ticket {
    fn try_complete(&mut self) -> Result<Option<Vec<Vec<u8>>>, BufferReadbackError> {
        let mut state = self.0.lock().unwrap();
        state.polls += 1;
        state.completion.take().transpose()
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.0.lock().unwrap().drops += 1;
    }
}

struct Request {
    ranges: Vec<BufferReadbackRange>,
    submitted: usize,
    ticket: Arc<Mutex<TicketState>>,
}

#[derive(Default)]
struct Queue {
    requests: Mutex<Vec<Request>>,
    submissions: AtomicUsize,
    attempts: AtomicUsize,
    failure: Mutex<Option<BufferReadbackError>>,
}

impl Queue {
    fn complete(&self, index: usize, bytes: Vec<Vec<u8>>) {
        self.requests.lock().unwrap()[index]
            .ticket
            .lock()
            .unwrap()
            .completion = Some(Ok(bytes));
    }

    fn error(&self, index: usize, error: BufferReadbackError) {
        self.requests.lock().unwrap()[index]
            .ticket
            .lock()
            .unwrap()
            .completion = Some(Err(error));
    }

    fn ticket(&self, index: usize) -> Arc<Mutex<TicketState>> {
        self.requests.lock().unwrap()[index].ticket.clone()
    }
}

impl RenderQueue for Queue {
    fn write_buffer(&self, _: BufferId, _: u64, _: &[u8]) {}
    fn write_texture(&self, _: TextureWrite, _: &[u8], _: ImageDataLayout) {
        panic!("feedback does not upload textures");
    }
    fn submit(&self, _: &[CommandBuffer]) {
        self.submissions.fetch_add(1, Ordering::Relaxed);
    }
    fn request_buffer_readback(
        &self,
        ranges: &[BufferReadbackRange],
        max_bytes: u64,
    ) -> Result<Box<dyn BufferReadback>, BufferReadbackError> {
        self.attempts.fetch_add(1, Ordering::Relaxed);
        if let Some(error) = *self.failure.lock().unwrap() {
            return Err(error);
        }
        assert_eq!(ranges.len(), 2);
        assert_eq!(
            ranges.iter().map(|range| range.size).sum::<u64>(),
            max_bytes
        );
        let ticket = Arc::new(Mutex::new(TicketState::default()));
        self.requests.lock().unwrap().push(Request {
            ranges: ranges.to_vec(),
            submitted: self.submissions.load(Ordering::Relaxed),
            ticket: ticket.clone(),
        });
        Ok(Box::new(Ticket(ticket)))
    }
}

impl FrameSync for Queue {
    fn submit_tracked(&self, commands: &[CommandBuffer]) -> CompletionToken {
        self.submit(commands);
        Box::new(())
    }
    fn wait_for(&self, _: &(dyn core::any::Any + Send + Sync)) -> bool {
        true
    }
    fn wait_idle(&self) -> bool {
        panic!("feedback must never wait for GPU idle");
    }
    fn on_submitted_work_done(&self, _: Box<dyn FnOnce() + Send + 'static>) {
        panic!("feedback must poll; no callback dependency");
    }
}

fn config() -> ParticleGameplayFeedbackConfig {
    ParticleGameplayFeedbackConfig {
        max_events_per_tick: 4,
        max_pending_tickets: 4,
        max_inflight_bytes: 4 * (CONTROL_BYTES + 4 * GPU_EVENT_STRIDE),
        max_captures_per_frame: 4,
        max_polls_per_frame: 4,
        max_ready_events: 16,
        max_latency_frames: 8,
    }
}

struct Fixture {
    app: App,
    render: World,
    device: NullDevice,
    queue: Queue,
    state: Option<ParticleGpuState>,
    feedback: ParticleGameplayFeedback,
    baseline: usize,
}

impl Fixture {
    fn new(config: ParticleGameplayFeedbackConfig) -> Self {
        let (device, _) = particle_device(Limits::desktop());
        let baseline = device.live_resource_count();
        let (mut app, mut render) = routed_simulation_app();
        let feedback = ParticleGameplayFeedback::new(config).unwrap();
        app.insert_resource(feedback.clone());
        extract_particle_simulation_inputs(app.world_mut(), &mut render);
        let mut state = ParticleGpuState::new(&device, Arc::new(device.clone()), 1, 4).unwrap();
        state.set_gameplay_feedback(Some(feedback.clone()));
        Self {
            app,
            render,
            device,
            queue: Queue::default(),
            state: Some(state),
            feedback,
            baseline,
        }
    }

    fn ticks(&mut self, count: usize) {
        for _ in 0..count {
            self.app.world_mut().run_schedule(FixedPreUpdate);
        }
        extract_particle_simulation_inputs(self.app.world_mut(), &mut self.render);
    }

    fn prepare(&mut self, frame: u64) {
        self.state
            .as_mut()
            .unwrap()
            .prepare_gpu_snapshot(
                &self.queue,
                &RenderAppConfig::default(),
                self.render.resource_mut::<ParticleGpuSimulationInputs>(),
                frame,
            )
            .unwrap();
    }

    fn payload(&self, records: &[(u32, u32, [f32; 4])], total: u32) -> Vec<Vec<u8>> {
        payload(
            self.state.as_ref().unwrap().gpu_simulation.event_capacity(),
            self.feedback
                .config
                .max_events_per_tick
                .min(self.state.as_ref().unwrap().gpu_simulation.event_capacity()),
            records,
            total,
        )
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if let Some(state) = self.state.take() {
            state.destroy();
        }
        assert_eq!(
            self.device.live_resource_count(),
            self.baseline,
            "feedback tickets leaked core resources"
        );
    }
}

fn payload(
    source_capacity: u32,
    captured: u32,
    records: &[(u32, u32, [f32; 4])],
    total: u32,
) -> Vec<Vec<u8>> {
    let mut control = vec![0; CONTROL_BYTES as usize];
    let put = |bytes: &mut [u8], word: usize, value: u32| {
        bytes[word * 4..word * 4 + 4].copy_from_slice(&value.to_le_bytes())
    };
    put(&mut control, 0, total);
    // Fixtures can truncate a single channel; ABI counters describe all events.
    put(&mut control, 3, total);
    put(&mut control, 7, total.saturating_sub(source_capacity));
    put(&mut control, 8, total.min(source_capacity));
    let mut data = vec![0; captured as usize * GPU_EVENT_STRIDE as usize];
    for (chunk, (kind, slot, values)) in data
        .chunks_exact_mut(GPU_EVENT_STRIDE as usize)
        .zip(records)
    {
        for (index, value) in values.iter().enumerate() {
            put(chunk, index, value.to_bits());
        }
        put(chunk, 4, *kind);
        put(chunk, 5, *slot);
    }
    vec![control, data]
}

#[test]
fn feedback_budget_rejects_zero_overflow_and_unfunded_staging() {
    let good = config();
    let mut bad = vec![];
    for index in 0..7 {
        let mut item = good;
        match index {
            0 => item.max_events_per_tick = 0,
            1 => item.max_pending_tickets = 0,
            2 => item.max_captures_per_frame = 0,
            3 => item.max_polls_per_frame = 0,
            4 => item.max_ready_events = 0,
            5 => item.max_latency_frames = 0,
            _ => item.max_inflight_bytes -= 1,
        }
        bad.push(item);
    }
    bad.push(ParticleGameplayFeedbackConfig {
        max_pending_tickets: usize::MAX,
        ..good
    });
    bad.push(ParticleGameplayFeedbackConfig {
        max_ready_events: usize::MAX,
        ..good
    });
    for item in bad {
        assert!(matches!(
            ParticleGameplayFeedback::new(item),
            Err(ParticleGameplayFeedbackError::InvalidBudget)
        ));
    }
    assert_eq!(ParticleGameplayFeedback::new(good).unwrap().config(), good);
}

#[test]
fn extraction_shares_main_world_mailbox_and_removal_disables_capture() {
    let mut f = Fixture::new(config());
    let render_mailbox = f.render.resource::<ParticleGameplayFeedback>();
    assert!(render_mailbox.same(&f.feedback));
    f.ticks(1);
    f.prepare(1);
    let ticket = f.queue.ticket(0);
    f.app
        .world_mut()
        .remove_resource::<ParticleGameplayFeedback>();
    extract_particle_simulation_inputs(f.app.world_mut(), &mut f.render);
    assert!(f
        .render
        .get_resource::<ParticleGameplayFeedback>()
        .is_none());
    f.state.as_mut().unwrap().set_gameplay_feedback(None);
    assert_eq!(ticket.lock().unwrap().drops, 1);
    assert_eq!(f.feedback.stats().cancelled_snapshots, 1);
    f.ticks(1);
    f.prepare(2);
    assert_eq!(f.queue.attempts.load(Ordering::Relaxed), 1);
}

#[test]
fn each_fixed_tick_is_copied_before_reset_and_disabled_frames_still_poll() {
    let mut f = Fixture::new(config());
    f.ticks(2);
    f.prepare(1);
    {
        let requests = f.queue.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[1].submitted,
            requests[0].submitted + 1,
            "copy must be placed between simulation ticks"
        );
        assert_eq!(
            requests[0].ranges[0].buffer,
            f.state.as_ref().unwrap().gpu_simulation.control()
        );
        assert_eq!(
            requests[0].ranges[1].buffer,
            f.state.as_ref().unwrap().gpu_simulation.source_events()
        );
    }
    // Completing the second mapping first must not reorder fixed-step events.
    f.queue
        .complete(1, f.payload(&[(3, 1, [4.0, 5.0, 6.0, 0.5])], 1));
    f.prepare(2);
    assert_eq!(f.feedback.ready_len(), 0);
    assert_eq!(f.queue.ticket(0).lock().unwrap().polls, 1);
    assert_eq!(f.queue.ticket(1).lock().unwrap().polls, 0);
    f.queue
        .complete(0, f.payload(&[(2, 0, [1.0, 2.0, 3.0, 0.25])], 1));
    f.render
        .resource_mut::<ParticleGpuSimulationInputs>()
        .enabled = false;
    let submits = f.queue.submissions.load(Ordering::Relaxed);
    f.prepare(3);
    assert_eq!(f.queue.submissions.load(Ordering::Relaxed), submits);
    let events = f
        .app
        .world()
        .resource::<ParticleGameplayFeedback>()
        .drain(usize::MAX);
    assert_eq!(events.len(), 2);
    assert_eq!((events[0].fixed_step, events[1].fixed_step), (1, 2));
    assert_eq!(events[0].kind, EventKind::OnCollision);
    assert_eq!(events[1].kind, EventKind::OnCondition);
    assert_eq!(events[0].position, [1.0, 2.0, 3.0]);
    assert_eq!(events[0].age_seconds, 0.25);
    assert_eq!(events[0].pool_slot, 0);
    assert_eq!(events[0].device_generation, 1);
    assert_eq!(
        events[0].lifecycle_serial,
        f.render
            .resource::<ParticleGpuSimulationInputs>()
            .lifecycle
            .as_ref()
            .unwrap()
            .serial
    );
    assert_eq!(f.feedback.stats().delivered_events, 2);
}

#[test]
fn inflight_capture_poll_and_ready_budgets_drop_without_blocking_simulation() {
    let mut c = config();
    c.max_pending_tickets = 1;
    c.max_captures_per_frame = 1;
    c.max_polls_per_frame = 1;
    c.max_events_per_tick = 2;
    c.max_ready_events = 1;
    c.max_inflight_bytes = CONTROL_BYTES + 2 * GPU_EVENT_STRIDE;
    let mut f = Fixture::new(c);
    f.ticks(3);
    f.prepare(1);
    assert_eq!(f.state.as_ref().unwrap().applied_steps, 3);
    assert_eq!(f.feedback.stats().requested_snapshots, 1);
    assert_eq!(f.feedback.stats().dropped_snapshots, 2);
    assert_eq!(
        f.state.as_ref().unwrap().gameplay_readbacks.inflight_bytes,
        c.max_inflight_bytes
    );
    f.queue
        .complete(0, f.payload(&[(0, 0, [0.0; 4]), (0, 1, [0.0; 4])], 8));
    f.prepare(2);
    assert_eq!(f.feedback.ready_len(), 1);
    assert_eq!(f.feedback.stats().truncated_events, 6);
    assert_eq!(f.feedback.stats().ready_overflow_events, 1);
    assert_eq!(
        f.state.as_ref().unwrap().gameplay_readbacks.inflight_bytes,
        0
    );
    assert_eq!(f.feedback.drain(0).len(), 0);
    assert_eq!(f.feedback.drain(1).len(), 1);
    assert_eq!(f.feedback.drain(1).len(), 0);
}

#[test]
fn captures_and_polls_are_bounded_across_repeated_prepare_in_one_frame() {
    let mut c = config();
    c.max_captures_per_frame = 1;
    c.max_polls_per_frame = 1;
    let mut f = Fixture::new(c);
    f.ticks(1);
    f.prepare(1);
    f.ticks(1);
    f.prepare(1);
    f.prepare(1);
    assert_eq!(f.queue.attempts.load(Ordering::Relaxed), 1);
    assert_eq!(f.queue.ticket(0).lock().unwrap().polls, 1);
    f.queue.complete(0, f.payload(&[], 0));
    f.prepare(1);
    assert_eq!(f.feedback.stats().completed_snapshots, 0);
    f.prepare(2);
    assert_eq!(f.feedback.stats().completed_snapshots, 1);
}

#[test]
fn pending_and_unclaimed_events_expire_even_when_no_ticks_arrive() {
    let mut c = config();
    c.max_latency_frames = 1;
    let mut f = Fixture::new(c);
    f.ticks(1);
    f.prepare(1);
    let ticket = f.queue.ticket(0);
    f.prepare(3);
    assert_eq!(ticket.lock().unwrap().polls, 0);
    assert_eq!(ticket.lock().unwrap().drops, 1);
    assert_eq!(f.feedback.stats().expired_snapshots, 1);
    f.ticks(1);
    f.prepare(4);
    f.queue.complete(1, f.payload(&[(1, 0, [0.0; 4])], 1));
    f.prepare(5);
    assert_eq!(f.feedback.ready_len(), 1);
    f.prepare(6);
    assert_eq!(f.feedback.ready_len(), 0);
    assert_eq!(f.feedback.stats().expired_ready_events, 1);
}

#[test]
fn lifecycle_reset_and_missing_lifecycle_cancel_old_tickets_without_polling() {
    let mut f = Fixture::new(config());
    f.ticks(1);
    f.prepare(1);
    let old = f.queue.ticket(0);
    f.queue.complete(0, f.payload(&[(0, 0, [0.0; 4])], 1));
    f.app
        .world_mut()
        .resource_mut::<ParticleSimulationConfig>()
        .reset();
    f.ticks(1);
    f.prepare(2);
    assert_eq!(old.lock().unwrap().polls, 0);
    assert_eq!(old.lock().unwrap().drops, 1);
    assert_eq!(f.feedback.ready_len(), 0);
    assert_eq!(f.feedback.stats().cancelled_snapshots, 1);
    let next = f.queue.ticket(1);
    let inputs = f.render.resource_mut::<ParticleGpuSimulationInputs>();
    inputs.lifecycle = None;
    inputs.enabled = false;
    f.prepare(3);
    assert_eq!(next.lock().unwrap().polls, 0);
    assert_eq!(next.lock().unwrap().drops, 1);
    assert_eq!(f.feedback.stats().cancelled_snapshots, 2);
}

#[test]
fn reconstruction_replays_committed_steps_without_duplicate_feedback() {
    let mut f = Fixture::new(config());
    f.ticks(2);
    f.prepare(1);
    f.queue.complete(0, f.payload(&[(0, 0, [0.0; 4])], 1));
    f.queue.complete(1, f.payload(&[(1, 0, [0.0; 4])], 1));
    f.prepare(2);
    assert_eq!(f.feedback.drain(8).len(), 2);
    f.state.take().unwrap().destroy();
    let mut rebuilt = ParticleGpuState::new(&f.device, Arc::new(f.device.clone()), 2, 4).unwrap();
    rebuilt.set_gameplay_feedback(Some(f.feedback.clone()));
    f.state = Some(rebuilt);
    f.prepare(3);
    assert_eq!(f.state.as_ref().unwrap().applied_steps, 2);
    assert_eq!(f.queue.attempts.load(Ordering::Relaxed), 2);
    assert_eq!(f.feedback.stats().replayed_steps_skipped, 2);
    f.ticks(1);
    f.prepare(4);
    assert_eq!(f.queue.attempts.load(Ordering::Relaxed), 3);
    f.queue
        .complete(2, f.payload(&[(3, 0, [2.0, 0.0, 0.0, 1.0])], 1));
    f.prepare(5);
    let events = f.feedback.drain(8);
    assert_eq!(events.len(), 1);
    assert_eq!((events[0].fixed_step, events[0].device_generation), (3, 2));
}

#[test]
fn pending_ticket_pins_core_until_cancel_and_abandon_revokes_delivery() {
    let mut f = Fixture::new(config());
    f.ticks(1);
    f.prepare(1);
    let ticket = f.queue.ticket(0);
    let weak = Arc::downgrade(&f.state.as_ref().unwrap().core_lease);
    assert!(Arc::strong_count(&f.state.as_ref().unwrap().core_lease) >= 2);
    f.queue.complete(0, f.payload(&[(0, 0, [0.0; 4])], 1));
    f.state.as_ref().unwrap().abandon();
    f.render
        .resource_mut::<ParticleGpuSimulationInputs>()
        .enabled = false;
    f.prepare(2);
    assert_eq!(f.feedback.ready_len(), 0);
    assert_eq!(ticket.lock().unwrap().polls, 0);
    assert_eq!(ticket.lock().unwrap().drops, 1);
    // A lost device deliberately does not explicitly destroy native objects.
    // Null does not simulate backend loss cleanup, so waive only that counter.
    f.state.take().unwrap().destroy();
    assert!(weak.upgrade().is_none());
    f.baseline = f.device.live_resource_count();
}

#[test]
fn state_destroy_cancels_pending_ticket_and_releases_healthy_device() {
    let mut f = Fixture::new(config());
    f.ticks(1);
    f.prepare(1);
    let ticket = f.queue.ticket(0);
    let weak = Arc::downgrade(&f.state.as_ref().unwrap().core_lease);
    f.state.take().unwrap().destroy();
    assert_eq!(ticket.lock().unwrap().drops, 1);
    assert!(weak.upgrade().is_none());
    assert_eq!(f.feedback.stats().cancelled_snapshots, 1);
}

#[test]
fn generation_change_discards_old_mapping_and_ready_inbox() {
    let mut f = Fixture::new(config());
    f.ticks(2);
    f.prepare(1);
    f.queue.complete(0, f.payload(&[(0, 0, [0.0; 4])], 1));
    f.prepare(2);
    assert_eq!(f.feedback.ready_len(), 1);
    let late = f.queue.ticket(1);
    f.state.as_mut().unwrap().device_generation = 2;
    f.prepare(3);
    assert_eq!(f.feedback.ready_len(), 0);
    assert_eq!(late.lock().unwrap().drops, 1);
    assert_eq!(f.feedback.stats().cancelled_snapshots, 1);
}

#[test]
fn request_errors_and_mapping_errors_are_observable_and_nonfatal() {
    for error in [
        BufferReadbackError::Unsupported,
        BufferReadbackError::DeviceLost,
        BufferReadbackError::ResourceUnavailable,
        BufferReadbackError::MapFailed,
        BufferReadbackError::BudgetExceeded {
            requested: 100,
            limit: 1,
        },
    ] {
        let mut f = Fixture::new(config());
        *f.queue.failure.lock().unwrap() = Some(error);
        f.ticks(2);
        f.prepare(1);
        assert_eq!(f.state.as_ref().unwrap().applied_steps, 2);
        assert_eq!(f.feedback.stats().dropped_snapshots, 2);
        assert_eq!(
            f.feedback.stats().last_error,
            Some(ParticleGameplayFeedbackError::Readback(error))
        );
        if error == BufferReadbackError::Unsupported {
            assert_eq!(f.queue.attempts.load(Ordering::Relaxed), 1);
        }
    }
    for error in [
        BufferReadbackError::DeviceLost,
        BufferReadbackError::MapFailed,
        BufferReadbackError::Consumed,
    ] {
        let mut f = Fixture::new(config());
        f.ticks(1);
        f.prepare(1);
        f.queue.error(0, error);
        f.prepare(2);
        assert_eq!(
            f.feedback.stats().last_error,
            Some(ParticleGameplayFeedbackError::Readback(error))
        );
        assert_eq!(f.feedback.stats().dropped_snapshots, 1);
        assert_eq!(f.queue.ticket(0).lock().unwrap().drops, 1);
    }
}

#[test]
fn malformed_abi_rejects_whole_snapshot_without_partial_gameplay_delivery() {
    for case in 0..9 {
        let mut f = Fixture::new(config());
        f.ticks(1);
        f.prepare(1);
        let mut bytes = f.payload(&[(0, 0, [0.0; 4]), (3, 1, [1.0; 4])], 2);
        match case {
            0 => {
                bytes.pop();
            }
            1 => {
                bytes[0].pop();
            }
            2 => {
                bytes[1].pop();
            }
            3 => bytes[1][48..52].copy_from_slice(&4_u32.to_le_bytes()),
            4 => bytes[1][52..56].copy_from_slice(&4_u32.to_le_bytes()),
            5 => bytes[1][32..36].copy_from_slice(&f32::NAN.to_le_bytes()),
            6 => bytes[1][44..48].copy_from_slice(&(-1.0_f32).to_le_bytes()),
            7 => bytes[1][52..56].copy_from_slice(&0_u32.to_le_bytes()),
            _ => bytes[0][28..32].copy_from_slice(&1_u32.to_le_bytes()),
        }
        // Case 7 must repeat both slot and kind, not merely share one slot.
        if case == 7 {
            bytes[1][48..52].copy_from_slice(&0_u32.to_le_bytes());
        }
        f.queue.complete(0, bytes);
        f.prepare(2);
        assert_eq!(f.feedback.ready_len(), 0, "case {case}");
        assert_eq!(
            f.feedback.stats().last_error,
            Some(ParticleGameplayFeedbackError::InvalidPayload),
            "case {case}"
        );
    }
}

#[test]
fn real_null_backend_reports_unsupported_without_faking_events() {
    let mut f = Fixture::new(config());
    f.ticks(2);
    let queue = NullQueue::new();
    f.state
        .as_mut()
        .unwrap()
        .prepare_gpu_snapshot(
            &queue,
            &RenderAppConfig::default(),
            f.render.resource_mut::<ParticleGpuSimulationInputs>(),
            1,
        )
        .unwrap();
    assert_eq!(f.feedback.stats().requested_snapshots, 0);
    assert_eq!(f.feedback.stats().dropped_snapshots, 2);
    assert_eq!(
        f.feedback.stats().last_error,
        Some(ParticleGameplayFeedbackError::Readback(
            BufferReadbackError::Unsupported
        ))
    );
    assert_eq!(f.feedback.ready_len(), 0);
}
