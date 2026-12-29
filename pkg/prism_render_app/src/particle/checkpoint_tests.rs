//! Render-world checkpoint lifecycle tests. Tickets are explicitly controlled;
//! real GPU byte/state parity is verified by the simulation checkpoint tests.

use super::*;
use prism_app::FixedPreUpdate;
use prism_particle_app::ParticleSimulationConfig;
use prism_render_driver::{
    BufferReadback, BufferReadbackError, BufferReadbackRange, CommandBuffer, CompletionToken,
    ImageDataLayout, Limits, TextureWrite,
};
use std::sync::atomic::AtomicUsize;

#[derive(Default)]
struct TicketState {
    completion: Option<Result<Vec<Vec<u8>>, BufferReadbackError>>,
    polls: usize,
    consumed: bool,
}

struct Ticket(Arc<Mutex<TicketState>>);

impl BufferReadback for Ticket {
    fn try_complete(&mut self) -> Result<Option<Vec<Vec<u8>>>, BufferReadbackError> {
        let mut state = self.0.lock().unwrap();
        state.polls += 1;
        if state.consumed {
            return Err(BufferReadbackError::Consumed);
        }
        match state.completion.take() {
            None => Ok(None),
            Some(result) => {
                state.consumed = true;
                result.map(Some)
            }
        }
    }
}

struct Request {
    ranges: Vec<BufferReadbackRange>,
    state: Arc<Mutex<TicketState>>,
}

#[derive(Default)]
struct CheckpointQueue {
    writes: Mutex<Vec<(BufferId, u64, Vec<u8>)>>,
    submissions: AtomicUsize,
    requests: Mutex<Vec<Request>>,
}

impl CheckpointQueue {
    fn finish(&self, index: usize) -> Vec<Vec<u8>> {
        let requests = self.requests.lock().unwrap();
        let request = &requests[index];
        // Distinct opaque payloads expose initialize/dt=0/clear overwrites. These
        // are not fake hardware simulation results and never execute on a GPU.
        let bytes: Vec<_> = request
            .ranges
            .iter()
            .enumerate()
            .map(|(index, range)| vec![0x40 + index as u8; range.size as usize])
            .collect();
        request.state.lock().unwrap().completion = Some(Ok(bytes.clone()));
        bytes
    }

    fn submitted(&self) -> usize {
        self.submissions.load(Ordering::Relaxed)
    }
}

impl RenderQueue for CheckpointQueue {
    fn write_buffer(&self, buffer: BufferId, offset: u64, bytes: &[u8]) {
        self.writes
            .lock()
            .unwrap()
            .push((buffer, offset, bytes.to_vec()));
    }

    fn write_texture(&self, _: TextureWrite, _: &[u8], _: ImageDataLayout) {
        panic!("fixed simulation checkpoint path must not upload textures");
    }

    fn submit(&self, _: &[CommandBuffer]) {
        self.submissions.fetch_add(1, Ordering::Relaxed);
    }

    fn request_buffer_readback(
        &self,
        ranges: &[BufferReadbackRange],
        max_bytes: u64,
    ) -> Result<Box<dyn BufferReadback>, BufferReadbackError> {
        let requested = ranges.iter().map(|range| range.size).sum();
        if requested > max_bytes {
            return Err(BufferReadbackError::BudgetExceeded {
                requested,
                limit: max_bytes,
            });
        }
        let state = Arc::new(Mutex::new(TicketState::default()));
        self.requests.lock().unwrap().push(Request {
            ranges: ranges.to_vec(),
            state: state.clone(),
        });
        Ok(Box::new(Ticket(state)))
    }
}

impl FrameSync for CheckpointQueue {
    fn submit_tracked(&self, commands: &[CommandBuffer]) -> CompletionToken {
        self.submit(commands);
        Box::new(())
    }

    fn wait_for(&self, _: &(dyn core::any::Any + Send + Sync)) -> bool {
        true
    }

    fn wait_idle(&self) -> bool {
        panic!("healthy checkpoint capture/restore must not wait for device idle");
    }

    fn on_submitted_work_done(&self, callback: Box<dyn FnOnce() + Send + 'static>) {
        callback();
    }
}

#[test]
fn completed_checkpoint_publishes_without_another_tick_when_paused_disabled_or_camera_less() {
    for mode in 0..3 {
        let (device, _) = simulation_input_tests::particle_device(Limits::desktop());
        let baseline = device.live_resource_count();
        let (mut app, mut render) = simulation_input_tests::routed_simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .checkpoint_interval_steps = 1;
        let queue = CheckpointQueue::default();
        let mut state = ParticleGpuState::new(&device, Arc::new(device.clone()), 1, 4).unwrap();
        if mode == 2 {
            state.native_views = Some(NativeParticleViews::default());
        }
        app.world_mut().run_schedule(FixedPreUpdate);
        extract_particle_simulation_inputs(app.world_mut(), &mut render);
        state
            .prepare_gpu_snapshot(
                &queue,
                &RenderAppConfig::default(),
                render.resource_mut::<ParticleGpuSimulationInputs>(),
                1,
            )
            .unwrap();
        assert_eq!(queue.requests.lock().unwrap().len(), 1);
        let bytes = queue.finish(0);
        let submitted = queue.submitted();
        let config = app.world_mut().resource_mut::<ParticleSimulationConfig>();
        if mode == 1 {
            config.enabled = false;
        } else {
            config.paused = true;
        }
        app.world_mut().run_schedule(FixedPreUpdate);
        extract_particle_simulation_inputs(app.world_mut(), &mut render);
        let inputs = render.resource_mut::<ParticleGpuSimulationInputs>();
        state
            .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), inputs, 2)
            .unwrap();
        assert_eq!(
            queue.submitted(),
            submitted,
            "polling may not simulate a zero-step frame"
        );
        assert_eq!(inputs.checkpoint.as_ref().unwrap().step(), 1);
        assert_eq!(inputs.checkpoint.as_ref().unwrap().buffers(), bytes);
        assert_eq!(inputs.history_start_step, 1);
        assert!(inputs.segments.is_empty());
        assert!(inputs.checkpoint_error.is_none());
        assert!(state.pending_checkpoint.is_none());
        if mode != 0 {
            assert!(state.fabric_gpu_frame().is_none());
        }
        state.destroy();
        assert_eq!(device.live_resource_count(), baseline);
    }
}

#[test]
fn durable_checkpoint_survives_device_state_replacement_without_bootstrap_or_zero_dt_dispatch() {
    let (device, _) = simulation_input_tests::particle_device(Limits::desktop());
    let baseline = device.live_resource_count();
    let (mut app, mut render) = simulation_input_tests::routed_simulation_app();
    app.world_mut()
        .resource_mut::<ParticleSimulationConfig>()
        .checkpoint_interval_steps = 1;
    let queue = CheckpointQueue::default();
    let mut state = ParticleGpuState::new(&device, Arc::new(device.clone()), 1, 4).unwrap();
    app.world_mut().run_schedule(FixedPreUpdate);
    extract_particle_simulation_inputs(app.world_mut(), &mut render);
    state
        .prepare_gpu_snapshot(
            &queue,
            &RenderAppConfig::default(),
            render.resource_mut::<ParticleGpuSimulationInputs>(),
            1,
        )
        .unwrap();
    let bytes = queue.finish(0);
    let inputs = render.resource_mut::<ParticleGpuSimulationInputs>();
    state
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), inputs, 2)
        .unwrap();
    let checkpoint = inputs.checkpoint.clone().unwrap();
    state.destroy();
    assert_eq!(device.live_resource_count(), baseline);

    let mut replacement = ParticleGpuState::new(&device, Arc::new(device.clone()), 2, 4).unwrap();
    queue.writes.lock().unwrap().clear();
    let submitted = queue.submitted();
    replacement
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), inputs, 3)
        .unwrap();
    assert_eq!(
        queue.submitted(),
        submitted,
        "restore must not run bootstrap compact/events"
    );
    assert_eq!(replacement.applied_steps, 1);
    assert!(replacement.gpu_initialized);
    assert!(replacement.fabric_gpu_frame().is_some());
    assert_eq!(
        inputs.checkpoint.as_ref().unwrap().buffers().as_ptr(),
        checkpoint.buffers().as_ptr()
    );
    let writes = queue.writes.lock().unwrap();
    for (index, range) in replacement
        .gpu_simulation
        .checkpoint_readback_ranges()
        .iter()
        .enumerate()
    {
        let matching: Vec<_> = writes
            .iter()
            .filter(|(id, _, _)| *id == range.buffer)
            .collect();
        assert_eq!(
            matching.len(),
            1,
            "persistent buffer {index} must be restored exactly once"
        );
        assert_eq!(matching[0].1, 0);
        assert_eq!(matching[0].2, bytes[index]);
    }
    drop(writes);
    app.world_mut().run_schedule(FixedPreUpdate);
    extract_particle_simulation_inputs(app.world_mut(), &mut render);
    let inputs = render.resource_mut::<ParticleGpuSimulationInputs>();
    replacement
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), inputs, 4)
        .unwrap();
    assert_eq!(
        queue.submitted(),
        submitted + 1,
        "only the next fixed tick is submitted"
    );
    assert_eq!(replacement.applied_steps, 2);
    replacement.destroy();
    assert_eq!(device.live_resource_count(), baseline);
}

#[test]
fn pending_checkpoint_stalls_capture_with_complete_prefix_then_releases_backpressure() {
    let (device, _) = simulation_input_tests::particle_device(Limits::desktop());
    let baseline = device.live_resource_count();
    let (mut app, mut render) = simulation_input_tests::routed_simulation_app();
    let config = app.world_mut().resource_mut::<ParticleSimulationConfig>();
    config.max_history_segments = 2;
    config.max_recovery_steps = 3;
    config.checkpoint_interval_steps = 1;
    let queue = CheckpointQueue::default();
    let mut state = ParticleGpuState::new(&device, Arc::new(device.clone()), 1, 4).unwrap();
    for tick in 0..12 {
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .params
            .condition_x = tick as f32;
        app.world_mut().run_schedule(FixedPreUpdate);
        extract_particle_simulation_inputs(app.world_mut(), &mut render);
        let inputs = render.resource_mut::<ParticleGpuSimulationInputs>();
        state
            .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), inputs, tick)
            .unwrap();
        assert_eq!(inputs.history_start_step, 0);
        assert!(inputs.checkpoint.is_none());
        assert_eq!(inputs.total_steps(), (tick + 1).min(2));
        assert_eq!(state.applied_steps, inputs.total_steps());
        assert!(inputs.segments.len() <= 2);
        assert!(inputs.error.is_none());
        assert!(inputs.overflow.is_none());
        assert_eq!(
            queue.requests.lock().unwrap().len(),
            1,
            "at most one staging ticket"
        );
        if tick >= 2 {
            assert!(inputs.checkpoint_backpressure);
        }
    }
    queue.finish(0);
    state
        .prepare_gpu_snapshot(
            &queue,
            &RenderAppConfig::default(),
            render.resource_mut::<ParticleGpuSimulationInputs>(),
            12,
        )
        .unwrap();
    assert_eq!(queue.requests.lock().unwrap().len(), 2);
    queue.finish(1);
    state
        .prepare_gpu_snapshot(
            &queue,
            &RenderAppConfig::default(),
            render.resource_mut::<ParticleGpuSimulationInputs>(),
            13,
        )
        .unwrap();
    let inputs = render.resource::<ParticleGpuSimulationInputs>();
    assert_eq!(inputs.history_start_step, 2);
    assert!(inputs.segments.is_empty());
    assert!(!inputs.checkpoint_backpressure);
    // Extraction informs the main clock that durable history has advanced.
    extract_particle_simulation_inputs(app.world_mut(), &mut render);
    app.world_mut().run_schedule(FixedPreUpdate);
    extract_particle_simulation_inputs(app.world_mut(), &mut render);
    let inputs = render.resource_mut::<ParticleGpuSimulationInputs>();
    state
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), inputs, 14)
        .unwrap();
    assert_eq!(inputs.total_steps(), 3);
    assert_eq!(state.applied_steps, 3);
    state.destroy();
    assert_eq!(device.live_resource_count(), baseline);
}

#[test]
fn stale_checkpoint_tickets_are_discarded_before_polling_or_publishing() {
    for stale in 0..3 {
        let (device, _) = simulation_input_tests::particle_device(Limits::desktop());
        let (mut app, mut render) = simulation_input_tests::routed_simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .checkpoint_interval_steps = 1;
        let queue = CheckpointQueue::default();
        let mut state = ParticleGpuState::new(&device, Arc::new(device.clone()), 1, 4).unwrap();
        app.world_mut().run_schedule(FixedPreUpdate);
        extract_particle_simulation_inputs(app.world_mut(), &mut render);
        state
            .prepare_gpu_snapshot(
                &queue,
                &RenderAppConfig::default(),
                render.resource_mut::<ParticleGpuSimulationInputs>(),
                1,
            )
            .unwrap();
        queue.finish(0);
        match stale {
            0 => {
                app.world_mut()
                    .resource_mut::<ParticleSimulationConfig>()
                    .reset();
                extract_particle_simulation_inputs(app.world_mut(), &mut render);
            }
            1 => state.device_generation += 1,
            2 => state.abandon(),
            _ => unreachable!(),
        }
        let inputs = render.resource_mut::<ParticleGpuSimulationInputs>();
        state.poll_checkpoint(inputs);
        assert!(state.pending_checkpoint.is_none());
        assert!(inputs.checkpoint.is_none());
        assert_eq!(inputs.history_start_step, 0);
        assert_eq!(
            queue.requests.lock().unwrap()[0]
                .state
                .lock()
                .unwrap()
                .polls,
            0
        );
        // Restore the Null lease's usability for explicit fixture cleanup;
        // production lost-device teardown deliberately does not destroy ids.
        state.core_lease.usable.store(true, Ordering::Release);
        state.destroy();
        assert_eq!(device.live_resource_count(), 0);
    }
}

#[test]
fn failed_or_malformed_readback_never_prunes_history_and_can_retry() {
    for malformed in [false, true] {
        let (device, _) = simulation_input_tests::particle_device(Limits::desktop());
        let (mut app, mut render) = simulation_input_tests::routed_simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .checkpoint_interval_steps = 1;
        let queue = CheckpointQueue::default();
        let mut state = ParticleGpuState::new(&device, Arc::new(device.clone()), 1, 4).unwrap();
        app.world_mut().run_schedule(FixedPreUpdate);
        extract_particle_simulation_inputs(app.world_mut(), &mut render);
        state
            .prepare_gpu_snapshot(
                &queue,
                &RenderAppConfig::default(),
                render.resource_mut::<ParticleGpuSimulationInputs>(),
                1,
            )
            .unwrap();
        if malformed {
            let mut bytes = queue.finish(0);
            bytes[3].pop();
            queue.requests.lock().unwrap()[0]
                .state
                .lock()
                .unwrap()
                .completion = Some(Ok(bytes));
        } else {
            queue.requests.lock().unwrap()[0]
                .state
                .lock()
                .unwrap()
                .completion = Some(Err(BufferReadbackError::MapFailed));
        }
        let inputs = render.resource_mut::<ParticleGpuSimulationInputs>();
        state
            .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), inputs, 2)
            .unwrap();
        assert!(inputs.checkpoint.is_none());
        assert!(inputs.checkpoint_error.is_some());
        assert_eq!(inputs.history_start_step, 0);
        assert_eq!(inputs.segments.len(), 1);
        assert_eq!(queue.requests.lock().unwrap().len(), 2);
        queue.finish(1);
        state
            .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), inputs, 3)
            .unwrap();
        assert_eq!(inputs.history_start_step, 1);
        assert!(inputs.checkpoint_error.is_none());
        assert!(inputs.segments.is_empty());
        state.destroy();
        assert_eq!(device.live_resource_count(), 0);
    }
}
