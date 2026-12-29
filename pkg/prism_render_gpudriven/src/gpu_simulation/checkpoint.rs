//! Queue-position snapshots of every persistent simulation output.

use super::*;
pub use prism_render_architecture::particle::checkpoint::ParticleSimulationCheckpoint as GpuSimulationCheckpoint;
use prism_render_architecture::particle::checkpoint::{
    checkpoint_buffer_sizes, ParticleCheckpointError,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuSimulationCheckpointError {
    Invalid(ParticleCheckpointError),
    CapacityMismatch { expected: u32, actual: u32 },
    EventCapacityMismatch { expected: u32, actual: u32 },
}

impl GpuSimulationStage {
    /// Pool, complete control (including previous spawn carry and u64 birth
    /// allocator), active indices, both event outputs, and channel cursors.
    /// The ticket captures these together before subsequent queue submissions.
    pub fn checkpoint_readback_ranges(&self) -> [rhi::BufferReadbackRange; 6] {
        let sizes = checkpoint_buffer_sizes(self.capacity, self.event_capacity)
            .expect("validated simulation capacity");
        let buffers = [
            self.particles,
            self.control,
            self.active_indices,
            self.compact_events,
            self.source_events,
            self.event_cursors,
        ];
        core::array::from_fn(|index| rhi::BufferReadbackRange {
            buffer: buffers[index],
            offset: 0,
            size: sizes[index],
        })
    }

    pub fn checkpoint_byte_size(&self) -> u64 {
        68 * u64::from(self.capacity) + 160 * u64::from(self.event_capacity) + 64
    }

    /// Nonblocking request. Call immediately after submitting tick K and before
    /// writing tick K+1; step K is metadata retained by the caller, not the GPU.
    pub fn request_checkpoint_readback(
        &self,
        queue: &impl RenderQueue,
        max_bytes: u64,
    ) -> Result<alloc::boxed::Box<dyn rhi::BufferReadback>, rhi::BufferReadbackError> {
        queue.request_buffer_readback(&self.checkpoint_readback_ranges(), max_bytes)
    }

    pub fn checkpoint_from_readback(
        &self,
        step: u64,
        buffers: Vec<Vec<u8>>,
    ) -> Result<GpuSimulationCheckpoint, GpuSimulationCheckpointError> {
        GpuSimulationCheckpoint::new(self.capacity, self.event_capacity, step, buffers)
            .map_err(GpuSimulationCheckpointError::Invalid)
    }

    /// Restores exactly the queue-position state, including zero-step event
    /// output. No bootstrap initialization or dt=0 dispatch may follow this.
    /// Every compatibility check precedes the first queue write.
    pub fn restore_checkpoint(
        &self,
        queue: &impl RenderQueue,
        checkpoint: &GpuSimulationCheckpoint,
    ) -> Result<(), GpuSimulationCheckpointError> {
        if checkpoint.capacity() != self.capacity {
            return Err(GpuSimulationCheckpointError::CapacityMismatch {
                expected: self.capacity,
                actual: checkpoint.capacity(),
            });
        }
        if checkpoint.event_capacity() != self.event_capacity {
            return Err(GpuSimulationCheckpointError::EventCapacityMismatch {
                expected: self.event_capacity,
                actual: checkpoint.event_capacity(),
            });
        }
        // The common immutable type has already checked the complete envelope.
        for (range, bytes) in self
            .checkpoint_readback_ranges()
            .iter()
            .zip(checkpoint.buffers())
        {
            queue.write_buffer(range.buffer, 0, bytes);
        }
        let offsets = [
            0,
            self.channel_capacity,
            self.channel_capacity * 2,
            self.channel_capacity * 3,
        ];
        queue.write_buffer(self.channel_offsets, 0, &u32_bytes(&offsets));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::RefCell;
    use prism_render_architecture::particle::checkpoint::{
        PARTICLE_CHECKPOINT_ABI, PARTICLE_CHECKPOINT_VERSION,
    };
    use prism_render_driver::Instance as _;
    use prism_render_driver_null::NullDevice;
    use prism_render_driver_wgpu::{require_hardware_gpu, HardwareDeviceError, WgpuInstance};
    use std::time::{Duration, Instant};

    #[derive(Default)]
    struct RecordingQueue {
        writes: RefCell<Vec<(BufferId, u64, Vec<u8>)>>,
    }

    impl RenderQueue for RecordingQueue {
        fn write_buffer(&self, buffer: BufferId, offset: u64, bytes: &[u8]) {
            self.writes
                .borrow_mut()
                .push((buffer, offset, bytes.to_vec()));
        }

        fn write_texture(&self, _: rhi::TextureWrite, _: &[u8], _: rhi::ImageDataLayout) {
            panic!("checkpoint restoration must not upload textures");
        }

        fn submit(&self, _: &[CommandBuffer]) {
            panic!("checkpoint restoration must not dispatch or submit bootstrap work");
        }
    }

    fn null_device() -> NullDevice {
        NullDevice::new_with_capabilities(rhi::DeviceCapabilities {
            backend: rhi::Backend::Noop,
            features: rhi::Features::NONE,
            limits: rhi::Limits::desktop(),
        })
    }

    fn patterned_buffers(capacity: u32, event_capacity: u32) -> Vec<Vec<u8>> {
        checkpoint_buffer_sizes(capacity, event_capacity)
            .unwrap()
            .into_iter()
            .enumerate()
            .map(|(index, size)| {
                (0..size)
                    .map(|offset| (offset.wrapping_mul(17) + index as u64 * 29) as u8)
                    .collect()
            })
            .collect()
    }

    // Deliberately independent of checkpoint_readback_ranges: a missing,
    // reordered or undersized range must not also corrupt the test's oracle.
    fn persistent_buffers(stage: &GpuSimulationStage) -> [(BufferId, u64); 6] {
        [
            (stage.particles, u64::from(stage.capacity) * 64),
            (stage.control, 48),
            (stage.active_indices, u64::from(stage.capacity) * 4),
            (stage.compact_events, u64::from(stage.event_capacity) * 128),
            (stage.source_events, u64::from(stage.event_capacity) * 32),
            (stage.event_cursors, 16),
        ]
    }

    #[test]
    fn incompatible_checkpoint_envelopes_and_capacities_make_zero_queue_writes() {
        let device = null_device();
        let resources = device.live_resource_count();
        let stage = GpuSimulationStage::new(&device, 65, 129).unwrap();
        let queue = RecordingQueue::default();
        for (version, abi) in [
            (PARTICLE_CHECKPOINT_VERSION + 1, PARTICLE_CHECKPOINT_ABI),
            (PARTICLE_CHECKPOINT_VERSION, PARTICLE_CHECKPOINT_ABI + 1),
        ] {
            let result = GpuSimulationCheckpoint::from_versioned_buffers(
                version,
                abi,
                65,
                129,
                7,
                patterned_buffers(65, 129),
            )
            .map(|checkpoint| {
                stage.restore_checkpoint(&queue, &checkpoint).unwrap();
            });
            assert_eq!(
                result,
                Err(ParticleCheckpointError::UnsupportedVersion { version, abi })
            );
            assert!(queue.writes.borrow().is_empty());
        }
        for (capacity, events) in [(0, 129), (65, 0), (u32::MAX, 129), (65, u32::MAX)] {
            let result = GpuSimulationCheckpoint::new(capacity, events, 7, Vec::new())
                .map(|checkpoint| stage.restore_checkpoint(&queue, &checkpoint).unwrap());
            assert_eq!(result, Err(ParticleCheckpointError::InvalidCapacity));
            assert!(queue.writes.borrow().is_empty());
        }
        for (capacity, events, expected) in [
            (
                64,
                129,
                GpuSimulationCheckpointError::CapacityMismatch {
                    expected: 65,
                    actual: 64,
                },
            ),
            (
                65,
                128,
                GpuSimulationCheckpointError::EventCapacityMismatch {
                    expected: 129,
                    actual: 128,
                },
            ),
            (
                64,
                128,
                GpuSimulationCheckpointError::CapacityMismatch {
                    expected: 65,
                    actual: 64,
                },
            ),
        ] {
            let checkpoint = GpuSimulationCheckpoint::new(
                capacity,
                events,
                7,
                patterned_buffers(capacity, events),
            )
            .unwrap();
            assert_eq!(stage.restore_checkpoint(&queue, &checkpoint), Err(expected));
            assert!(
                queue.writes.borrow().is_empty(),
                "even channel offsets must remain untouched"
            );
        }
        // Truncation of the last range must reject the complete batch, not
        // partially restore the five earlier buffers.
        for index in 0..6 {
            for extend in [false, true] {
                let mut buffers = patterned_buffers(65, 129);
                if extend {
                    buffers[index].push(0);
                } else {
                    buffers[index].pop();
                }
                let result = stage.checkpoint_from_readback(7, buffers);
                assert!(matches!(result, Err(GpuSimulationCheckpointError::Invalid(
                    ParticleCheckpointError::BufferLength { index: actual, .. }
                )) if actual == index));
                if let Ok(checkpoint) = result {
                    stage.restore_checkpoint(&queue, &checkpoint).unwrap();
                }
                assert!(queue.writes.borrow().is_empty());
            }
        }
        for count in [0, 5, 7] {
            let mut buffers = patterned_buffers(65, 129);
            buffers.resize(count, Vec::new());
            assert!(matches!(stage.checkpoint_from_readback(7, buffers),
                Err(GpuSimulationCheckpointError::Invalid(
                    ParticleCheckpointError::BufferCount { actual }
                )) if actual == count));
            assert!(queue.writes.borrow().is_empty());
        }
        stage.destroy(&device);
        assert_eq!(device.live_resource_count(), resources);
    }

    #[test]
    fn checkpoint_restores_all_six_exact_buffers_and_rebuilds_channel_offsets_only() {
        let device = null_device();
        let resources = device.live_resource_count();
        for (capacity, events) in [(1, 1), (65, 129)] {
            let stage = GpuSimulationStage::new(&device, capacity, events).unwrap();
            let expected = persistent_buffers(&stage);
            let ranges = stage.checkpoint_readback_ranges();
            for (range, (buffer, size)) in ranges.iter().zip(expected) {
                assert_eq!(
                    *range,
                    rhi::BufferReadbackRange {
                        buffer,
                        offset: 0,
                        size
                    }
                );
            }
            let bytes = patterned_buffers(capacity, events);
            let checkpoint = stage.checkpoint_from_readback(23, bytes.clone()).unwrap();
            assert_eq!(checkpoint.step(), 23);
            assert_eq!(
                stage.checkpoint_byte_size(),
                bytes.iter().map(|b| b.len() as u64).sum::<u64>()
            );
            assert_eq!(stage.checkpoint_byte_size(), checkpoint.byte_size());
            let queue = RecordingQueue::default();
            stage.restore_checkpoint(&queue, &checkpoint).unwrap();
            let writes = queue.writes.borrow();
            assert_eq!(
                writes.len(),
                7,
                "no params, uploads, or scratch may be reset"
            );
            for (index, (buffer, size)) in expected.into_iter().enumerate() {
                assert_eq!(writes[index], (buffer, 0, bytes[index].clone()));
                assert_eq!(writes[index].2.len() as u64, size);
            }
            assert_eq!(
                writes[6],
                (
                    stage.channel_offsets,
                    0,
                    u32_bytes(&[0, events, events * 2, events * 3])
                )
            );
            stage.destroy(&device);
            assert_eq!(device.live_resource_count(), resources);
        }
    }

    fn complete(ticket: &mut dyn rhi::BufferReadback) -> Vec<Vec<u8>> {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(buffers) = ticket
                .try_complete()
                .expect("snapshot readback must succeed")
            {
                assert_eq!(
                    ticket.try_complete(),
                    Err(rhi::BufferReadbackError::Consumed)
                );
                return buffers;
            }
            assert!(
                Instant::now() < deadline,
                "snapshot did not complete within ten seconds"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn read_full_state(stage: &GpuSimulationStage, queue: &impl ReadBuffer) -> Vec<Vec<u8>> {
        persistent_buffers(stage)
            .into_iter()
            .map(|(buffer, size)| {
                queue
                    .read_buffer(buffer, size)
                    .expect("GPU simulation state readback")
            })
            .collect()
    }

    fn assert_full_state(actual: &[Vec<u8>], expected: &[Vec<u8>], label: &str) {
        assert_eq!(actual.len(), 6);
        assert_eq!(expected.len(), 6);
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(actual, expected, "{label}, persistent buffer {index}");
        }
    }

    fn assert_zero_tails(buffers: &[Vec<u8>], capacity: u32, events: u32) {
        let control = read_u32s(&buffers[1]);
        let cursors = read_u32s(&buffers[5]);
        assert_eq!(control.len(), 12);
        assert_eq!(cursors.len(), 4);
        let live = control[2] as usize;
        assert!(
            live < capacity as usize,
            "fixture must exercise unused active slots"
        );
        assert!(buffers[2][live * 4..].iter().all(|&byte| byte == 0));
        let retained = control[0].min(events) as usize;
        assert_eq!(control[8] as usize, retained);
        assert_eq!(control[7], control[0] - retained as u32);
        assert!(buffers[4][retained * 32..].iter().all(|&byte| byte == 0));
        assert_eq!(cursors.iter().sum::<u32>() as usize, retained);
        for (kind, count) in cursors.into_iter().enumerate() {
            assert!(count <= events);
            let start = (kind * events as usize + count as usize) * 32;
            let end = (kind + 1) * events as usize * 32;
            assert!(buffers[3][start..end].iter().all(|&byte| byte == 0));
        }
    }

    fn initial_pool(capacity: u32) -> Vec<GpuParticle> {
        (0..capacity)
            .map(|slot| {
                let id = 100_000 - slot;
                let emitter = 7 + slot % 3;
                let ribbon = 11 + slot % 5;
                if slot % 3 == 0 {
                    let mut particle = GpuParticle::dead_for_emitter(id, emitter, ribbon);
                    particle.radius = 0.1;
                    particle
                } else {
                    GpuParticle::live(
                        [1.0, 0.05, 0.0],
                        [0.0; 3],
                        if slot % 5 == 0 { 0.125 } else { 2.0 },
                        0.1,
                        id,
                        emitter,
                    )
                    .with_ribbon_topology(ribbon, (1u64 << 32) - 2 - u64::from(capacity - 1 - slot))
                }
            })
            .collect()
    }

    #[test]
    fn physical_gpu_checkpoint_captures_k_before_k_plus_one_and_restores_full_next_tick_state() {
        let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
            Ok(pair) => pair,
            Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
                if !require_hardware_gpu() =>
            {
                eprintln!("SKIPPED checkpoint parity: no physical GPU (set PRISM_REQUIRE_GPU=1 to require one)");
                return;
            }
            Err(error) => panic!("physical GPU required for checkpoint parity: {error}"),
        };
        let capacity = 129; // Multiple workgroups with a partial final group.
        let forces = [ForceEntry::new(Force::Gravity {
            acceleration: Vec3::new(0.0, -1.0, 0.0),
        })];
        let colliders = [Collider::HalfSpace(Plane {
            normal: Vec3::new(0.0, 1.0, 0.0),
            d: 0.0,
        })];
        let k_params = GpuSimulationParams {
            dt: 0.125,
            spawn_count: 19,
            spawn_position: [2.0, 0.05, 0.0],
            spawn_lifetime: 0.25,
            condition_enabled: true,
            ..GpuSimulationParams::default()
        };
        let next_params = GpuSimulationParams {
            spawn_count: 3,
            ..k_params
        };
        // Overflow, a partial selected prefix, and ample storage with zero tails.
        for events in [1, 65, 1024] {
            // Establish an independent K oracle before the measured sequence;
            // no blocking read or ticket poll may intervene between K and K+1.
            let oracle = GpuSimulationStage::new(&device, capacity, events).unwrap();
            oracle.initialize_particles(&queue, &initial_pool(capacity));
            oracle.upload_inputs(&queue, &forces, &colliders, k_params);
            queue.submit(&[oracle.encode()]);
            let expected_k = read_full_state(&oracle, &queue);
            oracle.destroy(&device);
            assert_zero_tails(&expected_k, capacity, events);
            let control = read_u32s(&expected_k[1]);
            assert_eq!(
                control[1], 19,
                "checkpoint must contain pending spawn carry"
            );
            assert_eq!(&control[9..12], &[u32::MAX, 0, 0]);
            assert!(
                control[3..7].iter().all(|&count| count > 0),
                "all event channels must be exercised"
            );
            let particles = decode_particles(&expected_k[0]);
            let births = particles
                .iter()
                .enumerate()
                .filter(|(slot, particle)| slot % 3 == 0 && particle.alive)
                .map(|(_, particle)| particle.birth_sequence)
                .collect::<Vec<_>>();
            assert_eq!(
                births,
                (0..19).map(|i| u64::from(u32::MAX) + i).collect::<Vec<_>>()
            );

            let uninterrupted = GpuSimulationStage::new(&device, capacity, events).unwrap();
            uninterrupted.initialize_particles(&queue, &initial_pool(capacity));
            let bytes = uninterrupted.checkpoint_byte_size();
            assert!(
                matches!(uninterrupted.request_checkpoint_readback(&queue, bytes - 1),
                Err(rhi::BufferReadbackError::BudgetExceeded { requested, limit })
                if requested == bytes && limit == bytes - 1)
            );
            uninterrupted.upload_inputs(&queue, &forces, &colliders, k_params);
            queue.submit(&[uninterrupted.encode()]);
            let mut ticket = uninterrupted
                .request_checkpoint_readback(&queue, bytes)
                .unwrap();
            // Immediately overwrite per-frame inputs and run K+1 on the same
            // buffers before the first try_complete or blocking state read.
            uninterrupted.upload_inputs(&queue, &forces, &colliders, next_params);
            queue.submit(&[uninterrupted.encode()]);
            let checkpoint = uninterrupted
                .checkpoint_from_readback(1, complete(ticket.as_mut()))
                .unwrap();
            assert_eq!(checkpoint.step(), 1);
            assert_full_state(
                checkpoint.buffers(),
                &expected_k,
                "ticket must contain K, not K+1",
            );
            let expected_next = read_full_state(&uninterrupted, &queue);
            assert_ne!(expected_next[0], expected_k[0]);
            assert_eq!(
                &read_u32s(&expected_next[1])[9..12],
                &[18, 1, 0],
                "the next reset must add K's births with low-word carry"
            );

            let restored = GpuSimulationStage::new(&device, capacity, events).unwrap();
            // No initialize_particles, dt=0 bootstrap, or input upload after
            // restore: current event output must be observable immediately.
            restored.restore_checkpoint(&queue, &checkpoint).unwrap();
            assert_eq!(
                queue
                    .read_buffer(restored.channel_offsets, 16)
                    .expect("channel offset readback"),
                u32_bytes(&[0, events, events * 2, events * 3])
            );
            assert_full_state(
                &read_full_state(&restored, &queue),
                &expected_k,
                "fresh restore K",
            );
            restored.upload_inputs(&queue, &forces, &colliders, next_params);
            queue.submit(&[restored.encode()]);
            assert_full_state(
                &read_full_state(&restored, &queue),
                &expected_next,
                "restored next tick",
            );
            assert_zero_tails(&expected_next, capacity, events);

            // Clear all event output, then reuse dead slots. Carry must also
            // survive ticks with no new births, and no stale tail may leak.
            for params in [
                GpuSimulationParams {
                    dt: 0.0,
                    ..GpuSimulationParams::default()
                },
                GpuSimulationParams {
                    spawn_count: 2,
                    ..k_params
                },
            ] {
                for stage in [&uninterrupted, &restored] {
                    stage.upload_inputs(&queue, &[], &[], params);
                    queue.submit(&[stage.encode()]);
                }
                let expected = read_full_state(&uninterrupted, &queue);
                assert_full_state(
                    &read_full_state(&restored, &queue),
                    &expected,
                    "continued replay",
                );
                assert_zero_tails(&expected, capacity, events);
                if params.dt == 0.0 {
                    assert!(expected[3]
                        .iter()
                        .chain(&expected[4])
                        .chain(&expected[5])
                        .all(|&byte| byte == 0));
                }
            }
            restored.destroy(&device);
            uninterrupted.destroy(&device);
        }
    }
}
