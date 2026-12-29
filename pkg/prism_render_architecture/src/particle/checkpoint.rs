//! Device-independent, immutable snapshots of the fixed particle simulation ABI.
//!
//! A snapshot describes the output after `step` submitted fixed ticks. It owns
//! no device handles, so the last completed snapshot survives device loss.

use alloc::{sync::Arc, vec::Vec};

/// Version of the snapshot envelope and of its exact storage-buffer layout.
pub const PARTICLE_CHECKPOINT_VERSION: u32 = 1;
/// Pool/control/event layout, distinct from the renderer-input ABI.
pub const PARTICLE_CHECKPOINT_ABI: u32 = 1;
/// Ordered buffers: pool, control, active indices, compact events, source events,
/// and event cursors. Scratch is overwritten each tick and is not persistent.
pub const PARTICLE_CHECKPOINT_BUFFER_COUNT: usize = 6;

/// Invalid metadata or truncated snapshot bytes. Validation never allocates GPU
/// resources or writes a partially accepted snapshot to a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleCheckpointError {
    UnsupportedVersion {
        version: u32,
        abi: u32,
    },
    InvalidCapacity,
    SizeOverflow,
    BufferCount {
        actual: usize,
    },
    BufferLength {
        index: usize,
        expected: u64,
        actual: u64,
    },
}

/// Exact buffer sizes for the fixed 64-byte pool / 12-word control ABI.
pub fn checkpoint_buffer_sizes(
    capacity: u32,
    event_capacity: u32,
) -> Result<[u64; PARTICLE_CHECKPOINT_BUFFER_COUNT], ParticleCheckpointError> {
    if capacity == 0
        || event_capacity == 0
        || capacity.checked_mul(3).is_none()
        || event_capacity.checked_mul(4).is_none()
    {
        return Err(ParticleCheckpointError::InvalidCapacity);
    }
    let sizes = [
        u64::from(capacity) * 64,
        48,
        u64::from(capacity) * 4,
        u64::from(event_capacity) * 128,
        u64::from(event_capacity) * 32,
        16,
    ];
    for size in sizes {
        usize::try_from(size).map_err(|_| ParticleCheckpointError::SizeOverflow)?;
    }
    Ok(sizes)
}

/// Cheaply cloned immutable CPU-owned simulation state. Constructors validate
/// the complete envelope before publication. The bytes are opaque shader ABI,
/// not a reconstructed pool: allocator carry and current event output matter.
#[derive(Clone, Debug)]
pub struct ParticleSimulationCheckpoint {
    capacity: u32,
    event_capacity: u32,
    step: u64,
    buffers: Arc<[Vec<u8>]>,
}

impl ParticleSimulationCheckpoint {
    pub fn new(
        capacity: u32,
        event_capacity: u32,
        step: u64,
        buffers: Vec<Vec<u8>>,
    ) -> Result<Self, ParticleCheckpointError> {
        Self::from_versioned_buffers(
            PARTICLE_CHECKPOINT_VERSION,
            PARTICLE_CHECKPOINT_ABI,
            capacity,
            event_capacity,
            step,
            buffers,
        )
    }

    /// Validates a persisted or read-back envelope without accepting a future
    /// format as the current ABI. Byte contents are trusted simulation output.
    pub fn from_versioned_buffers(
        version: u32,
        abi: u32,
        capacity: u32,
        event_capacity: u32,
        step: u64,
        buffers: Vec<Vec<u8>>,
    ) -> Result<Self, ParticleCheckpointError> {
        if version != PARTICLE_CHECKPOINT_VERSION || abi != PARTICLE_CHECKPOINT_ABI {
            return Err(ParticleCheckpointError::UnsupportedVersion { version, abi });
        }
        let sizes = checkpoint_buffer_sizes(capacity, event_capacity)?;
        if buffers.len() != sizes.len() {
            return Err(ParticleCheckpointError::BufferCount {
                actual: buffers.len(),
            });
        }
        for (index, (buffer, expected)) in buffers.iter().zip(sizes).enumerate() {
            if buffer.len() as u64 != expected {
                return Err(ParticleCheckpointError::BufferLength {
                    index,
                    expected,
                    actual: buffer.len() as u64,
                });
            }
        }
        Ok(Self {
            capacity,
            event_capacity,
            step,
            buffers: buffers.into(),
        })
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }
    pub fn event_capacity(&self) -> u32 {
        self.event_capacity
    }
    pub fn step(&self) -> u64 {
        self.step
    }
    pub fn buffers(&self) -> &[Vec<u8>] {
        &self.buffers
    }
    pub fn byte_size(&self) -> u64 {
        self.buffers.iter().map(|b| b.len() as u64).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn buffers() -> Vec<Vec<u8>> {
        checkpoint_buffer_sizes(3, 2)
            .unwrap()
            .into_iter()
            .enumerate()
            .map(|(i, size)| vec![i as u8; size as usize])
            .collect()
    }

    #[test]
    fn exact_abi_and_shared_immutable_ownership() {
        let checkpoint = ParticleSimulationCheckpoint::new(3, 2, 17, buffers()).unwrap();
        assert_eq!(checkpoint.byte_size(), 68 * 3 + 160 * 2 + 64);
        assert_eq!(checkpoint.step(), 17);
        let copy = checkpoint.clone();
        assert!(Arc::ptr_eq(&checkpoint.buffers, &copy.buffers));
        assert_eq!(copy.buffers()[3], vec![3; 256]);
    }

    #[test]
    fn rejects_versions_counts_and_every_truncated_or_extended_buffer() {
        assert!(matches!(
            ParticleSimulationCheckpoint::from_versioned_buffers(2, 1, 3, 2, 0, buffers()),
            Err(ParticleCheckpointError::UnsupportedVersion { .. })
        ));
        assert!(matches!(
            ParticleSimulationCheckpoint::from_versioned_buffers(1, 2, 3, 2, 0, buffers()),
            Err(ParticleCheckpointError::UnsupportedVersion { .. })
        ));
        assert_eq!(
            ParticleSimulationCheckpoint::new(3, 2, 0, Vec::new()).unwrap_err(),
            ParticleCheckpointError::BufferCount { actual: 0 }
        );
        for index in 0..PARTICLE_CHECKPOINT_BUFFER_COUNT {
            for extend in [false, true] {
                let mut bytes = buffers();
                if extend {
                    bytes[index].push(0);
                } else {
                    bytes[index].pop();
                }
                assert!(matches!(ParticleSimulationCheckpoint::new(3, 2, 0, bytes),
                    Err(ParticleCheckpointError::BufferLength { index: i, .. }) if i == index));
            }
        }
        for (capacity, events) in [(0, 1), (1, 0), (u32::MAX, 1), (1, u32::MAX)] {
            assert_eq!(
                checkpoint_buffer_sizes(capacity, events),
                Err(ParticleCheckpointError::InvalidCapacity)
            );
        }
    }
}
