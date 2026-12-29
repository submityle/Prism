//! GPU particle simulation-to-rendering contracts.
//!
//! The public particle path is split into three explicit stages:
//! [`crate::GpuSimulationStage`] owns the simulation pool,
//! [`ParticleSimulationRendererBridge`] gathers simulation state into the
//! renderer ABI, and [`ParticleRendererGpu`] performs cull/sort/indirect
//! rendering. The module intentionally contains no standalone legacy pool
//! stage or CPU snapshot renderer.

pub mod renderer_matrix;
pub mod simulation_bridge;

pub use renderer_matrix::{
    ParticleAuxiliaryGpu, ParticleAuxiliaryGraphOutputs, ParticleCamera, ParticleCameraError,
    ParticleCullView, ParticleMeshVertex, ParticleRenderInput, ParticleRendererGpu,
    ParticleRendererGpuError, ParticleRendererGraphOutputs, ParticleRendererRoute,
    ParticleRendererRouteError,
};

/// Error returned while constructing or preparing the GPU-authoritative
/// particle path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParticleGpuError {
    /// The optional particle path requires GPU-authored indirect draws.
    MissingIndirectDraw,
    /// The extracted emitter ranges are not a contiguous, valid partition of
    /// the snapshot pool.
    InvalidSnapshotRange,
    /// A previously declared graph still owns mutable inputs and has not been
    /// submitted on the owning ordered queue. Submit or discard it before prepare.
    PendingGraphSubmission,
    /// The bounded pipeline worker could not be started or terminated early.
    PipelineWorkerUnavailable,
    /// The initial particle snapshot exceeds the fixed GPU pool capacity.
    PoolExceedsCapacity {
        /// Number of records supplied by the snapshot.
        requested: usize,
        /// Configured fixed pool capacity.
        capacity: u32,
    },
    /// An uploaded particle record contains a non-finite field or invalid age
    /// and lifetime values.
    InvalidParticleRecord {
        /// Index of the malformed record in the snapshot.
        index: usize,
    },
    /// The simulation pool cannot be represented on this device.
    Simulation(crate::gpu_simulation::GpuSimulationError),
    /// The renderer matrix could not be created or prepared.
    RendererMatrix(ParticleRendererGpuError),
    /// The simulation-to-renderer bridge could not be created or prepared.
    SimulationBridge(simulation_bridge::ParticleSimulationBridgeError),
}
