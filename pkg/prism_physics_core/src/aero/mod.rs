//! Rigid and multibody aerodynamics for M12.
//!
//! This module is backend-neutral: it evaluates force and torque from a body
//! snapshot and a sampled flow field, then exposes a narrow sink callback for a
//! fixed-step world adapter. It does not know about `PhysicsWorld`, the solver,
//! storage layout, or an integrator. The same pure evaluator can therefore be
//! used by CPU, GPU preparation, offline baking, and deterministic tests.

mod apply;
mod assembly;
mod batch;
mod field;
mod fluid;
mod registry;
mod sanitize;
mod scene;
mod surface;

pub use apply::{
    apply_aero_forces, compute_aero_wrench, compute_aero_wrench_sampled, compute_aero_wrench_with,
    surface_point, AeroBodyState, AeroForceSink, AeroModel, AeroWrench, SampledFlow,
};
pub use assembly::{aggregate_assembly_aero, AeroAggregationError, AeroAssemblyMember, AeroField};
pub use batch::{
    step_aero_batch, AeroBatchError, AeroBatchReport, AeroFlowBatch, CpuFlowBatch,
};
pub use field::{
    Downwash, FlowField, FlowJet, GroundEffect, GroundEffectScale, Gust, Real, Slipstream,
    Turbulence, WindField, WindSample, WindShear,
};
pub use fluid::{AddedMass, BuoyancyVolume, FluidPlane, MagnusParams};
pub use registry::AeroBodyConfig;
pub use scene::{
    AeroInstallReport, AeroScene, AeroSceneError, FluidProperties, MediumChoice, MediumProperty,
    MediumSlot, SceneBody, SpatialWind, WakeEmitter, WakeSource, WaterBody, MAX_GUSTS,
    MAX_GUST_AMPLITUDE, MAX_SCENE_BODIES, MAX_SHEAR_GRADIENT, MAX_WAKES, MAX_WAKE_SPEED,
};
pub use surface::{AeroSurface, ControlSurface, FluidKind, LiftCurve, Thruster};

/// The mutually exclusive owners of per-fixed-step aero injection.
pub use crate::world::AeroPassAuthority;
