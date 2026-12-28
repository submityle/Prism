//! Batched multi-body aerodynamic stepping.
//!
//! # Contract
//!
//! [`step_aero_batch`] evaluates every registered aero body in one fixed step
//! with exactly **one** sample pass over the composed flow field. A sampler
//! receives the complete probe list for the whole world (panels in registration
//! order, then one body-centre probe per body) and returns one
//! [`SampledFlow`] per probe. That shape lets a device sampler batch the work
//! into a single dispatch and a single readback, so the number of host
//! synchronizations per step is `O(1)` in body count instead of `O(bodies)`.
//!
//! The arithmetic after sampling is the same evaluator the scalar path uses
//! ([`AeroBodyConfig::compute_substep_wrench_sampled`]), and the wrench is
//! queued through the same accumulator calls as
//! [`PhysicsWorld::step_aero_substep`]. Identical samples therefore produce
//! bit-identical queued loads, which is what the CPU/GPU parity tests assert.
//!
//! # Ownership
//!
//! A successful step sets [`AeroPassAuthority::Batched`], which makes the
//! scalar per-body pass a no-op. The caller injects the queued loads once with
//! [`PhysicsWorld::consume_external_forces`] and integrates; it may return
//! control with [`PhysicsWorld::set_aero_pass_authority`].
//!
//! # Allocation
//!
//! Per step the stepper allocates one probe vector and one sample vector, both
//! bounded by the world's panel count, plus one prepared-body vector bounded by
//! the registration count. Nothing is allocated per body inside a loop that
//! could grow with the number of bodies beyond those three vectors.

use alloc::vec::Vec;

use glam::Vec3;

use super::apply::{surface_point, AeroBodyState, AeroWrench, SampledFlow};
use super::field::{Real, WindField};
use super::scene::{AeroScene, WakeSource};
use crate::world::{AeroPassAuthority, PhysicsWorld};
use crate::BodyHandle;

/// One batched flow-field sampler.
///
/// Implementations must return exactly one record per probe, in probe order.
/// The returned error type is surfaced unchanged through
/// [`AeroBatchError::Sampler`].
pub trait AeroFlowBatch {
    /// Sampler failure, e.g. a device validation error.
    type Error;

    /// Samples every probe against one immutable flow snapshot.
    ///
    /// # Errors
    ///
    /// Returns the sampler's own error; the stepper propagates it without
    /// mutating the world.
    fn sample(
        &mut self,
        flow: &WindField,
        time: Real,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, Self::Error>;

    /// Cumulative number of host synchronizations (device wait plus map)
    /// performed by this sampler. A conforming implementation increments this
    /// at most once per [`Self::sample`] call.
    fn host_syncs(&self) -> u64 {
        0
    }

    /// Cumulative number of device dispatches performed by this sampler.
    fn dispatches(&self) -> u64 {
        0
    }
}

/// Reference CPU sampler: the golden twin every accelerated sampler must match.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuFlowBatch {
    samples: u64,
    probes: u64,
}

impl CpuFlowBatch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of sample passes performed.
    #[must_use]
    pub fn samples(&self) -> u64 {
        self.samples
    }

    /// Total number of probes sampled.
    #[must_use]
    pub fn probes(&self) -> u64 {
        self.probes
    }
}

impl AeroFlowBatch for CpuFlowBatch {
    type Error = core::convert::Infallible;

    fn sample(
        &mut self,
        flow: &WindField,
        time: Real,
        probes: &[Vec3],
    ) -> Result<Vec<SampledFlow>, Self::Error> {
        self.samples += 1;
        self.probes += probes.len() as u64;
        Ok(probes
            .iter()
            .map(|&probe| SampledFlow::from_field(flow, probe, time))
            .collect())
    }
}

/// Why one batched step was refused.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AeroBatchError<E> {
    /// The sub-step duration must be finite and strictly positive.
    InvalidTimeStep,
    /// The sampler did not return one record per probe.
    SampleCountMismatch {
        /// Probes submitted.
        expected: usize,
        /// Records returned.
        actual: usize,
    },
    /// A sampler returned a non-finite sample.
    NonFiniteSample {
        /// Probe index of the first non-finite record.
        probe: usize,
    },
    /// The sampler reported its own failure.
    Sampler(E),
}

impl<E> From<E> for AeroBatchError<E> {
    fn from(error: E) -> Self {
        Self::Sampler(error)
    }
}

/// What one batched fixed step did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AeroBatchReport {
    /// Registered bodies visited.
    pub bodies: usize,
    /// Panels among those bodies.
    pub panels: usize,
    /// Probes submitted to the sampler.
    pub probes: usize,
    /// Bodies whose wrench was computed.
    pub sampled: usize,
    /// Wrenches accepted by the force accumulator.
    pub applied: usize,
    /// Host synchronizations performed by this step.
    pub host_syncs: u64,
    /// Device dispatches performed by this step.
    pub dispatches: u64,
    /// Deterministic sum of the queued world-space wrenches.
    pub wrench: AeroWrench,
    /// Flow-field time the step sampled at.
    pub time: Real,
}

#[derive(Clone, Copy, Debug)]
struct PreparedBody {
    index: usize,
    body: BodyHandle,
    state: AeroBodyState,
    inverse_mass: Real,
    inverse_inertia: Vec3,
    gravity: Vec3,
    pending: AeroWrench,
    first: usize,
    count: usize,
}

fn body_state(world: &PhysicsWorld, body: BodyHandle) -> Option<AeroBodyState> {
    Some(AeroBodyState {
        position: world.bodies.position(body)?,
        orientation: world.bodies.orientation(body)?,
        linear_velocity: world.bodies.linear_velocity(body)?,
        angular_velocity: world.bodies.angular_velocity(body)?,
        ..AeroBodyState::default()
    })
}

/// Evaluates every registered aero body with one sampler pass and queues the
/// resulting wrenches.
///
/// `wakes` may add per-step trailing emitters ([`WakeSource::Trailing`]);
/// [`WakeSource::Fixed`] entries are already part of the world's field and are
/// ignored here.
///
/// # Errors
///
/// Refuses a non-positive or non-finite `dt`, a sampler that returns the wrong
/// number of records, a non-finite sample, or a sampler error. Every refusal
/// happens before any wrench is queued, so a failed step leaves the world
/// unchanged.
pub fn step_aero_batch<S: AeroFlowBatch + ?Sized>(
    world: &mut PhysicsWorld,
    dt: Real,
    wakes: &[WakeSource],
    sampler: &mut S,
) -> Result<AeroBatchReport, AeroBatchError<S::Error>> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(AeroBatchError::InvalidTimeStep);
    }
    let time = world.aero_time;
    let mut flow = world.aero_field.clone();
    // Publish propulsor wakes and trailing emitters into one immutable snapshot
    // before evaluating any body, so the result is independent of registration
    // order (the same contract as the scalar world pass).
    for entry in &world.aero_bodies {
        let Some(state) = body_state(world, entry.body) else {
            continue;
        };
        for thruster in &entry.config.thrusters {
            if let Some(wake) = thruster.world_slipstream(&state) {
                flow.slipstreams.push(wake);
            }
        }
    }
    for wake in wakes {
        let WakeSource::Trailing(emitter) = wake else {
            continue;
        };
        let (Some(position), Some(velocity)) = (
            world.bodies.position(emitter.body),
            world.bodies.linear_velocity(emitter.body),
        ) else {
            continue;
        };
        if let Some(jet) = emitter.jet(position, velocity) {
            flow.slipstreams.push(jet);
        }
    }

    let mut probes = Vec::with_capacity(world.aero_bodies.len());
    let mut prepared: Vec<PreparedBody> = Vec::with_capacity(world.aero_bodies.len());
    for index in 0..world.aero_bodies.len() {
        let body = world.aero_bodies[index].body;
        let Some(state) = body_state(world, body) else {
            continue;
        };
        let Some(mass) = world.bodies.mass_properties(body) else {
            continue;
        };
        let first = probes.len();
        // Probe geometry comes from the same sanitized snapshot the shared
        // evaluator re-derives it from (`compute_substep_wrench_with` calls
        // `sanitized_state` and then `surface_point`): `sanitize::rotation`
        // re-normalizes the orientation quaternion, so probing the raw state
        // would displace panel points by a few ULP and change the sampled wind
        // wherever the flow is discontinuous (value-noise lattice, jet edges).
        let probe_state = super::apply::sanitized_state(state);
        for surface in &world.aero_bodies[index].config.surfaces {
            probes.push(surface_point(&probe_state, surface));
        }
        probes.push(probe_state.position);
        let gravity = world
            .bodies
            .gravity_override(body)
            .flatten()
            .unwrap_or(world.config.gravity);
        let pending = world.external_forces.pending(body).unwrap_or_default();
        prepared.push(PreparedBody {
            index,
            body,
            state,
            inverse_mass: mass.inv_mass,
            inverse_inertia: mass.inv_inertia,
            gravity,
            pending: AeroWrench {
                force: pending.force,
                torque: pending.torque,
            },
            first,
            count: probes.len() - first,
        });
    }

    if prepared.is_empty() {
        // No registered body means nothing to evaluate: a batched sampler is
        // never dispatched, so an empty world costs no host synchronization.
        world.aero_time += dt;
        world.set_aero_pass_authority(AeroPassAuthority::Batched);
        return Ok(AeroBatchReport {
            time,
            ..AeroBatchReport::default()
        });
    }

    let syncs_before = sampler.host_syncs();
    let dispatches_before = sampler.dispatches();
    let samples = sampler
        .sample(&flow, time, &probes)
        .map_err(AeroBatchError::Sampler)?;
    if samples.len() != probes.len() {
        return Err(AeroBatchError::SampleCountMismatch {
            expected: probes.len(),
            actual: samples.len(),
        });
    }
    for (probe, sample) in samples.iter().enumerate() {
        if !sample.wind.velocity.is_finite()
            || !sample.wind.acceleration.is_finite()
            || !sample.ground_effect.lift.is_finite()
            || !sample.ground_effect.drag.is_finite()
        {
            return Err(AeroBatchError::NonFiniteSample { probe });
        }
    }

    let mut wrenches = Vec::with_capacity(prepared.len());
    let mut report = AeroBatchReport {
        bodies: prepared.len(),
        probes: probes.len(),
        sampled: prepared.len(),
        host_syncs: sampler.host_syncs().saturating_sub(syncs_before),
        dispatches: sampler.dispatches().saturating_sub(dispatches_before),
        time,
        ..AeroBatchReport::default()
    };
    for entry in &prepared {
        let config = &world.aero_bodies[entry.index].config;
        report.panels += config.surfaces.len();
        let flows = &samples[entry.first..entry.first + entry.count];
        let wrench = config.compute_substep_wrench_sampled(
            &entry.state,
            flows,
            dt,
            entry.inverse_mass,
            entry.inverse_inertia,
            entry.pending,
            entry.gravity,
        );
        report.wrench.force += wrench.force;
        report.wrench.torque += wrench.torque;
        wrenches.push(wrench);
    }

    for (entry, wrench) in prepared.iter().zip(&wrenches) {
        if world.apply_force(entry.body, wrench.force, entry.state.position) {
            report.applied += 1;
        }
        world.apply_torque(entry.body, wrench.torque);
    }
    world.aero_time += dt;
    world.set_aero_pass_authority(AeroPassAuthority::Batched);
    Ok(report)
}

impl AeroScene {
    /// Advances the installed scene by one fixed step through a batched
    /// sampler.
    ///
    /// The scene contributes its fixed wakes through the world field (published
    /// by [`AeroScene::install`]) and its trailing emitters through `wakes`
    /// here. The world must already have been installed from this scene.
    ///
    /// # Errors
    ///
    /// See [`step_aero_batch`].
    pub fn step<S: AeroFlowBatch>(
        &self,
        world: &mut PhysicsWorld,
        dt: Real,
        sampler: &mut S,
    ) -> Result<AeroBatchReport, AeroBatchError<S::Error>> {
        step_aero_batch(world, dt, &self.wakes, sampler)
    }
}
