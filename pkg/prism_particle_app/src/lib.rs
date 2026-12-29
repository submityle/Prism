//! Bevy-free Prism App/ECS integration for the Ember CPU particle runtime.
//!
//! [`ParticleRuntimePlugin`] advances each [`EmitterRuntimeComponent`] once
//! per `FixedUpdate` using the configured fixed timestep. During `Last`, it
//! publishes a one-way, flat [`ParticleSnapshot`] in the main world. The
//! snapshot owns one reusable contiguous `Vec` and is suitable for downstream
//! render extraction; this crate does not depend on or install a renderer.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::time::Duration;

use prism_app::SubAppLabel;
use prism_app::{App, EngineClocks, FixedPreUpdate, FixedUpdate, Last, Plugin};
use prism_ecs::extract::ExtractResource;
use prism_ecs::prelude::Entity;
use prism_ecs::prelude::{Component, Query, Res, ResMut, Resource};
use prism_ecs::world::World;
use prism_render_architecture::particle::checkpoint::ParticleSimulationCheckpoint;
use prism_render_architecture::particle::runtime::{EmitterRuntime, ParticleRecord};
use prism_render_architecture::particle::{
    collision::Collider,
    forces::{Force, ForceEntry},
    IntegratorKind,
};

extern crate alloc;

pub mod render_authoring;
pub use render_authoring::{
    ParticleMaterialStyle, ParticleMeshVertex, ParticleRendererAuthoringError,
    ParticleRendererComponent, ParticleRendererConfig, ParticleSurfaceRenderer,
};

/// Scalar GPU simulation policy. `dt` deliberately comes only from `EngineClocks`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleSimulationParams {
    pub restitution: f32,
    pub friction: f32,
    pub spawn_count: u32,
    pub spawn_position: [f32; 3],
    pub spawn_velocity: [f32; 3],
    pub spawn_lifetime: f32,
    pub condition_x: f32,
    pub condition_enabled: bool,
    pub integrator: IntegratorKind,
}

impl Default for ParticleSimulationParams {
    fn default() -> Self {
        Self {
            restitution: 0.5,
            friction: 0.0,
            spawn_count: 0,
            spawn_position: [0.0; 3],
            spawn_velocity: [0.0; 3],
            spawn_lifetime: 1.0,
            condition_x: 0.0,
            condition_enabled: false,
            integrator: IntegratorKind::SemiImplicitEuler,
        }
    }
}

/// Main-world policy for the optional GPU-authoritative pool.
///
/// Resource entries precede component entries (sorted by entity bits). Capacity,
/// seed, or an explicit reset starts a new lifecycle from the current CPU emitters.
/// CPU emitter changes otherwise do not overwrite an already running GPU pool.
/// Disabling/pausing freezes the pool; disabling also hides its render bindings.
#[derive(Clone, Debug, Resource)]
pub struct ParticleSimulationConfig {
    pub capacity: u32,
    /// Mixed with each turbulence force's local seed; spawning itself is not random.
    pub seed: u32,
    pub enabled: bool,
    pub paused: bool,
    pub forces: Vec<ForceEntry>,
    pub colliders: Vec<Collider>,
    pub params: ParticleSimulationParams,
    /// Hard journal budget in consecutive distinct input segments, not elapsed ticks.
    /// Identical inputs extend the last segment without allocating another record.
    /// Includes render-world history and main-world pending inputs after RLE merging.
    /// New distinct inputs wait for a durable checkpoint when this budget is full.
    pub max_history_segments: usize,
    /// Total reconstruction tail limit since the durable checkpoint (or bootstrap),
    /// even for one compressed run. Capture freezes until a checkpoint frees room.
    pub max_recovery_steps: u64,
    /// Admission budget for one complete snapshot's readback staging allocation.
    pub max_checkpoint_bytes: u64,
    /// Requested durable snapshot cadence; zero means every submitted step.
    pub checkpoint_interval_steps: u64,
    /// Hard budget for fixed inputs not yet consumed by the GPU.
    pub max_backlog_steps: usize,
    /// Work budget during reconstruction. Rendering stays hidden until caught up;
    /// capture intentionally freezes the GPU clock while recovery is in progress.
    pub max_replay_steps_per_frame: usize,
    reset_epoch: u64,
}

impl Default for ParticleSimulationConfig {
    fn default() -> Self {
        Self {
            capacity: 4096,
            seed: 0,
            enabled: true,
            paused: false,
            forces: Vec::new(),
            colliders: Vec::new(),
            params: ParticleSimulationParams::default(),
            max_history_segments: 4096,
            max_recovery_steps: 65_536,
            max_checkpoint_bytes: 256 * 1024 * 1024,
            checkpoint_interval_steps: 256,
            max_backlog_steps: 128,
            max_replay_steps_per_frame: 256,
            reset_epoch: 0,
        }
    }
}

impl ParticleSimulationConfig {
    /// Rebootstrap on the next fixed step/extraction, discarding old input history.
    pub fn reset(&mut self) {
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
    }
}

/// A main-world force, sampled once per fixed step.
#[derive(Clone, Copy, Debug, Component)]
pub struct ParticleForceComponent(pub ForceEntry);

/// A main-world collider, sampled once per fixed step.
#[derive(Clone, Copy, Debug, Component)]
pub struct ParticleColliderComponent(pub Collider);

/// Stable main-world identity for GPU-only spawning when no CPU emitter exists.
#[derive(Component)]
pub struct ParticleSimulationSource;

/// Invalid input is reported to RenderApp instead of panicking in GPU upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleSimulationInputError {
    TooManyForces {
        count: usize,
        limit: usize,
    },
    TooManyColliders {
        count: usize,
        limit: usize,
    },
    InvalidParams,
    InvalidRendererAuthoring {
        entity: Entity,
        error: ParticleRendererAuthoringError,
    },
    RecoveryUnavailable,
    BacklogBudgetExceeded {
        limit: usize,
    },
    StepCounterExhausted,
    InvalidReplayBudget,
    CheckpointLifecycleMismatch,
    CheckpointCapacityMismatch {
        expected: u32,
        actual: u32,
    },
    InvalidCheckpointStep {
        step: u64,
        committed: u64,
        recorded: u64,
    },
    CheckpointStepRegression {
        step: u64,
        minimum: u64,
    },
}

/// An immutable fixed-step input, including that step's clock and seeded forces.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleSimulationStep {
    pub dt: f32,
    pub forces: Vec<ForceEntry>,
    pub colliders: Vec<Collider>,
    pub params: ParticleSimulationParams,
}

impl ParticleSimulationStep {
    pub fn validate(&self) -> Result<(), ParticleSimulationInputError> {
        // These are the fixed upload ABI limits of the built-in GPU kernel.
        if self.forces.len() > 64 {
            return Err(ParticleSimulationInputError::TooManyForces {
                count: self.forces.len(),
                limit: 64,
            });
        }
        if self.colliders.len() > 32 {
            return Err(ParticleSimulationInputError::TooManyColliders {
                count: self.colliders.len(),
                limit: 32,
            });
        }
        let p = self.params;
        if !self.dt.is_finite()
            || self.dt <= 0.0
            || !p.restitution.is_finite()
            || !p.friction.is_finite()
            || !p.spawn_lifetime.is_finite()
            || p.spawn_lifetime < 0.0
            || !p.condition_x.is_finite()
            || !p
                .spawn_position
                .iter()
                .chain(p.spawn_velocity.iter())
                .all(|v| v.is_finite())
        {
            return Err(ParticleSimulationInputError::InvalidParams);
        }
        let vector = |v: prism_render_architecture::particle::Vec3| {
            v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
        };
        let forces_valid = self.forces.iter().all(|entry| {
            entry.weight.is_finite()
                && entry.gate_radius.is_finite()
                && vector(entry.gate_center)
                && match entry.force {
                    Force::Gravity { acceleration } => vector(acceleration),
                    Force::LinearDrag { coefficient, dt } => {
                        coefficient.is_finite() && dt.is_finite()
                    }
                    Force::QuadraticDrag { coefficient } => coefficient.is_finite(),
                    Force::Wind {
                        velocity,
                        coefficient,
                    } => vector(velocity) && coefficient.is_finite(),
                    Force::Vortex {
                        center,
                        axis,
                        strength,
                    } => vector(center) && vector(axis) && strength.is_finite(),
                    Force::PointAttractor {
                        point,
                        strength,
                        radius,
                        softening,
                        ..
                    } => {
                        vector(point) && [strength, radius, softening].iter().all(|v| v.is_finite())
                    }
                    Force::LineAttractor {
                        point,
                        direction,
                        strength,
                        radius,
                        softening,
                        ..
                    } => {
                        vector(point)
                            && vector(direction)
                            && [strength, radius, softening].iter().all(|v| v.is_finite())
                    }
                    Force::Radial {
                        center,
                        strength,
                        radius,
                        softening,
                        ..
                    } => {
                        vector(center)
                            && [strength, radius, softening].iter().all(|v| v.is_finite())
                    }
                    Force::Orbital {
                        center,
                        axis,
                        target_radius,
                        tangential_strength,
                        radial_stiffness,
                    } => {
                        vector(center)
                            && vector(axis)
                            && [target_radius, tangential_strength, radial_stiffness]
                                .iter()
                                .all(|v| v.is_finite())
                    }
                    Force::GravityWell {
                        center,
                        strength,
                        softening,
                    } => vector(center) && strength.is_finite() && softening.is_finite(),
                    Force::Turbulence {
                        frequency,
                        amplitude,
                        frequency_multiplier,
                        amplitude_multiplier,
                        epsilon,
                        ..
                    } => [
                        frequency,
                        amplitude,
                        frequency_multiplier,
                        amplitude_multiplier,
                        epsilon,
                    ]
                    .iter()
                    .all(|v| v.is_finite()),
                    Force::SpringDamper {
                        anchor,
                        stiffness,
                        damping,
                    } => vector(anchor) && stiffness.is_finite() && damping.is_finite(),
                }
        });
        let colliders_valid = self.colliders.iter().all(|collider| match *collider {
            Collider::HalfSpace(p) => vector(p.normal) && p.d.is_finite(),
            Collider::Sphere(s) => vector(s.center) && s.radius.is_finite(),
            Collider::Box(b) => vector(b.min) && vector(b.max),
            Collider::Capsule(c) => vector(c.a) && vector(c.b) && c.radius.is_finite(),
            Collider::Sdf(s) => vector(s.gradient) && s.distance.is_finite(),
        });
        if !forces_valid || !colliders_valid {
            return Err(ParticleSimulationInputError::InvalidParams);
        }
        Ok(())
    }
}

/// Bootstrap shared by extraction and device reconstruction, never refreshed per frame.
#[derive(Clone, Debug)]
pub struct ParticleSimulationLifecycle {
    pub serial: u64,
    pub capacity: u32,
    pub seed: u32,
    pub spawn_entity: Entity,
    pub bootstrap: ExtractedParticleSnapshot,
    /// One ordered, nonempty consumer list per bootstrap emitter, including
    /// emitters with no live particles. All consumers share the emitter pool.
    pub renderers: Vec<ParticleRendererComponent>,
    /// Frozen consumer list of the minimum-entity-bits GPU-only spawn source.
    pub spawn_renderer: ParticleRendererComponent,
}

/// Run-length encoded inputs. The previous segment's end (or `history_start_step`) is the start.
/// Absolute exclusive ends let an already consumed last segment grow safely.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleSimulationSegment {
    pub input: ParticleSimulationStep,
    pub end_step: u64,
}

/// Durable checkpoint plus a complete input tail, independent of GPU state lifetime.
/// Only publication of a validated checkpoint permits pruning the covered prefix.
/// Budget exhaustion applies temporary capture backpressure, never revokes recovery.
#[derive(Clone, Debug, Default, Resource)]
pub struct ExtractedParticleSimulationInputs {
    pub lifecycle: Option<Arc<ParticleSimulationLifecycle>>,
    pub enabled: bool,
    pub segments: Vec<ParticleSimulationSegment>,
    pub error: Option<ParticleSimulationInputError>,
    pub max_history_segments: usize,
    pub max_recovery_steps: u64,
    pub max_checkpoint_bytes: u64,
    pub checkpoint_interval_steps: u64,
    pub max_backlog_steps: usize,
    pub max_replay_steps_per_frame: usize,
    pub recovering: bool,
    /// Number of inputs submitted on the last/current device (retained across loss).
    /// Submission is not durability and never permits journal eviction by itself.
    pub committed_steps: u64,
    /// Absolute start of the first retained segment, including partially consumed runs.
    pub history_start_step: u64,
    pub checkpoint: Option<ParticleSimulationCheckpoint>,
    /// Readback/publication diagnostics, separate from sticky input validation errors.
    pub checkpoint_error: Option<String>,
    /// A checkpoint is needed for more tail steps or distinct segments. Identical
    /// inputs may still extend a full RLE segment if the tail-step budget permits.
    pub checkpoint_backpressure: bool,
    recorded_steps: u64,
    /// Sticky overflow, cleared only when a new lifecycle is extracted.
    pub overflow: Option<ParticleSimulationInputError>,
}

impl ExtractedParticleSimulationInputs {
    pub fn total_steps(&self) -> u64 {
        self.recorded_steps
    }

    /// Publishes completed readback bytes, not merely a submitted GPU copy.
    /// The caller must validate the readback's lifecycle before calling; async
    /// callers can use `publish_checkpoint_for_lifecycle` for an identity guard.
    /// Re-publication at the same step is allowed; older checkpoints are rejected.
    pub fn publish_checkpoint(
        &mut self,
        checkpoint: ParticleSimulationCheckpoint,
    ) -> Result<(), ParticleSimulationInputError> {
        let result = self.validate_checkpoint(&checkpoint);
        if let Err(error) = result {
            self.checkpoint_error = Some(alloc::format!("{error:?}"));
            return Err(error);
        }
        let step = checkpoint.step();
        let count = self.segments.partition_point(|s| s.end_step <= step);
        self.segments.drain(..count);
        // A partial RLE run retains its original absolute end; only its start moves.
        self.history_start_step = step;
        self.checkpoint = Some(checkpoint);
        self.checkpoint_error = None;
        self.refresh_checkpoint_backpressure();
        Ok(())
    }

    /// Rejects a completed readback from a retired lifecycle, including a reset
    /// with the same capacity and matching step counters.
    pub fn publish_checkpoint_for_lifecycle(
        &mut self,
        lifecycle: &Arc<ParticleSimulationLifecycle>,
        checkpoint: ParticleSimulationCheckpoint,
    ) -> Result<(), ParticleSimulationInputError> {
        if !self
            .lifecycle
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, lifecycle))
        {
            let error = ParticleSimulationInputError::CheckpointLifecycleMismatch;
            self.checkpoint_error = Some(alloc::format!("{error:?}"));
            return Err(error);
        }
        self.publish_checkpoint(checkpoint)
    }

    fn validate_checkpoint(
        &self,
        checkpoint: &ParticleSimulationCheckpoint,
    ) -> Result<(), ParticleSimulationInputError> {
        let lifecycle = self
            .lifecycle
            .as_ref()
            .ok_or(ParticleSimulationInputError::CheckpointLifecycleMismatch)?;
        if checkpoint.capacity() != lifecycle.capacity {
            return Err(ParticleSimulationInputError::CheckpointCapacityMismatch {
                expected: lifecycle.capacity,
                actual: checkpoint.capacity(),
            });
        }
        let step = checkpoint.step();
        if step > self.committed_steps || self.committed_steps > self.recorded_steps {
            return Err(ParticleSimulationInputError::InvalidCheckpointStep {
                step,
                committed: self.committed_steps,
                recorded: self.recorded_steps,
            });
        }
        let minimum = self
            .checkpoint
            .as_ref()
            .map_or(self.history_start_step, |checkpoint| checkpoint.step());
        if step < minimum {
            return Err(ParticleSimulationInputError::CheckpointStepRegression { step, minimum });
        }
        Ok(())
    }

    fn refresh_checkpoint_backpressure(&mut self) {
        self.checkpoint_backpressure = self.lifecycle.is_some()
            && (self.recorded_steps.saturating_sub(self.history_start_step)
                >= self.max_recovery_steps
                || self.segments.len() >= self.max_history_segments);
    }
}

#[derive(Default, Resource)]
struct ParticleSimulationTimeline {
    capture_installed: bool,
    serial: u64,
    key: Option<(u32, u32, u64)>,
    lifecycle: Option<Arc<ParticleSimulationLifecycle>>,
    pending: Vec<ParticleSimulationSegment>,
    error: Option<ParticleSimulationInputError>,
    recorded_steps: u64,
    /// Small render-world feedback: never clone the full retained journal per tick.
    checkpoint_step: u64,
    retained_segments: usize,
    retained_last_input: Option<ParticleSimulationStep>,
    committed_steps: u64,
    recovering: bool,
    checkpoint_backpressure: bool,
    overflow: Option<ParticleSimulationInputError>,
}

/// Installs fixed-input capture independently of the CPU runtime plugin.
#[derive(Clone, Copy, Debug, Default)]
pub struct ParticleSimulationPlugin;

impl Plugin for ParticleSimulationPlugin {
    fn build(&self, app: &mut App) {
        install_particle_simulation_inputs(app);
    }
}

/// Idempotent registration used by both particle and renderer app integration.
pub fn install_particle_simulation_inputs(app: &mut App) {
    if app
        .world()
        .get_resource::<ParticleSimulationTimeline>()
        .is_some_and(|timeline| timeline.capture_installed)
    {
        return;
    }
    app.init_resource::<ParticleSimulationConfig>()
        .init_resource::<ParticleSimulationTimeline>()
        .add_systems(FixedPreUpdate, capture_particle_simulation_step);
    app.world_mut()
        .resource_mut::<ParticleSimulationTimeline>()
        .capture_installed = true;
}

fn capture_particle_renderer(
    world: &World,
    entity: Entity,
    error: &mut Option<ParticleSimulationInputError>,
) -> ParticleRendererComponent {
    let renderer = world
        .get::<ParticleRendererComponent>(entity)
        .cloned()
        .unwrap_or_default();
    if let Err(invalid) = renderer.validate() {
        error.get_or_insert(ParticleSimulationInputError::InvalidRendererAuthoring {
            entity,
            error: invalid,
        });
    }
    renderer
}

fn sync_particle_simulation_lifecycle(world: &mut World) {
    let key = world
        .get_resource::<ParticleSimulationConfig>()
        .filter(|config| config.capacity != 0)
        .map(|config| (config.capacity, config.seed, config.reset_epoch));
    world.init_resource::<ParticleSimulationTimeline>();
    if world.resource::<ParticleSimulationTimeline>().key == key {
        return;
    }
    let mut timeline = world
        .remove_resource::<ParticleSimulationTimeline>()
        .unwrap();
    timeline.serial = timeline.serial.wrapping_add(1);
    timeline.key = key;
    timeline.pending.clear();
    timeline.error = None;
    timeline.recorded_steps = 0;
    timeline.checkpoint_step = 0;
    timeline.retained_segments = 0;
    timeline.retained_last_input = None;
    timeline.committed_steps = 0;
    timeline.recovering = false;
    timeline.checkpoint_backpressure = false;
    timeline.overflow = None;
    timeline.lifecycle = key.map(|(capacity, seed, _)| {
        let source_query = world.query::<(Entity, &ParticleSimulationSource)>();
        let source = source_query
            .iter(world)
            .map(|(entity, _)| entity)
            .min_by_key(|entity| entity.to_bits());
        let spawn_entity = source.unwrap_or_else(|| world.spawn(ParticleSimulationSource));
        let spawn_renderer = capture_particle_renderer(world, spawn_entity, &mut timeline.error);
        let query = world.query::<(Entity, &EmitterRuntimeComponent)>();
        let mut emitters = query.iter(world).collect::<Vec<_>>();
        emitters.sort_unstable_by_key(|(entity, _)| entity.to_bits());
        let mut bootstrap = ExtractedParticleSnapshot::default();
        let mut renderers = Vec::with_capacity(emitters.len());
        for (entity, emitter) in emitters {
            renderers.push(capture_particle_renderer(
                world,
                entity,
                &mut timeline.error,
            ));
            let first_particle = bootstrap.particles.len() as u32;
            bootstrap
                .particles
                .extend(emitter.runtime().live_particles().map(|(slot, particle)| {
                    ParticleSnapshotEntry {
                        emitter_entity: entity,
                        slot,
                        particle,
                    }
                }));
            bootstrap.emitters.push(ParticleEmitterSnapshot {
                emitter_entity: entity,
                first_particle,
                particle_count: bootstrap.particles.len() as u32 - first_particle,
            });
        }
        Arc::new(ParticleSimulationLifecycle {
            serial: timeline.serial,
            capacity,
            seed,
            spawn_entity,
            bootstrap,
            renderers,
            spawn_renderer,
        })
    });
    world.insert_resource(timeline);
}

fn capture_particle_simulation_step(world: &mut World) {
    sync_particle_simulation_lifecycle(world);
    let Some(config) = world.get_resource::<ParticleSimulationConfig>() else {
        return;
    };
    if !config.enabled || config.paused || config.capacity == 0 {
        return;
    }
    let max_history_segments = config.max_history_segments;
    let max_recovery_steps = config.max_recovery_steps;
    let max_backlog_steps = config.max_backlog_steps;
    let timeline = world.resource::<ParticleSimulationTimeline>();
    if timeline.overflow.is_some() || timeline.error.is_some() || timeline.recovering {
        return;
    }
    let overflow = if timeline.recorded_steps == u64::MAX {
        Some(ParticleSimulationInputError::StepCounterExhausted)
    } else if config.max_replay_steps_per_frame == 0 {
        Some(ParticleSimulationInputError::InvalidReplayBudget)
    } else {
        None
    };
    if let Some(error) = overflow {
        world.resource_mut::<ParticleSimulationTimeline>().overflow = Some(error);
        return;
    }
    let config = world.resource::<ParticleSimulationConfig>();
    if config.forces.len() > 64 || config.colliders.len() > 32 {
        let error = if config.forces.len() > 64 {
            ParticleSimulationInputError::TooManyForces {
                count: config.forces.len(),
                limit: 64,
            }
        } else {
            ParticleSimulationInputError::TooManyColliders {
                count: config.colliders.len(),
                limit: 32,
            }
        };
        world.resource_mut::<ParticleSimulationTimeline>().error = Some(error);
        return;
    }
    let mut step = ParticleSimulationStep {
        dt: world
            .resource::<EngineClocks>()
            .fixed()
            .timestep()
            .as_secs_f32(),
        forces: config.forces.clone(),
        colliders: config.colliders.clone(),
        params: config.params,
    };
    let seed = config.seed;
    let query = world.query::<(Entity, &ParticleForceComponent)>();
    let mut forces = query
        .iter(world)
        .take(65)
        .map(|(entity, force)| (entity.to_bits(), force.0))
        .collect::<Vec<_>>();
    forces.sort_unstable_by_key(|(entity, _)| *entity);
    step.forces
        .extend(forces.into_iter().map(|(_, force)| force));
    let query = world.query::<(Entity, &ParticleColliderComponent)>();
    let mut colliders = query
        .iter(world)
        .take(33)
        .map(|(entity, collider)| (entity.to_bits(), collider.0))
        .collect::<Vec<_>>();
    colliders.sort_unstable_by_key(|(entity, _)| *entity);
    step.colliders
        .extend(colliders.into_iter().map(|(_, collider)| collider));
    for entry in &mut step.forces {
        match &mut entry.force {
            Force::LinearDrag { dt, .. } => *dt = step.dt,
            Force::Turbulence {
                seed: local_seed, ..
            } => *local_seed ^= seed,
            _ => {}
        }
    }
    let timeline = world.resource_mut::<ParticleSimulationTimeline>();
    timeline.error = step.validate().err();
    if timeline.error.is_some() {
        return;
    }
    let extends_pending = timeline.pending.last().is_some_and(|s| s.input == step);
    let boundary_merges = timeline
        .pending
        .first()
        .is_some_and(|first| timeline.retained_last_input.as_ref() == Some(&first.input));
    let combined_segments =
        timeline.retained_segments + timeline.pending.len() - usize::from(boundary_merges);
    let extends_retained =
        timeline.pending.is_empty() && timeline.retained_last_input.as_ref() == Some(&step);
    let next_segments = combined_segments + usize::from(!extends_pending && !extends_retained);
    if next_segments > max_history_segments
        || timeline
            .recorded_steps
            .saturating_sub(timeline.checkpoint_step)
            >= max_recovery_steps
    {
        timeline.checkpoint_backpressure = true;
        return;
    }
    if timeline
        .recorded_steps
        .saturating_sub(timeline.committed_steps)
        >= max_backlog_steps as u64
    {
        timeline.overflow = Some(ParticleSimulationInputError::BacklogBudgetExceeded {
            limit: max_backlog_steps,
        });
        return;
    }
    timeline.checkpoint_backpressure = false;
    timeline.recorded_steps += 1;
    if extends_pending {
        timeline.pending.last_mut().unwrap().end_step = timeline.recorded_steps;
    } else {
        timeline.pending.push(ParticleSimulationSegment {
            input: step,
            end_step: timeline.recorded_steps,
        });
    }
}

/// Moves only newly captured fixed inputs; repeated/zero-step extracts do not advance.
pub fn extract_particle_simulation_inputs(main: &mut World, secondary: &mut World) {
    sync_particle_simulation_lifecycle(main);
    let enabled = main
        .get_resource::<ParticleSimulationConfig>()
        .is_some_and(|c| c.enabled && c.capacity != 0);
    let (
        max_history_segments,
        max_backlog_steps,
        max_replay_steps_per_frame,
        max_recovery_steps,
        max_checkpoint_bytes,
        checkpoint_interval_steps,
    ) = main
        .get_resource::<ParticleSimulationConfig>()
        .map_or((0, 0, 0, 0, 0, 0), |c| {
            (
                c.max_history_segments,
                c.max_backlog_steps,
                c.max_replay_steps_per_frame,
                c.max_recovery_steps,
                c.max_checkpoint_bytes,
                c.checkpoint_interval_steps,
            )
        });
    let timeline = main.resource_mut::<ParticleSimulationTimeline>();
    secondary.init_resource::<ExtractedParticleSimulationInputs>();
    let extracted = secondary.resource_mut::<ExtractedParticleSimulationInputs>();
    let same = match (&extracted.lifecycle, &timeline.lifecycle) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    };
    if !same {
        extracted.segments.clear();
        extracted.lifecycle = timeline.lifecycle.clone();
        extracted.committed_steps = 0;
        extracted.overflow = None;
        extracted.recovering = false;
        extracted.history_start_step = 0;
        extracted.checkpoint = None;
        extracted.checkpoint_error = None;
        extracted.checkpoint_backpressure = false;
        extracted.recorded_steps = 0;
    }
    extracted.enabled = enabled;
    if same && extracted.error.is_some() {
        timeline.error = extracted.error;
    }
    extracted.error = timeline.error;
    extracted.max_history_segments = max_history_segments;
    extracted.max_recovery_steps = max_recovery_steps;
    extracted.max_checkpoint_bytes = max_checkpoint_bytes;
    extracted.checkpoint_interval_steps = checkpoint_interval_steps;
    extracted.max_backlog_steps = max_backlog_steps;
    extracted.max_replay_steps_per_frame = max_replay_steps_per_frame;
    timeline.committed_steps = extracted.committed_steps;
    timeline.recovering = extracted.recovering;
    if same && extracted.overflow.is_some() {
        timeline.overflow = extracted.overflow;
    }
    if timeline.lifecycle.is_some() && max_replay_steps_per_frame == 0 {
        timeline.overflow = Some(ParticleSimulationInputError::InvalidReplayBudget);
    }
    extracted.overflow = timeline.overflow;
    // Everything admitted by capture is retained, even if budgets shrank since.
    // A submitted step is not a durable checkpoint and cannot authorize pruning.
    for segment in timeline.pending.drain(..) {
        if let Some(last) = extracted
            .segments
            .last_mut()
            .filter(|last| last.input == segment.input)
        {
            last.end_step = segment.end_step;
        } else {
            extracted.segments.push(segment);
        }
    }
    extracted.recorded_steps = timeline.recorded_steps;
    extracted.overflow = timeline.overflow;
    extracted.refresh_checkpoint_backpressure();
    timeline.checkpoint_step = extracted.history_start_step;
    timeline.retained_segments = extracted.segments.len();
    timeline.retained_last_input = extracted.segments.last().map(|s| s.input.clone());
    timeline.checkpoint_backpressure = extracted.checkpoint_backpressure;
    if timeline
        .recorded_steps
        .saturating_sub(extracted.committed_steps)
        > max_backlog_steps as u64
    {
        let error = ParticleSimulationInputError::BacklogBudgetExceeded {
            limit: max_backlog_steps,
        };
        extracted.overflow = Some(error);
        timeline.overflow = Some(error);
    }
}

/// An ECS component owning one already-constructed Ember emitter runtime.
#[derive(Component)]
pub struct EmitterRuntimeComponent(pub EmitterRuntime);

impl EmitterRuntimeComponent {
    /// Wraps an already validated runtime without changing its configuration.
    #[must_use]
    pub const fn new(runtime: EmitterRuntime) -> Self {
        Self(runtime)
    }

    /// Shared access to the owned runtime.
    #[must_use]
    pub const fn runtime(&self) -> &EmitterRuntime {
        &self.0
    }

    /// Mutable access to the owned runtime.
    pub fn runtime_mut(&mut self) -> &mut EmitterRuntime {
        &mut self.0
    }
}

/// A live particle paired with its source entity and stable pool slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleSnapshotEntry {
    /// Main-world entity whose component owns the emitter.
    pub emitter_entity: Entity,
    /// Stable slot in that emitter's fixed-capacity particle pool.
    pub slot: u32,
    /// Current particle data copied from the authoritative CPU runtime.
    pub particle: ParticleRecord,
}

/// Stable contiguous range for one emitter in [`ParticleSnapshot`].
///
/// The range refers to the snapshot's packed `particles` slice. Keeping this
/// metadata beside the flat payload lets render consumers route or batch
/// emitters without rescanning every particle or relying on ECS iteration
/// order after extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParticleEmitterSnapshot {
    /// Main-world entity owning the emitter runtime.
    pub emitter_entity: Entity,
    /// First entry in [`ParticleSnapshot::particles`].
    pub first_particle: u32,
    /// Number of live particles belonging to the emitter.
    pub particle_count: u32,
}

/// Main-world render handoff containing every live particle for the latest
/// `Last` phase. Its storage is retained and reused across snapshot updates.
#[derive(Resource, Debug, Default)]
pub struct ParticleSnapshot {
    frame: u64,
    particles: Vec<ParticleSnapshotEntry>,
    emitters: Vec<ParticleEmitterSnapshot>,
}

/// Render-world projection of [`ParticleSnapshot`].
///
/// The projection deliberately exposes only the contiguous particle payload;
/// the authoritative emitter components and runtime remain in the main world.
#[derive(Clone, Debug, Default, PartialEq, Resource)]
pub struct ExtractedParticleSnapshot {
    frame: u64,
    particles: Vec<ParticleSnapshotEntry>,
    emitters: Vec<ParticleEmitterSnapshot>,
}

impl ExtractedParticleSnapshot {
    /// Frame sequence number copied from the main-world snapshot.
    #[must_use]
    pub const fn frame(&self) -> u64 {
        self.frame
    }

    /// Live particles copied for render preparation.
    #[must_use]
    pub fn particles(&self) -> &[ParticleSnapshotEntry] {
        &self.particles
    }

    /// Packed live-particle ranges grouped by source emitter.
    #[must_use]
    pub fn emitters(&self) -> &[ParticleEmitterSnapshot] {
        &self.emitters
    }

    /// Number of live particles in the extracted projection.
    #[must_use]
    pub fn len(&self) -> usize {
        self.particles.len()
    }

    /// Whether the extracted projection is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }
}

impl ExtractResource for ParticleSnapshot {
    type Out = ExtractedParticleSnapshot;

    fn extract(&self, _main: &World) -> Option<Self::Out> {
        Some(ExtractedParticleSnapshot {
            frame: self.frame,
            particles: self.particles.clone(),
            emitters: self.emitters.clone(),
        })
    }
}

/// Installs the one-way main-world snapshot extraction on a secondary app.
///
/// The caller supplies the secondary app label so this crate stays independent
/// of any particular renderer crate or renderer-specific label type.
pub fn install_particle_snapshot_extract<L>(app: &mut App, label: L) -> &mut App
where
    L: SubAppLabel,
{
    app.add_extract(label, |main, secondary| {
        extract_particle_snapshot(main, secondary);
    })
}

/// Copies the latest snapshot into a secondary world, reusing its allocation.
pub fn extract_particle_snapshot(main: &World, secondary: &mut World) {
    secondary.init_resource::<ExtractedParticleSnapshot>();
    let extracted = secondary.resource_mut::<ExtractedParticleSnapshot>();
    let Some(source) = main.get_resource::<ParticleSnapshot>() else {
        extracted.frame = extracted.frame.wrapping_add(1);
        extracted.particles.clear();
        extracted.emitters.clear();
        return;
    };
    extracted.frame = source.frame;
    extracted.particles.clear();
    extracted.particles.extend_from_slice(&source.particles);
    extracted.emitters.clear();
    extracted.emitters.extend_from_slice(&source.emitters);
}

impl ParticleSnapshot {
    /// Frame sequence number, incremented each time the snapshot is rebuilt.
    #[must_use]
    pub const fn frame(&self) -> u64 {
        self.frame
    }

    /// Contiguous live-particle entries in deterministic ECS/emitter order.
    #[must_use]
    pub fn particles(&self) -> &[ParticleSnapshotEntry] {
        &self.particles
    }

    /// Packed live-particle ranges grouped by source emitter.
    #[must_use]
    pub fn emitters(&self) -> &[ParticleEmitterSnapshot] {
        &self.emitters
    }

    /// Number of live particles represented by this snapshot.
    #[must_use]
    pub fn len(&self) -> usize {
        self.particles.len()
    }

    /// Whether the most recently built snapshot contains no live particles.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }

    /// Allocated entry capacity, useful for diagnostics and reuse validation.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.particles.capacity()
    }
}

/// Installs fixed-step simulation and main-world snapshot production.
#[derive(Clone, Copy, Debug, Default)]
pub struct ParticleRuntimePlugin;

impl Plugin for ParticleRuntimePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ParticleSnapshot>()
            .add_systems(FixedUpdate, step_emitters)
            .add_systems(Last, rebuild_snapshot);
    }
}

fn step_emitters(mut emitters: Query<&mut EmitterRuntimeComponent>, clocks: Res<EngineClocks>) {
    let fixed_delta = clocks.fixed().timestep().as_secs_f32();
    for mut emitter in emitters.iter_mut() {
        emitter.runtime_mut().step(fixed_delta);
    }
}

fn rebuild_snapshot(
    emitters: Query<(Entity, &EmitterRuntimeComponent)>,
    mut snapshot: ResMut<ParticleSnapshot>,
) {
    snapshot.particles.clear();
    snapshot.emitters.clear();
    for (entity, emitter) in emitters.iter() {
        let first_particle = snapshot.particles.len();
        snapshot
            .particles
            .extend(emitter.runtime().live_particles().map(|(slot, particle)| {
                ParticleSnapshotEntry {
                    emitter_entity: entity,
                    slot,
                    particle,
                }
            }));
        let particle_count = snapshot.particles.len() - first_particle;
        snapshot.emitters.push(ParticleEmitterSnapshot {
            emitter_entity: entity,
            first_particle: first_particle as u32,
            particle_count: particle_count as u32,
        });
    }
    snapshot.frame = snapshot.frame.wrapping_add(1);
}

/// Sets the fixed timestep used by the particle bridge.
///
/// The application fixed-loop driver uses the same clock for `FixedUpdate`;
/// this helper keeps tests and headless hosts explicit about the step size.
pub fn set_particle_fixed_timestep(app: &mut App, timestep: Duration) {
    assert!(
        !timestep.is_zero(),
        "particle fixed timestep must be non-zero"
    );
    app.world_mut()
        .resource_mut::<EngineClocks>()
        .fixed_mut()
        .set_timestep(timestep);
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_app::App;
    use prism_ecs::prelude::World;
    use prism_render_architecture::particle::emitter::{
        BurstSpawn, Emitter, EmitterShape, SpawnParams,
    };
    use prism_render_architecture::particle::runtime::EmitterRuntimeConfig;
    use prism_render_architecture::particle::{EmitterHandle, Vec3};

    fn runtime() -> EmitterRuntime {
        let config = EmitterRuntimeConfig {
            capacity: 8,
            bursts: alloc::vec![BurstSpawn {
                time: 0.1,
                count: 1,
            }],
            lifetime: 0.2,
            ..EmitterRuntimeConfig::default()
        };
        EmitterRuntime::new(
            Emitter::new(
                EmitterHandle(7),
                EmitterShape::Point,
                SpawnParams::default(),
            ),
            config,
            Vec3::ZERO,
            Vec3::ZERO,
        )
        .expect("test emitter configuration is valid")
    }

    fn run_phase(world: &mut World, phase: impl prism_ecs::prelude::ScheduleLabel) {
        world.run_schedule(phase);
    }

    fn simulation_app() -> (App, World) {
        let mut app = App::new();
        app.add_plugins(ParticleSimulationPlugin);
        set_particle_fixed_timestep(&mut app, Duration::from_millis(20));
        (app, World::new())
    }

    fn extract_inputs(app: &mut App, render: &mut World) {
        extract_particle_simulation_inputs(app.world_mut(), render);
    }

    fn acknowledge_inputs(app: &mut App, render: &mut World) {
        let inputs = render.resource_mut::<ExtractedParticleSimulationInputs>();
        inputs.committed_steps = inputs.total_steps();
        extract_inputs(app, render);
    }

    fn checkpoint_at(capacity: u32, step: u64) -> ParticleSimulationCheckpoint {
        let buffers = prism_render_architecture::particle::checkpoint::checkpoint_buffer_sizes(
            capacity, capacity,
        )
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(index, size)| vec![index as u8 + 1; size as usize])
        .collect();
        ParticleSimulationCheckpoint::new(capacity, capacity, step, buffers).unwrap()
    }

    fn publish_checkpoint_at(render: &mut World, step: u64) {
        let inputs = render.resource_mut::<ExtractedParticleSimulationInputs>();
        let capacity = inputs.lifecycle.as_ref().unwrap().capacity;
        inputs
            .publish_checkpoint(checkpoint_at(capacity, step))
            .unwrap();
    }

    #[test]
    fn renderer_authoring_defaults_include_empty_emitters_and_spawn_source() {
        let (mut app, mut render) = simulation_app();
        let entity = app
            .world_mut()
            .spawn(EmitterRuntimeComponent::new(runtime()));
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        let lifecycle = inputs.lifecycle.as_ref().unwrap();
        assert_eq!(inputs.error, None);
        assert_eq!(lifecycle.bootstrap.emitters.len(), 1);
        assert_eq!(lifecycle.bootstrap.emitters[0].emitter_entity, entity);
        assert_eq!(lifecycle.bootstrap.emitters[0].particle_count, 0);
        assert!(lifecycle.bootstrap.particles.is_empty());
        assert_eq!(lifecycle.renderers, [ParticleRendererComponent::default()]);
        assert_eq!(
            lifecycle.spawn_renderer,
            ParticleRendererComponent::default()
        );
        assert!(app
            .world()
            .get::<ParticleSimulationSource>(lifecycle.spawn_entity)
            .is_some());
    }

    #[test]
    fn renderer_authoring_selects_minimum_source_entity_bits() {
        let (mut app, mut render) = simulation_app();
        let authored = ParticleRendererComponent::from(ParticleRendererConfig {
            renderer: ParticleSurfaceRenderer::Beam { ribbon_id: 91 },
            ..Default::default()
        });
        // Move entities between source archetypes in reverse allocation order;
        // selection must use entity bits, not archetype/query traversal order.
        let a = app.world_mut().spawn(authored.clone());
        let b = app.world_mut().spawn(ParticleRendererComponent::default());
        assert!(app.world_mut().insert(b, ParticleSimulationSource));
        assert!(app.world_mut().insert(a, ParticleSimulationSource));
        let expected = [a, b]
            .into_iter()
            .min_by_key(|entity| entity.to_bits())
            .unwrap();
        extract_inputs(&mut app, &mut render);
        let lifecycle = render
            .resource::<ExtractedParticleSimulationInputs>()
            .lifecycle
            .as_ref()
            .unwrap();
        assert_eq!(lifecycle.spawn_entity, expected);
        assert_eq!(
            &lifecycle.spawn_renderer,
            app.world()
                .get::<ParticleRendererComponent>(expected)
                .unwrap()
        );
        assert!(lifecycle.renderers.is_empty());
    }

    #[test]
    fn renderer_authoring_is_immutable_until_explicit_lifecycle_reset() {
        use prism_render_architecture::particle::SortStrategy;
        let (mut app, mut render) = simulation_app();
        let mesh_config = ParticleRendererConfig {
            renderer: ParticleSurfaceRenderer::Mesh {
                vertices: Arc::from([
                    ParticleMeshVertex {
                        position: [-1.0, -1.0, 0.0],
                        uv: [0.0, 0.0],
                    },
                    ParticleMeshVertex {
                        position: [1.0, -1.0, 0.0],
                        uv: [1.0, 0.0],
                    },
                    ParticleMeshVertex {
                        position: [0.0, 1.0, 0.0],
                        uv: [0.5, 1.0],
                    },
                ]),
                indices: Arc::from([0, 1, 2]),
            },
            sort: SortStrategy::ViewDepthRadix,
            material: ParticleMaterialStyle {
                scale: [2.0, 0.5],
                softness: 0.25,
                depth_fade_distance: 0.5,
                tint: [2.0, 0.4, 0.1, 0.75],
                ribbon_width: 0.15,
            },
        };
        let authored = ParticleRendererComponent {
            renderers: alloc::vec![
                mesh_config,
                ParticleRendererConfig {
                    renderer: ParticleSurfaceRenderer::Ribbon { ribbon_id: 29 },
                    ..Default::default()
                },
                ParticleRendererConfig {
                    renderer: ParticleSurfaceRenderer::Beam { ribbon_id: 29 },
                    ..Default::default()
                },
            ],
        };
        let emitter = app
            .world_mut()
            .spawn((EmitterRuntimeComponent::new(runtime()), authored.clone()));
        let source = app
            .world_mut()
            .spawn((ParticleSimulationSource, authored.clone()));
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        let first = render
            .resource::<ExtractedParticleSimulationInputs>()
            .lifecycle
            .clone()
            .unwrap();
        assert_eq!(first.renderers, [authored.clone()]);
        assert_eq!(first.spawn_renderer, authored);
        let ParticleSurfaceRenderer::Mesh {
            vertices: frozen_vertices,
            ..
        } = &first.renderers[0].renderers[0].renderer
        else {
            unreachable!("authored mesh captured as mesh");
        };
        {
            let mut component = app
                .world_mut()
                .get_mut::<ParticleRendererComponent>(emitter)
                .unwrap();
            let ParticleSurfaceRenderer::Mesh { vertices, .. } =
                &mut component.renderers[0].renderer
            else {
                unreachable!("emitter authoring is a mesh");
            };
            Arc::make_mut(vertices)[0].position = [-0.5, -0.5, 0.0];
            assert!(!Arc::ptr_eq(vertices, frozen_vertices));
            component.renderers[0].material.tint[0] = 3.0;
            component.renderers.pop();
        }
        assert!(app
            .world_mut()
            .insert(source, ParticleRendererComponent::default()));
        let added = app
            .world_mut()
            .spawn(EmitterRuntimeComponent::new(runtime()));
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert!(Arc::ptr_eq(inputs.lifecycle.as_ref().unwrap(), &first));
        assert_eq!(
            inputs.total_steps(),
            1,
            "author edits must not discard queued simulation"
        );
        assert_eq!(first.renderers, [authored.clone()]);
        assert_eq!(first.spawn_renderer, authored);
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .reset();
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        let reset = inputs.lifecycle.as_ref().unwrap();
        assert!(!Arc::ptr_eq(reset, &first));
        assert_eq!(inputs.total_steps(), 0);
        assert_eq!(reset.spawn_renderer, ParticleRendererComponent::default());
        assert_eq!(reset.renderers.len(), reset.bootstrap.emitters.len());
        for (entry, renderer) in reset.bootstrap.emitters.iter().zip(&reset.renderers) {
            let expected = if entry.emitter_entity == emitter {
                app.world()
                    .get::<ParticleRendererComponent>(emitter)
                    .unwrap()
                    .clone()
            } else {
                assert_eq!(entry.emitter_entity, added);
                ParticleRendererComponent::default()
            };
            assert_eq!(renderer, &expected);
        }
        assert_eq!(
            first.renderers,
            [authored],
            "reset cannot mutate the old recovery bootstrap"
        );
    }

    #[test]
    fn renderer_authoring_captures_independent_ribbon_and_beam_strip_ids() {
        use prism_render_architecture::particle::indirect_draw::RendererGeometry;
        let (mut app, mut render) = simulation_app();
        let ribbon = ParticleRendererComponent::from(ParticleRendererConfig {
            renderer: ParticleSurfaceRenderer::Ribbon { ribbon_id: 14 },
            material: ParticleMaterialStyle {
                ribbon_width: 0.2,
                ..Default::default()
            },
            ..Default::default()
        });
        let beam = ParticleRendererComponent::from(ParticleRendererConfig {
            renderer: ParticleSurfaceRenderer::Beam { ribbon_id: 27 },
            ..Default::default()
        });
        app.world_mut()
            .spawn((EmitterRuntimeComponent::new(runtime()), ribbon.clone()));
        app.world_mut()
            .spawn((ParticleSimulationSource, beam.clone()));
        extract_inputs(&mut app, &mut render);
        let lifecycle = render
            .resource::<ExtractedParticleSimulationInputs>()
            .lifecycle
            .as_ref()
            .unwrap();
        assert_eq!(lifecycle.renderers, [ribbon]);
        assert_eq!(lifecycle.renderers[0].ribbon_id(), Some(14));
        assert_eq!(
            lifecycle.renderers[0].renderers[0].geometry(8, 3),
            RendererGeometry::Ribbon {
                chain_count: 8,
                segments_per_chain: 1,
                first_instance: 3,
            }
        );
        assert_eq!(lifecycle.spawn_renderer, beam);
        assert_eq!(lifecycle.spawn_renderer.ribbon_id(), Some(27));
        assert_eq!(
            lifecycle.spawn_renderer.renderers[0].geometry(8, 3),
            RendererGeometry::Beam {
                chain_count: 8,
                segments_per_chain: 1,
                first_instance: 3,
            }
        );
    }

    #[test]
    fn invalid_renderer_authoring_fails_closed_until_reset_for_emitters_and_sources() {
        // A valid first consumer cannot mask an invalid later consumer during
        // lifecycle capture, for either a bootstrap emitter or spawn source.
        let invalid_style = ParticleRendererComponent {
            renderers: alloc::vec![
                ParticleRendererConfig::default(),
                ParticleRendererConfig {
                    material: ParticleMaterialStyle {
                        softness: f32::NAN,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            ],
        };
        let invalid_mesh = ParticleRendererComponent {
            renderers: alloc::vec![
                ParticleRendererConfig::default(),
                ParticleRendererConfig {
                    renderer: ParticleSurfaceRenderer::Mesh {
                        vertices: Arc::from([]),
                        indices: Arc::from([]),
                    },
                    ..Default::default()
                },
            ],
        };
        let empty = ParticleRendererComponent {
            renderers: Vec::new(),
        };
        let conflicting = ParticleRendererComponent {
            renderers: alloc::vec![
                ParticleRendererConfig {
                    renderer: ParticleSurfaceRenderer::Ribbon { ribbon_id: 1 },
                    ..Default::default()
                },
                ParticleRendererConfig {
                    renderer: ParticleSurfaceRenderer::Beam { ribbon_id: 2 },
                    ..Default::default()
                },
            ],
        };
        for renderer in [invalid_style, invalid_mesh, empty, conflicting] {
            for source in [false, true] {
                let (mut app, mut render) = simulation_app();
                let error = renderer.validate().unwrap_err();
                let entity = if source {
                    app.world_mut()
                        .spawn((ParticleSimulationSource, renderer.clone()))
                } else {
                    app.world_mut()
                        .spawn((EmitterRuntimeComponent::new(runtime()), renderer.clone()))
                };
                let expected =
                    ParticleSimulationInputError::InvalidRendererAuthoring { entity, error };
                run_phase(app.world_mut(), FixedPreUpdate);
                extract_inputs(&mut app, &mut render);
                let inputs = render.resource::<ExtractedParticleSimulationInputs>();
                assert_eq!(inputs.error, Some(expected));
                assert_eq!(inputs.total_steps(), 0);
                assert_eq!(
                    app.world().resource::<ParticleSimulationTimeline>().error,
                    Some(expected)
                );
                // Fixing live authoring must neither hide the captured failure
                // nor implicitly replace resident state/recovery history.
                assert!(app
                    .world_mut()
                    .insert(entity, ParticleRendererComponent::default()));
                run_phase(app.world_mut(), FixedPreUpdate);
                extract_inputs(&mut app, &mut render);
                let inputs = render.resource::<ExtractedParticleSimulationInputs>();
                assert_eq!(inputs.error, Some(expected));
                assert_eq!(inputs.total_steps(), 0);
                app.world_mut()
                    .resource_mut::<ParticleSimulationConfig>()
                    .reset();
                run_phase(app.world_mut(), FixedPreUpdate);
                extract_inputs(&mut app, &mut render);
                let inputs = render.resource::<ExtractedParticleSimulationInputs>();
                assert_eq!(inputs.error, None);
                assert_eq!(inputs.total_steps(), 1);
            }
        }
    }

    #[test]
    fn simulation_inputs_extract_config_components_fixed_clock_and_seed() {
        use prism_render_architecture::particle::collision::Sphere;
        let (mut app, mut render) = simulation_app();
        let config = app.world_mut().resource_mut::<ParticleSimulationConfig>();
        config.seed = 37;
        config.params.spawn_count = 3;
        config.params.friction = 0.25;
        config.forces.push(ForceEntry::new(Force::LinearDrag {
            coefficient: 2.0,
            dt: 99.0,
        }));
        let turbulence = ForceEntry::new(Force::Turbulence {
            seed: 5,
            frequency: 1.0,
            amplitude: 2.0,
            octaves: 2,
            frequency_multiplier: 2.0,
            amplitude_multiplier: 0.5,
            epsilon: 0.01,
        });
        let gravity = ForceEntry::new(Force::Gravity {
            acceleration: Vec3::new(0.0, -9.0, 0.0),
        });
        let a = app.world_mut().spawn(ParticleForceComponent(turbulence));
        let b = app.world_mut().spawn(ParticleForceComponent(gravity));
        let collider = Collider::Sphere(Sphere::new(Vec3::ZERO, 2.0));
        app.world_mut().spawn(ParticleColliderComponent(collider));
        install_particle_simulation_inputs(&mut app);
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(
            inputs.total_steps(),
            1,
            "idempotent installation captures once"
        );
        let step = &inputs.segments[0].input;
        assert!((step.dt - 0.02).abs() < 1.0e-6);
        assert_eq!(step.params.spawn_count, 3);
        assert!((step.params.friction - 0.25).abs() < 1.0e-6);
        assert!(
            matches!(step.forces[0].force, Force::LinearDrag { dt, .. } if (dt - step.dt).abs() < 1.0e-6)
        );
        let turbulence_index = if a.to_bits() < b.to_bits() { 1 } else { 2 };
        assert!(matches!(
            step.forces[turbulence_index].force,
            Force::Turbulence { seed: 32, .. }
        ));
        assert_eq!(step.colliders, vec![collider]);
        assert_eq!(inputs.lifecycle.as_ref().unwrap().seed, 37);
    }

    #[test]
    fn simulation_history_compresses_across_extracts_without_68_second_limit() {
        let (mut app, mut render) = simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .max_backlog_steps = 1;
        for _ in 0..10_000 {
            run_phase(app.world_mut(), FixedPreUpdate);
            extract_inputs(&mut app, &mut render);
            acknowledge_inputs(&mut app, &mut render);
        }
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 10_000);
        assert_eq!(inputs.segments.len(), 1);
        assert_eq!(inputs.overflow, None);
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .params
            .spawn_count = 1;
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        assert_eq!(
            render
                .resource::<ExtractedParticleSimulationInputs>()
                .segments
                .len(),
            2
        );
    }

    #[test]
    fn simulation_multiple_ticks_pause_disable_and_recovery_do_not_duplicate_inputs() {
        let (mut app, mut render) = simulation_app();
        for _ in 0..3 {
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        extract_inputs(&mut app, &mut render);
        let lifecycle = render
            .resource::<ExtractedParticleSimulationInputs>()
            .lifecycle
            .clone()
            .unwrap();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .paused = true;
        for _ in 0..4 {
            run_phase(app.world_mut(), FixedPreUpdate);
            extract_inputs(&mut app, &mut render);
        }
        assert_eq!(
            render
                .resource::<ExtractedParticleSimulationInputs>()
                .total_steps(),
            3
        );
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .paused = false;
        render
            .resource_mut::<ExtractedParticleSimulationInputs>()
            .recovering = true;
        extract_inputs(&mut app, &mut render);
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        assert_eq!(
            render
                .resource::<ExtractedParticleSimulationInputs>()
                .total_steps(),
            3
        );
        render
            .resource_mut::<ExtractedParticleSimulationInputs>()
            .recovering = false;
        acknowledge_inputs(&mut app, &mut render);
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .enabled = false;
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        assert!(
            !render
                .resource::<ExtractedParticleSimulationInputs>()
                .enabled
        );
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .enabled = true;
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 4);
        assert!(Arc::ptr_eq(inputs.lifecycle.as_ref().unwrap(), &lifecycle));
    }

    #[test]
    fn simulation_bootstrap_changes_only_on_lifecycle_transition() {
        let (mut app, mut render) = simulation_app();
        app.add_plugins(ParticleRuntimePlugin);
        app.world_mut()
            .spawn(EmitterRuntimeComponent::new(runtime()));
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        let first = render
            .resource::<ExtractedParticleSimulationInputs>()
            .lifecycle
            .clone()
            .unwrap();
        assert!(
            first.bootstrap.is_empty(),
            "bootstrap precedes CPU FixedUpdate"
        );
        // CPU runtime advances to its burst independently; extraction cannot
        // accidentally replace the immutable initial pool on later frames.
        for _ in 0..6 {
            run_phase(app.world_mut(), FixedUpdate);
        }
        extract_inputs(&mut app, &mut render);
        assert!(Arc::ptr_eq(
            render
                .resource::<ExtractedParticleSimulationInputs>()
                .lifecycle
                .as_ref()
                .unwrap(),
            &first
        ));
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .reset();
        extract_inputs(&mut app, &mut render);
        let reset = render
            .resource::<ExtractedParticleSimulationInputs>()
            .lifecycle
            .clone()
            .unwrap();
        assert!(!Arc::ptr_eq(&reset, &first));
        assert_eq!(reset.bootstrap.len(), 1);
        assert_eq!(
            render
                .resource::<ExtractedParticleSimulationInputs>()
                .total_steps(),
            0
        );
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .seed = 42;
        extract_inputs(&mut app, &mut render);
        let seeded = render
            .resource::<ExtractedParticleSimulationInputs>()
            .lifecycle
            .clone()
            .unwrap();
        assert!(!Arc::ptr_eq(&seeded, &reset));
        assert_eq!(seeded.seed, 42);
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .capacity = 23;
        extract_inputs(&mut app, &mut render);
        assert_eq!(
            render
                .resource::<ExtractedParticleSimulationInputs>()
                .lifecycle
                .as_ref()
                .unwrap()
                .capacity,
            23
        );
        let config = app
            .world_mut()
            .remove_resource::<ParticleSimulationConfig>()
            .unwrap();
        extract_inputs(&mut app, &mut render);
        assert!(render
            .resource::<ExtractedParticleSimulationInputs>()
            .lifecycle
            .is_none());
        app.insert_resource(config);
        extract_inputs(&mut app, &mut render);
        assert!(!Arc::ptr_eq(
            render
                .resource::<ExtractedParticleSimulationInputs>()
                .lifecycle
                .as_ref()
                .unwrap(),
            &seeded
        ));
    }

    #[test]
    fn simulation_segment_backpressure_is_temporary_and_does_not_revoke_recovery() {
        let (mut app, mut render) = simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .max_history_segments = 1;
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .params
            .spawn_count = 1;
        for _ in 0..3 {
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 1);
        assert!(inputs.checkpoint_backpressure);
        assert_eq!(inputs.overflow, None);
        assert_eq!(inputs.history_start_step, 0);
        assert!(inputs.checkpoint.is_none());
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .max_history_segments = 4;
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        assert_eq!(
            render
                .resource::<ExtractedParticleSimulationInputs>()
                .total_steps(),
            2
        );
        assert!(
            !render
                .resource::<ExtractedParticleSimulationInputs>()
                .checkpoint_backpressure
        );
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .reset();
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.overflow, None);
        assert!(!inputs.checkpoint_backpressure);
        assert!(inputs.checkpoint.is_none());
    }

    #[test]
    fn simulation_dynamic_inputs_advance_only_with_durable_checkpoint_pruning() {
        let (mut app, mut render) = simulation_app();
        let config = app.world_mut().resource_mut::<ParticleSimulationConfig>();
        config.capacity = 4;
        config.max_history_segments = 4;
        for tick in 0..32 {
            app.world_mut()
                .resource_mut::<ParticleSimulationConfig>()
                .params
                .condition_x = tick as f32;
            run_phase(app.world_mut(), FixedPreUpdate);
            extract_inputs(&mut app, &mut render);
            let inputs = render.resource::<ExtractedParticleSimulationInputs>();
            assert!(inputs.segments.len() <= 4);
            assert_eq!(inputs.overflow, None);
            assert_eq!(inputs.total_steps(), tick + 1);
            acknowledge_inputs(&mut app, &mut render);
            if (tick + 1) % 4 == 0 {
                let inputs = render.resource::<ExtractedParticleSimulationInputs>();
                assert!(inputs.checkpoint_backpressure);
                assert_eq!(inputs.segments.len(), 4, "submission cannot prune history");
                publish_checkpoint_at(&mut render, tick + 1);
                extract_inputs(&mut app, &mut render);
                assert!(
                    !render
                        .resource::<ExtractedParticleSimulationInputs>()
                        .checkpoint_backpressure
                );
            }
        }
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 32);
        assert_eq!(inputs.committed_steps, 32);
        assert_eq!(inputs.history_start_step, 32);
        assert_eq!(inputs.checkpoint.as_ref().unwrap().step(), 32);
        assert!(inputs.segments.is_empty());
        assert_eq!(inputs.error, None);
    }

    #[test]
    fn simulation_pending_fixedsteps_obey_checkpoint_tail_budget_inside_one_rle_run() {
        let (mut app, mut render) = simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .max_recovery_steps = 3;
        for _ in 0..10 {
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        extract_inputs(&mut app, &mut render);
        acknowledge_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 3);
        assert_eq!(inputs.segments.len(), 1);
        assert_eq!(inputs.segments[0].end_step, 3);
        assert_eq!(inputs.history_start_step, 0);
        assert!(inputs.checkpoint_backpressure);
        assert_eq!(inputs.overflow, None);
        publish_checkpoint_at(&mut render, 2);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.history_start_step, 2);
        assert_eq!(
            inputs.segments[0].end_step, 3,
            "partial RLE keeps absolute end"
        );
        assert!(!inputs.checkpoint_backpressure);
        extract_inputs(&mut app, &mut render);
        assert_eq!(
            app.world()
                .resource::<ParticleSimulationTimeline>()
                .checkpoint_step,
            2
        );
        for _ in 0..10 {
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 5, "N - K, not total N, bounds replay");
        assert_eq!(inputs.segments.len(), 1);
        assert_eq!(inputs.segments[0].end_step, 5);
        assert_eq!(inputs.history_start_step, 2);
        assert!(inputs.checkpoint_backpressure);
        assert_eq!(inputs.overflow, None);
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .reset();
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.history_start_step, 0);
        assert_eq!(inputs.total_steps(), 0);
        assert!(inputs.checkpoint.is_none());
        assert!(!inputs.checkpoint_backpressure);
    }

    #[test]
    fn simulation_without_snapshot_never_evicts_even_submitted_history() {
        let (mut app, mut render) = simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .max_history_segments = 2;
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        acknowledge_inputs(&mut app, &mut render);
        for tick in 1..=3 {
            app.world_mut()
                .resource_mut::<ParticleSimulationConfig>()
                .params
                .condition_x = tick as f32;
            run_phase(app.world_mut(), FixedPreUpdate);
            extract_inputs(&mut app, &mut render);
        }
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 2);
        assert_eq!(inputs.history_start_step, 0);
        assert_eq!(inputs.committed_steps, 1);
        assert_eq!(
            inputs
                .segments
                .iter()
                .map(|s| s.end_step)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(inputs.overflow, None);
        assert!(inputs.checkpoint_backpressure);
        assert!(inputs.checkpoint.is_none());
    }

    #[test]
    fn simulation_combined_segment_budget_merges_only_the_world_boundary_run() {
        let (mut app, mut render) = simulation_app();
        let config = app.world_mut().resource_mut::<ParticleSimulationConfig>();
        config.capacity = 4;
        config.max_history_segments = 2;
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        acknowledge_inputs(&mut app, &mut render);
        // Render holds A, main holds A,B. The combined journal is A,B, not A,A,B.
        run_phase(app.world_mut(), FixedPreUpdate);
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .params
            .condition_x = 1.0;
        run_phase(app.world_mut(), FixedPreUpdate);
        // A after B is a new run and must not merge with the older A in render.
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .params
            .condition_x = 0.0;
        for _ in 0..3 {
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        let timeline = app.world().resource::<ParticleSimulationTimeline>();
        assert_eq!(timeline.recorded_steps, 3);
        assert_eq!(timeline.pending.len(), 2);
        assert!(timeline.checkpoint_backpressure);
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(
            inputs
                .segments
                .iter()
                .map(|s| s.end_step)
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert!(inputs.checkpoint_backpressure);
        assert_eq!(inputs.overflow, None);
        acknowledge_inputs(&mut app, &mut render);
        publish_checkpoint_at(&mut render, 1);
        assert!(
            render
                .resource::<ExtractedParticleSimulationInputs>()
                .checkpoint_backpressure
        );
        publish_checkpoint_at(&mut render, 2);
        assert!(
            !render
                .resource::<ExtractedParticleSimulationInputs>()
                .checkpoint_backpressure
        );
        extract_inputs(&mut app, &mut render);
        for _ in 0..2 {
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 5);
        assert_eq!(inputs.history_start_step, 2);
        assert_eq!(
            inputs
                .segments
                .iter()
                .map(|s| s.end_step)
                .collect::<Vec<_>>(),
            vec![3, 5]
        );
        assert_eq!(inputs.overflow, None);
    }

    #[test]
    fn simulation_budget_shrink_preserves_render_and_pending_inputs_until_snapshot() {
        let (mut app, mut render) = simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .capacity = 4;
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        // A crosses the world boundary, then B and C are pending distinct runs.
        for value in [0.0, 1.0, 2.0] {
            app.world_mut()
                .resource_mut::<ParticleSimulationConfig>()
                .params
                .condition_x = value;
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        let config = app.world_mut().resource_mut::<ParticleSimulationConfig>();
        config.max_history_segments = 1;
        config.max_recovery_steps = 1;
        extract_inputs(&mut app, &mut render);
        for _ in 0..3 {
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 4);
        assert_eq!(inputs.history_start_step, 0);
        assert_eq!(
            inputs
                .segments
                .iter()
                .map(|s| s.end_step)
                .collect::<Vec<_>>(),
            vec![2, 3, 4]
        );
        assert_eq!(inputs.overflow, None);
        assert!(inputs.checkpoint_backpressure);
        acknowledge_inputs(&mut app, &mut render);
        publish_checkpoint_at(&mut render, 2);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(
            inputs
                .segments
                .iter()
                .map(|s| s.end_step)
                .collect::<Vec<_>>(),
            vec![3, 4]
        );
        assert!(
            inputs.checkpoint_backpressure,
            "an insufficient snapshot cannot free the budget"
        );
        publish_checkpoint_at(&mut render, 4);
        assert!(
            !render
                .resource::<ExtractedParticleSimulationInputs>()
                .checkpoint_backpressure
        );
        extract_inputs(&mut app, &mut render);
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.history_start_step, 4);
        assert_eq!(inputs.total_steps(), 5);
        assert_eq!(inputs.segments[0].end_step, 5);
        assert_eq!(inputs.overflow, None);
    }

    #[test]
    fn simulation_checkpoint_publication_validates_without_mutating_the_durable_tail() {
        let (mut app, mut render) = simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .capacity = 4;
        for value in [0.0, 1.0, 2.0] {
            app.world_mut()
                .resource_mut::<ParticleSimulationConfig>()
                .params
                .condition_x = value;
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource_mut::<ExtractedParticleSimulationInputs>();
        inputs.committed_steps = 2;
        inputs.publish_checkpoint(checkpoint_at(4, 1)).unwrap();
        let durable = inputs.checkpoint.clone().unwrap();
        assert_eq!(
            inputs.publish_checkpoint(checkpoint_at(5, 2)),
            Err(ParticleSimulationInputError::CheckpointCapacityMismatch {
                expected: 4,
                actual: 5
            })
        );
        assert_eq!(
            inputs.publish_checkpoint(checkpoint_at(4, 3)),
            Err(ParticleSimulationInputError::InvalidCheckpointStep {
                step: 3,
                committed: 2,
                recorded: 3
            })
        );
        assert_eq!(
            inputs.publish_checkpoint(checkpoint_at(4, 0)),
            Err(ParticleSimulationInputError::CheckpointStepRegression {
                step: 0,
                minimum: 1
            })
        );
        inputs.committed_steps = 4;
        assert_eq!(
            inputs.publish_checkpoint(checkpoint_at(4, 2)),
            Err(ParticleSimulationInputError::InvalidCheckpointStep {
                step: 2,
                committed: 4,
                recorded: 3
            })
        );
        assert_eq!(inputs.history_start_step, 1);
        assert_eq!(
            inputs
                .segments
                .iter()
                .map(|s| s.end_step)
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert_eq!(
            inputs.checkpoint.as_ref().unwrap().buffers().as_ptr(),
            durable.buffers().as_ptr()
        );
        assert!(inputs.checkpoint_error.is_some());
        assert_eq!(inputs.error, None);
        assert_eq!(inputs.overflow, None);
        inputs.committed_steps = 2;
        // Equal-step replacement is idempotent, and a later successful publish clears diagnostics.
        inputs.publish_checkpoint(checkpoint_at(4, 1)).unwrap();
        inputs.publish_checkpoint(checkpoint_at(4, 2)).unwrap();
        assert_eq!(inputs.checkpoint_error, None);
        assert_eq!(inputs.history_start_step, 2);
        assert_eq!(inputs.segments[0].end_step, 3);
        assert_eq!(
            durable.step(),
            1,
            "replacing the journal does not invalidate old CPU bytes"
        );
        let mut absent = ExtractedParticleSimulationInputs::default();
        assert_eq!(
            absent.publish_checkpoint(checkpoint_at(4, 0)),
            Err(ParticleSimulationInputError::CheckpointLifecycleMismatch)
        );
    }

    #[test]
    fn simulation_checkpoint_survives_recovery_but_old_lifecycle_cannot_publish() {
        let (mut app, mut render) = simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .capacity = 4;
        for _ in 0..2 {
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        extract_inputs(&mut app, &mut render);
        acknowledge_inputs(&mut app, &mut render);
        publish_checkpoint_at(&mut render, 1);
        let inputs = render.resource_mut::<ExtractedParticleSimulationInputs>();
        let old_lifecycle = inputs.lifecycle.clone().unwrap();
        let durable = inputs.checkpoint.clone().unwrap();
        inputs.recovering = true;
        for _ in 0..3 {
            extract_inputs(&mut app, &mut render);
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 2);
        assert_eq!(inputs.history_start_step, 1);
        assert_eq!(inputs.segments[0].end_step, 2);
        assert_eq!(
            inputs.checkpoint.as_ref().unwrap().buffers().as_ptr(),
            durable.buffers().as_ptr()
        );
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .reset();
        for _ in 0..2 {
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        extract_inputs(&mut app, &mut render);
        acknowledge_inputs(&mut app, &mut render);
        let inputs = render.resource_mut::<ExtractedParticleSimulationInputs>();
        assert!(inputs.checkpoint.is_none());
        assert_eq!(inputs.checkpoint_error, None);
        assert!(!inputs.checkpoint_backpressure);
        // The reset has the same capacity and counters: only identity distinguishes it.
        assert_eq!(
            inputs.publish_checkpoint_for_lifecycle(&old_lifecycle, durable.clone()),
            Err(ParticleSimulationInputError::CheckpointLifecycleMismatch)
        );
        assert!(inputs.checkpoint.is_none());
        assert_eq!(inputs.history_start_step, 0);
        let current_lifecycle = inputs.lifecycle.clone().unwrap();
        inputs
            .publish_checkpoint_for_lifecycle(&current_lifecycle, checkpoint_at(4, 1))
            .unwrap();
        assert_eq!(inputs.checkpoint_error, None);
    }

    #[test]
    fn simulation_checkpoint_admission_policy_extracts_defaults_overrides_and_zero_interval() {
        let (mut app, mut render) = simulation_app();
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.max_checkpoint_bytes, 256 * 1024 * 1024);
        assert_eq!(inputs.checkpoint_interval_steps, 256);
        let config = app.world_mut().resource_mut::<ParticleSimulationConfig>();
        config.max_checkpoint_bytes = 0;
        config.checkpoint_interval_steps = 0;
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(
            inputs.max_checkpoint_bytes, 0,
            "zero denies staging admission"
        );
        assert_eq!(
            inputs.checkpoint_interval_steps, 0,
            "RenderApp clamps the cadence to one"
        );
        assert_eq!(inputs.overflow, None);
    }

    #[test]
    fn simulation_backlog_budget_includes_render_tail_and_all_pending_fixedsteps() {
        let (mut app, mut render) = simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .max_backlog_steps = 3;
        for _ in 0..2 {
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        extract_inputs(&mut app, &mut render);
        for _ in 0..3 {
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 3);
        assert_eq!(inputs.segments[0].end_step, 3);
        assert_eq!(
            inputs.overflow,
            Some(ParticleSimulationInputError::BacklogBudgetExceeded { limit: 3 })
        );
        acknowledge_inputs(&mut app, &mut render);
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        assert_eq!(
            render
                .resource::<ExtractedParticleSimulationInputs>()
                .total_steps(),
            3,
            "real backlog errors stay sticky after submission catches up"
        );
    }

    #[test]
    fn simulation_backlog_counts_ticks_even_inside_one_compressed_segment() {
        let (mut app, mut render) = simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .max_backlog_steps = 2;
        for _ in 0..3 {
            run_phase(app.world_mut(), FixedPreUpdate);
        }
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 2);
        assert_eq!(inputs.segments.len(), 1);
        assert_eq!(
            inputs.overflow,
            Some(ParticleSimulationInputError::BacklogBudgetExceeded { limit: 2 })
        );
    }

    #[test]
    fn simulation_invalid_input_does_not_silently_skip_then_resume() {
        let (mut app, mut render) = simulation_app();
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .params
            .spawn_lifetime = f32::NAN;
        run_phase(app.world_mut(), FixedPreUpdate);
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .params
            .spawn_lifetime = 1.0;
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.total_steps(), 0);
        assert_eq!(
            inputs.error,
            Some(ParticleSimulationInputError::InvalidParams)
        );
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .reset();
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        assert_eq!(
            render.resource::<ExtractedParticleSimulationInputs>().error,
            None
        );
    }

    #[test]
    fn simulation_budget_shrink_and_zero_replay_budget_are_observable() {
        let (mut app, mut render) = simulation_app();
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        acknowledge_inputs(&mut app, &mut render);
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .max_history_segments = 0;
        extract_inputs(&mut app, &mut render);
        let inputs = render.resource::<ExtractedParticleSimulationInputs>();
        assert_eq!(inputs.overflow, None);
        assert!(inputs.checkpoint_backpressure);
        assert!(
            !inputs.segments.is_empty(),
            "shrinking cannot evict without a durable snapshot"
        );
        let config = app.world_mut().resource_mut::<ParticleSimulationConfig>();
        config.max_replay_steps_per_frame = 0;
        config.reset();
        extract_inputs(&mut app, &mut render);
        assert_eq!(
            render
                .resource::<ExtractedParticleSimulationInputs>()
                .overflow,
            Some(ParticleSimulationInputError::InvalidReplayBudget)
        );
    }

    #[test]
    fn simulation_force_abi_limit_and_nonfinite_force_are_sticky_errors() {
        let (mut app, mut render) = simulation_app();
        let force = ForceEntry::new(Force::Gravity {
            acceleration: Vec3::ZERO,
        });
        app.world_mut()
            .resource_mut::<ParticleSimulationConfig>()
            .forces = vec![force; 65];
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        assert_eq!(
            render.resource::<ExtractedParticleSimulationInputs>().error,
            Some(ParticleSimulationInputError::TooManyForces {
                count: 65,
                limit: 64
            })
        );
        let config = app.world_mut().resource_mut::<ParticleSimulationConfig>();
        config.forces = vec![ForceEntry::new(Force::Gravity {
            acceleration: Vec3::new(f32::NAN, 0.0, 0.0),
        })];
        config.reset();
        run_phase(app.world_mut(), FixedPreUpdate);
        extract_inputs(&mut app, &mut render);
        assert_eq!(
            render.resource::<ExtractedParticleSimulationInputs>().error,
            Some(ParticleSimulationInputError::InvalidParams)
        );
    }

    #[test]
    fn fixed_update_advances_runtime_by_fixed_timestep() {
        let mut app = App::new();
        app.add_plugins(ParticleRuntimePlugin);
        set_particle_fixed_timestep(&mut app, Duration::from_millis(100));
        app.world_mut()
            .spawn(EmitterRuntimeComponent::new(runtime()));

        run_phase(app.world_mut(), FixedUpdate);
        run_phase(app.world_mut(), Last);
        let snapshot = app.world().resource::<ParticleSnapshot>();
        assert_eq!(snapshot.len(), 1);
        assert_eq!(snapshot.particles()[0].particle.age, 0.0);

        run_phase(app.world_mut(), FixedUpdate);
        run_phase(app.world_mut(), Last);
        let snapshot = app.world().resource::<ParticleSnapshot>();
        assert_eq!(snapshot.len(), 1);
        assert!((snapshot.particles()[0].particle.age - 0.1).abs() < 1.0e-6);
    }

    #[test]
    fn last_publishes_contiguous_live_particles_and_retires_expired_entries() {
        let mut app = App::new();
        app.add_plugins(ParticleRuntimePlugin);
        set_particle_fixed_timestep(&mut app, Duration::from_millis(100));
        let emitter_entity = app
            .world_mut()
            .spawn(EmitterRuntimeComponent::new(runtime()));

        run_phase(app.world_mut(), FixedUpdate);
        run_phase(app.world_mut(), Last);
        let first = app.world().resource::<ParticleSnapshot>();
        assert_eq!(first.particles()[0].emitter_entity, emitter_entity);
        assert_eq!(first.particles()[0].slot, 0);
        let capacity = first.capacity();
        let first_ptr = first.particles().as_ptr();

        run_phase(app.world_mut(), FixedUpdate);
        run_phase(app.world_mut(), Last);
        assert_eq!(app.world().resource::<ParticleSnapshot>().len(), 1);

        run_phase(app.world_mut(), FixedUpdate);
        run_phase(app.world_mut(), Last);
        let expired = app.world().resource::<ParticleSnapshot>();
        assert!(expired.is_empty());
        assert_eq!(expired.capacity(), capacity);
        assert_eq!(expired.particles().as_ptr(), first_ptr);
        assert_eq!(expired.frame(), 3);
    }

    #[test]
    fn snapshot_extracts_as_a_one_way_secondary_projection() {
        let mut main = World::new();
        main.insert_resource(ParticleSnapshot {
            frame: 11,
            particles: vec![ParticleSnapshotEntry {
                emitter_entity: Entity::from_bits(1_u64 << 32).expect("valid test entity"),
                slot: 3,
                particle: ParticleRecord {
                    position: Vec3::ZERO,
                    velocity: Vec3::ZERO,
                    age: 0.25,
                    lifetime: 1.0,
                    particle_id: 7,
                    birth_sequence: 8,
                    size: 1.0,
                },
            }],
            emitters: vec![ParticleEmitterSnapshot {
                emitter_entity: Entity::from_bits(1_u64 << 32).expect("valid test entity"),
                first_particle: 0,
                particle_count: 1,
            }],
        });
        let mut secondary = World::new();
        extract_particle_snapshot(&main, &mut secondary);
        let extracted = secondary.resource::<ExtractedParticleSnapshot>();
        let first_ptr = extracted.particles.as_ptr();
        assert_eq!(extracted.frame(), 11);
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted.particles()[0].slot, 3);
        assert_eq!(extracted.emitters()[0].particle_count, 1);

        extract_particle_snapshot(&main, &mut secondary);
        assert_eq!(
            secondary
                .resource::<ExtractedParticleSnapshot>()
                .particles
                .as_ptr(),
            first_ptr
        );

        main.remove_resource::<ParticleSnapshot>();
        extract_particle_snapshot(&main, &mut secondary);
        let cleared = secondary.resource::<ExtractedParticleSnapshot>();
        assert_eq!(cleared.frame(), 12);
        assert!(cleared.particles().is_empty());
        assert!(cleared.emitters().is_empty());
    }

    #[test]
    fn snapshot_keeps_one_packed_range_per_emitter() {
        let mut app = App::new();
        app.add_plugins(ParticleRuntimePlugin);
        set_particle_fixed_timestep(&mut app, Duration::from_millis(100));
        let first = app
            .world_mut()
            .spawn(EmitterRuntimeComponent::new(runtime()));
        let second = app
            .world_mut()
            .spawn(EmitterRuntimeComponent::new(runtime()));

        run_phase(app.world_mut(), FixedUpdate);
        run_phase(app.world_mut(), Last);
        let snapshot = app.world().resource::<ParticleSnapshot>();
        assert_eq!(snapshot.emitters().len(), 2);
        assert_eq!(snapshot.emitters()[0].emitter_entity, first);
        assert_eq!(snapshot.emitters()[1].emitter_entity, second);
        assert_eq!(snapshot.emitters()[0].first_particle, 0);
        assert_eq!(snapshot.emitters()[0].particle_count, 1);
        assert_eq!(snapshot.emitters()[1].first_particle, 1);
        assert_eq!(snapshot.emitters()[1].particle_count, 1);
        assert_eq!(snapshot.len(), 2);
    }
}
