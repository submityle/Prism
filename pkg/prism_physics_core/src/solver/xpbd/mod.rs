//! Extended Position Based Dynamics (XPBD) rigid-body solver.
//!
//! This is Prism's first constraint-solving [`Solver`]. It advances the world
//! with sub-stepped position-based dynamics: each sub-step predicts new poses
//! from the current velocities, detects contacts against those predicted poses,
//! resolves penetration and static friction with a compliant position solve,
//! recovers velocities from the net pose change, and finally applies
//! restitution and dynamic friction at the velocity level.
//!
//! The sub-modules split the pipeline into focused pieces:
//!
//! - [`rigid`] — shared rigid-body impulse algebra.
//! - [`integrate`] — pose prediction and velocity recovery.
//! - [`island_solve`] — grouping of contacts/joints into independent islands.
//! - [`parallel_solve`] — rayon-backed per-island solve (feature `parallel`).
//! - [`contact_constraint`] — the position-level contact + static-friction solve.
//! - [`graph_color`] — constraint-graph colouring for intra-island parallelism.
//! - [`velocity_solve`] — the velocity-level restitution + dynamic-friction solve.
//! - [`sleep_solve`] — island sleeping so settled bodies stop costing time.
//! - [`config`] — the [`XpbdConfig`] tuning parameters.
//!
//! # Small steps
//!
//! Following Müller et al. (2020), the solver relies on many small sub-steps
//! rather than many iterations per step; with sub-stepping a single position
//! iteration per sub-step already gives stable stacks. Contacts are detected
//! once per sub-step at the predicted poses; incremental contact reuse is a
//! later-milestone optimisation.
//!
//! # What a ten-thousand-body frame actually costs
//!
//! Measured on the `scale_10k` field scene (10 000 free cuboids resting on one
//! static plane, four sub-steps, one position iteration), debug profile with
//! `CARGO_PROFILE_DEV_DEBUG=0`, 8-core Apple M2. The numbers are counts and
//! `sample`-derived CPU mass, because wall clock on a shared machine moves by
//! more than the effects being chased:
//!
//! - The scene forms **10 000 degenerate single-body islands**, one contact
//!   each (`IslandWorkReport`), scheduled as 40 rayon batches — five per worker.
//! - Worker CPU is **76 % per-contact-point arithmetic**:
//!   `contact_constraint::solve_constraint_positions` 26 %,
//!   `rigid::inv_mass_world` 16 %, `velocity_solve::solve_constraint` 12 %, the
//!   impulse appliers and anchor queries the rest.
//! - `IslandScratch::gather_into` (the copy in and out of per-island scratch) is
//!   **6.9 %**, and the narrow phase on workers another **7 %**.
//! - The main thread is **24.6 % busy and 75 % waiting** for the parallel
//!   region.
//!
//! So the frame is CPU-bound at roughly 25 ms of thread work (about 4 ms serial
//! plus a parallel region using ~2.5 of 8 cores effectively), and it runs at
//! **~17–19 ms** awake on this machine. The P99 tail above the 16.667 ms budget
//! is bounded by CPU scheduling and by other tenants of the machine at the time
//! of measurement, not by a property of the solver: the same binary swings from
//! p99 39 ms to p99 215 ms under load. The 16.667 ms P99 target is therefore not
//! reachable at this scale without either changing the numerics (the per-point
//! arithmetic cannot be cached across points without changing results, because
//! the position solve mutates poses between them) or accepting a different
//! scheduling model.
//!
//! Three levers were measured and closed: batching granularity (128 → 512 →
//! 1024 work units per task, neutral), an in-place solo-island solve (blocked by
//! `#![forbid(unsafe_code)]` — disjoint `&mut` access to the body columns cannot
//! be expressed safely, and it would only remove the 6.9 % gather), and
//! parallelising the narrow phase and the constraint build (landed: it halved
//! the serial block, 49 % → 24.6 % main-thread busy, but left the frame time
//! unchanged, which is how the island-solve critical path was identified as the
//! limiter). What did pay off was removing per-step allocation and the
//! redundant velocity-pass inverse masses (worker CPU mass −6.1 %).
//!
//! # Provenance
//!
//! The whole predict / solve-positions / recover / solve-velocities structure
//! follows Müller et al., *Detailed Rigid Body Simulation with Extended
//! Position Based Dynamics* (2020). This file contains no Unreal Engine source
//! or derived code.

mod articulation_contact;
mod bounded_pd;
#[cfg(feature = "parallel")]
pub mod color_solve;
pub mod config;
pub mod contact_constraint;
pub mod gear;
pub mod graph_color;
pub mod integrate;
pub mod island_solve;
pub mod joint_constraint;
mod joint_damping;
#[cfg(feature = "parallel")]
pub mod parallel_solve;
pub mod rigid;
pub mod sleep_solve;
pub mod velocity_solve;

pub use config::XpbdConfig;
pub use contact_constraint::ContactConstraint;
pub use island_solve::SolveIslands;

use crate::dynamics::assembly::JointLoadAccumulator;
use crate::dynamics::field::{FieldBatchError, FieldBatchSampler};
use crate::joint::ragdoll::{RagdollBinding, RagdollConstraint};
use crate::joint::{Joint, JointHandle};
use crate::pipeline::{detect_contacts_into, DetectionCache};
use crate::solver::Solver;
use crate::world::PhysicsWorld;

/// A sub-stepped Extended Position Based Dynamics rigid-body solver.
#[derive(Clone, Debug, Default)]
pub struct XpbdSolver {
    /// Tuning parameters for the position and velocity passes.
    pub config: XpbdConfig,
    /// Live ragdoll Swing-Twist constraints solved alongside ordinary joints.
    ragdolls: Vec<RagdollConstraint>,
    /// Retained disposable work only; never part of world state or snapshots.
    bounded_pd_scratch: bounded_pd::ScratchCache,
    /// Retained disposable work for the passive damping batch.
    joint_damping_scratch: joint_damping::ScratchCache,
    /// Retained broad-phase tree and manifold buffer, reused between
    /// sub-steps. Disposable work only; never part of world state or snapshots.
    detection_scratch: DetectionCache,
    /// Retained per-batch island work buffers, reused between sub-steps.
    /// Disposable work only; never part of world state or snapshots.
    #[cfg(feature = "parallel")]
    island_scratch: bounded_pd::ScratchCache<parallel_solve::IslandSolvePool>,
}

/// External field sampling failed before the next substep mutated the world.
/// Earlier completed substeps remain committed and are reported explicitly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FieldStepError<E> {
    InvalidTimeStep,
    /// Integration reached a rejected joint boundary. Its loads are retained
    /// by the world and retried before another substep can mutate it.
    JointBoundary {
        completed_substeps: u32,
        source: crate::dynamics::assembly::BoundaryLoadError,
    },
    Sampling {
        completed_substeps: u32,
        source: FieldBatchError<E>,
    },
}

impl XpbdSolver {
    /// Creates a solver with the default [`XpbdConfig`].
    #[must_use]
    pub fn new() -> XpbdSolver {
        XpbdSolver::default()
    }

    /// Creates a solver with the given configuration.
    #[must_use]
    pub fn with_config(config: XpbdConfig) -> XpbdSolver {
        XpbdSolver {
            config,
            ragdolls: Vec::new(),
            bounded_pd_scratch: bounded_pd::ScratchCache::default(),
            joint_damping_scratch: joint_damping::ScratchCache::default(),
            detection_scratch: DetectionCache::new(),
            #[cfg(feature = "parallel")]
            island_scratch: bounded_pd::ScratchCache::default(),
        }
    }

    /// Creates a solver with a bound ragdoll definition.
    #[must_use]
    pub fn with_ragdoll_binding(config: XpbdConfig, binding: &RagdollBinding) -> XpbdSolver {
        XpbdSolver {
            config,
            ragdolls: binding.constraints().to_vec(),
            bounded_pd_scratch: bounded_pd::ScratchCache::default(),
            joint_damping_scratch: joint_damping::ScratchCache::default(),
            detection_scratch: DetectionCache::new(),
            #[cfg(feature = "parallel")]
            island_scratch: bounded_pd::ScratchCache::default(),
        }
    }

    /// Replaces the live ragdoll constraints used by this solver.
    #[must_use]
    pub fn with_ragdolls(mut self, ragdolls: Vec<RagdollConstraint>) -> XpbdSolver {
        self.ragdolls = ragdolls;
        self
    }

    /// Advances the world by a single sub-step of duration `h`.
    fn substep(&self, world: &mut PhysicsWorld, h: f32) {
        self.substep_with_contact_generator(world, h, None);
    }

    fn substep_with_contact_generator(
        &self,
        world: &mut PhysicsWorld,
        h: f32,
        generate_external_contacts: Option<
            &mut dyn FnMut(&PhysicsWorld, &mut Vec<crate::collide::ContactManifold>),
        >,
    ) {
        if world.retry_joint_boundary().is_err() {
            return;
        }
        let _ = world.prepare_external_substep(h);
        self.solve_prepared_substep(world, h, generate_external_contacts);
    }

    fn solve_prepared_substep(
        &self,
        world: &mut PhysicsWorld,
        h: f32,
        mut generate_external_contacts: Option<
            &mut dyn FnMut(&PhysicsWorld, &mut Vec<crate::collide::ContactManifold>),
        >,
    ) {
        world.breakable_joints.begin_substep();
        let _ = world.step_articulations_substep(h);
        let gravity = world.config.gravity;

        // Phase 1: sample explicit drives and passive damping, then predict
        // poses forward under gravity.
        let mut joint_loads = JointLoadAccumulator::new();
        // External field preparation has already succeeded. Sample all
        // explicit drives from the same velocities, then spend effort*h once.
        // Prediction carries this impulse into velocity recovery in both the
        // serial and parallel paths; no iteration or recovery reapplies it.
        // Skip even the cache lock when no drive is enabled. Some platforms
        // initialize mutex storage lazily, which must not cost a no-drive step.
        let mut drive_scratch = world
            .joints
            .active_entries()
            .any(|(_, joint)| joint.bounded_pd.is_some())
            .then(|| self.bounded_pd_scratch.checkout());
        let drive_activity = if let Some(scratch) = drive_scratch.as_mut() {
            bounded_pd::apply(
                &mut world.bodies,
                &mut world.joints,
                h,
                &mut joint_loads,
                scratch,
            )
        } else {
            for (_, joint) in world.joints.active_entries_mut() {
                joint.bounded_pd_failure = None;
            }
            &[]
        };
        // Passive damping is integrated once per fixed substep, after any
        // explicit drive has spent its impulse and before prediction. The
        // whole batch is validated and factored before the first velocity
        // write, so a rejected batch cannot leave a partial decay behind.
        let mut damping_scratch = world
            .joints
            .active_entries()
            .any(|(_, joint)| joint.joint_damping.is_some())
            .then(|| self.joint_damping_scratch.checkout());
        if let Some(scratch) = damping_scratch.as_mut() {
            joint_damping::apply(
                &mut world.bodies,
                &mut world.joints,
                h,
                &mut joint_loads,
                scratch,
            );
        } else {
            for (_, joint) in world.joints.active_entries_mut() {
                joint.joint_damping_failure = None;
            }
        }
        {
            let mut view = world.bodies.solver_view_mut();
            if drive_activity.iter().any(|&active| active) {
                let active: Vec<_> = world.joints.active_joints().collect();
                let islands =
                    SolveIslands::build_with_ragdolls(&view, &[], &active, &self.ragdolls);
                sleep_solve::wake_driven_islands(&mut view, &islands, drive_activity);
            }
            gear::begin_substep(&view, &mut world.joints);
            joint_constraint::begin_revolute_substep(&view, &mut world.joints, h);
            integrate::predict(&mut view, gravity, h);
            joint_constraint::observe_revolute_joints(&view, &mut world.joints);
        }

        // Phase 1.5: continuous collision detection. Sweep opt-in fast movers
        // along their just-predicted displacement and clamp them to the first
        // surface they would cross, so the discrete detection below can resolve
        // the touch instead of letting them tunnel through thin geometry.
        crate::ccd::resolve_ccd(world, h);

        // A world whose dynamic bodies are all asleep cannot change this
        // sub-step: prediction skipped every body, so every island is frozen
        // and neither the position nor the velocity pass would produce an
        // impulse. Skipping detection, constraint building, island
        // partitioning, and both solve passes is then exact, and turns a fully
        // resting world into a near no-op. Coupled subsystems that can move
        // rigid bodies outside prediction (joints with drives, articulation
        // trees, soft bodies) and caller-owned contact generators keep the
        // regular path, so the shortcut never hides their work.
        let resting = self.config.resting_fast_path
            && generate_external_contacts.is_none()
            && world.joints.is_empty()
            && world.soft_bodies.is_empty()
            && world.articulations.is_empty()
            && {
                let view = world.bodies.solver_view_mut();
                sleep_solve::all_dynamic_asleep(&view)
            };

        // Phase 2: detect contacts at the predicted poses. This needs an
        // immutable borrow of the whole world, so it must run outside the
        // mutable solver view scopes.
        // The broad-phase tree is retained across sub-steps, so a pass only
        // refits boxes that moved past their fat margin.
        let mut detection = self.detection_scratch.checkout();
        let manifolds: &[crate::collide::ContactManifold] = if resting {
            &[]
        } else {
            let scratch = detection.scratch_mut();
            scratch.serial_planes = !self.config.parallel_plane_detection;
            detect_contacts_into(world, scratch);
            if let Some(generate) = generate_external_contacts.as_deref_mut() {
                generate(world, &mut scratch.manifolds);
            }
            &scratch.manifolds
        };

        // Phase 3: resolve positions, recover velocities, resolve velocities.
        {
            // Copy the sleep policy out before splitting the world borrow.
            let sleep_config = world.config.sleep;
            // Split-borrow the world so the joint storage stays readable while
            // the solver view mutably borrows only the body columns.
            let PhysicsWorld { bodies, joints, .. } = world;
            let mut view = bodies.solver_view_mut();
            if !resting {
                // Hard joint limits need a velocity-level pass that must run
                // after velocity recovery and before the velocity solve of each
                // island. The per-island parallel solve runs both steps inside
                // one scratch, so a world with any limited joint takes the
                // serial path, which can interleave the pass at exactly that
                // point. The parallel and serial paths are bit-identical, so
                // this only trades speed, never results, and it keeps one
                // authoritative implementation of the limit ordering.
                let limits_enabled = joints
                    .active_entries()
                    .any(|(_, joint)| joint.limits.is_enabled());
                let mut constraints = if self.config.parallel_contact_build {
                    ContactConstraint::build(&view, manifolds)
                } else {
                    ContactConstraint::build_serial(&view, manifolds)
                };
                // Collect the active joints once so they can be indexed per island.
                let mut active_entries: Vec<(JointHandle, &mut Joint)> =
                    joints.active_entries_mut().collect();
                let active: Vec<&Joint> =
                    active_entries.iter().map(|(_, joint)| &**joint).collect();
                // Partition the constraints/joints into independent islands. Solving
                // islands one after another is numerically identical to a single
                // global Gauss-Seidel pass because islands touch disjoint dynamic
                // bodies (statics are read-only separators).
                let islands =
                    SolveIslands::build_with_ragdolls(&view, &constraints, &active, &self.ragdolls);
                // Skip fully-asleep islands and wake the sleeping members of any
                // island that still has an awake body. Only the returned active
                // islands are solved below.
                let active_islands =
                    sleep_solve::classify_and_wake(&mut view, &islands, &sleep_config);
                // Solve the active islands. With the `parallel` feature and the
                // `parallel_islands` config flag both on, each island is solved in
                // its own scratch across worker threads; otherwise the islands are
                // solved in place one after another. Both paths are numerically
                // identical because islands touch disjoint dynamic bodies.
                #[cfg(feature = "parallel")]
                let solved_in_parallel = if self.config.parallel_islands && !limits_enabled {
                    let mut island_scratch = self.island_scratch.checkout();
                    let parallel_loads = parallel_solve::solve_islands_parallel(
                        &mut view,
                        &islands,
                        &active_islands,
                        &constraints,
                        &mut active_entries,
                        &self.ragdolls,
                        &self.config,
                        h,
                        true,
                        &mut island_scratch,
                    );
                    joint_loads
                        .merge(&parallel_loads)
                        .expect("all XPBD islands in one sub-step share the same finite dt");
                    true
                } else {
                    false
                };
                #[cfg(not(feature = "parallel"))]
                let solved_in_parallel = false;

                if !solved_in_parallel {
                    let iterations = self.config.position_iterations.max(1);
                    for _ in 0..iterations {
                        for &island in &active_islands {
                            for &joint_index in islands.joints(island) {
                                let (handle, joint) = &mut active_entries[joint_index];
                                joint_constraint::solve_joint_with_load(
                                    &mut view,
                                    *handle,
                                    joint,
                                    h,
                                    &mut joint_loads,
                                );
                            }
                            for &ragdoll_index in islands.ragdolls(island) {
                                joint_constraint::solve_ragdoll(
                                    &mut view,
                                    &self.ragdolls[ragdoll_index],
                                    h,
                                );
                            }
                            contact_constraint::solve_positions_indexed(
                                &mut view,
                                &mut constraints,
                                islands.contacts(island),
                                &self.config,
                                h,
                            );
                        }
                    }
                    // Velocity recovery from the net pose change is a per-body pass
                    // and stays global (it already skips sleeping bodies); the
                    // velocity-level solve is then applied per active island.
                    integrate::recover_velocities(&mut view, h);

                    // Hard joint limits project poses. Velocity recovery from the
                    // net pose change would otherwise report that projection as
                    // motion and launch the body back across the allowed set, so
                    // remove the outward component before the velocity solve.
                    if limits_enabled {
                        joint_constraint::project_limit_velocities(&mut view, joints, h);
                    }

                    for &island in &active_islands {
                        for &ragdoll_index in islands.ragdolls(island) {
                            joint_constraint::solve_ragdoll_velocity(
                                &mut view,
                                &self.ragdolls[ragdoll_index],
                                h,
                            );
                        }
                        velocity_solve::solve_indexed(
                            &mut view,
                            &constraints,
                            islands.contacts(island),
                            &self.config,
                            h,
                        );
                    }
                }

                // Advance idle timers for the solved islands and sleep the ones that
                // have settled below the velocity thresholds long enough. This runs
                // once for whichever solve path executed above.
                sleep_solve::update_after_solve_with_activity(
                    &mut view,
                    &islands,
                    &active_islands,
                    &sleep_config,
                    h,
                    drive_activity,
                );
            }
        }

        // Recover rigid velocities before coupling reduced-coordinate trees:
        // no later pose-to-velocity recovery may overwrite these impulses.
        articulation_contact::solve(world, &self.config, h);

        // World-owned soft bodies share the same fixed substep boundary. Their
        // internal projection runs first, then the opt-in driver gathers rigid
        // proxies, performs two-way coupling, writes reactions back to rigid
        // bodies, and finally recovers particle velocities.
        world.step_soft_bodies_substep(h);
        {
            let view = world.bodies.solver_view_mut();
            gear::finish_substep(&view, &mut world.joints);
            joint_constraint::finish_revolute_substep(&view, &mut world.joints);
        }
        // Joint reaction loads are committed only after every position
        // iteration has completed. The world filters ordinary (unbreakable)
        // joints, evaluates policies, disables failures, and updates the
        // corresponding assembly topology atomically at this fixed boundary.
        let loads = joint_loads
            .loads()
            .expect("XPBD joint projections must produce finite fixed-step loads");
        world.submit_solver_joint_loads(h, loads);
    }
}

impl Solver for XpbdSolver {
    fn step(&mut self, world: &mut PhysicsWorld, dt: f32, substeps: u32) {
        let n = substeps.max(1);
        let h = dt / n as f32;
        if !h.is_finite() || h <= 0.0 {
            return;
        }
        for _ in 0..n {
            self.substep(world, h);
            if world.joint_boundary_failure().is_some() {
                return;
            }
        }
    }

    fn name(&self) -> &str {
        "xpbd"
    }
}

impl XpbdSolver {
    /// Advances XPBD with one external analytic-field batch on every substep,
    /// before prediction, contacts, articulation coupling, and force consumption.
    /// There is no duplicate CPU field pass and no implicit CPU fallback.
    pub fn step_with_field_sampler<S: FieldBatchSampler + ?Sized>(
        &self,
        world: &mut PhysicsWorld,
        dt: f32,
        substeps: u32,
        sampler: &mut S,
    ) -> Result<(), FieldStepError<S::Error>> {
        let n = substeps.max(1);
        let h = dt / n as f32;
        if !h.is_finite() || h <= 0.0 {
            return Err(FieldStepError::InvalidTimeStep);
        }
        for completed_substeps in 0..n {
            world
                .retry_joint_boundary()
                .map_err(|source| FieldStepError::JointBoundary {
                    completed_substeps,
                    source,
                })?;
            world
                .prepare_external_substep_with(h, sampler)
                .map_err(|source| FieldStepError::Sampling {
                    completed_substeps,
                    source,
                })?;
            self.solve_prepared_substep(world, h, None);
            if let Some(failure) = world.joint_boundary_failure() {
                return Err(FieldStepError::JointBoundary {
                    completed_substeps: completed_substeps + 1,
                    source: failure.error,
                });
            }
        }
        Ok(())
    }

    /// Advances the world while appending caller-owned contact manifolds after
    /// the built-in broad/narrow phase on every predicted substep.
    ///
    /// The generator sees predicted body poses, before XPBD solves this
    /// substep, and may append contacts against representations not registered
    /// as ordinary colliders (for example a shared world SDF). Every emitted
    /// handle must identify a live body in `world`; static world geometry must
    /// use a live static body rather than
    /// [`crate::state::handle::BodyHandle::INVALID`]. Manifolds
    /// must follow the solver witness/normal convention and the generator must
    /// enforce its own query/work/memory budgets. Existing [`Solver::step`]
    /// behavior is unchanged and does not call this hook.
    pub fn step_with_contact_generator(
        &self,
        world: &mut PhysicsWorld,
        dt: f32,
        substeps: u32,
        mut generate_external_contacts: impl FnMut(
            &PhysicsWorld,
            &mut Vec<crate::collide::ContactManifold>,
        ),
    ) {
        let n = substeps.max(1);
        let h = dt / n as f32;
        if !h.is_finite() || h <= 0.0 {
            return;
        }
        for _ in 0..n {
            self.substep_with_contact_generator(world, h, Some(&mut generate_external_contacts));
            if world.joint_boundary_failure().is_some() {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collider::{ColliderShape, PhysicsMaterial};
    use crate::state::body::BodyDesc;
    use glam::Vec3;

    /// Spawns a static ground plane and returns the world.
    fn world_with_ground() -> PhysicsWorld {
        let mut world = PhysicsWorld::with_gravity(Vec3::new(0.0, -9.81, 0.0));
        let plane = world.shapes.insert(ColliderShape::Plane {
            normal: Vec3::Y,
            offset: 0.0,
        });
        world.spawn(
            BodyDesc::static_at(Vec3::ZERO)
                .with_collider(plane)
                .with_material(PhysicsMaterial::DEFAULT),
        );
        world
    }

    /// Spawns a unit cube (half-extent 0.5) at `y` and returns its handle.
    fn spawn_box(world: &mut PhysicsWorld, y: f32) -> crate::state::handle::BodyHandle {
        let shape = ColliderShape::Cuboid {
            half_extents: Vec3::splat(0.5),
        };
        let cuboid = world.shapes.insert(shape);
        let mp = shape.mass_properties(1.0);
        world.spawn(
            BodyDesc::dynamic_at(Vec3::new(0.0, y, 0.0))
                .with_collider(cuboid)
                .with_mass_properties(mp)
                .with_material(PhysicsMaterial::DEFAULT),
        )
    }

    /// Spawns a unit cube at horizontal offset `x` and height `y`.
    fn spawn_box_at(world: &mut PhysicsWorld, x: f32, y: f32) -> crate::state::handle::BodyHandle {
        let shape = ColliderShape::Cuboid {
            half_extents: Vec3::splat(0.5),
        };
        let cuboid = world.shapes.insert(shape);
        let mp = shape.mass_properties(1.0);
        world.spawn(
            BodyDesc::dynamic_at(Vec3::new(x, y, 0.0))
                .with_collider(cuboid)
                .with_mass_properties(mp)
                .with_material(PhysicsMaterial::DEFAULT),
        )
    }

    #[test]
    fn single_box_settles_on_ground() {
        let mut world = world_with_ground();
        // Drop the box from just above its resting height (0.5).
        let handle = spawn_box(&mut world, 1.2);
        let mut solver = XpbdSolver::new();
        for _ in 0..120 {
            solver.step(&mut world, 1.0 / 60.0, 8);
        }
        let y = world.bodies.position(handle).unwrap().y;
        // The box rests with its center half an extent above the plane.
        assert!(
            (y - 0.5).abs() < 0.02,
            "box settled at y = {y}, expected ~0.5"
        );
        let v = world.bodies.linear_velocity(handle).unwrap();
        assert!(v.length() < 0.05, "box should be at rest, v = {v:?}");
    }

    #[test]
    fn penetrating_box_is_pushed_out() {
        let mut world = world_with_ground();
        // Start already sunk into the ground.
        let handle = spawn_box(&mut world, 0.1);
        let mut solver = XpbdSolver::new();
        for _ in 0..60 {
            solver.step(&mut world, 1.0 / 60.0, 8);
        }
        let y = world.bodies.position(handle).unwrap().y;
        assert!(y > 0.45, "box should be lifted out of the ground, y = {y}");
    }

    #[test]
    fn box_stack_stays_stable() {
        let mut world = world_with_ground();
        // Three stacked unit cubes at rest heights 0.5, 1.5, 2.5 with a small
        // seating gap so the solver must settle them onto each other.
        let handles = [
            spawn_box(&mut world, 0.5),
            spawn_box(&mut world, 1.52),
            spawn_box(&mut world, 2.54),
        ];
        let mut solver = XpbdSolver::new();
        for _ in 0..240 {
            solver.step(&mut world, 1.0 / 60.0, 12);
        }
        let expected = [0.5, 1.5, 2.5];
        for (h, want) in handles.iter().zip(expected) {
            let pos = world.bodies.position(*h).unwrap();
            let vel = world.bodies.linear_velocity(*h).unwrap();
            assert!(
                (pos.y - want).abs() < 0.08,
                "box settled at y = {}, expected ~{want}",
                pos.y
            );
            // No horizontal drift and no residual jitter.
            assert!(
                pos.x.abs() < 0.05 && pos.z.abs() < 0.05,
                "lateral drift: {pos:?}"
            );
            assert!(vel.length() < 0.1, "stack should be at rest, v = {vel:?}");
        }
    }

    /// Two identical two-box stacks placed far apart horizontally form two
    /// separate islands (they share only the static ground). Solving both
    /// together must match solving each stack alone, proving that per-island
    /// solving is independent and equivalent to the global pass.
    #[test]
    fn separated_stacks_solve_independently() {
        fn run(offsets: &[f32]) -> Vec<Vec3> {
            let mut world = world_with_ground();
            let mut handles = Vec::new();
            for &x in offsets {
                handles.push(spawn_box_at(&mut world, x, 0.5));
                handles.push(spawn_box_at(&mut world, x, 1.52));
            }
            let mut solver = XpbdSolver::new();
            for _ in 0..120 {
                solver.step(&mut world, 1.0 / 60.0, 8);
            }
            handles
                .iter()
                .map(|h| world.bodies.position(*h).unwrap())
                .collect()
        }

        let a_alone = run(&[-50.0]);
        let b_alone = run(&[50.0]);
        let both = run(&[-50.0, 50.0]);

        assert_eq!(both.len(), 4);
        for (i, want) in a_alone.iter().enumerate() {
            assert!(
                (both[i] - *want).length() < 1e-5,
                "stack A body {i} diverged: {:?} vs {:?}",
                both[i],
                want
            );
        }
        for (i, want) in b_alone.iter().enumerate() {
            assert!(
                (both[2 + i] - *want).length() < 1e-5,
                "stack B body {i} diverged: {:?} vs {:?}",
                both[2 + i],
                want
            );
        }
    }

    #[test]
    fn settled_stack_goes_to_sleep() {
        let mut world = world_with_ground();
        // A settled box on the ground forms a one-body island against the
        // static plane; once it stops moving for the sleep dwell it must sleep.
        let handle = spawn_box(&mut world, 1.2);
        let mut solver = XpbdSolver::new();
        // Two seconds is well past the settle time plus the default 0.5s dwell.
        for _ in 0..120 {
            solver.step(&mut world, 1.0 / 60.0, 8);
        }
        assert_eq!(
            world.bodies.is_sleeping(handle),
            Some(true),
            "settled box should be asleep"
        );
        // A sleeping body neither drifts nor jitters: it holds its rest pose.
        let y = world.bodies.position(handle).unwrap().y;
        assert!((y - 0.5).abs() < 0.02, "sleeping box drifted to y = {y}");
        for _ in 0..120 {
            solver.step(&mut world, 1.0 / 60.0, 8);
        }
        assert_eq!(
            world.bodies.is_sleeping(handle),
            Some(true),
            "box must stay asleep while undisturbed"
        );
        let y2 = world.bodies.position(handle).unwrap().y;
        assert!((y2 - 0.5).abs() < 0.02, "sleeping box moved to y = {y2}");
    }

    #[test]
    fn impulse_command_wakes_sleeping_box() {
        use crate::command::kind::PhysicsCommand;

        let mut world = world_with_ground();
        let handle = spawn_box(&mut world, 1.2);
        let mut solver = XpbdSolver::new();
        for _ in 0..120 {
            solver.step(&mut world, 1.0 / 60.0, 8);
        }
        assert_eq!(world.bodies.is_sleeping(handle), Some(true));

        // Applying an impulse must wake the target immediately.
        let applied = PhysicsCommand::ApplyLinearImpulse {
            body: handle,
            impulse: Vec3::new(0.0, 8.0, 0.0),
        }
        .apply(&mut world);
        assert!(applied);
        assert_eq!(
            world.bodies.is_sleeping(handle),
            Some(false),
            "impulse should wake the sleeping box"
        );

        // The woken box actually responds to the impulse instead of staying put.
        let start_y = world.bodies.position(handle).unwrap().y;
        for _ in 0..10 {
            solver.step(&mut world, 1.0 / 60.0, 8);
        }
        let y = world.bodies.position(handle).unwrap().y;
        assert!(
            y > start_y,
            "woken box should rise, y = {y} start = {start_y}"
        );
    }

    /// The rayon-backed parallel island solve must produce byte-identical
    /// results to the single-threaded island solve. Two separated stacks form
    /// two islands and a lone box falls freely (a free body in no island), so
    /// this exercises the gather/scatter path and the masked free-body
    /// velocity recovery together.
    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_and_serial_solves_are_bit_identical() {
        fn run(parallel_islands: bool) -> Vec<(Vec3, glam::Quat, Vec3, Vec3)> {
            let mut world = world_with_ground();
            let handles = [
                spawn_box_at(&mut world, -40.0, 0.5),
                spawn_box_at(&mut world, -40.0, 1.52),
                spawn_box_at(&mut world, 40.0, 0.5),
                spawn_box_at(&mut world, 40.0, 1.52),
                spawn_box_at(&mut world, 0.0, 8.0),
            ];
            let config = XpbdConfig {
                parallel_islands,
                ..XpbdConfig::default()
            };
            let mut solver = XpbdSolver::with_config(config);
            for _ in 0..30 {
                solver.step(&mut world, 1.0 / 60.0, 4);
            }
            handles
                .iter()
                .map(|h| {
                    (
                        world.bodies.position(*h).unwrap(),
                        world.bodies.orientation(*h).unwrap(),
                        world.bodies.linear_velocity(*h).unwrap(),
                        world.bodies.angular_velocity(*h).unwrap(),
                    )
                })
                .collect()
        }

        let serial = run(false);
        let parallel = run(true);
        assert_eq!(serial.len(), parallel.len());
        for (i, (s, p)) in serial.iter().zip(&parallel).enumerate() {
            assert_eq!(s.0, p.0, "body {i} position diverged");
            assert_eq!(s.1, p.1, "body {i} orientation diverged");
            assert_eq!(s.2, p.2, "body {i} linear velocity diverged");
            assert_eq!(s.3, p.3, "body {i} angular velocity diverged");
        }
    }
}
