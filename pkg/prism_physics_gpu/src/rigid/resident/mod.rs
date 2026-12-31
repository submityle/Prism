//! Device-resident rigid-body stepping: one host upload, then whole frames that
//! never round-trip through the CPU.
//!
//! [`GpuResidentRigidWorld`] owns a body set, its `LBVH`, the broad-phase
//! histograms, the contact manifolds, the warm-start caches, and the solver
//! scratch *on the device*. [`GpuResidentRigidWorld::step`] records one frame —
//! broad phase, narrow phase, incidence, substepped contact solve, integration,
//! then the hierarchy refit — into a single command buffer whose every
//! data-dependent dispatch size comes from an indirect argument block the device
//! itself wrote. The host learns a frame's sizes only by explicitly reading the
//! metrics ring, which is asynchronous and non-blocking.
//!
//! # Why this exists
//!
//! The rest of this crate exposes one-shot, host-in/host-out primitives: upload
//! a slice, run a kernel, read a `Vec` back. That is the right shape for a
//! library primitive and the wrong shape for a frame loop, where the upload and
//! the readback *are* the cost. This module is the frame loop: buffers are
//! allocated once at a capacity, bind groups are built once, and the per-frame
//! work is nothing but recorded dispatches.
//!
//! # Pipeline
//!
//! ```text
//! build_motion_args        gate: zero workgroups when nothing moved last frame
//! reset_scratch            zero histograms, wake flags, counters
//! capture_frame_pose       store each body's frame-start pose
//! broadphase_count         per-leaf candidate pair counts
//! scan (leaf)              exclusive scan -> per-leaf slab offsets
//! broadphase_fill          emit pairs, owner-major, traversal order
//! build_args               indirect block from the pair counter
//! narrow_phase             pairs -> manifolds (indirect)
//! warm_transfer            adopt last frame's impulses (indirect)
//! incidence_count          contact points per body
//! scan (body)              exclusive scan -> per-body slab offsets
//! incidence_fill           packed (pair, point, side) per body (indirect)
//! incidence_sort           deterministic ascending order per body
//! wake_apply               consume this frame's wake requests
//!   for each substep:
//!     integrate_velocities   gravity + damping
//!     warm_start_impulse     re-apply accumulators (indirect)
//!     gather_apply           deterministic per-body impulse sum
//!     relinearise            live separation from current poses (indirect)
//!     x velocity_iterations: solve_impulse (indirect), gather_apply
//!     integrate_positions    advance pose
//!     x relax_iterations:    relax_impulse (indirect), gather_apply
//! restitution_impulse      pre-step approach speed, then gather_apply
//! update_aabb              primitive boxes in original order
//! sleep_update             quiet timers, wake requests, sleep promotion
//! clear_bounds/build_bounds  incremental hierarchy refit
//! motion_probe             record whether any body left its frame-start pose
//! counters -> staging       metrics, asynchronous and non-blocking
//! ```
//!
//! # Invariants
//!
//! * **No host synchronisation on the step path.** `step` submits one encoder
//!   and returns. It never calls `poll(Wait)`, never maps a buffer, and never
//!   reads a device-written value. `host_sync_count()` counts the operations
//!   that *do* synchronise — [`read_bodies`], and the blocking wait behind a
//!   metrics drain that has nothing ready — and the test suite asserts the
//!   counter is unchanged across thousands of steps.
//! * **No per-step host allocation.** Every buffer and bind group is built once
//!   at construction at a fixed capacity. The metrics ring holds its staging
//!   buffers and their map callbacks up front.
//! * **Deterministic.** Pair slots are assigned by owner-leaf order and
//!   traversal order, never by atomic arrival; the solver is a Jacobi projection
//!   whose per-body update is a sum over a slab sorted by `(pair, point, side)`.
//!   Same input, same order, same result — bit-for-bit, which the determinism
//!   test checks.
//! * **The broad phase is gated, not skipped.** `motion_probe` records, after the
//!   last solve pass, whether any body left the pose `capture_frame_pose` stored.
//!   The next frame's `build_motion_args` turns that into a zero-workgroup
//!   indirect dispatch when the answer is "no body moved", so a settled scene
//!   records no broad-phase, narrow-phase, incidence or solve work at all. The
//!   gate can only ever be too open: any pose change — including a rotation of a
//!   fraction of an ULP — re-opens it, so a contact is never missed. The quiet
//!   timer lane (`pos.w`) is deliberately excluded from the comparison, because a
//!   sleeping body ticks its timer while its pose stays fixed.
//! * **Fail closed.** Construction rejects unsupported shape *pairs* instead of
//!   inventing contacts; the two runtime capacity failures are latched on device
//!   and poison the world, so a truncated frame is never silently continued.
//!   Nothing is `unwrap`ped on a device-provided value.
//! * **Resident state is owned by the device.** There is no per-frame upload of
//!   poses. Callers must not mix resident stepping with per-frame host edits of
//!   the same bodies; the only supported interactions are `step`, `read_bodies`,
//!   and the metrics drain, each with explicit and documented cost.
//!
//! # Measured cost
//!
//! Ten-thousand-body scenes on an Apple M2 adapter, complete frames (each frame
//! followed by a device poll, so the number includes submission and execution):
//! a settled grid costs mean 18.1 ms / P50 17.2 ms with the gate set, down from
//! 27.2 ms / 24.6 ms before it; an all-awake grid costs mean 26.4 ms / P50 26.0 ms
//! and reports the gate clear. The residual settled cost is not physics: it is
//! the fixed cost of the passes that must run every frame (pose capture, box
//! refresh, quiet timers, hierarchy refit) plus one dispatch per pass. The CPU
//! core still beats it on a sleeping scene because it skips sleeping bodies
//! wholesale rather than paying per-frame dispatch overhead for a whole array.
//!
//! # Parity with the CPU reference
//!
//! `tests/resident_rigid_parity.rs` steps the same scene through this world and
//! through the crate's CPU twin [`crate::rigid::cpu_solve_contacts_tgs`] for 600
//! steps and compares every body's rest pose and velocity, not an average. The
//! documented tolerances are 2 mm on position and 5 cm/s on velocity for
//! decoupled contacts, and 1 cm for a five-body sphere column, where a Jacobi
//! gather converges measurably differently from a sequential sweep. Sleeping is
//! disabled in that comparison because it is a device-only optimisation.
//!
//! # Not supported (by design, not by omission)
//!
//! * Soft bodies, cloth, `MPM` particles, fluids, and fracture: those live in
//!   their own resident modules and do not interoperate with this stepper yet.
//! * Articulations, joints, and motors: this stepper has no joint stage.
//! * Two halfspaces in one scene: plane against plane has no bounded contact
//!   patch, so that is the one shape pair the construction check still rejects
//!   with [`ResidentRigidError::UnsupportedPair`]. Every other pair carries an
//!   exact kernel: sphere/sphere, sphere/box, box/box, sphere/halfspace,
//!   box/halfspace, capsule/sphere, capsule/halfspace, capsule/box, and
//!   capsule/capsule.
//! * A capsule whose segment is not centred on its body origin: the resident
//!   body position *is* the centre of mass, so there is nowhere to store a
//!   centre-of-mass offset and the scene is rejected as an invalid input rather
//!   than simulated as a body whose mass sits away from its shape.
//! * Per-frame host edits of body state, mid-simulation body insertion or
//!   removal, and retuning the configuration without rebuilding.
//! * Continuous collision detection: momentum is resolved at discrete substeps,
//!   so a body moving more than its own size per substep may tunnel.
//!
//! Provenance: substepped temporal Gauss-Seidel contact solving follows Macklin
//! et al., "Small Steps in Physics Simulation" (2020) and the soft-constraint
//! form of Macklin et al., "XPBD" (2016); the hierarchy is the linear `BVH` of
//! Karras (2012) refit bottom-up each frame. No Unreal Engine source or derived
//! code.

mod capsule_twin;
mod error;
mod joint;
mod layout;
mod scene;
mod world;

pub use capsule_twin::{ResidentManifold, capsule_axis_of, resident_manifold};
pub use error::{LatchedFailure, ResidentRigidError};
pub use joint::{ResidentJoint, ResidentJointKind, ResidentJointMotor, ResidentJointSnapshot};
pub use scene::{DEFAULT_FRICTION, ResidentBody, ResidentShape, ResidentWorldConfig};
pub use world::{
    GpuResidentRigidWorld, ResidentBodySnapshot, ResidentContactManifoldSnapshot,
    ResidentContactPointSnapshot, ResidentMetrics,
};

/// Body flag: the body moves under forces (it has a positive inverse mass).
pub(crate) const FLAG_DYNAMIC: u32 = 1;
/// Body flag: the body is asleep and is solved as immovable.
pub(crate) const FLAG_ASLEEP: u32 = 2;
/// Body flag: a wake request raised by this frame's narrow phase.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "mirrors the device-side wake flag; only the shaders consume it")
)]
pub(crate) const FLAG_WAKE: u32 = 4;

/// Shape kind: sphere.
pub(crate) const SHAPE_SPHERE: u32 = 0;
/// Shape kind: oriented box.
pub(crate) const SHAPE_BOX: u32 = 1;
/// Shape kind: halfspace.
pub(crate) const SHAPE_HALFSPACE: u32 = 2;
/// Shape kind: capsule (segment `a`-`b` plus radius).
pub(crate) const SHAPE_CAPSULE: u32 = 3;

/// Largest pair count the resident indirect argument block can express.
///
/// One argument lane covers `65_535` workgroups of 64 items; a pair capacity
/// above that would silently truncate every pair-shaped dispatch, so it is a
/// construction error instead.
pub(crate) const MAX_PAIR_CAPACITY: u32 = 65_535 * 64;

/// Largest joint count the resident indirect argument block can express.
///
/// The same one-lane bound as [`MAX_PAIR_CAPACITY`]: a joint capacity above
/// `65_535` workgroups of 64 would silently truncate every joint-shaped
/// dispatch, so it is a configuration error instead.
pub(crate) const MAX_JOINT_CAPACITY: u32 = 65_535 * 64;

/// Validates a scene and configuration without touching a device.
///
/// This is the exact check [`GpuResidentRigidWorld::new`] performs, exposed
/// separately so a headless caller can reject a scene before paying for device
/// setup, and so the rejections are testable without a `GPU`.
///
/// # Errors
///
/// Returns [`ResidentRigidError::TooFewBodies`] for fewer than two bodies,
/// [`ResidentRigidError::InvalidInput`] for a field outside its domain, and
/// [`ResidentRigidError::UnsupportedPair`] for a shape combination the resident
/// narrow phase has no exact manifold for.
pub fn validate_scene(
    bodies: &[ResidentBody],
    config: ResidentWorldConfig,
) -> Result<(), ResidentRigidError> {
    config.validated()?;
    if bodies.len() < 2 {
        return Err(ResidentRigidError::TooFewBodies {
            bodies: bodies.len(),
        });
    }
    if u32::try_from(bodies.len()).is_err() {
        return Err(ResidentRigidError::TooManyBodies {
            bodies: bodies.len(),
        });
    }
    for body in bodies {
        body.validated()?;
    }

    // Shape-pair support. Every pair of the four kinds has a kernel except two
    // halfspaces, which have no bounded contact patch. One representative of
    // each distinct shape kind is enough: support is a function of the two kinds
    // only.
    let mut kinds: Vec<(ResidentShape, usize)> = Vec::new();
    for body in bodies {
        match kinds
            .iter_mut()
            .find(|(kind, _)| kind.kind() == body.shape.kind())
        {
            Some((_, count)) => *count += 1,
            None => kinds.push((body.shape, 1)),
        }
    }
    for (index, &(a, count_a)) in kinds.iter().enumerate() {
        // Two bodies of the same kind need a kernel between that kind and
        // itself; one body of a kind never pairs with another, so its diagonal
        // is vacuous and must not reject the scene.
        if count_a >= 2 && !pair_is_supported(a, a) {
            return Err(ResidentRigidError::UnsupportedPair {
                a: a.name(),
                b: a.name(),
            });
        }
        for &(b, _) in &kinds[index + 1..] {
            if !pair_is_supported(a, b) {
                return Err(ResidentRigidError::UnsupportedPair {
                    a: a.name(),
                    b: b.name(),
                });
            }
        }
    }
    Ok(())
}

/// Validates a scene, its joints, and the configuration without a device.
///
/// This is the exact check
/// [`GpuResidentRigidWorld::new_with_joints`] performs, exposed separately so a
/// headless caller can reject a scene before paying for device setup. Nothing is
/// allocated on the error path.
///
/// # Errors
///
/// Everything [`validate_scene`] returns, plus the joint rejections documented
/// on [`ResidentJoint`]: a capacity that cannot hold the authored list, a body
/// index outside the scene, a joint between two immovable bodies, a revolute
/// axis with no direction, and a limit or motor value outside its domain.
pub fn validate_scene_with_joints(
    bodies: &[ResidentBody],
    joints: &[ResidentJoint],
    config: ResidentWorldConfig,
) -> Result<(), ResidentRigidError> {
    validate_scene(bodies, config)?;
    joint::validate_joints(joints, bodies, config.joint_capacity)
}

/// Whether the pair of shapes `a` and `b` has a resident manifold kernel.
///
/// Used by the scene validator and by the tests that pin the rejection
/// behaviour; keeping one predicate means the construction check and the
/// documented support matrix cannot drift apart.
#[must_use]
pub(crate) fn pair_is_supported(a: ResidentShape, b: ResidentShape) -> bool {
    match (a, b) {
        // Two infinite planes have no bounded contact patch, and the broad phase
        // never emits a halfspace/halfspace pair (`owner_pairs` skips halfspace
        // partners). Accepting the scene would silently produce no contact at
        // all, so the pair stays a construction error.
        (ResidentShape::Halfspace { .. }, ResidentShape::Halfspace { .. }) => false,
        (ResidentShape::Halfspace { .. }, _)
        | (_, ResidentShape::Halfspace { .. })
        | (ResidentShape::Sphere { .. }, ResidentShape::Sphere { .. })
        | (ResidentShape::Sphere { .. }, ResidentShape::Box { .. })
        | (ResidentShape::Box { .. }, ResidentShape::Sphere { .. })
        | (ResidentShape::Box { .. }, ResidentShape::Box { .. })
        | (ResidentShape::Sphere { .. }, ResidentShape::Capsule { .. })
        | (ResidentShape::Capsule { .. }, ResidentShape::Sphere { .. })
        | (ResidentShape::Capsule { .. }, ResidentShape::Box { .. })
        | (ResidentShape::Box { .. }, ResidentShape::Capsule { .. })
        | (ResidentShape::Capsule { .. }, ResidentShape::Capsule { .. }) => true,
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;

    fn sphere(x: f32) -> ResidentBody {
        ResidentBody::solid_sphere(Vec3::new(x, 1.0, 0.0), 0.5, 1000.0)
    }

    #[test]
    fn a_single_body_world_is_rejected() {
        let bodies = [ResidentBody::halfspace(Vec3::Y, 0.0)];
        assert!(matches!(
            validate_scene(&bodies, ResidentWorldConfig::default()),
            Err(ResidentRigidError::TooFewBodies { .. })
        ));
    }

    #[test]
    fn two_spheres_and_a_halfspace_are_accepted() {
        let bodies = [
            ResidentBody::halfspace(Vec3::Y, 0.0),
            sphere(0.0),
            sphere(2.0),
        ];
        assert!(validate_scene(&bodies, ResidentWorldConfig::default()).is_ok());
    }

    #[test]
    fn a_box_mixed_with_a_sphere_is_accepted() {
        let bodies = [
            ResidentBody::halfspace(Vec3::Y, 0.0),
            ResidentBody::solid_box(
                Vec3::new(0.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.5),
                1000.0,
            ),
            sphere(2.0),
        ];
        assert!(validate_scene(&bodies, ResidentWorldConfig::default()).is_ok());
    }

    #[test]
    fn two_boxes_are_accepted() {
        let bodies = [
            ResidentBody::halfspace(Vec3::Y, 0.0),
            ResidentBody::static_box(Vec3::new(0.0, 1.0, 0.0), glam::Quat::IDENTITY, Vec3::splat(0.5)),
            ResidentBody::solid_box(
                Vec3::new(2.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.5),
                1000.0,
            ),
        ];
        assert!(validate_scene(&bodies, ResidentWorldConfig::default()).is_ok());
    }

    #[test]
    fn two_halfspaces_are_rejected() {
        let bodies = [ResidentBody::halfspace(Vec3::Y, 0.0), ResidentBody::halfspace(Vec3::NEG_Y, 0.0)];
        match validate_scene(&bodies, ResidentWorldConfig::default()) {
            Err(ResidentRigidError::UnsupportedPair { a, b }) => {
                assert_eq!((a, b), ("halfspace", "halfspace"));
            }
            other => panic!("expected a typed rejection, got {other:?}"),
        }
    }

    #[test]
    fn halfspace_against_halfspace_is_the_only_unsupported_pair() {
        let kinds = [
            ResidentShape::Sphere { radius: 0.5 },
            ResidentShape::Box {
                half_extents: Vec3::splat(0.5),
            },
            ResidentShape::Halfspace {
                normal: Vec3::Y,
                offset: 0.0,
            },
            ResidentShape::Capsule {
                a: Vec3::NEG_Y * 0.5,
                b: Vec3::Y * 0.5,
                radius: 0.25,
            },
        ];
        for a in kinds {
            for b in kinds {
                let unsupported = matches!(
                    (a, b),
                    (ResidentShape::Halfspace { .. }, ResidentShape::Halfspace { .. })
                );
                assert_eq!(
                    pair_is_supported(a, b),
                    !unsupported,
                    "{} against {}",
                    a.name(),
                    b.name()
                );
            }
        }
    }

    #[test]
    fn a_capsule_scene_is_accepted() {
        let bodies = [
            ResidentBody::halfspace(Vec3::Y, 0.0),
            sphere(2.0),
            ResidentBody::solid_box(
                Vec3::new(4.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.5),
                1000.0,
            ),
            ResidentBody::solid_capsule(
                Vec3::new(0.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                0.5,
                0.25,
                1000.0,
            ),
            ResidentBody::solid_capsule(
                Vec3::new(0.0, 2.0, 0.0),
                glam::Quat::IDENTITY,
                0.5,
                0.25,
                1000.0,
            ),
        ];
        assert!(validate_scene(&bodies, ResidentWorldConfig::default()).is_ok());
    }

    #[test]
    fn two_capsules_are_accepted() {
        let bodies = [
            ResidentBody::static_capsule(Vec3::ZERO, glam::Quat::IDENTITY, 0.5, 0.25),
            ResidentBody::solid_capsule(
                Vec3::new(0.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                0.5,
                0.25,
                1000.0,
            ),
        ];
        assert!(validate_scene(&bodies, ResidentWorldConfig::default()).is_ok());
    }

    #[test]
    fn a_box_against_a_halfspace_is_accepted() {
        let bodies = [
            ResidentBody::halfspace(Vec3::Y, 0.0),
            ResidentBody::solid_box(
                Vec3::new(0.0, 1.0, 0.0),
                glam::Quat::IDENTITY,
                Vec3::splat(0.5),
                1000.0,
            ),
        ];
        assert!(validate_scene(&bodies, ResidentWorldConfig::default()).is_ok());
    }
}
