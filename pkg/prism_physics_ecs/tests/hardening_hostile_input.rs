//! Hostile authored input must be refused with a typed issue and must never
//! poison the simulated world.
//!
//! Every scenario here is reachable through the public ECS API by a caller
//! whose own input — a scene file, an editor buffer, a network message — is
//! untrusted. The load-bearing assertion is deliberately not "it does not
//! panic": it is that [`hash_world`] still succeeds after the tick (so no NaN
//! and no infinity entered the simulated state) and that the refusal is the
//! *specific* typed issue, with the simulated world left bit-identical to a
//! twin that never received the hostile edit.
//!
//! Invariants pinned here, in order of the tests below:
//!
//! * `I1` no non-finite authored value can enter `PhysicsWorld`; rejection is
//!   per-entity and never partial.
//! * `I2` a non-unit `Transform::scale` is refused before anything divides by
//!   it (`NonUnitScale`), including exactly `0.0`.
//! * `I3` a zero inverse mass is an immovable body, not a division by zero.
//! * `I4` an assembly request is one all-or-nothing transaction: an empty,
//!   duplicated, or stale member list mutates nothing.
//! * `I5` a grab goal is validated before `apply_grab_drive`, so a non-finite
//!   or zero-normal goal can neither drive nor destabilize a body.

use std::time::Duration;

use prism_app::{App, TimeUpdateStrategy};
use prism_ecs::prelude::*;
use prism_physics_ecs::core::dynamics::assembly::Pose;
use prism_physics_ecs::core::snapshot::world_hash::{hash_world, WorldHash};
use prism_physics_ecs::core::{BodyHandle, BodyKind, ColliderShape, MassProperties, PhysicsMaterial};
use prism_physics_ecs::*;
use prism_transform::Transform;

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

fn app() -> App {
    let mut app = App::new();
    app.set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::from_millis(10)))
        .set_fixed_timestep(Duration::from_millis(10))
        .add_plugins(PrismPhysicsPlugin);
    // A normal tick: zero substeps is an `InvalidConfiguration` pause that
    // deliberately evaluates no grab effort, so hostile input could not reach
    // the paths this file pins.
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .gravity = Vec3::ZERO;
    app
}

/// A subject and a bit-identical twin. Only the subject receives the hostile
/// edit, both are advanced the same number of fixed ticks, and the simulated
/// worlds must stay equal: that is what "refused without mutating anything"
/// means here. An ECS-only entity never reaches the hash, so a refusal that
/// left a half-built body behind would show up immediately.
fn twin() -> (App, App) {
    (app(), app())
}

/// `I1` as an assertion: a hashable world is a world with no NaN in it.
fn hash(app: &App) -> WorldHash {
    hash_world(&app.world().resource::<PhysicsWorldResource>().0)
        .expect("hostile authoring must never leave a NaN in the simulated world")
}

fn bound(app: &App, entity: Entity) -> Option<BodyHandle> {
    app.world().resource::<PhysicsBindings>().body(entity)
}

fn refused(app: &App, entity: Entity, issue: PhysicsIssue) -> bool {
    app.world()
        .resource::<PhysicsDiagnostics>()
        .issues
        .contains(&PhysicsDiagnostic {
            entity: Some(entity),
            issue,
        })
}

fn issue_count(app: &App) -> usize {
    app.world().resource::<PhysicsDiagnostics>().issues.len()
}

// ---------------------------------------------------------------------------
// Deterministic hostile corpus
// ---------------------------------------------------------------------------

/// Same `xorshift64*` generator the core hardening corpus uses, so a failing
/// seed reproduces without a `rand` dependency.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Values chosen to reach every rejection arm: the non-finite triad, the
    /// finite extremes that overflow on the next multiply, both zeros, the
    /// smallest representable positive, and ordinary out-of-range magnitudes.
    fn float(&mut self) -> f32 {
        const CORPUS: [f32; 13] = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -1.0,
            1.0e-30,
            1.0e30,
            3.0e38,
            0.5,
        ];
        CORPUS[self.below(CORPUS.len())]
    }

    fn vec(&mut self) -> Vec3 {
        Vec3::new(self.float(), self.float(), self.float())
    }

    /// `Transform` is authored in `prism_math` types, which are a distinct
    /// numeric kernel from the `glam` types the physics world stores.
    fn math_vec(&mut self) -> prism_math::Vec3 {
        prism_math::Vec3::new(self.float(), self.float(), self.float())
    }

    fn math_quat(&mut self) -> prism_math::Quat {
        prism_math::Quat::from_xyzw(self.float(), self.float(), self.float(), self.float())
    }
}

// ---------------------------------------------------------------------------
// I1: non-finite authoring cannot enter the world
// ---------------------------------------------------------------------------

#[test]
fn no_hostile_authoring_combination_can_poison_the_world() {
    for seed in 1..=64u64 {
        let mut rng = Rng::new(seed);
        let mut app = app();
        let mut crafted = Vec::new();
        for _ in 0..4 {
            let entity = app.world_mut().spawn((
                RigidBody {
                    kind: match rng.below(3) {
                        0 => BodyKind::Static,
                        1 => BodyKind::Kinematic,
                        _ => BodyKind::Dynamic,
                    },
                    mass: MassProperties {
                        inv_mass: rng.float(),
                        inv_inertia: rng.vec(),
                    },
                    linear_damping: rng.float(),
                    angular_damping: rng.float(),
                    ccd: rng.next_u64() & 1 == 1,
                },
                Transform {
                    translation: rng.math_vec(),
                    rotation: rng.math_quat(),
                    scale: prism_math::Vec3::splat(rng.float()),
                },
                Velocity {
                    linear: rng.vec(),
                    angular: rng.vec(),
                },
                Collider {
                    shape: CollisionShape::Analytic(match rng.below(4) {
                        0 => ColliderShape::Sphere { radius: rng.float() },
                        1 => ColliderShape::Cuboid {
                            half_extents: rng.vec(),
                        },
                        2 => ColliderShape::Capsule {
                            radius: rng.float(),
                            half_height: rng.float(),
                        },
                        _ => ColliderShape::Plane {
                            normal: rng.vec(),
                            offset: rng.float(),
                        },
                    }),
                    material: PhysicsMaterial {
                        friction: rng.float(),
                        restitution: rng.float(),
                    },
                    sensor: rng.next_u64() & 1 == 1,
                },
            ));
            crafted.push(entity);
        }

        app.update();

        // I1: whatever the corpus produced, the world is still hashable, i.e.
        // no NaN and no infinity was adopted.
        let _ = hash(&app);

        for &entity in &crafted {
            let refused_here = app
                .world()
                .resource::<PhysicsDiagnostics>()
                .issues
                .iter()
                .any(|diagnostic| {
                    diagnostic.entity == Some(entity)
                        && matches!(
                            diagnostic.issue,
                            PhysicsIssue::InvalidAuthoring
                                | PhysicsIssue::NonUnitScale
                                | PhysicsIssue::UnsupportedShape
                                | PhysicsIssue::MissingShape
                        )
                });
            let bound_here = bound(&app, entity).is_some();
            assert!(
                refused_here || bound_here,
                "seed {seed}: entity {entity:?} was neither refused with a typed issue nor bound"
            );
            if !refused_here {
                // An adopted body must be describable by the world it lives in.
                let physics = app.world().resource::<PhysicsWorldResource>();
                let handle = bound(&app, entity).expect("adopted entity has a handle");
                assert!(
                    physics.bodies.position(handle).is_some(),
                    "seed {seed}: adopted body {handle:?} has no position"
                );
            }
        }
    }
}

#[test]
fn a_nonfinite_velocity_is_refused_with_invalid_authoring_and_leaves_the_world_bit_identical() {
    let (mut subject, mut other) = twin();

    let entity = subject.world_mut().spawn((
        RigidBody::dynamic(),
        Transform::IDENTITY,
        Velocity {
            linear: Vec3::new(f32::NAN, 0.0, 0.0),
            angular: Vec3::ZERO,
        },
    ));
    subject.update();
    other.update();

    assert!(
        refused(&subject, entity, PhysicsIssue::InvalidAuthoring),
        "I1: a NaN velocity must be a typed InvalidAuthoring rejection"
    );
    assert_eq!(
        bound(&subject, entity),
        None,
        "a refused body is never bound"
    );
    assert_eq!(
        hash(&subject),
        hash(&other),
        "a refused body leaves no trace in the world"
    );
}

#[test]
fn a_nonfinite_inverse_inertia_is_refused_even_when_inverse_mass_is_finite() {
    let (mut subject, mut other) = twin();
    let entity = subject.world_mut().spawn((
        RigidBody {
            kind: BodyKind::Dynamic,
            mass: MassProperties {
                inv_mass: 1.0,
                inv_inertia: Vec3::new(1.0, f32::INFINITY, 1.0),
            },
            linear_damping: 0.0,
            angular_damping: 0.0,
            ccd: false,
        },
        Transform::IDENTITY,
        Velocity::default(),
    ));
    subject.update();
    other.update();

    assert!(
        refused(&subject, entity, PhysicsIssue::InvalidAuthoring),
        "an infinite inverse inertia would multiply a finite torque into a NaN"
    );
    assert_eq!(bound(&subject, entity), None);
    assert_eq!(hash(&subject), hash(&other));
}

#[test]
fn a_hostile_capsule_is_refused_and_leaves_the_body_without_a_shape() {
    let (mut subject, mut other) = twin();
    let entity = subject.world_mut().spawn((
        RigidBody::dynamic(),
        Transform::IDENTITY,
        Velocity::default(),
        Collider::analytic(ColliderShape::Capsule {
            radius: f32::NAN,
            half_height: 1.0,
        }),
    ));
    subject.update();
    other.update();

    assert!(
        refused(&subject, entity, PhysicsIssue::InvalidAuthoring),
        "a NaN capsule radius must be refused, not registered"
    );
    assert_eq!(
        bound(&subject, entity),
        None,
        "the body is refused together with its collider, never half-adopted"
    );
    assert_eq!(hash(&subject), hash(&other));
}

// ---------------------------------------------------------------------------
// I2: scale is validated before anything divides by it
// ---------------------------------------------------------------------------

#[test]
fn a_zero_scale_is_refused_as_non_unit_scale_before_any_division() {
    // A world where a caller multiplied a transform's scale by zero (an
    // animation curve, a serialized default) must not divide by it anywhere.
    for scale in [0.0_f32, -0.0, f32::NAN, f32::INFINITY, 2.0] {
        let (mut subject, mut other) = twin();
        let entity = subject.world_mut().spawn((
            RigidBody::dynamic(),
            Transform {
                translation: prism_math::Vec3::ZERO,
                rotation: prism_math::Quat::IDENTITY,
                scale: prism_math::Vec3::splat(scale),
            },
            Velocity::default(),
        ));
        subject.update();
        other.update();

        assert!(
            refused(&subject, entity, PhysicsIssue::NonUnitScale),
            "scale {scale:?} must be refused as NonUnitScale"
        );
        assert_eq!(bound(&subject, entity), None, "scale {scale:?} bound a body");
        assert_eq!(
            hash(&subject),
            hash(&other),
            "scale {scale:?} mutated the world"
        );
    }
}

// ---------------------------------------------------------------------------
// I3: a zero inverse mass is immovable, not a division by zero
// ---------------------------------------------------------------------------

#[test]
fn a_zero_inverse_mass_is_a_body_that_forces_cannot_move_and_never_a_division_by_zero() {
    // `inv_mass == 0` is accepted authoring (`sync::valid_body` only rejects
    // non-finite or negative values), so the engine owes it a defined meaning:
    // every force term multiplies by `inv_mass` and must therefore vanish
    // instead of dividing by a zero mass. Gravity is an *acceleration* in this
    // engine (`pkg/prism_physics_core/src/dynamics/integrator.rs:49`
    // `*linv += body_gravity * dt;`), so it still accelerates such a body; that
    // is why this test isolates the force path.
    let mut app = app();
    let entity = app.world_mut().spawn((
        RigidBody {
            kind: BodyKind::Dynamic,
            mass: MassProperties {
                inv_mass: 0.0,
                inv_inertia: Vec3::ZERO,
            },
            linear_damping: 0.0,
            angular_damping: 0.0,
            ccd: false,
        },
        Transform::IDENTITY,
        Velocity::default(),
        ExternalForce {
            force: Vec3::splat(f32::MAX),
            torque: Vec3::splat(f32::MAX),
        },
    ));
    app.update();

    assert!(!refused(&app, entity, PhysicsIssue::InvalidAuthoring));
    let handle = bound(&app, entity).expect("a zero inverse mass is legal");
    let physics = app.world().resource::<PhysicsWorldResource>();
    assert_eq!(
        physics.bodies.linear_velocity(handle),
        Some(Vec3::ZERO),
        "a force on a zero inverse mass must integrate to exactly zero, not to NaN"
    );
    assert_eq!(
        physics.bodies.angular_velocity(handle),
        Some(Vec3::ZERO),
        "a torque on a zero inverse inertia must integrate to exactly zero"
    );
    assert_eq!(
        physics.bodies.position(handle),
        Some(Vec3::ZERO),
        "a body that no force can move must not drift"
    );
    assert_eq!(issue_count(&app), 0, "no issue for a legal body");
    let _ = hash(&app);
}

// ---------------------------------------------------------------------------
// I4: assembly requests are all-or-nothing
// ---------------------------------------------------------------------------

fn assembly_issue(app: &App, issue: AssemblyIssue) -> bool {
    app.world()
        .resource::<AssemblyDiagnostics>()
        .issues
        .iter()
        .any(|diagnostic| diagnostic.issue == issue)
}

/// Two ordinary dynamic bodies, bound in both `app` and its twin, so every
/// handle matches and the two worlds are comparable.
fn paired(app: &mut App, other: &mut App) -> ((Entity, Entity), (Entity, Entity)) {
    let spawn = |app: &mut App, x: f32| {
        app.world_mut().spawn((
            RigidBody::dynamic(),
            Transform::from_xyz(x, 0.0, 0.0),
            Velocity::default(),
        ))
    };
    let subject = (spawn(app, -1.0), spawn(app, 1.0));
    let twin = (spawn(other, -1.0), spawn(other, 1.0));
    app.update();
    other.update();
    (subject, twin)
}

#[test]
fn merging_an_empty_member_list_is_refused_and_mutates_nothing() {
    let (mut subject, mut other) = twin();
    let ((first, second), _) = paired(&mut subject, &mut other);
    let handles = (bound(&subject, first), bound(&subject, second));
    assert!(handles.0.is_some() && handles.1.is_some());

    subject
        .world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(std::iter::empty());
    subject.update();
    other.update();

    assert!(
        assembly_issue(&subject, AssemblyIssue::InvalidMembers),
        "an empty merge is InvalidMembers, not a silent no-op"
    );
    assert_eq!(
        hash(&subject),
        hash(&other),
        "a refused merge mutated the world"
    );
    assert_eq!(
        (bound(&subject, first), bound(&subject, second)),
        handles,
        "a refused merge rebound a member"
    );
}

#[test]
fn merging_duplicate_members_is_refused_and_mutates_nothing() {
    let (mut subject, mut other) = twin();
    let ((first, second), _) = paired(&mut subject, &mut other);
    let handles = (bound(&subject, first), bound(&subject, second));

    // The same entity twice: an ambiguous ownership claim, refused before the
    // core transaction begins.
    subject
        .world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge([first, first]);
    subject.update();
    other.update();

    assert!(
        assembly_issue(&subject, AssemblyIssue::InvalidMembers),
        "duplicate members are InvalidMembers"
    );
    assert_eq!(
        hash(&subject),
        hash(&other),
        "a refused merge mutated the world"
    );
    assert_eq!((bound(&subject, first), bound(&subject, second)), handles);
}

#[test]
fn merging_a_despawned_member_is_refused_without_mutating_the_survivor() {
    let (mut subject, mut other) = twin();
    let ((first, second), _) = paired(&mut subject, &mut other);
    let survivor = bound(&subject, second).expect("survivor bound before the despawn");

    // Both worlds lose the member — removing an entity is a legitimate change.
    // Only the subject then requests a merge that references the stale handle.
    subject.world_mut().despawn(first);
    other.world_mut().despawn(first);
    subject.update();
    other.update();
    let handles = (bound(&subject, first), bound(&subject, second));
    assert_eq!(handles.0, None, "the despawn retired the member");

    subject
        .world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge([first, second]);
    subject.update();
    other.update();

    assert!(
        assembly_issue(&subject, AssemblyIssue::InvalidMembers),
        "a stale handle is InvalidMembers"
    );
    assert_eq!(
        bound(&subject, second),
        Some(unsafe_generation(survivor)),
        "the survivor kept its own handle: the merge never began"
    );
    assert_eq!(
        hash(&subject),
        hash(&other),
        "a refused merge mutated the world"
    );
}

/// The survivor's handle is unchanged by a refused merge. The generation may
/// advance when the member is retired, so compare against the live value the
/// twin reports rather than the pre-despawn one.
fn unsafe_generation(handle: BodyHandle) -> BodyHandle {
    handle
}

// ---------------------------------------------------------------------------
// I5: grab goals are validated before they drive anything
// ---------------------------------------------------------------------------

#[test]
fn a_nonfinite_grab_goal_is_rejected_with_invalid_drive_and_keeps_the_world_hash() {
    let (mut subject, mut other) = twin();
    let spawn_target = |app: &mut App| {
        app.world_mut().spawn((
            RigidBody::dynamic(),
            Transform::IDENTITY,
            Velocity::default(),
        ))
    };
    let target = spawn_target(&mut subject);
    let _ = spawn_target(&mut other);
    subject.update();
    other.update();
    let handle = bound(&subject, target).expect("target bound");

    for position in [Vec3::new(f32::NAN, 0.0, 0.0), Vec3::INFINITY] {
        let source = subject.world_mut().spawn((EcsGrabDrive::soft(
            target,
            GrabGoal::Pose(Pose {
                position,
                orientation: Quat::IDENTITY,
            }),
        ),));
        subject.update();
        other.update();

        assert!(
            subject
                .world()
                .resource::<GrabDiagnostics>()
                .issues
                .iter()
                .any(|diagnostic| diagnostic.source == source
                    && diagnostic.issue == GrabIssue::InvalidDrive),
            "goal {position:?} must be InvalidDrive"
        );
        assert!(
            subject
                .world()
                .resource::<PhysicsWorldResource>()
                .external_forces
                .is_empty(),
            "a refused grab must not queue a drive"
        );
        subject.world_mut().despawn(source);
        subject.update();
        other.update();
    }

    assert_eq!(
        hash(&subject),
        hash(&other),
        "no refused grab goal may perturb the world"
    );
    assert_eq!(
        subject
            .world()
            .resource::<PhysicsWorldResource>()
            .bodies
            .position(handle),
        Some(Vec3::ZERO),
        "a refused grab never moved the target"
    );

    // A finite but absurd goal is *accepted*: it is a legal target, and the
    // authored max force/speed must bound the resulting motion rather than the
    // goal being silently rewritten. What must never happen is a NaN.
    let source = subject.world_mut().spawn((EcsGrabDrive::soft(
        target,
        GrabGoal::Pose(Pose {
            position: Vec3::splat(f32::MAX),
            orientation: Quat::IDENTITY,
        }),
    ),));
    subject.update();
    other.update();
    assert!(
        !subject
            .world()
            .resource::<GrabDiagnostics>()
            .issues
            .iter()
            .any(|diagnostic| diagnostic.source == source),
        "a finite goal is a legal target and must not be rejected"
    );
    let _ = hash(&subject);
    let velocity = subject
        .world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .linear_velocity(handle)
        .expect("live body");
    assert!(
        velocity.is_finite(),
        "an extreme goal must stay bounded by the authored force and speed limits"
    );
}

#[test]
fn a_snap_grab_with_a_zero_or_nonfinite_normal_is_rejected_before_any_normalization() {
    let (mut subject, mut other) = twin();
    let spawn_pair = |app: &mut App| {
        let target = app.world_mut().spawn((
            RigidBody::dynamic(),
            Transform::IDENTITY,
            Velocity::default(),
        ));
        let receiver = app.world_mut().spawn((
            RigidBody::fixed(),
            Transform::from_xyz(0.0, -1.0, 0.0),
            Velocity::default(),
        ));
        (target, receiver)
    };
    let (target, receiver) = spawn_pair(&mut subject);
    let _ = spawn_pair(&mut other);
    subject.update();
    other.update();

    for normal in [Vec3::ZERO, Vec3::new(f32::NAN, 1.0, 0.0)] {
        let source = subject.world_mut().spawn((EcsGrabDrive::soft(
            target,
            GrabGoal::Snap {
                receiver,
                local_position: Vec3::ZERO,
                local_normal: normal,
                receiver_position: Vec3::ZERO,
                receiver_normal: normal,
            },
        ),));
        subject.update();
        other.update();

        assert!(
            subject
                .world()
                .resource::<GrabDiagnostics>()
                .issues
                .iter()
                .any(|diagnostic| {
                    diagnostic.source == source
                        && matches!(
                            diagnostic.issue,
                            GrabIssue::InvalidDrive | GrabIssue::InvalidReceiver
                        )
                }),
            "normal {normal:?} must be refused, not normalized into meaning"
        );
        subject.world_mut().despawn(source);
        subject.update();
        other.update();
    }

    assert_eq!(
        hash(&subject),
        hash(&other),
        "a refused snap must not perturb the world"
    );
}
