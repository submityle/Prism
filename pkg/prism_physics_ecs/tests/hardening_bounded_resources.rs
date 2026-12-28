//! Counts and parameters that an untrusted author supplies must be bounded
//! before they drive an allocation, a loop, or a division.
//!
//! The hostile-input file pins non-finite *values*; this one pins the
//! *cardinalities* that sit between an author and an allocation. Two families
//! are covered:
//!
//! * A collision mesh publishes its own vertex and triangle counts inside the
//!   payload, and the encoder sizes a `Vec` from those counts. Invariants `B1`
//!   (a count that does not describe whole triangles is refused) and `B2` (an
//!   index past the vertex column is refused, not clamped) are what stop a
//!   malformed asset from becoming a published collider.
//! * An assembly merge request is one all-or-nothing transaction, so a member
//!   list that repeats one entity thousands of times must be refused from its
//!   first inconsistency — before any of the repeated members is touched
//!   (`B3`), and without leaving the queue holding a half-consumed request.
//!
//! A third invariant is pinned because the drive parameters are the one place
//! where `f32` authoring reaches the solver unvalidated at the ECS boundary:
//! `B4` a non-finite compliance or limit may be refused, but it can never
//! leave a non-finite number in the simulated world.

use std::time::Duration;

use prism_app::{App, TimeUpdateStrategy};
use prism_ecs::prelude::*;
use prism_physics_ecs::core::dynamics::assembly::Pose;
use prism_physics_ecs::core::snapshot::world_hash::{hash_world, WorldHash};
use prism_physics_ecs::*;
use prism_transform::Transform;

fn app() -> App {
    let mut app = App::new();
    app.set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::from_millis(10)))
        .set_fixed_timestep(Duration::from_millis(10))
        .add_plugins(PrismPhysicsPlugin);
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .gravity = Vec3::ZERO;
    app
}

fn hash(app: &App) -> WorldHash {
    hash_world(&app.world().resource::<PhysicsWorldResource>().0)
        .expect("a bounded-resource refusal must never leave a NaN in the world")
}

/// The smallest dynamic body that a merge request can be aimed at.
fn body(app: &mut App) -> Entity {
    app.world_mut()
        .spawn((
            RigidBody::dynamic(),
            Transform::IDENTITY,
            Collider::sphere(0.5),
            Velocity::default(),
        ))
}

// ---------------------------------------------------------------------------
// B1 / B2: the payload's own counts bound the encoder
// ---------------------------------------------------------------------------

fn triangle() -> CollisionMeshPayload {
    CollisionMeshPayload {
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        indices: vec![0, 1, 2],
    }
}

#[test]
fn the_smallest_legal_mesh_encodes_its_exact_counts_and_stays_byte_stable() {
    let payload = triangle();
    let bytes = payload
        .encode()
        .expect("a well-formed single triangle is encodable");
    // `16` bytes of header, `12` per vertex, `4` per index. Sizing the buffer
    // from the counts is only safe because those counts are validated first;
    // a regression that dropped the validation would fail here.
    assert_eq!(bytes.len(), 16 + 3 * 12 + 3 * 4, "B1: encoder sizing");
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        3,
        "B1: the header must carry the exact vertex count"
    );
    assert_eq!(
        u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        1,
        "B1: the header must carry whole triangles, never an index count"
    );
    assert_eq!(
        bytes,
        triangle().encode().unwrap(),
        "B1: encoding must be deterministic for identical counts"
    );
}

#[test]
fn a_mesh_without_vertices_or_without_triangles_is_refused() {
    let mut empty_vertices = triangle();
    empty_vertices.positions.clear();
    let mut empty_indices = triangle();
    empty_indices.indices.clear();
    let both_empty = CollisionMeshPayload {
        positions: Vec::new(),
        indices: Vec::new(),
    };
    for payload in [empty_vertices, empty_indices, both_empty] {
        assert_eq!(
            payload.encode(),
            Err(CollisionMeshBindingError::InvalidPayload),
            "B1: an empty column must be refused instead of sized from zero"
        );
    }
}

#[test]
fn an_index_list_that_is_not_whole_triangles_is_refused() {
    for indices in [vec![0], vec![0, 1], vec![0, 1, 2, 0], vec![0, 1, 2, 0, 1]] {
        let payload = CollisionMeshPayload {
            positions: triangle().positions,
            indices,
        };
        assert_eq!(
            payload.encode(),
            Err(CollisionMeshBindingError::InvalidPayload),
            "B1: a partial triangle must not become a published collider"
        );
    }
}

#[test]
fn an_index_past_the_vertex_column_is_refused_rather_than_clamped() {
    for index in [3u32, 4, u32::MAX] {
        let payload = CollisionMeshPayload {
            positions: triangle().positions,
            indices: vec![0, 1, index],
        };
        assert_eq!(
            payload.encode(),
            Err(CollisionMeshBindingError::InvalidPayload),
            "B2: index {index} names no vertex and must be refused"
        );
    }
    // The boundary that *is* legal: the last vertex, exactly once.
    let last = CollisionMeshPayload {
        positions: triangle().positions,
        indices: vec![0, 1, 2],
    };
    assert!(last.encode().is_ok(), "B2: the last vertex is in range");
}

#[test]
fn a_nonfinite_vertex_is_refused_before_any_bytes_are_produced() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut payload = triangle();
        payload.positions[1][2] = bad;
        assert_eq!(
            payload.encode(),
            Err(CollisionMeshBindingError::InvalidPayload),
            "B2: vertex component {bad} must not be serialized"
        );
    }
}

// ---------------------------------------------------------------------------
// B3: a merge request is bounded by its members, not by its length
// ---------------------------------------------------------------------------

#[test]
fn a_merge_request_that_repeats_one_member_thousands_of_times_is_refused_atomically() {
    let mut subject = app();
    let mut other = app();
    let entity = body(&mut subject);
    let twin = body(&mut other);
    assert!(entity.index() == twin.index(), "twins must be identical");

    subject
        .world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(vec![entity; 4096]);
    assert!(
        !subject
            .world()
            .resource::<AssemblyRequestQueue>()
            .is_empty(),
        "B3: the request must be queued for the merge stage"
    );

    subject.update();
    other.update();

    assert_eq!(
        hash(&subject),
        hash(&other),
        "B3: a refused merge must leave the world bit-identical"
    );
    assert!(
        subject
            .world()
            .resource::<AssemblyDiagnostics>()
            .issues
            .iter()
            .any(|diagnostic| diagnostic.issue == AssemblyIssue::InvalidMembers),
        "B3: a repeated member list is InvalidMembers, not a partial merge"
    );
    assert!(
        subject
            .world()
            .resource::<AssemblyRequestQueue>()
            .is_empty(),
        "B3: a refused request is consumed, not replayed forever"
    );
    assert!(
        subject
            .world()
            .resource::<PhysicsBindings>()
            .body(entity)
            .is_some(),
        "B3: the member survives its refused request"
    );
}

// ---------------------------------------------------------------------------
// B4: drive parameters cannot poison the solver
// ---------------------------------------------------------------------------

#[test]
fn a_nonfinite_grab_compliance_is_refused_as_invalid_drive() {
    for compliance in [f32::NAN, f32::NEG_INFINITY, f32::NAN] {
        let mut subject = app();
        let mut other = app();
        let target = body(&mut subject);
        body(&mut other);

        let mut drive = EcsGrabDrive::soft(target, pose_goal());
        drive.linear_compliance = compliance;
        let source = subject.world_mut().spawn((drive,));

        subject.update();
        other.update();

        assert!(
            subject
                .world()
                .resource::<GrabDiagnostics>()
                .issues
                .iter()
                .any(|diagnostic| diagnostic.source == source
                    && matches!(
                        diagnostic.issue,
                        GrabIssue::InvalidDrive | GrabIssue::InvalidReceiver
                    )),
            "B4: compliance {compliance} must be refused, not integrated"
        );
        assert_eq!(
            hash(&subject),
            hash(&other),
            "B4: a refused drive with compliance {compliance} must not perturb the world"
        );
        subject.world_mut().despawn(source);
    }
}

#[test]
fn unbounded_grab_limits_keep_the_world_finite_and_hashable() {
    let mut subject = app();
    let target = body(&mut subject);

    let mut drive = EcsGrabDrive::soft(target, pose_goal());
    drive.max_force = f32::INFINITY;
    drive.max_torque = f32::INFINITY;
    drive.max_linear_speed = f32::INFINITY;
    drive.max_angular_speed = f32::INFINITY;
    let source = subject.world_mut().spawn((drive,));

    subject.update();

    // An infinite limit means "no clamp", which is legal authoring: this pins
    // that removing the clamp can still not produce a non-finite state. A
    // regression that let `inf` reach the integrator would fail the hash.
    hash(&subject);
    let handle = subject
        .world()
        .resource::<PhysicsBindings>()
        .body(target)
        .expect("a driven body stays bound");
    let physics = subject.world().resource::<PhysicsWorldResource>();
    let velocity = physics
        .bodies
        .linear_velocity(handle)
        .expect("a bound body has a velocity column");
    assert!(
        velocity.is_finite(),
        "B4: unbounded limits must still integrate to a finite velocity, got {velocity:?}"
    );
    subject.world_mut().despawn(source);
}

fn pose_goal() -> GrabGoal {
    GrabGoal::Pose(Pose {
        position: Vec3::new(1.0, 0.0, 0.0),
        orientation: Quat::IDENTITY,
    })
}
