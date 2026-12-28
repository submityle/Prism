//! Adversarial lifecycle coverage for merged rigid assemblies and compliant grabs.
//!
//! Every case exercises the fixed Sync/Step/Writeback chain rather than calling
//! private helpers, so a regression in system order or in the ownership handoff
//! boundary fails here even when the unit-level invariants still hold.

use std::time::Duration;

use prism_app::{App, TimeUpdateStrategy};
use prism_ecs::prelude::*;
use prism_physics_ecs::core::dynamics::assembly::{BreakLimit, JointLoad, Pose, SolverJointLoad};
use prism_physics_ecs::core::joint::ragdoll::{
    RagdollBuilder, RagdollLink, RagdollPart, RagdollPartId,
};
use prism_physics_ecs::core::joint::{SwingTwistConfig, SwingTwistJoint};
use prism_physics_ecs::core::math::transform::Isometry;
use prism_physics_ecs::core::snapshot::world_hash::hash_world;
use prism_physics_ecs::core::{
    BodyDesc, BodyHandle, DistanceJoint, JointDesc, JointHandle, JointKind,
};
use prism_physics_ecs::*;
use prism_transform::Transform;

const ROOT: RagdollPartId = RagdollPartId::new(10);
const LIMB: RagdollPartId = RagdollPartId::new(20);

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

fn body(app: &App, entity: Entity) -> BodyHandle {
    app.world()
        .resource::<PhysicsBindings>()
        .body(entity)
        .unwrap()
}

fn pose(app: &App, entity: Entity) -> Isometry {
    let transform = app.world().get::<Transform>(entity).unwrap();
    Isometry::new(
        Vec3::new(
            transform.translation.x,
            transform.translation.y,
            transform.translation.z,
        ),
        Quat::from_array(transform.rotation.to_array()),
    )
}

fn clean(app: &App) {
    assert_eq!(
        app.world().resource::<AssemblyDiagnostics>().issues,
        Vec::new()
    );
}

fn has_issue(app: &App, expected: AssemblyIssue) -> bool {
    app.world()
        .resource::<AssemblyDiagnostics>()
        .issues
        .iter()
        .any(|diagnostic| diagnostic.issue == expected)
}

fn pause(app: &mut App) {
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 0;
}

fn split(app: &mut App, joint: JointHandle) {
    assert_eq!(
        app.world_mut()
            .resource_mut::<PhysicsWorldResource>()
            .submit_joint_loads(
                0.1,
                &[SolverJointLoad {
                    joint,
                    load: JointLoad {
                        linear_impulse: Vec3::ZERO,
                        angular_impulse: Vec3::Y * 2.0,
                        substep_dt: 0.1,
                    },
                }],
            )
            .unwrap()
            .len(),
        1
    );
}

fn pair(app: &mut App) -> [Entity; 2] {
    let entities = [-1.0, 1.0].map(|x| {
        app.world_mut().spawn((
            RigidBody::dynamic(),
            Transform::from_xyz(x, 0.0, 0.0),
            Collider::sphere(0.2),
            Velocity::default(),
        ))
    });
    app.update();
    entities
}

/// Connect two ordinary bodies through the graph with a breakable, joint-backed
/// weld and merge them. Substepping is paused so the ownership boundary can be
/// observed exactly.
fn merged(app: &mut App) -> ([Entity; 2], JointHandle, BodyHandle, [BodyHandle; 2]) {
    let entities = pair(app);
    let originals = entities.map(|entity| body(app, entity));
    let joint = {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        // `spawn_joint` would auto-connect the pair; the explicit connection
        // below owns both the graph edge and the break policy.
        let joint = physics.joints.insert(JointDesc::distance(
            originals[0],
            Vec3::ZERO,
            originals[1],
            Vec3::ZERO,
            DistanceJoint::rigid(2.0),
        ));
        physics
            .connect_assembly(
                originals[0],
                originals[1],
                Some(joint),
                JointKind::Distance(DistanceJoint::rigid(2.0)),
                Some(BreakLimit::new(10.0, 10.0)),
            )
            .unwrap();
        physics.config.default_substeps = 0;
        joint
    };
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge([entities[1], entities[0]]);
    app.update();
    clean(app);
    let proxy = body(app, entities[0]);
    assert_eq!(body(app, entities[1]), proxy);
    (entities, joint, proxy, originals)
}

fn ragdoll_definition() -> prism_physics_ecs::core::joint::ragdoll::RagdollDefinition {
    let joint = SwingTwistJoint::try_new(SwingTwistConfig::symmetric(
        Vec3::X,
        Vec3::X,
        Vec3::Y,
        Vec3::Y,
        0.45,
        0.35,
    ))
    .expect("test joint is valid");
    let mut builder = RagdollBuilder::new();
    for id in [ROOT, LIMB] {
        builder
            .add_part(RagdollPart {
                id,
                body: BodyDesc::dynamic_at(Vec3::ZERO),
                local_pose: Isometry::IDENTITY,
            })
            .unwrap();
    }
    builder
        .add_link(RagdollLink {
            parent: ROOT,
            child: LIMB,
            anchor_parent: Vec3::ZERO,
            anchor_child: Vec3::ZERO,
            joint,
        })
        .unwrap();
    builder.build().unwrap()
}

fn ragdoll(app: &mut App, entities: [Entity; 2]) -> Entity {
    app.world_mut().spawn(EcsRagdoll::new(
        ragdoll_definition(),
        [(LIMB, entities[1]), (ROOT, entities[0])],
    ))
}

#[test]
fn merge_break_merge_break_keeps_entity_identity_and_body_count() {
    let mut app = app();
    let (entities, joint, proxy, originals) = merged(&mut app);
    split(&mut app, joint);
    app.update();
    let restored = entities.map(|entity| body(&app, entity));
    assert_ne!(restored[0], restored[1]);
    assert!(!app
        .world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .contains(proxy));
    clean(&app);

    // Re-connect the restored pair and merge again. Entity identity, not handle
    // identity, must survive every cycle.
    let second = {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        let joint = physics.joints.insert(JointDesc::distance(
            restored[0],
            Vec3::ZERO,
            restored[1],
            Vec3::ZERO,
            DistanceJoint::rigid(2.0),
        ));
        physics
            .connect_assembly(
                restored[0],
                restored[1],
                Some(joint),
                JointKind::Distance(DistanceJoint::rigid(2.0)),
                Some(BreakLimit::new(10.0, 10.0)),
            )
            .unwrap();
        joint
    };
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    clean(&app);
    let second_proxy = body(&app, entities[0]);
    assert_eq!(body(&app, entities[1]), second_proxy);
    assert_ne!(second_proxy, proxy);
    {
        let bindings = app.world().resource::<PhysicsBindings>();
        assert_eq!(bindings.entity(second_proxy), Some(entities[0]));
        for handle in restored {
            assert_eq!(bindings.entity(handle), None);
        }
    }
    assert_eq!(
        app.world().resource::<PhysicsWorldResource>().bodies.len(),
        1
    );

    split(&mut app, second);
    app.update();
    let third = entities.map(|entity| body(&app, entity));
    assert_ne!(third[0], third[1]);
    assert_eq!(
        app.world().resource::<PhysicsWorldResource>().bodies.len(),
        2
    );
    clean(&app);
    let bindings = app.world().resource::<PhysicsBindings>();
    for (entity, handle) in entities.into_iter().zip(third) {
        assert_eq!(bindings.entity(handle), Some(entity));
    }
    assert_eq!(originals.len(), 2);
}

#[test]
fn break_while_a_split_request_is_queued_reports_the_stale_request() {
    let mut app = app();
    let (entities, joint, proxy, _) = merged(&mut app);
    split(&mut app, joint);
    // Both the automatic report and the explicit request are pending for the
    // same tick. The report wins; the request must observe that it is stale
    // instead of splitting a proxy that no longer exists.
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .split(entities[0]);
    app.update();
    assert!(has_issue(&app, AssemblyIssue::NotMerged));
    let restored = entities.map(|entity| body(&app, entity));
    assert_ne!(restored[0], restored[1]);
    assert!(!app
        .world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .contains(proxy));
    app.update();
    clean(&app);
    assert_eq!(entities.map(|entity| body(&app, entity)), restored);
}

#[test]
fn member_despawn_and_break_in_one_tick_leave_a_consistent_survivor() {
    let mut app = app();
    let (entities, joint, proxy, _) = merged(&mut app);
    split(&mut app, joint);
    app.world_mut().despawn(entities[1]);
    app.update();
    assert!(!app
        .world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .contains(proxy));
    let bindings = app.world().resource::<PhysicsBindings>();
    assert!(bindings.body(entities[1]).is_none());
    let survivor = bindings.body(entities[0]).unwrap();
    assert!(app
        .world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .contains(survivor));
    assert_eq!(
        app.world().resource::<PhysicsWorldResource>().bodies.len(),
        1
    );
    app.update();
    assert_eq!(body(&app, entities[0]), survivor);
    assert_eq!(
        app.world().resource::<PhysicsWorldResource>().bodies.len(),
        1
    );
}

#[test]
fn grab_never_resolves_a_recycled_generation() {
    let mut app = app();
    let target = app.world_mut().spawn((
        RigidBody::dynamic(),
        Transform::from_xyz(0.0, 0.0, 0.0),
        Collider::sphere(0.2),
        Velocity::default(),
    ));
    app.update();
    let source = app.world_mut().spawn((EcsGrabDrive::soft(
        target,
        GrabGoal::Pose(Pose {
            position: Vec3::new(5.0, 0.0, 0.0),
            orientation: Quat::IDENTITY,
        }),
    ),));
    app.update();
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());

    app.world_mut().despawn(target);
    app.update();
    assert!(app
        .world()
        .resource::<GrabDiagnostics>()
        .issues
        .iter()
        .any(|diagnostic| diagnostic.source == source
            && diagnostic.issue == GrabIssue::MissingTarget));

    // Recycle the slot with a fresh generation: the drive still names the dead
    // generation and must not adopt the replacement.
    let recycled = app.world_mut().spawn((
        RigidBody::dynamic(),
        Transform::from_xyz(0.0, 0.0, 0.0),
        Collider::sphere(0.2),
        Velocity::default(),
    ));
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 1;
    app.update();
    assert!(app
        .world()
        .resource::<GrabDiagnostics>()
        .issues
        .iter()
        .any(|diagnostic| diagnostic.source == source
            && diagnostic.issue == GrabIssue::MissingTarget));
    let velocity = app.world().get::<Velocity>(recycled).unwrap();
    assert_eq!(velocity.linear, Vec3::ZERO);
    assert!(velocity.angular.is_finite());

    app.world_mut()
        .get_mut::<EcsGrabDrive>(source)
        .unwrap()
        .target = recycled;
    app.update();
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
    let velocity = app.world().get::<Velocity>(recycled).unwrap();
    assert!(velocity.linear.is_finite() && velocity.linear.length() > 0.0);
}

#[test]
fn grab_drives_a_merged_member_and_survives_its_break() {
    let mut app = app();
    let (entities, joint, proxy, _) = merged(&mut app);
    let member = pose(&app, entities[0]);
    let source = app.world_mut().spawn((EcsGrabDrive::soft(
        entities[0],
        GrabGoal::Pose(Pose {
            position: member.translation + Vec3::new(1.0, 0.0, 0.0),
            orientation: member.rotation,
        }),
    ),));
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 2;
    for _ in 0..4 {
        app.update();
        assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
    }
    let moved = pose(&app, entities[0]);
    assert!(
        moved.translation.x > member.translation.x + 1.0e-3,
        "grab must move the member authored frame, got {moved:?}"
    );
    // The proxy, not just the member, carries the assembly.
    let proxy_pose = app
        .world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .position(proxy)
        .unwrap();
    assert!(proxy_pose.is_finite());
    let velocity = app.world().get::<Velocity>(entities[1]).unwrap();
    assert!(velocity.linear.is_finite() && velocity.angular.is_finite());

    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 0;
    split(&mut app, joint);
    app.update();
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
    let restored = body(&app, entities[0]);
    assert_ne!(restored, proxy);
    let velocity = app.world().get::<Velocity>(entities[0]).unwrap();
    assert!(velocity.linear.is_finite() && velocity.angular.is_finite());
    app.update();
    assert_eq!(
        app.world().get::<EcsGrabDrive>(source).unwrap().target,
        entities[0]
    );
}

#[test]
fn merged_member_cannot_be_a_ragdoll_part_in_either_order() {
    // Ragdoll first: the merge request must name the conflict and change nothing.
    let mut app = app();
    let entities = pair(&mut app);
    let handles = entities.map(|entity| body(&app, entity));
    let owner = ragdoll(&mut app, entities);
    app.update();
    assert!(app
        .world()
        .resource::<EcsRagdollDiagnostics>()
        .issues
        .is_empty());
    assert_eq!(
        app.world()
            .resource::<EcsRagdollBindings>()
            .body(owner, ROOT),
        Some(handles[0])
    );
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    assert!(has_issue(&app, AssemblyIssue::RagdollOwned));
    assert_eq!(entities.map(|entity| body(&app, entity)), handles);
    assert_eq!(
        app.world().resource::<PhysicsWorldResource>().bodies.len(),
        2
    );
    assert_eq!(
        app.world()
            .resource::<EcsRagdollBindings>()
            .body(owner, LIMB),
        Some(handles[1])
    );

    // Merge first: attaching the ragdoll fails closed and leaves the assembly
    // merged, so the failing request owns the diagnostic.
    let mut app = self::app();
    let (entities, _, proxy, _) = merged(&mut app);
    let owner = ragdoll(&mut app, entities);
    app.update();
    assert!(app
        .world()
        .resource::<EcsRagdollDiagnostics>()
        .issues
        .iter()
        .any(|diagnostic| diagnostic.owner == owner
            && diagnostic.issue == EcsRagdollIssue::AssemblyMember));
    assert!(app.world().resource::<EcsRagdollBindings>().is_empty());
    assert_eq!(entities.map(|entity| body(&app, entity)), [proxy; 2]);
    assert_eq!(
        app.world().resource::<PhysicsWorldResource>().bodies.len(),
        1
    );
}

#[test]
fn a_break_policy_attached_to_a_merged_proxy_is_reported_and_never_a_silent_no_op() {
    let mut app = app();
    let entities = pair(&mut app);
    let anchors = entities.map(|entity| body(&app, entity));
    {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        physics
            .connect_assembly(
                anchors[0],
                anchors[1],
                None,
                JointKind::Distance(DistanceJoint::rigid(4.0)),
                None,
            )
            .unwrap();
        physics.config.default_substeps = 0;
    }
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    clean(&app);
    let proxy = body(&app, entities[0]);
    assert_eq!(body(&app, entities[1]), proxy);

    // A break policy spanning a collapsed proxy cannot be measured: the proxy
    // owns the solver frames, so the assembly must be reported and released
    // (or its release refused with a reason) instead of silently continuing.
    let third_entity = app.world_mut().spawn((
        RigidBody::dynamic(),
        Transform::from_xyz(4.0, 0.0, 0.0),
        Collider::sphere(0.2),
    ));
    app.update();
    let third = body(&app, third_entity);
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .connect_assembly(
            proxy,
            third,
            None,
            JointKind::Distance(DistanceJoint::rigid(4.0)),
            Some(BreakLimit::new(10.0, 10.0)),
        )
        .unwrap();
    app.update();
    let diagnostics = app.world().resource::<AssemblyDiagnostics>();
    assert!(
        diagnostics.issues.iter().any(|diagnostic| matches!(
            diagnostic.issue,
            AssemblyIssue::BreakableJointUnsupported
                | AssemblyIssue::MemberLostSplitRejected(_)
                | AssemblyIssue::OwnershipConflict
        )),
        "a proxy-spanning break policy must be reported: {:?}",
        diagnostics.issues
    );
}

/// A set that mixes sensor and solid leaves cannot collapse into one body, and
/// the ECS no longer guesses before asking core. Core resolves the member
/// leaves inside its transaction, so the refusal is typed, names both
/// offenders, and leaves every authored body untouched.
#[test]
fn mixed_sensor_members_are_rejected_without_mutation() {
    let mut app = app();
    let entities = pair(&mut app);
    let handles = entities.map(|entity| body(&app, entity));
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .connect_assembly(
            handles[0],
            handles[1],
            None,
            JointKind::Distance(DistanceJoint::rigid(2.0)),
            None,
        )
        .unwrap();
    app.world_mut()
        .get_mut::<Collider>(entities[0])
        .unwrap()
        .sensor = true;
    pause(&mut app);
    app.update();
    let before = hash_world(app.world().resource::<PhysicsWorldResource>()).unwrap();
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    assert_eq!(
        app.world().resource::<AssemblyDiagnostics>().issues.clone(),
        vec![AssemblyDiagnostic {
            entity: None,
            issue: AssemblyIssue::MixedSensorMembers {
                sensor: handles[0],
                rigid: handles[1],
                sensor_members: 1,
            },
        }],
        "the refusal must name the sensor member, the solid member, and the count"
    );
    // The rejected batch is atomic: not just the visible poses but every field
    // of the world, including assembly recovery and allocation bookkeeping, is
    // unchanged.
    assert_eq!(
        before,
        hash_world(app.world().resource::<PhysicsWorldResource>()).unwrap(),
        "a refused merge must leave the world untouched"
    );
    // Both authored bodies are still live and still own their own bindings.
    let physics = app.world().resource::<PhysicsWorldResource>();
    assert_eq!(physics.bodies.len(), 2);
    assert!(handles
        .iter()
        .all(|handle| physics.bodies.contains(*handle)));
    assert_eq!(physics.bodies.is_sensor(handles[0]), Some(true));
    assert_eq!(physics.bodies.is_sensor(handles[1]), Some(false));
    assert_eq!(body(&app, entities[0]), handles[0]);
    assert_eq!(body(&app, entities[1]), handles[1]);

    // Making every member a sensor admits the merge, and the collapsed proxy is
    // the sensor rather than an ordinary compound.
    app.world_mut()
        .get_mut::<Collider>(entities[1])
        .unwrap()
        .sensor = true;
    app.update();
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    clean(&app);
    let proxy = body(&app, entities[0]);
    assert_eq!(body(&app, entities[1]), proxy);
    assert_eq!(
        app.world()
            .resource::<PhysicsWorldResource>()
            .bodies
            .is_sensor(proxy),
        Some(true)
    );
}

/// The sensor flag survives the merge: core resolves it per member leaf, so an
/// all-sensor request collapses into a sensor proxy that owns no inverse mass.
/// The flag survives the split too, so the authored members come back as
/// sensors on fresh generational handles.
#[test]
fn sensor_member_survives_merge() {
    let mut app = app();
    let entities = pair(&mut app);
    let handles = entities.map(|entity| body(&app, entity));
    let member_mass = handles.map(|handle| {
        1.0 / app
            .world()
            .resource::<PhysicsWorldResource>()
            .bodies
            .mass_properties(handle)
            .unwrap()
            .inv_mass
    });
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .connect_assembly(
            handles[0],
            handles[1],
            None,
            JointKind::Distance(DistanceJoint::rigid(2.0)),
            None,
        )
        .unwrap();
    for entity in entities {
        app.world_mut().get_mut::<Collider>(entity).unwrap().sensor = true;
    }
    pause(&mut app);

    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    clean(&app);
    let proxy = body(&app, entities[0]);
    assert_eq!(body(&app, entities[1]), proxy);
    {
        let physics = app.world().resource::<PhysicsWorldResource>();
        assert_eq!(physics.bodies.is_sensor(proxy), Some(true));
        let properties = physics.bodies.mass_properties(proxy).unwrap();
        // Counterfactual: a solid proxy of the same members would answer a unit
        // impulse with dv = 1/(m0+m1) > 0. The sensor proxy answers 0, so the
        // two differ by the full solid inverse mass, far outside 1e-6.
        let solid_inv_mass = 1.0 / (member_mass[0] + member_mass[1]);
        assert!(
            solid_inv_mass > 0.1,
            "the pair must be heavy enough for the counterfactual to bite: {solid_inv_mass}"
        );
        assert_eq!(
            properties.inv_mass, 0.0,
            "a sensor proxy must keep no inverse mass; a solid proxy would report {solid_inv_mass}"
        );
    }

    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .split(entities[1]);
    app.update();
    clean(&app);
    let restored = entities.map(|entity| body(&app, entity));
    assert_ne!(restored[0], restored[1]);
    let physics = app.world().resource::<PhysicsWorldResource>();
    assert_eq!(physics.bodies.is_sensor(restored[0]), Some(true));
    assert_eq!(physics.bodies.is_sensor(restored[1]), Some(true));
    assert!(
        physics
            .bodies
            .mass_properties(restored[0])
            .unwrap()
            .inv_mass
            > 0.0,
        "a restored member keeps its authored mass"
    );
}

/// The proxy is a trigger volume, not a solid: a body passing through it is
/// reported as a trigger and never receives a contact response. A solid proxy
/// of the same members would decelerate the penetrator by the full impulse, so
/// an unchanged velocity is a discriminating observation rather than an
/// absence of motion.
#[test]
fn sensor_proxy_reports_triggers_without_contact_response() {
    let mut app = app();
    let entities = pair(&mut app);
    let handles = entities.map(|entity| body(&app, entity));
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .connect_assembly(
            handles[0],
            handles[1],
            None,
            JointKind::Distance(DistanceJoint::rigid(2.0)),
            None,
        )
        .unwrap();
    for entity in entities {
        app.world_mut().get_mut::<Collider>(entity).unwrap().sensor = true;
    }
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    clean(&app);
    let proxy = body(&app, entities[0]);

    // Overlaps the left member sphere (center -1.0, radius 0.2) and flies
    // through the volume.
    let penetrator = app.world_mut().spawn((
        RigidBody::dynamic(),
        Transform::from_xyz(-0.85, 0.0, 0.0),
        Collider::sphere(0.3),
        Velocity {
            linear: Vec3::X * -2.0,
            angular: Vec3::ZERO,
        },
    ));
    app.update();
    let penetrator_body = body(&app, penetrator);
    let expected = Vec3::X * -2.0;
    let mut cursor = EventCursor::<PhysicsContactEvent>::default();
    let mut events = Vec::new();
    for _ in 0..6 {
        app.update();
        events.extend(
            cursor
                .read(app.world().resource::<Events<PhysicsContactEvent>>())
                .copied(),
        );
    }
    assert!(
        events
            .iter()
            .any(|event| event.kind == ContactEventKind::TriggerEntered
                && event.first.body == proxy
                && event.second.body == penetrator_body),
        "the sensor proxy must report the overlap as a trigger: {events:?}"
    );
    assert!(
        !events.iter().any(|event| matches!(
            event.kind,
            ContactEventKind::CollisionStarted | ContactEventKind::CollisionEnded
        ) && [event.first.body, event.second.body].contains(&proxy)),
        "a sensor pair must never report a solid transition: {events:?}"
    );
    let physics = app.world().resource::<PhysicsWorldResource>();
    let velocity = physics.bodies.linear_velocity(penetrator_body).unwrap();
    assert!(
        (velocity - expected).length() < 1e-5,
        "a sensor proxy must not push the penetrator: {velocity:?} != {expected:?}"
    );
    assert!(
        physics.bodies.position(penetrator_body).unwrap().x < -0.9,
        "the penetrator must have flown through, not been stopped"
    );
}
