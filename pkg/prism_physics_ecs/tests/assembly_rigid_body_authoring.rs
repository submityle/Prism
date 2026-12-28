//! Ordinary-body ownership through the actual fixed Sync/Step/Writeback chain.
use std::time::Duration;

use prism_app::{App, TimeUpdateStrategy};
use prism_ecs::prelude::*;
use prism_physics_ecs::core::collider::compound::{CompoundChild, CompoundLeafPolicy};
use prism_physics_ecs::core::dynamics::assembly::{
    AssemblyError, BreakLimit, JointLoad, SolverJointLoad,
};
use prism_physics_ecs::core::math::transform::Isometry;
use prism_physics_ecs::core::snapshot::world_hash::hash_world;
use prism_physics_ecs::core::world::AssemblyWorldError;
use prism_physics_ecs::core::{
    BodyDesc, BodyHandle, ColliderShape, DistanceJoint, JointDesc, JointKind, PhysicsMaterial,
    QueryFilter, Solver,
};
use prism_physics_ecs::*;
use prism_transform::Transform;

const DT: f32 = 0.01;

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
    let pose = app.world().get::<Transform>(entity).unwrap();
    Isometry::new(
        Vec3::new(pose.translation.x, pose.translation.y, pose.translation.z),
        Quat::from_array(pose.rotation.to_array()),
    )
}

fn near(actual: Vec3, expected: Vec3) {
    assert!(
        (actual - expected).length() < 2e-4,
        "{actual:?} != {expected:?}"
    );
}

fn near_pose(actual: Isometry, expected: Isometry) {
    near(actual.translation, expected.translation);
    assert!(actual.rotation.dot(expected.rotation).abs() > 1.0 - 2e-5);
}

fn clean(app: &App) {
    assert!(app
        .world()
        .resource::<AssemblyDiagnostics>()
        .issues
        .is_empty());
}

fn has_issue(app: &App, expected: AssemblyIssue) {
    assert!(app
        .world()
        .resource::<AssemblyDiagnostics>()
        .issues
        .iter()
        .any(|diagnostic| diagnostic.issue == expected));
}

fn pair(app: &mut App) -> [Entity; 2] {
    let mut heavy = RigidBody::dynamic();
    heavy.mass.inv_mass = 1.0 / 3.0;
    let first = app.world_mut().spawn((
        RigidBody::dynamic(),
        Transform::from_xyz(3.0, -2.0, 1.0),
        Collider::sphere(0.2),
        Velocity::default(),
    ));
    let mut rotated = Transform::from_xyz(7.0, -2.0, 1.0);
    rotated.rotation = prism_math::Quat::from_rotation_z(0.7);
    let second =
        app.world_mut()
            .spawn((heavy, rotated, Collider::sphere(0.3), Velocity::default()));
    app.update();
    let a = body(app, first);
    let b = body(app, second);
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .connect_assembly(
            a,
            b,
            None,
            JointKind::Distance(DistanceJoint::rigid(4.0)),
            None,
        )
        .unwrap();
    [first, second]
}

fn merge(app: &mut App, entities: [Entity; 2]) -> BodyHandle {
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    clean(app);
    assert_eq!(body(app, entities[0]), body(app, entities[1]));
    body(app, entities[0])
}

// A rejected step still executes Sync and Writeback. Use this to inspect exact
// lifecycle boundaries without integrating the freshly reconstructed bodies.
fn pause(app: &mut App) {
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 0;
}

#[test]
fn ordinary_merge_split_preserves_nonzero_com_frames_materials_and_generations() {
    let mut app = app();
    let entities = pair(&mut app);
    let old = entities.map(|entity| body(&app, entity));
    let poses = entities.map(|entity| pose(&app, entity));
    let authored = entities.map(|entity| *app.world().get::<RigidBody>(entity).unwrap());
    let mut material = *app.world().get::<Collider>(entities[1]).unwrap();
    material.material = PhysicsMaterial {
        friction: 0.91,
        restitution: 0.72,
    };
    app.world_mut().insert(entities[1], (material,));
    let proxy = merge(&mut app, [entities[1], entities[0]]);
    let physics = app.world().resource::<PhysicsWorldResource>();
    near(
        physics.bodies.position(proxy).unwrap(),
        Vec3::new(6.0, -2.0, 1.0),
    );
    assert_eq!(physics.bodies.len(), 1);
    assert!(old.iter().all(|handle| !physics.bodies.contains(*handle)));
    assert_eq!(
        app.world().resource::<PhysicsBindings>().entity(proxy),
        Some(entities[0].min(entities[1]))
    );
    let shape = physics.bodies.collider(proxy).unwrap();
    let ColliderShape::Compound { compound, .. } = *physics.shapes.get(shape).unwrap() else {
        panic!("compound required")
    };
    let leaves = physics.shapes.compound(compound).unwrap();
    assert_eq!(leaves.children().len(), 2);
    assert_eq!(leaves.policies()[1].material, Some(material.material));
    let proxy_pose = Isometry::new(
        physics.bodies.position(proxy).unwrap(),
        physics.bodies.orientation(proxy).unwrap(),
    );
    for (index, &entity) in entities.iter().enumerate() {
        near_pose(pose(&app, entity), poses[index]);
        near_pose(
            proxy_pose.mul(&leaves.children()[index].local_pose),
            poses[index],
        );
        assert_eq!(
            *app.world().get::<RigidBody>(entity).unwrap(),
            authored[index]
        );
        assert!(app.world().get::<AssemblyBody>(entity).is_none());
        assert_eq!(
            app.world().resource::<PhysicsBindings>().entity(old[index]),
            None
        );
    }
    for _ in 0..5 {
        app.update();
        clean(&app);
        assert_eq!(body(&app, entities[0]), proxy);
        assert_eq!(
            app.world().resource::<PhysicsWorldResource>().bodies.len(),
            1
        );
    }
    pause(&mut app);
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .split(entities[1]);
    app.update();
    clean(&app);
    let restored = entities.map(|entity| body(&app, entity));
    assert_ne!(restored[0], restored[1]);
    let physics = app.world().resource::<PhysicsWorldResource>();
    assert_eq!(physics.bodies.len(), 2);
    assert!(!physics.bodies.contains(proxy));
    assert_eq!(
        physics.bodies.material(restored[1]),
        Some(material.material)
    );
    for (index, &entity) in entities.iter().enumerate() {
        assert_ne!(restored[index], old[index]);
        assert_eq!(
            app.world()
                .resource::<PhysicsBindings>()
                .entity(restored[index]),
            Some(entity)
        );
        near_pose(pose(&app, entity), poses[index]);
    }
}

#[test]
fn nested_leaf_overrides_and_rotated_attachment_queries_survive_merge() {
    let mut app = app();
    let entities = pair(&mut app);
    let child_pose = Isometry::new(Vec3::new(0.4, -0.3, 0.2), Quat::from_rotation_y(0.8));
    let explicit = PhysicsMaterial {
        friction: 0.13,
        restitution: 0.42,
    };
    let inherited = PhysicsMaterial {
        friction: 0.83,
        restitution: 0.24,
    };
    let shape = {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        let primitive = physics.shapes.insert(ColliderShape::Cuboid {
            half_extents: Vec3::splat(0.1),
        });
        physics
            .shapes
            .insert_compound_with_policies(
                &[
                    CompoundChild {
                        collider: primitive,
                        local_pose: child_pose,
                    },
                    CompoundChild {
                        collider: primitive,
                        local_pose: Isometry::from_translation(Vec3::NEG_Y),
                    },
                ],
                &[
                    CompoundLeafPolicy {
                        material: Some(explicit),
                        self_collision: Some(false),
                        sensor: None,
                    },
                    CompoundLeafPolicy {
                        material: None,
                        self_collision: Some(true),
                        sensor: None,
                    },
                ],
            )
            .unwrap()
    };
    let mut collider = Collider::registered(shape);
    collider.material = inherited;
    app.world_mut().insert(entities[1], (collider,));
    let member_pose = pose(&app, entities[1]);
    let proxy = merge(&mut app, entities);
    let physics = app.world().resource::<PhysicsWorldResource>();
    let ColliderShape::Compound { compound, .. } = *physics
        .shapes
        .get(physics.bodies.collider(proxy).unwrap())
        .unwrap()
    else {
        panic!("compound required")
    };
    let data = physics.shapes.compound(compound).unwrap();
    assert_eq!(data.children().len(), 3);
    assert_eq!(
        data.policies()[1],
        CompoundLeafPolicy {
            material: Some(explicit),
            self_collision: Some(false),
            sensor: None
        }
    );
    assert_eq!(
        data.policies()[2],
        CompoundLeafPolicy {
            material: Some(inherited),
            self_collision: Some(true),
            sensor: None
        }
    );
    let proxy_pose = Isometry::new(
        physics.bodies.position(proxy).unwrap(),
        physics.bodies.orientation(proxy).unwrap(),
    );
    let expected = member_pose.mul(&child_pose);
    near_pose(proxy_pose.mul(&data.children()[1].local_pose), expected);
    let direction = expected.rotation * Vec3::Z;
    let hit = physics
        .raycast(
            &geometry::Ray::new(expected.translation - direction, direction),
            &QueryFilter::ALL,
        )
        .unwrap();
    assert_eq!(hit.body, proxy);
    assert_eq!(
        app.world().resource::<PhysicsBindings>().entity(hit.body),
        Some(entities[0].min(entities[1]))
    );
    pause(&mut app);
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .split(entities[0]);
    app.update();
    assert_eq!(
        app.world()
            .resource::<PhysicsWorldResource>()
            .bodies
            .collider(body(&app, entities[1])),
        Some(shape)
    );
}

#[test]
fn proxy_motion_writes_each_member_pose_and_point_velocity_without_respawn() {
    let mut app = app();
    let entities = pair(&mut app);
    let before = entities.map(|entity| pose(&app, entity));
    let proxy = merge(&mut app, entities);
    let initial = {
        let physics = app.world().resource::<PhysicsWorldResource>();
        Isometry::new(
            physics.bodies.position(proxy).unwrap(),
            physics.bodies.orientation(proxy).unwrap(),
        )
    };
    let target = Isometry::new(
        Vec3::new(-3.0, 4.0, 2.0),
        Quat::from_rotation_x(0.4) * Quat::from_rotation_z(1.1),
    );
    let linear = Vec3::new(2.0, -1.0, 3.0);
    let angular = Vec3::new(0.2, -0.4, 1.3);
    {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        physics.bodies.set_position(proxy, target.translation);
        physics.bodies.set_orientation(proxy, target.rotation);
        physics.bodies.set_linear_velocity(proxy, linear);
        physics.bodies.set_angular_velocity(proxy, angular);
    }
    pause(&mut app);
    app.update();
    for (index, &entity) in entities.iter().enumerate() {
        let local = initial.inverse().mul(&before[index]);
        near_pose(pose(&app, entity), target.mul(&local));
        let velocity = *app.world().get::<Velocity>(entity).unwrap();
        near(
            velocity.linear,
            linear + angular.cross(target.rotation * local.translation),
        );
        near(velocity.angular, angular);
        assert_eq!(body(&app, entity), proxy);
    }
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .split(entities[1]);
    app.update();
    clean(&app);
    for &entity in &entities {
        let physics = app.world().resource::<PhysicsWorldResource>();
        let handle = body(&app, entity);
        near(
            physics.bodies.position(handle).unwrap(),
            pose(&app, entity).translation,
        );
        near(
            physics.bodies.linear_velocity(handle).unwrap(),
            app.world().get::<Velocity>(entity).unwrap().linear,
        );
    }
}

#[test]
fn persistent_member_force_rotates_com_arm_at_every_substep() {
    let mut app = app();
    let entities = pair(&mut app);
    let proxy = merge(&mut app, entities);
    let member_center = pose(&app, entities[0]).translation;
    let force = ExternalForce {
        force: Vec3::new(4.0, 11.0, -3.0),
        torque: Vec3::new(1.0, 0.5, 2.0),
    };
    app.world_mut().insert(entities[0], (force,));
    let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
    physics.bodies.set_angular_velocity(proxy, Vec3::Z * 80.0);
    let center = physics.bodies.position(proxy).unwrap();
    let radius = member_center - center;
    let local = physics.bodies.orientation(proxy).unwrap().inverse() * radius;
    let mut reference = physics.0.clone();
    let mut frozen_arm = reference.clone();
    let mut solver = app.world().resource::<PhysicsSolver>().0.clone();
    let mut frozen_solver = solver.clone();
    let substeps = reference.config.default_substeps;
    for _ in 0..substeps {
        let arm = reference.bodies.orientation(proxy).unwrap() * local;
        let point = reference.bodies.position(proxy).unwrap() + arm;
        reference.apply_force(proxy, force.force, point);
        reference.apply_torque(proxy, force.torque);
        solver.step(&mut reference, DT / substeps as f32, 1);
        let point = frozen_arm.bodies.position(proxy).unwrap() + radius;
        frozen_arm.apply_force(proxy, force.force, point);
        frozen_arm.apply_torque(proxy, force.torque);
        frozen_solver.step(&mut frozen_arm, DT / substeps as f32, 1);
    }
    app.update();
    clean(&app);
    let physics = app.world().resource::<PhysicsWorldResource>();
    near(
        physics.bodies.angular_velocity(proxy).unwrap(),
        reference.bodies.angular_velocity(proxy).unwrap(),
    );
    near(
        physics.bodies.linear_velocity(proxy).unwrap(),
        reference.bodies.linear_velocity(proxy).unwrap(),
    );
    near(
        physics.bodies.position(proxy).unwrap(),
        reference.bodies.position(proxy).unwrap(),
    );
    assert!(
        (reference.bodies.angular_velocity(proxy).unwrap()
            - frozen_arm.bodies.angular_velocity(proxy).unwrap())
        .length()
            > 1e-3
    );
    assert_eq!(
        *app.world().get::<ExternalForce>(entities[0]).unwrap(),
        force
    );
}

#[test]
fn authoring_edits_release_before_sync_and_keep_unchanged_live_member_motion() {
    let mut app = app();
    let entities = pair(&mut app);
    let proxy = merge(&mut app, entities);
    pause(&mut app);
    let target = Transform::from_xyz(20.0, 3.0, -2.0);
    let velocity = Velocity {
        linear: Vec3::Y * 4.0,
        angular: Vec3::X,
    };
    let mut edited = *app.world().get::<RigidBody>(entities[0]).unwrap();
    edited.mass.inv_mass = 0.5;
    app.world_mut().insert(
        entities[0],
        (target, velocity, edited, Collider::sphere(0.7)),
    );
    let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
    let live_center = physics.bodies.position(proxy).unwrap() + Vec3::Z * 3.0;
    physics.bodies.set_position(proxy, live_center);
    physics.bodies.set_linear_velocity(proxy, Vec3::X * 2.0);
    let expected_second = pose(&app, entities[1]).translation + Vec3::Z * 3.0;
    app.update();
    clean(&app);
    assert_ne!(body(&app, entities[0]), body(&app, entities[1]));
    assert_eq!(*app.world().get::<Transform>(entities[0]).unwrap(), target);
    assert_eq!(*app.world().get::<Velocity>(entities[0]).unwrap(), velocity);
    near(pose(&app, entities[1]).translation, expected_second);
    near(
        app.world().get::<Velocity>(entities[1]).unwrap().linear,
        Vec3::X * 2.0,
    );
    let physics = app.world().resource::<PhysicsWorldResource>();
    assert_eq!(
        physics
            .bodies
            .mass_properties(body(&app, entities[0]))
            .unwrap(),
        edited.mass
    );
    assert_eq!(
        physics
            .shapes
            .get(physics.bodies.collider(body(&app, entities[0])).unwrap()),
        Some(&ColliderShape::Sphere { radius: 0.7 })
    );
    let handles = entities.map(|entity| body(&app, entity));
    app.update();
    assert_eq!(entities.map(|entity| body(&app, entity)), handles);
}

#[test]
fn failed_split_retry_keeps_pose_collider_and_mass_edits_until_graph_is_repaired() {
    let mut app = app();
    let entities = pair(&mut app);
    let proxy = merge(&mut app, entities);
    pause(&mut app);
    assert!(app
        .world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .assemblies
        .remove_body(proxy));
    let target = Transform::from_xyz(31.0, -4.0, 8.0);
    let mut edited = *app.world().get::<RigidBody>(entities[0]).unwrap();
    edited.linear_damping = 0.3;
    app.world_mut()
        .insert(entities[0], (target, edited, Collider::sphere(0.8)));
    for _ in 0..2 {
        app.update();
        has_issue(
            &app,
            AssemblyIssue::MemberLostSplitRejected(AssemblyWorldError::Graph(
                AssemblyError::ProxyConflict,
            )),
        );
        assert_eq!(*app.world().get::<Transform>(entities[0]).unwrap(), target);
        assert_eq!(body(&app, entities[0]), proxy);
        assert_eq!(
            app.world().resource::<PhysicsWorldResource>().bodies.len(),
            1
        );
        assert!(app
            .world()
            .resource::<PhysicsWorldResource>()
            .bodies
            .contains(proxy));
    }
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .assemblies
        .add_body(proxy);
    app.update();
    clean(&app);
    assert_ne!(body(&app, entities[0]), proxy);
    assert_eq!(*app.world().get::<Transform>(entities[0]).unwrap(), target);
    assert_eq!(*app.world().get::<RigidBody>(entities[0]).unwrap(), edited);
    assert_eq!(
        *app.world().get::<Collider>(entities[0]).unwrap(),
        Collider::sphere(0.8)
    );
    assert_eq!(
        app.world().resource::<PhysicsWorldResource>().bodies.len(),
        2
    );
}

#[test]
fn failed_split_retry_remembers_remove_readd_even_when_authoring_is_equal() {
    // RigidBody and Transform removals mean a fresh lifecycle; Velocity
    // removal/readd means a fresh explicit input even if equal to last output.
    for removed in 0..3 {
        let mut app = app();
        let entities = pair(&mut app);
        let proxy = merge(&mut app, entities);
        pause(&mut app);
        let authored_body = *app.world().get::<RigidBody>(entities[0]).unwrap();
        let authored_pose = *app.world().get::<Transform>(entities[0]).unwrap();
        let authored_velocity = *app.world().get::<Velocity>(entities[0]).unwrap();
        match removed {
            0 => {
                app.world_mut().remove::<RigidBody>(entities[0]);
                app.world_mut().insert(entities[0], (authored_body,));
            }
            1 => {
                app.world_mut().remove::<Transform>(entities[0]);
                app.world_mut().insert(entities[0], (authored_pose,));
            }
            _ => {
                app.world_mut().remove::<Velocity>(entities[0]);
                app.world_mut().insert(entities[0], (authored_velocity,));
            }
        }
        {
            let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
            physics.assemblies.remove_body(proxy);
            physics.bodies.set_linear_velocity(proxy, Vec3::X * 5.0);
        }
        app.update();
        app.update();
        assert_eq!(
            *app.world().get::<Velocity>(entities[0]).unwrap(),
            authored_velocity
        );
        let expected = {
            let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
            physics.assemblies.add_body(proxy);
            let mut reference = physics.0.clone();
            reference.split_assembly(proxy).unwrap()
        };
        app.update();
        clean(&app);
        if removed < 2 {
            assert_ne!(
                body(&app, entities[0]),
                expected[0],
                "removal lifecycle must retire the split member"
            );
        } else {
            assert_eq!(body(&app, entities[0]), expected[0]);
        }
        near(
            app.world().get::<Velocity>(entities[0]).unwrap().linear,
            Vec3::ZERO,
        );
        near(
            app.world().get::<Velocity>(entities[1]).unwrap().linear,
            Vec3::X * 5.0,
        );
        assert_eq!(
            app.world().resource::<PhysicsWorldResource>().bodies.len(),
            2
        );
    }
}

#[test]
fn failed_split_retry_keeps_member_despawn_pending_without_deleting_foreign_bodies() {
    let mut app = app();
    let entities = pair(&mut app);
    let proxy = merge(&mut app, entities);
    pause(&mut app);
    let foreign = {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        physics.assemblies.remove_body(proxy);
        physics.spawn(BodyDesc::dynamic_at(Vec3::splat(100.0)))
    };
    app.world_mut().despawn(entities[0]);
    app.update();
    app.update();
    assert_eq!(body(&app, entities[1]), proxy);
    assert_eq!(
        app.world().resource::<PhysicsWorldResource>().bodies.len(),
        2
    );
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .assemblies
        .add_body(proxy);
    app.update();
    clean(&app);
    assert!(app
        .world()
        .resource::<PhysicsBindings>()
        .body(entities[0])
        .is_none());
    assert_ne!(body(&app, entities[1]), proxy);
    assert!(app
        .world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .contains(foreign));
    assert_eq!(
        app.world().resource::<PhysicsWorldResource>().bodies.len(),
        2
    );
    let survivor = body(&app, entities[1]);
    app.update();
    assert_eq!(body(&app, entities[1]), survivor);
}

#[test]
fn missing_velocity_and_collider_release_without_reinserting_components() {
    let mut app = app();
    let entities = pair(&mut app);
    let proxy = merge(&mut app, entities);
    pause(&mut app);
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .bodies
        .set_linear_velocity(proxy, Vec3::X);
    app.world_mut().remove::<Velocity>(entities[0]);
    app.world_mut().remove::<Collider>(entities[0]);
    app.update();
    clean(&app);
    assert!(app.world().get::<Velocity>(entities[0]).is_none());
    assert!(app.world().get::<Collider>(entities[0]).is_none());
    let physics = app.world().resource::<PhysicsWorldResource>();
    assert_eq!(physics.bodies.collider(body(&app, entities[0])), None);
    near(
        physics
            .bodies
            .linear_velocity(body(&app, entities[0]))
            .unwrap(),
        Vec3::ZERO,
    );
    near(
        physics
            .bodies
            .linear_velocity(body(&app, entities[1]))
            .unwrap(),
        Vec3::X,
    );
}

#[test]
fn invalid_compound_merge_is_atomic_for_handles_graph_shapes_and_queued_wrench() {
    let mut app = app();
    let entities = pair(&mut app);
    // A valid ordinary plane is unbounded, hence invalid as a compound child.
    app.world_mut().insert(
        entities[0],
        (Collider::analytic(ColliderShape::Plane {
            normal: Vec3::Y,
            offset: 0.0,
        }),),
    );
    pause(&mut app);
    app.update();
    let handles = entities.map(|entity| body(&app, entity));
    let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
    physics.apply_force(handles[0], Vec3::X, Vec3::ZERO);
    let shapes = physics.shapes.len();
    let graph = physics.assemblies.clone();
    let forces = physics.external_forces.clone();
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    has_issue(
        &app,
        AssemblyIssue::MergeRejected(AssemblyWorldError::UnsupportedCollider),
    );
    let physics = app.world().resource::<PhysicsWorldResource>();
    assert_eq!(entities.map(|entity| body(&app, entity)), handles);
    assert_eq!(physics.bodies.len(), 2);
    assert_eq!(physics.shapes.len(), shapes);
    assert_eq!(physics.assemblies, graph);
    assert_eq!(physics.external_forces, forces);
}

#[test]
fn mixed_sensor_and_breakable_ownership_are_rejected_without_mutation() {
    for policy in [0, 2] {
        let mut app = app();
        let entities = pair(&mut app);
        if policy != 0 {
            let a = body(&app, entities[0]);
            let b = body(&app, entities[1]);
            let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
            let joint = (policy == 1).then(|| {
                physics.joints.insert(JointDesc::distance(
                    a,
                    Vec3::ZERO,
                    b,
                    Vec3::ZERO,
                    DistanceJoint::rigid(4.0),
                ))
            });
            let edge = physics.assemblies.connections().next().unwrap().id;
            physics.assemblies.disconnect(edge);
            physics
                .connect_assembly(
                    a,
                    b,
                    joint,
                    JointKind::Distance(DistanceJoint::rigid(4.0)),
                    Some(BreakLimit::new(10.0, 10.0)),
                )
                .unwrap();
        } else {
            app.world_mut()
                .get_mut::<Collider>(entities[0])
                .unwrap()
                .sensor = true;
        }
        pause(&mut app);
        app.update();
        let handles = entities.map(|entity| body(&app, entity));
        let shapes = app.world().resource::<PhysicsWorldResource>().shapes.len();
        app.world_mut()
            .resource_mut::<AssemblyRequestQueue>()
            .merge(entities);
        app.update();
        if policy == 0 {
            // A sensor leaf is no longer refused before core is asked; core
            // resolves the member leaves and names the mixed set instead.
            let issues = app.world().resource::<AssemblyDiagnostics>().issues.clone();
            assert!(
                issues.iter().any(|diagnostic| diagnostic.issue
                    == AssemblyIssue::MixedSensorMembers {
                        sensor: handles[0],
                        rigid: handles[1],
                        sensor_members: 1,
                    }),
                "{issues:?}"
            );
        } else {
            has_issue(&app, AssemblyIssue::BreakableJointUnsupported);
        }
        assert_eq!(entities.map(|entity| body(&app, entity)), handles);
        assert_eq!(
            app.world().resource::<PhysicsWorldResource>().bodies.len(),
            2
        );
        assert_eq!(
            app.world().resource::<PhysicsWorldResource>().shapes.len(),
            shapes
        );
    }
}

#[test]
fn solver_break_remaps_ordinary_member_ownership_before_next_sync() {
    let mut app = app();
    let entities = pair(&mut app);
    let a = body(&app, entities[0]);
    let b = body(&app, entities[1]);
    let joint = {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        let edge = physics.assemblies.connections().next().unwrap().id;
        physics.assemblies.disconnect(edge);
        let joint = physics.joints.insert(JointDesc::distance(
            a,
            Vec3::ZERO,
            b,
            Vec3::ZERO,
            DistanceJoint::rigid(4.0),
        ));
        physics
            .connect_assembly(
                a,
                b,
                Some(joint),
                JointKind::Distance(DistanceJoint::rigid(4.0)),
                Some(BreakLimit::new(10.0, 10.0)),
            )
            .unwrap();
        joint
    };
    let proxy = merge(&mut app, entities);
    let originals = entities.map(|entity| body(&app, entity));
    assert_eq!(originals[0], proxy);
    pause(&mut app);

    let events = app
        .world_mut()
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
        .unwrap();
    assert_eq!(events.len(), 1);
    assert!(!app
        .world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .contains(proxy));

    app.update();
    clean(&app);
    let restored = entities.map(|entity| body(&app, entity));
    assert_ne!(restored[0], restored[1]);
    assert!(restored.iter().all(|handle| *handle != proxy));
    assert!(restored.iter().all(|handle| {
        app.world()
            .resource::<PhysicsWorldResource>()
            .bodies
            .contains(*handle)
    }));
    let physics = app.world().resource::<PhysicsWorldResource>();
    let restored_joint = physics.joints.get(joint).unwrap();
    assert!(!restored_joint.enabled);
    assert_eq!(restored_joint.anchor_a.body, restored[0]);
    assert_eq!(restored_joint.anchor_b.body, restored[1]);
    assert_eq!(physics.assemblies.connections().count(), 0);
}

#[test]
fn breakable_registration_after_merge_releases_before_any_solver_boundary() {
    let mut app = app();
    let entities = pair(&mut app);
    let a = body(&app, entities[0]);
    let b = body(&app, entities[1]);
    let joint = {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        let edge = physics.assemblies.connections().next().unwrap().id;
        physics.assemblies.disconnect(edge);
        physics.spawn_joint(JointDesc::distance(
            a,
            Vec3::ZERO,
            b,
            Vec3::ZERO,
            DistanceJoint::rigid(4.0),
        ))
    };
    let proxy = merge(&mut app, entities);
    assert!(
        !app.world()
            .resource::<PhysicsWorldResource>()
            .joints
            .get(joint)
            .unwrap()
            .enabled
    );
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .breakable_joints
        .register(joint, BreakLimit::new(10.0, 10.0))
        .unwrap();
    pause(&mut app);
    app.update();
    // The release is intentional, so it is reported instead of being silent:
    // the proxy cannot measure loads for a weld core collapsed at merge time.
    has_issue(&app, AssemblyIssue::BreakableJointRegistered);
    assert_ne!(body(&app, entities[0]), proxy);
    let physics = app.world().resource::<PhysicsWorldResource>();
    let restored = physics.joints.get(joint).unwrap();
    assert!(restored.enabled);
    assert_eq!(restored.anchor_a.body, body(&app, entities[0]));
    assert_eq!(restored.anchor_b.body, body(&app, entities[1]));
    assert!(physics.breakable_joints.contains(joint));
    app.update();
    clean(&app);
}

#[test]
fn aliases_cannot_take_over_ordinary_body_handles_and_duplicate_requests_do_not_respawn() {
    let mut app = app();
    let entities = pair(&mut app);
    let handles = entities.map(|entity| body(&app, entity));
    let aliases = handles.map(|handle| app.world_mut().spawn((AssemblyBody { handle },)));
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(aliases);
    app.update();
    has_issue(&app, AssemblyIssue::OwnershipConflict);
    assert_eq!(entities.map(|entity| body(&app, entity)), handles);
    for alias in aliases {
        app.world_mut().despawn(alias);
    }
    let proxy = merge(&mut app, entities);
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    has_issue(&app, AssemblyIssue::AlreadyManaged);
    assert_eq!(body(&app, entities[0]), proxy);
    assert_eq!(
        app.world().resource::<PhysicsWorldResource>().bodies.len(),
        1
    );
    app.update();
    clean(&app);
}

fn surface_config(area: f32, drag_normal: f32) -> core::AeroBodyConfig {
    core::AeroBodyConfig {
        surfaces: vec![authored_surface(area, drag_normal)],
        ..core::AeroBodyConfig::default()
    }
}

fn authored_surface(area: f32, drag_normal: f32) -> core::AeroSurface {
    let mut surface = core::AeroSurface::new(Vec3::ZERO, Vec3::Y, Vec3::X, area);
    surface.drag_normal = drag_normal;
    surface
}

/// A model whose only effect is added mass: `compare_models` deliberately
/// ignores it, so two members carrying different fluids stay individually valid
/// and only the added-mass fold can reject the pair.
fn added_mass_config(fluid: core::aero::FluidKind) -> core::AeroBodyConfig {
    let mut config = core::AeroBodyConfig::default();
    config.model.added_mass = Some(core::aero::AddedMass {
        fluid,
        volume: 1.0,
        linear_coefficients: Vec3::new(1.0, 1.0, 1.0),
        angular_coefficients: Vec3::new(1.0, 1.0, 1.0),
        reference_radius: 1.0,
    });
    config
}

/// A member model is reduced into one proxy model by core, so the merge is
/// admitted and the member registrations move onto the proxy. The reduction is
/// area weighted rather than an average, a last-wins pick, or a single member's
/// numbers, and the aggregate is exercised by the fixed step.
#[test]
fn body_level_aero_members_merge_into_one_area_weighted_proxy_model() {
    let mut app = app();
    let entities = pair(&mut app);
    let originals = entities.map(|entity| body(&app, entity));
    app.world_mut()
        .insert(entities[0], (RigidBodyAero(surface_config(1.0, 0.2)),));
    app.world_mut()
        .insert(entities[1], (RigidBodyAero(surface_config(3.0, 0.6)),));
    // Aero composition precedes the merge transaction, so the models registered
    // by this tick's composition are the ones the merge request reduces.
    app.update();
    clean(&app);
    {
        let physics = app.world().resource::<PhysicsWorldResource>();
        assert!(physics.aero_body(originals[0]).is_some());
        assert!(physics.aero_body(originals[1]).is_some());
    }
    let proxy = merge(&mut app, entities);
    clean(&app);
    {
        let physics = app.world().resource::<PhysicsWorldResource>();
        let config = physics
            .aero_body(proxy)
            .expect("the proxy owns the reduced model");
        assert_eq!(config.surfaces.len(), 1);
        let surface = config.surfaces[0];
        // Counterfactuals: an unweighted mean gives 0.4, last-wins gives 0.6,
        // and the area is neither 1.0 nor 3.0. All are far outside 1e-4.
        assert!(
            (surface.area - 4.0).abs() < 1e-4,
            "area must be summed: {surface:?}"
        );
        assert!(
            (surface.drag_normal - 0.5).abs() < 1e-4,
            "drag_normal must be (1*0.2 + 3*0.6)/4 = 0.5, not 0.4 or 0.6: {surface:?}"
        );
        assert!((surface.drag_normal - 0.4).abs() > 0.05);
        assert!((surface.drag_normal - 0.6).abs() > 0.05);
        assert!(
            physics.aero_body(originals[0]).is_none() && physics.aero_body(originals[1]).is_none(),
            "the member registrations must move onto the proxy"
        );
    }

    // The aggregate is live: a moving proxy is damped every fixed step, which a
    // model-less proxy is not. Gravity is zero, so the only force is aero.
    let velocity = Vec3::Y * -2.0;
    let steps = 8;
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .bodies
        .set_linear_velocity(proxy, velocity);
    for _ in 0..steps {
        app.update();
    }
    let dragged = app
        .world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .linear_velocity(proxy)
        .unwrap();
    let drag_loss = (velocity - dragged).length();
    assert!(
        drag_loss > 0.01,
        "the reduced model must be exercised each step: {drag_loss}"
    );
    {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        assert!(
            physics.unregister_aero_body(proxy),
            "the proxy model is registered"
        );
        physics.bodies.set_linear_velocity(proxy, velocity);
    }
    for _ in 0..steps {
        app.update();
    }
    let undragged = app
        .world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .linear_velocity(proxy)
        .unwrap();
    let baseline = (velocity - undragged).length();
    // The remaining motion is f32 integration noise, not physics: no gravity,
    // no contact, and no aero model.
    assert!(
        baseline < 1e-3,
        "without the model the same motion is unchanged: {baseline}"
    );
    assert!(
        drag_loss > baseline * 100.0,
        "the observed damping must dwarf the no-model baseline: {drag_loss} vs {baseline}"
    );

    // The split restores each member's own model on its fresh handle; the proxy
    // is no longer registered. Re-registering on the retired handle here would
    // leave the restored members weightless.
    pause(&mut app);
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .split(entities[1]);
    app.update();
    clean(&app);
    let restored = entities.map(|entity| body(&app, entity));
    assert_ne!(restored[0], restored[1]);
    let physics = app.world().resource::<PhysicsWorldResource>();
    assert!(physics.aero_body(proxy).is_none());
    let first = physics
        .aero_body(restored[0])
        .expect("the restored member owns its own model again");
    let second = physics
        .aero_body(restored[1])
        .expect("the restored member owns its own model again");
    assert!((first.surfaces[0].area - 1.0).abs() < 1e-4, "{first:?}");
    assert!((first.surfaces[0].drag_normal - 0.2).abs() < 1e-4);
    assert!((second.surfaces[0].area - 3.0).abs() < 1e-4, "{second:?}");
    assert!((second.surfaces[0].drag_normal - 0.6).abs() < 1e-4);
}

/// A member model the ECS composes but cannot register is not a model core may
/// reduce: the merge would drop it, so it is refused by name and the world stays
/// bit-identical. A model that is registered but that core cannot combine with
/// another member's is refused the same way, naming both handles.
#[test]
fn unregistered_and_unaggregatable_member_models_are_refused_by_name() {
    // (a) Invalid authoring is composed, named on the aero channel, and
    // therefore not registered. A merge would drop it, so it is refused.
    let mut app = app();
    let entities = pair(&mut app);
    let originals = entities.map(|entity| body(&app, entity));
    // Bind both bodies first: an assembly request for unbound bodies is a
    // different diagnostic.
    app.update();
    pause(&mut app);
    app.world_mut()
        .insert(entities[0], (RigidBodyAero(surface_config(-1.0, 0.2)),));
    app.update();
    {
        let issues = app.world().resource::<AeroDiagnostics>().issues.clone();
        assert!(
            matches!(
                issues.as_slice(),
                [AeroDiagnostic {
                    entity,
                    target,
                    source: AeroSource::BodyConfig,
                    issue: AeroIssue::InvalidParameter {
                        parameter: "surface.area",
                        index: Some(0),
                    },
                }] if *entity == entities[0] && *target == entities[0]
            ),
            "{issues:?}"
        );
    }
    {
        let physics = app.world().resource::<PhysicsWorldResource>();
        assert_eq!(physics.bodies.len(), 2);
        assert!(
            physics.aero_body(originals[0]).is_none(),
            "invalid authoring must register no model"
        );
    }
    let before = hash_world(app.world().resource::<PhysicsWorldResource>()).unwrap();
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    has_issue(&app, AssemblyIssue::AeroOwned);
    assert_eq!(
        before,
        hash_world(app.world().resource::<PhysicsWorldResource>()).unwrap(),
        "a refused merge must leave the world untouched"
    );
    assert_eq!(entities.map(|entity| body(&app, entity)), originals);
    app.world_mut().remove::<RigidBodyAero>(entities[0]);
    app.update();
    clean(&app);

    // (b) Each member model is valid on its own, and core cannot combine them:
    // the two added masses claim different fluids, so the aggregate is refused
    // by name with both handles, before any mutation.
    let (low, high) = if entities[0] < entities[1] {
        (originals[0], originals[1])
    } else {
        (originals[1], originals[0])
    };
    app.world_mut().insert(
        entities[0],
        (RigidBodyAero(added_mass_config(core::aero::FluidKind::Air)),),
    );
    app.world_mut().insert(
        entities[1],
        (RigidBodyAero(added_mass_config(
            core::aero::FluidKind::Water,
        )),),
    );
    app.update();
    clean(&app);
    {
        let physics = app.world().resource::<PhysicsWorldResource>();
        assert!(
            physics.aero_body(originals[0]).is_some() && physics.aero_body(originals[1]).is_some(),
            "both member models are individually valid"
        );
    }
    let before = hash_world(app.world().resource::<PhysicsWorldResource>()).unwrap();
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    {
        let issues = app.world().resource::<AssemblyDiagnostics>().issues.clone();
        assert!(
            issues.iter().any(|diagnostic| matches!(
                diagnostic.issue,
                AssemblyIssue::AeroAggregation(core::aero::AeroAggregationError::MixedFluid {
                    first,
                    second,
                    field: core::aero::AeroField::Fluid,
                }) if first == low && second == high
            )),
            "{issues:?}"
        );
    }
    assert_eq!(
        before,
        hash_world(app.world().resource::<PhysicsWorldResource>()).unwrap(),
        "a refused merge must leave the world untouched"
    );
    {
        let physics = app.world().resource::<PhysicsWorldResource>();
        assert_eq!(physics.bodies.len(), 2);
        assert!(originals
            .iter()
            .all(|handle| physics.bodies.contains(*handle)));
    }
    assert_eq!(entities.map(|entity| body(&app, entity)), originals);

    // A valid model registers, and the merge reduces it onto the proxy.
    app.world_mut().remove::<RigidBodyAero>(entities[1]);
    app.world_mut()
        .insert(entities[0], (RigidBodyAero(surface_config(1.0, 0.2)),));
    app.update();
    clean(&app);
    let proxy = merge(&mut app, entities);
    clean(&app);
    assert!(
        app.world()
            .resource::<PhysicsWorldResource>()
            .aero_body(proxy)
            .is_some(),
        "the registered member model must reach the proxy"
    );

    // (c) Rewriting the model of a welded member is a policy violation, not a
    // silent authoring edit: the release is reported, then the world settles
    // with the member's own model on its new handle.
    app.world_mut()
        .insert(entities[0], (RigidBodyAero(surface_config(2.0, 0.2)),));
    app.update();
    has_issue(&app, AssemblyIssue::AeroOwned);
    app.update();
    clean(&app);
    let restored = body(&app, entities[0]);
    assert_ne!(restored, proxy);
    let physics = app.world().resource::<PhysicsWorldResource>();
    let config = physics
        .aero_body(restored)
        .expect("the restored member owns its edited model");
    assert!((config.surfaces[0].area - 2.0).abs() < 1e-4, "{config:?}");
    assert!(physics.aero_body(proxy).is_none());
}

/// A per-member composition is published in `SyncStage::Composition`, strictly
/// before the merge transaction in `SyncStage::Merge`. A model authored in the
/// very tick of the merge request therefore reaches the proxy. Under the
/// previous order the request was refused as `AeroOwned`, because at merge time
/// the member held only the registration made by the previous tick.
#[test]
fn composed_aero_reaches_the_merge_transaction_in_one_tick() {
    let mut app = app();
    let entities = pair(&mut app);
    let originals = entities.map(|entity| body(&app, entity));
    app.world_mut().insert(
        entities[0],
        (AeroFunctionalComponents {
            surfaces: vec![authored_surface(1.0, 0.2)],
            ..AeroFunctionalComponents::default()
        },),
    );
    app.world_mut()
        .insert(entities[1], (RigidBodyAero(surface_config(3.0, 0.6)),));
    // No intermediate update: authoring, composition and the merge request all
    // belong to one tick.
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    clean(&app);
    let proxy = body(&app, entities[0]);
    assert_eq!(
        proxy,
        body(&app, entities[1]),
        "a merge requested in the authoring tick must succeed"
    );
    let physics = app.world().resource::<PhysicsWorldResource>();
    let config = physics
        .aero_body(proxy)
        .expect("the models composed in this tick must reach the proxy");
    assert_eq!(config.surfaces.len(), 1);
    let surface = config.surfaces[0];
    assert!((surface.area - 4.0).abs() < 1e-4, "{surface:?}");
    assert!(
        (surface.drag_normal - 0.5).abs() < 1e-4,
        "drag_normal must be (1*0.2 + 3*0.6)/4 = 0.5: {surface:?}"
    );
    assert!(
        physics.aero_body(originals[0]).is_none() && physics.aero_body(originals[1]).is_none(),
        "the member registrations must move onto the proxy"
    );
}

/// A welded member keeps composing while the proxy owns the registration, so a
/// functional component set and a part targeting a member both contribute to
/// the proxy model: the reduction is area weighted, it is exercised every fixed
/// step, and the split restores each member's own composed model on its new
/// handle. Before the reorder these sources were composed after the merge and
/// refused as `AeroOwned`; admitted but uncomposed, the proxy would lose both.
#[test]
fn welded_functional_and_part_sources_aggregate_by_area() {
    let mut app = app();
    let entities = pair(&mut app);
    let originals = entities.map(|entity| body(&app, entity));
    app.world_mut().insert(
        entities[0],
        (AeroFunctionalComponents {
            surfaces: vec![authored_surface(1.0, 0.2)],
            ..AeroFunctionalComponents::default()
        },),
    );
    app.world_mut().spawn((AeroSurfaceComponent {
        target: entities[1],
        surface: authored_surface(3.0, 0.6),
    },));
    app.update();
    clean(&app);
    {
        let physics = app.world().resource::<PhysicsWorldResource>();
        let first = physics
            .aero_body(originals[0])
            .expect("the functional set registers");
        assert!((first.surfaces[0].area - 1.0).abs() < 1e-4, "{first:?}");
        let second = physics
            .aero_body(originals[1])
            .expect("the part target registers");
        assert!((second.surfaces[0].area - 3.0).abs() < 1e-4, "{second:?}");
    }
    let proxy = merge(&mut app, entities);
    clean(&app);
    {
        let physics = app.world().resource::<PhysicsWorldResource>();
        let config = physics
            .aero_body(proxy)
            .expect("both authored sources must reach the proxy");
        assert_eq!(config.surfaces.len(), 1);
        let surface = config.surfaces[0];
        // Counterfactuals: an unweighted mean gives 0.4, last-wins gives 0.6,
        // and the area is neither 1.0 nor 3.0. All are far outside 1e-4.
        assert!((surface.area - 4.0).abs() < 1e-4, "{surface:?}");
        assert!(
            (surface.drag_normal - 0.5).abs() < 1e-4,
            "drag_normal must be (1*0.2 + 3*0.6)/4 = 0.5: {surface:?}"
        );
        assert!((surface.drag_normal - 0.4).abs() > 0.05);
        assert!((surface.drag_normal - 0.6).abs() > 0.05);
        assert!(
            physics.aero_body(originals[0]).is_none() && physics.aero_body(originals[1]).is_none(),
            "the member registrations must move onto the proxy"
        );
    }

    // The aggregate is live: a moving proxy is damped every fixed step, and the
    // same motion is unchanged once the registration is removed.
    let velocity = Vec3::Y * -2.0;
    let steps = 8;
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .bodies
        .set_linear_velocity(proxy, velocity);
    for _ in 0..steps {
        app.update();
    }
    let dragged = app
        .world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .linear_velocity(proxy)
        .unwrap();
    let drag_loss = (velocity - dragged).length();
    assert!(
        drag_loss > 0.01,
        "the aggregate must be exercised each step: {drag_loss}"
    );
    {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        assert!(
            physics.unregister_aero_body(proxy),
            "the proxy model is registered"
        );
        physics.bodies.set_linear_velocity(proxy, velocity);
    }
    for _ in 0..steps {
        app.update();
    }
    let baseline = (velocity
        - app
            .world()
            .resource::<PhysicsWorldResource>()
            .bodies
            .linear_velocity(proxy)
            .unwrap())
    .length();
    assert!(
        baseline < 1e-3,
        "without the model the same motion is unchanged: {baseline}"
    );
    assert!(
        drag_loss > baseline * 100.0,
        "the observed damping must dwarf the no-model baseline: {drag_loss} vs {baseline}"
    );

    // The split restores each member's own composed model on its fresh handle:
    // the functional surface for the first member, the part's surface for the
    // second. The proxy is no longer registered.
    pause(&mut app);
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .split(entities[1]);
    app.update();
    clean(&app);
    let restored = entities.map(|entity| body(&app, entity));
    assert_ne!(restored[0], restored[1]);
    let physics = app.world().resource::<PhysicsWorldResource>();
    assert!(physics.aero_body(proxy).is_none());
    let first = physics
        .aero_body(restored[0])
        .expect("the restored member owns its functional model again");
    assert!((first.surfaces[0].area - 1.0).abs() < 1e-4, "{first:?}");
    assert!((first.surfaces[0].drag_normal - 0.2).abs() < 1e-4);
    let second = physics
        .aero_body(restored[1])
        .expect("the restored member owns the part's model again");
    assert!((second.surfaces[0].area - 3.0).abs() < 1e-4, "{second:?}");
    assert!((second.surfaces[0].drag_normal - 0.6).abs() < 1e-4);
}

/// A component set that composes no effect registers no aero body, and is not
/// aero ownership for a merge request. Emptying a set that did compose releases
/// its registration in the next tick.
#[test]
fn empty_functional_component_set_registers_nothing() {
    let mut app = app();
    let entities = pair(&mut app);
    let originals = entities.map(|entity| body(&app, entity));
    app.world_mut()
        .insert(entities[0], (AeroFunctionalComponents::default(),));
    app.update();
    clean(&app);
    {
        let physics = app.world().resource::<PhysicsWorldResource>();
        assert!(
            physics.aero_body(originals[0]).is_none(),
            "an empty set must register no model"
        );
        assert!(app.world().resource::<AeroDiagnostics>().issues.is_empty());
    }

    // A set that composes a surface registers, and emptying it again releases.
    app.world_mut().insert(
        entities[0],
        (AeroFunctionalComponents {
            surfaces: vec![authored_surface(2.0, 0.2)],
            ..AeroFunctionalComponents::default()
        },),
    );
    app.update();
    {
        let physics = app.world().resource::<PhysicsWorldResource>();
        let config = physics
            .aero_body(originals[0])
            .expect("a composing set registers");
        assert!((config.surfaces[0].area - 2.0).abs() < 1e-4, "{config:?}");
    }
    app.world_mut()
        .insert(entities[0], (AeroFunctionalComponents::default(),));
    app.update();
    clean(&app);
    assert!(
        app.world()
            .resource::<PhysicsWorldResource>()
            .aero_body(originals[0])
            .is_none(),
        "emptying the set must release the registration"
    );

    // An empty set is not aero ownership, so the merge is admitted.
    let proxy = merge(&mut app, entities);
    clean(&app);
    assert_eq!(proxy, body(&app, entities[0]));
    assert!(
        app.world()
            .resource::<PhysicsWorldResource>()
            .aero_body(proxy)
            .is_none(),
        "a merge with nothing composed must register no proxy model"
    );
}
