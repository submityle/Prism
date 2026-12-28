//! Automatic core split reports through the fixed ECS ownership boundary.
use std::time::Duration;

use glam::Mat3;
use prism_app::{App, FixedUpdate, TimeUpdateStrategy};
use prism_ecs::prelude::*;
use prism_physics_ecs::core::dynamics::assembly::{
    BoundaryLoadError, BreakLimit, Connection, JointLoad, SolverJointLoad,
};
use prism_physics_ecs::core::{
    BodyDesc, BodyHandle, DistanceJoint, JointDesc, JointHandle, JointKind,
};
use prism_physics_ecs::*;
use prism_transform::Transform;

// Momentum about the world origin: `sum(m v)` and `sum(I w + r x m v)`. The
// compound proxy and its restored members must describe the same rigid motion,
// so both sums are compared across the break.
fn momentum(physics: &PhysicsWorldResource, handles: &[BodyHandle]) -> (Vec3, Vec3) {
    let mut linear = Vec3::ZERO;
    let mut angular = Vec3::ZERO;
    for handle in handles {
        let velocity = physics.bodies.linear_velocity(*handle).unwrap();
        let spin = physics.bodies.angular_velocity(*handle).unwrap();
        let props = physics.bodies.mass_properties(*handle).unwrap();
        let mass = 1.0 / props.inv_mass;
        let position = physics.bodies.position(*handle).unwrap();
        let rotation = Mat3::from_quat(physics.bodies.orientation(*handle).unwrap());
        let inertia: Mat3 =
            rotation * Mat3::from_diagonal(props.inv_inertia.recip()) * rotation.transpose();
        linear += mass * velocity;
        angular += inertia * spin + position.cross(mass * velocity);
    }
    (linear, angular)
}

// Absolute tolerance in kg*m/s and kg*m^2/s. Velocities are O(1) and member
// masses are O(1), so the true values are O(1); f32 accumulation over two
// bodies and the reciprocal-inertia reconstruction are two to three orders
// below this. A velocity reset or a missing `w x r` offset changes these sums
// by O(1), which is three orders above the tolerance.
fn assert_close(left: Vec3, right: Vec3, what: &str) {
    assert!(
        (left - right).abs().max_element() <= 1.0e-3,
        "{what}: {left:?} != {right:?}"
    );
}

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

fn handle(app: &App, entity: Entity) -> BodyHandle {
    app.world()
        .resource::<PhysicsBindings>()
        .body(entity)
        .unwrap()
}

fn clean(app: &App) {
    assert!(app
        .world()
        .resource::<AssemblyDiagnostics>()
        .issues
        .is_empty());
}

fn load(joint: JointHandle) -> SolverJointLoad {
    SolverJointLoad {
        joint,
        load: JointLoad {
            linear_impulse: Vec3::ZERO,
            angular_impulse: Vec3::Y * 2.0,
            substep_dt: 0.1,
        },
    }
}

fn split(physics: &mut PhysicsWorldResource, joint: JointHandle) {
    assert_eq!(
        physics
            .submit_joint_loads(0.1, &[load(joint)])
            .unwrap()
            .len(),
        1
    );
}

// Return entities in original BODY order; aliases deliberately have opposite
// Entity order. The report must follow core member identity, not a zipped ECS
// query or the caller's request order.
fn merged(app: &mut App, aliases: bool) -> ([Entity; 2], [BodyHandle; 2], JointHandle, BodyHandle) {
    let (entities, originals) = if aliases {
        let originals = {
            let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
            [
                physics.spawn(BodyDesc::dynamic_at(-Vec3::X)),
                physics.spawn(BodyDesc::dynamic_at(Vec3::X)),
            ]
        };
        let second = app.world_mut().spawn((AssemblyBody {
            handle: originals[1],
        },));
        let first = app.world_mut().spawn((AssemblyBody {
            handle: originals[0],
        },));
        ([first, second], originals)
    } else {
        let entities = [-1.0, 1.0].map(|x| {
            app.world_mut().spawn((
                RigidBody::dynamic(),
                Transform::from_xyz(x, 0.0, 0.0),
                Collider::sphere(0.2),
                Velocity::default(),
            ))
        });
        app.update();
        (entities, entities.map(|entity| handle(app, entity)))
    };
    let joint = {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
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
        // Keep assertions at an exact ownership boundary, without integrating.
        physics.config.default_substeps = 0;
        joint
    };
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge([entities[1], entities[0]]);
    app.update();
    clean(app);
    let proxy = handle(app, entities[0]);
    assert_eq!(handle(app, entities[1]), proxy);
    (entities, originals, joint, proxy)
}

fn assert_restored(
    app: &App,
    entities: [Entity; 2],
    joint: JointHandle,
    proxy: BodyHandle,
) -> [BodyHandle; 2] {
    clean(app);
    let restored = entities.map(|entity| handle(app, entity));
    assert_ne!(restored[0], restored[1]);
    let physics = app.world().resource::<PhysicsWorldResource>();
    let bindings = app.world().resource::<PhysicsBindings>();
    for (entity, current) in entities.into_iter().zip(restored) {
        assert_ne!(current, proxy);
        assert!(physics.bodies.contains(current));
        assert_eq!(bindings.entity(current), Some(entity));
    }
    assert!(!physics.bodies.contains(proxy));
    let desc = physics.joints.get(joint).unwrap();
    assert!(!desc.enabled);
    assert_eq!(desc.anchor_a.body, restored[0]);
    assert_eq!(desc.anchor_b.body, restored[1]);
    assert_eq!(physics.assemblies.connections().count(), 0);
    restored
}

#[test]
fn break_migrates_linear_and_angular_momentum_without_a_velocity_reset() {
    let mut app = app();
    let (entities, _, joint, proxy) = merged(&mut app, false);
    {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        physics
            .bodies
            .set_linear_velocity(proxy, Vec3::new(1.5, -0.5, 0.25));
        physics
            .bodies
            .set_angular_velocity(proxy, Vec3::new(0.5, 2.0, -1.0));
    }
    let before = momentum(app.world().resource::<PhysicsWorldResource>(), &[proxy]);
    let proxy_motion = {
        let physics = app.world().resource::<PhysicsWorldResource>();
        (
            physics.bodies.linear_velocity(proxy).unwrap(),
            physics.bodies.angular_velocity(proxy).unwrap(),
        )
    };
    split(
        app.world_mut().resource_mut::<PhysicsWorldResource>(),
        joint,
    );
    app.update();
    let restored = assert_restored(&app, entities, joint, proxy);
    let after = momentum(app.world().resource::<PhysicsWorldResource>(), &restored);
    assert_close(after.0, before.0, "linear momentum");
    assert_close(after.1, before.1, "angular momentum");
    // Discriminating power: the classic break bug hands every member the
    // proxy's linear velocity and drops `w x r`. Reproduce that counterfactual
    // from the restored members and require it to be far outside the
    // tolerance, so a regression cannot hide inside f32 noise. For this rig the
    // two-halves margin measures at 4.472136, i.e. 4472x the 1e-3 tolerance.
    let physics = app.world().resource::<PhysicsWorldResource>();
    let mut counterfactual = Vec3::ZERO;
    for handle in restored {
        let props = physics.bodies.mass_properties(handle).unwrap();
        let mass = 1.0 / props.inv_mass;
        let position = physics.bodies.position(handle).unwrap();
        let rotation = Mat3::from_quat(physics.bodies.orientation(handle).unwrap());
        let inertia: Mat3 =
            rotation * Mat3::from_diagonal(props.inv_inertia.recip()) * rotation.transpose();
        counterfactual += inertia * proxy_motion.1 + position.cross(mass * proxy_motion.0);
    }
    let margin = (counterfactual - before.1).length();
    assert!(
        margin > 1.0,
        "a velocity-reset break must move angular momentum by more than the tolerance; margin {margin}"
    );
    // The migrated members carry the proxy's motion; no member is left at rest.
    let physics = app.world().resource::<PhysicsWorldResource>();
    assert!(restored.iter().all(|handle| physics
        .bodies
        .linear_velocity(*handle)
        .is_some_and(|velocity| velocity.length() > 0.1)));
}

/// The authored graph edge is the break limit's only home. A merge must retire
/// that edge into the proxy without changing its integer identity, and a plain
/// split (no break) must put back exactly one connection with the same id,
/// kind, limit and endpoints, restore the joint as live, and keep the
/// entity/handle bijection.
#[test]
fn merge_split_round_trip_preserves_connection_break_limit_and_ownership() {
    let mut app = app();
    let entities = [-1.0, 1.0].map(|x| {
        app.world_mut().spawn((
            RigidBody::dynamic(),
            Transform::from_xyz(x, 0.0, 0.0),
            Collider::sphere(0.2),
            Velocity::default(),
        ))
    });
    app.update();
    let originals = entities.map(|entity| handle(&app, entity));
    let authored_mass = {
        let physics = app.world().resource::<PhysicsWorldResource>();
        originals.map(|handle| physics.bodies.mass_properties(handle).unwrap())
    };
    let (joint, authored) = {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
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
        let connections: Vec<Connection> = physics.assemblies.connections().copied().collect();
        assert_eq!(connections.len(), 1, "the authored edge is the only one");
        physics.config.default_substeps = 0;
        (joint, connections[0])
    };
    assert_eq!(authored.joint, Some(joint));
    assert!(authored.enabled);
    assert_eq!(authored.break_limit, Some(BreakLimit::new(10.0, 10.0)));

    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    clean(&app);
    let proxy = handle(&app, entities[0]);
    assert_eq!(handle(&app, entities[1]), proxy);
    {
        let physics = app.world().resource::<PhysicsWorldResource>();
        assert_eq!(physics.bodies.len(), 1, "two bodies collapse to one proxy");
        assert_eq!(physics.joints.len(), 1, "the member joint is retained");
        assert_eq!(
            physics.assemblies.connections().count(),
            0,
            "the internal edge is retired into the proxy"
        );
        assert!(!physics.joints.get(joint).unwrap().enabled);
        assert!(physics.breakable_joints.contains(joint));
    }

    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .split(entities[1]);
    app.update();
    clean(&app);
    let restored = entities.map(|entity| handle(&app, entity));
    assert_ne!(restored[0], restored[1]);
    assert_ne!(restored[0], proxy);
    assert_ne!(restored[1], proxy);
    let physics = app.world().resource::<PhysicsWorldResource>();
    let bindings = app.world().resource::<PhysicsBindings>();
    assert_eq!(physics.bodies.len(), 2);
    assert_eq!(physics.joints.len(), 1);
    assert!(!physics.bodies.contains(proxy));
    let connections: Vec<Connection> = physics.assemblies.connections().copied().collect();
    assert_eq!(connections.len(), 1, "exactly the authored edge returns");
    assert_eq!(connections[0].id, authored.id, "connection id is exact");
    assert_eq!(connections[0].kind, authored.kind);
    assert_eq!(connections[0].break_limit, authored.break_limit);
    assert_eq!(connections[0].joint, authored.joint);
    assert_eq!(
        (connections[0].a, connections[0].b),
        (restored[0], restored[1])
    );
    assert!(connections[0].enabled, "a plain split does not break");
    assert!(
        physics.joints.get(joint).unwrap().enabled,
        "the restored weld is live again"
    );
    assert!(physics.breakable_joints.contains(joint));
    for (index, (entity, current)) in entities.into_iter().zip(restored).enumerate() {
        assert_eq!(bindings.body(entity), Some(current));
        assert_eq!(bindings.entity(current), Some(entity));
        assert_eq!(
            physics.bodies.mass_properties(current),
            Some(authored_mass[index])
        );
    }
}

#[test]
fn authored_breakable_joint_stays_merged_across_sync_and_real_steps() {
    let mut app = app();
    let (entities, _, joint, proxy) = merged(&mut app, false);
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 2;
    for _ in 0..4 {
        app.update();
        clean(&app);
        assert_eq!(handle(&app, entities[0]), proxy);
        assert_eq!(handle(&app, entities[1]), proxy);
    }
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 0;
    split(
        app.world_mut().resource_mut::<PhysicsWorldResource>(),
        joint,
    );
    app.update();
    let restored = assert_restored(&app, entities, joint, proxy);
    for _ in 0..3 {
        app.update();
        clean(&app);
        assert_eq!(entities.map(|entity| handle(&app, entity)), restored);
        assert_eq!(
            app.world().resource::<PhysicsWorldResource>().bodies.len(),
            2
        );
    }
}

#[derive(Resource)]
struct BoundaryBreak(JointHandle);

fn break_after_step(world: &mut World) {
    if let Some(request) = world.remove_resource::<BoundaryBreak>() {
        split(world.resource_mut::<PhysicsWorldResource>(), request.0);
    }
}

#[test]
fn step_reports_migrate_before_same_frame_writeback_and_do_not_replay_old_pose() {
    for aliases in [false, true] {
        let mut app = app();
        let (entities, _, joint, proxy) = merged(&mut app, aliases);
        {
            let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
            assert!(physics
                .bodies
                .set_position(proxy, Vec3::new(10.0, 3.0, -2.0)));
            assert!(physics.bodies.set_linear_velocity(proxy, Vec3::X * 3.0));
            assert!(physics.bodies.set_angular_velocity(proxy, Vec3::Y * 0.4));
        }
        app.world_mut().insert_resource(BoundaryBreak(joint));
        app.add_systems(
            FixedUpdate,
            break_after_step
                .after(PhysicsSystems::Step)
                .before(PhysicsSystems::Writeback),
        );
        app.update();
        let restored = assert_restored(&app, entities, joint, proxy);
        let expected = restored.map(|body| {
            app.world()
                .resource::<PhysicsWorldResource>()
                .bodies
                .position(body)
                .unwrap()
        });
        let expected_velocities = restored.map(|body| {
            app.world()
                .resource::<PhysicsWorldResource>()
                .bodies
                .linear_velocity(body)
                .unwrap()
        });
        if aliases {
            for (entity, body) in entities.into_iter().zip(restored) {
                assert_eq!(
                    app.world().get::<AssemblyBody>(entity).unwrap().handle,
                    body
                );
            }
        } else {
            for (entity, position) in entities.into_iter().zip(expected) {
                let output = app.world().get::<Transform>(entity).unwrap().translation;
                assert!((Vec3::new(output.x, output.y, output.z) - position).length() < 1e-5);
            }
        }
        app.update();
        clean(&app);
        assert_eq!(entities.map(|entity| handle(&app, entity)), restored);
        for ((body, position), velocity) in
            restored.into_iter().zip(expected).zip(expected_velocities)
        {
            let physics = app.world().resource::<PhysicsWorldResource>();
            assert_eq!(physics.bodies.position(body), Some(position));
            assert_eq!(physics.bodies.linear_velocity(body), Some(velocity));
        }
    }
}

#[test]
fn rejected_core_boundary_keeps_ecs_proxy_then_repair_consumes_exactly_one_report() {
    for aliases in [false, true] {
        let mut app = app();
        let (entities, _, joint, proxy) = merged(&mut app, aliases);
        {
            let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
            assert!(physics.assemblies.remove_body(proxy));
            for _ in 0..2 {
                assert!(matches!(physics.submit_joint_loads(0.1, &[load(joint)]),
                    Err(BoundaryLoadError::AssemblySplit { proxy: rejected, .. }) if rejected == proxy));
                assert!(physics.bodies.contains(proxy));
                assert!(physics.drain_assembly_split_reports().is_empty());
            }
        }
        app.update();
        clean(&app);
        assert_eq!(entities.map(|entity| handle(&app, entity)), [proxy; 2]);
        {
            let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
            physics.assemblies.add_body(proxy);
            split(physics, joint);
        }
        app.update();
        let restored = assert_restored(&app, entities, joint, proxy);
        app.update();
        clean(&app);
        assert_eq!(entities.map(|entity| handle(&app, entity)), restored);
        assert!(app
            .world_mut()
            .resource_mut::<PhysicsWorldResource>()
            .drain_assembly_split_reports()
            .is_empty());
        assert_eq!(
            app.world().resource::<PhysicsWorldResource>().bodies.len(),
            2
        );
    }
}

#[test]
fn alias_report_does_not_overwrite_explicit_replacement_or_revive_despawned_entity() {
    for despawn in [false, true] {
        let mut app = app();
        let (entities, _, joint, proxy) = merged(&mut app, true);
        split(
            app.world_mut().resource_mut::<PhysicsWorldResource>(),
            joint,
        );
        let replacement = app
            .world_mut()
            .resource_mut::<PhysicsWorldResource>()
            .spawn(BodyDesc::dynamic_at(Vec3::new(20.0, 0.0, 0.0)));
        if despawn {
            assert!(app.world_mut().despawn(entities[0]));
        } else {
            app.world_mut()
                .get_mut::<AssemblyBody>(entities[0])
                .unwrap()
                .handle = replacement;
        }
        app.update();
        clean(&app);
        let bindings = app.world().resource::<PhysicsBindings>();
        if despawn {
            assert_eq!(bindings.body(entities[0]), None);
        } else {
            assert_eq!(
                app.world().get::<AssemblyBody>(entities[0]).unwrap().handle,
                replacement
            );
            assert_eq!(bindings.body(entities[0]), Some(replacement));
        }
        let survivor = bindings.body(entities[1]).unwrap();
        assert_ne!(survivor, proxy);
        assert_eq!(bindings.entity(survivor), Some(entities[1]));
        assert_eq!(
            app.world().resource::<PhysicsWorldResource>().bodies.len(),
            3
        );
        app.update();
        clean(&app);
        assert_eq!(handle(&app, entities[1]), survivor);
    }
}

#[test]
fn ordinary_component_removal_after_core_break_retires_only_its_fresh_member() {
    let mut app = app();
    let (entities, _, joint, proxy) = merged(&mut app, false);
    split(
        app.world_mut().resource_mut::<PhysicsWorldResource>(),
        joint,
    );
    assert!(app.world_mut().remove::<RigidBody>(entities[0]));
    app.update();
    clean(&app);
    assert_eq!(
        app.world().resource::<PhysicsBindings>().body(entities[0]),
        None
    );
    let survivor = handle(&app, entities[1]);
    assert_ne!(survivor, proxy);
    assert_eq!(
        app.world().resource::<PhysicsBindings>().entity(survivor),
        Some(entities[1])
    );
    assert_eq!(
        app.world().resource::<PhysicsWorldResource>().bodies.len(),
        1
    );
    app.update();
    clean(&app);
    assert_eq!(handle(&app, entities[1]), survivor);
}
