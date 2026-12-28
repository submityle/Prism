//! Automatic core split reports through the fixed ECS ownership boundary.
use std::time::Duration;

use prism_app::{App, FixedUpdate, TimeUpdateStrategy};
use prism_ecs::prelude::*;
use prism_physics_ecs::core::dynamics::assembly::{
    BoundaryLoadError, BreakLimit, JointLoad, SolverJointLoad,
};
use prism_physics_ecs::core::{
    BodyDesc, BodyHandle, DistanceJoint, JointDesc, JointHandle, JointKind,
};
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
