//! Grab rejection boundaries and deterministic multi-source accumulation.
use std::time::Duration;

use prism_app::{App, TimeUpdateStrategy};
use prism_ecs::prelude::*;
use prism_physics_ecs::core::dynamics::assembly::{solve_snap, GrabDrive, Pose};
use prism_physics_ecs::core::{BodyHandle, DistanceJoint, JointKind, Solver};
use prism_physics_ecs::*;
use prism_transform::Transform;

const DT: f32 = 0.01;

fn app() -> App {
    let mut app = App::new();
    app.set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::from_millis(10)))
        .set_fixed_timestep(Duration::from_millis(10))
        .add_plugins(PrismPhysicsPlugin);
    let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
    physics.config.gravity = Vec3::ZERO;
    physics.config.default_substeps = 0;
    app
}

fn substeps(app: &mut App, count: u32) {
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = count;
}

fn spawn(app: &mut App, x: f32) -> Entity {
    app.world_mut().spawn((
        RigidBody::dynamic(),
        Transform::from_xyz(x, 0.0, 0.0),
        Velocity::default(),
    ))
}

fn body(app: &App, entity: Entity) -> BodyHandle {
    app.world()
        .resource::<PhysicsBindings>()
        .body(entity)
        .unwrap()
}

fn pose(physics: &PhysicsWorldResource, body: BodyHandle) -> Pose {
    Pose {
        position: physics.bodies.position(body).unwrap(),
        orientation: physics.bodies.orientation(body).unwrap(),
    }
}

fn pose_goal(x: f32) -> GrabGoal {
    GrabGoal::Pose(Pose {
        position: Vec3::X * x,
        orientation: Quat::IDENTITY,
    })
}

fn snap_goal(receiver: Entity, local_normal: Vec3, receiver_normal: Vec3) -> GrabGoal {
    GrabGoal::Snap {
        receiver,
        local_position: Vec3::ZERO,
        local_normal,
        receiver_position: Vec3::ZERO,
        receiver_normal,
    }
}

fn core_drive(input: EcsGrabDrive, target: BodyHandle, target_pose: Pose) -> GrabDrive {
    GrabDrive {
        target,
        target_pose,
        linear_compliance: input.linear_compliance,
        angular_compliance: input.angular_compliance,
        max_force: input.max_force,
        max_torque: input.max_torque,
        max_linear_speed: input.max_linear_speed,
        max_angular_speed: input.max_angular_speed,
    }
}

fn rejected(app: &App, source: Entity, issue: GrabIssue) {
    assert_eq!(
        app.world().resource::<GrabDiagnostics>().issues,
        [GrabDiagnostic { source, issue }]
    );
    assert!(app
        .world()
        .resource::<PhysicsWorldResource>()
        .external_forces
        .is_empty());
}

fn matches_motion(app: &App, reference: &PhysicsWorldResource, handles: &[BodyHandle]) {
    let actual = app.world().resource::<PhysicsWorldResource>();
    for &body in handles {
        for (actual, expected) in [
            (
                actual.bodies.position(body),
                reference.bodies.position(body),
            ),
            (
                actual.bodies.linear_velocity(body),
                reference.bodies.linear_velocity(body),
            ),
            (
                actual.bodies.angular_velocity(body),
                reference.bodies.angular_velocity(body),
            ),
        ] {
            let (actual, expected) = (actual.unwrap(), expected.unwrap());
            assert!(
                actual.abs_diff_eq(expected, 2e-5),
                "{actual:?} != {expected:?}"
            );
        }
        assert!(
            actual
                .bodies
                .orientation(body)
                .unwrap()
                .dot(reference.bodies.orientation(body).unwrap())
                .abs()
                > 1.0 - 2e-6
        );
    }
    assert!(actual.external_forces.is_empty());
}

fn matches_reference(app: &App, reference: &PhysicsWorldResource, handles: &[BodyHandle]) {
    matches_motion(app, reference, handles);
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
}

fn coast_reference(app: &App, count: u32) -> PhysicsWorldResource {
    let mut reference =
        PhysicsWorldResource(app.world().resource::<PhysicsWorldResource>().0.clone());
    let mut solver = app.world().resource::<PhysicsSolver>().0.clone();
    for _ in 0..count {
        solver.step(&mut reference, DT / count as f32, 1);
    }
    reference
}

// An independent ordinary-body snap reference, with the same live resampling
// boundary as core: all loads are sampled before each solver substep.
fn snap_reference(app: &App, input: EcsGrabDrive, count: u32) -> PhysicsWorldResource {
    let mut reference =
        PhysicsWorldResource(app.world().resource::<PhysicsWorldResource>().0.clone());
    let mut solver = app.world().resource::<PhysicsSolver>().0.clone();
    let target = body(app, input.target);
    let GrabGoal::Snap {
        receiver,
        local_position,
        local_normal,
        receiver_position,
        receiver_normal,
    } = input.goal
    else {
        panic!("snap reference requires a snap goal")
    };
    let receiver = body(app, receiver);
    for _ in 0..count {
        let receiving = pose(&reference, receiver);
        let goal = solve_snap(
            pose(&reference, target),
            local_position,
            local_normal,
            receiving.position + receiving.orientation * receiver_position,
            receiving.orientation * receiver_normal,
        )
        .unwrap()
        .pose;
        assert!(reference.apply_grab_drive(&core_drive(input, target, goal), DT / count as f32));
        solver.step(&mut reference, DT / count as f32, 1);
    }
    reference
}

fn merged_pair(app: &mut App) -> [Entity; 2] {
    let members = [spawn(app, 0.0), spawn(app, 2.0)];
    for member in members {
        app.world_mut().insert(member, (Collider::sphere(0.2),));
    }
    app.update();
    let handles = members.map(|entity| body(app, entity));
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
        .resource_mut::<AssemblyRequestQueue>()
        .merge(members);
    app.update();
    assert!(app
        .world()
        .resource::<AssemblyDiagnostics>()
        .issues
        .is_empty());
    assert_eq!(body(app, members[0]), body(app, members[1]));
    members
}

#[test]
fn multiple_drives_follow_entity_order_not_insertion_or_packed_generation_order() {
    for count in [1, 4, 8] {
        let mut app = app();
        let target = spawn(&mut app, 0.0);
        let old = app.world_mut().spawn(());
        let middle = app.world_mut().spawn(());
        let last = app.world_mut().spawn(());
        app.world_mut().despawn(old);
        let recycled = app.world_mut().spawn(());
        assert_eq!(recycled.index(), old.index());
        assert_ne!(recycled.generation(), old.generation());
        assert!(recycled < middle && middle < last);
        // Entity::Ord is slot-first; sorting packed bits instead would put
        // the recycled source last, which changes floating-point addition.
        assert!(recycled.to_bits() > last.to_bits());
        app.update();
        let target_body = body(&app, target);
        let mut drives = [
            (recycled, EcsGrabDrive::soft(target, pose_goal(1e6))),
            (middle, EcsGrabDrive::soft(target, pose_goal(-1e6))),
            (last, EcsGrabDrive::soft(target, pose_goal(1.0))),
        ];
        for (index, (_, input)) in drives.iter_mut().enumerate() {
            input.linear_compliance = 0.0;
            input.max_linear_speed = f32::INFINITY;
            input.max_force = if index == 2 { 1.0 } else { 67_108_864.0 };
            input.max_torque = 0.0;
        }
        // The small load survives (+large - large) + small, but is lost in
        // reverse insertion order or generation-first packed-handle order.
        for &(source, input) in drives.iter().rev() {
            app.world_mut().insert(source, (input,));
        }
        let initial = app.world().resource::<PhysicsWorldResource>().0.clone();
        let solver = app.world().resource::<PhysicsSolver>().0.clone();
        let advance = |order: &[usize]| {
            let mut solver = solver.clone();
            let mut reference = PhysicsWorldResource(initial.clone());
            for _ in 0..count {
                for &index in order {
                    let input = drives[index].1;
                    let GrabGoal::Pose(goal) = input.goal else {
                        unreachable!()
                    };
                    assert!(reference.apply_grab_drive(
                        &core_drive(input, target_body, goal),
                        DT / count as f32,
                    ));
                }
                solver.step(&mut reference, DT / count as f32, 1);
            }
            reference
        };
        let reference = advance(&[0, 1, 2]);
        for wrong in [advance(&[2, 1, 0]), advance(&[1, 2, 0])] {
            assert_ne!(
                reference.bodies.linear_velocity(target_body),
                wrong.bodies.linear_velocity(target_body),
                "fixture must distinguish incorrect source ordering"
            );
        }
        substeps(&mut app, count);
        app.update();
        matches_reference(&app, &reference, &[target_body]);
    }
}

#[test]
fn invalid_snap_normals_reject_once_without_waking_and_recover_after_edit() {
    for (local, receiver_normal) in [
        (Vec3::ZERO, -Vec3::X),
        (Vec3::new(f32::NAN, 0.0, 0.0), -Vec3::X),
        (Vec3::new(f32::INFINITY, 0.0, 0.0), -Vec3::X),
        (Vec3::X, Vec3::ZERO),
        (Vec3::X, Vec3::new(0.0, f32::NAN, 0.0)),
        (Vec3::X, Vec3::new(0.0, f32::NEG_INFINITY, 0.0)),
    ] {
        let mut app = app();
        let target = spawn(&mut app, 0.0);
        let receiver = spawn(&mut app, 2.0);
        let source = app.world_mut().spawn((EcsGrabDrive::soft(
            target,
            snap_goal(receiver, local, receiver_normal),
        ),));
        app.update();
        let target_body = body(&app, target);
        {
            let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
            let view = physics.bodies.solver_view_mut();
            view.sleeping[target_body.index() as usize] = true;
            view.sleep_timers[target_body.index() as usize] = 1.25;
        }
        substeps(&mut app, 8);
        let mut previous_tick = app.world().resource::<GrabDiagnostics>().tick;
        for _ in 0..2 {
            app.update();
            rejected(&app, source, GrabIssue::InvalidDrive);
            let report = app.world().resource::<GrabDiagnostics>();
            assert!(report.tick > previous_tick);
            previous_tick = report.tick;
            let physics = app.world().resource::<PhysicsWorldResource>();
            assert_eq!(physics.bodies.position(target_body), Some(Vec3::ZERO));
            assert_eq!(
                physics.bodies.linear_velocity(target_body),
                Some(Vec3::ZERO)
            );
            assert_eq!(
                physics.bodies.angular_velocity(target_body),
                Some(Vec3::ZERO)
            );
            assert_eq!(physics.bodies.is_sleeping(target_body), Some(true));
            assert_eq!(physics.bodies.sleep_timer(target_body), Some(1.25));
        }
        let input = EcsGrabDrive::soft(target, snap_goal(receiver, Vec3::X, -Vec3::X));
        app.world_mut().insert(source, (input,));
        let reference = snap_reference(&app, input, 8);
        app.update();
        matches_reference(&app, &reference, &[target_body, body(&app, receiver)]);
        assert!(app.world().get::<Velocity>(target).unwrap().linear.x > 0.0);
    }
}

#[test]
fn missing_rebuilt_and_recycled_receivers_are_resolved_fresh_and_can_recover() {
    let mut app = app();
    let target = spawn(&mut app, 0.0);
    let receiver = app.world_mut().spawn(());
    let source = app.world_mut().spawn((EcsGrabDrive::soft(
        target,
        snap_goal(receiver, Vec3::X, -Vec3::X),
    ),));
    app.update();
    substeps(&mut app, 4);
    app.update();
    rejected(&app, source, GrabIssue::InvalidReceiver);
    assert_eq!(
        app.world().get::<Velocity>(target).unwrap().linear,
        Vec3::ZERO
    );
    app.world_mut().insert(
        receiver,
        (
            RigidBody::dynamic(),
            Transform::from_xyz(2.0, 0.0, 0.0),
            Velocity::default(),
        ),
    );
    app.update();
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
    assert!(app.world().get::<Velocity>(target).unwrap().linear.x > 0.0);
    let old_body = body(&app, receiver);
    let mut changed = *app.world().get::<RigidBody>(receiver).unwrap();
    changed.mass.inv_mass = 0.25;
    app.world_mut().insert(receiver, (changed,));
    app.update();
    assert_ne!(body(&app, receiver), old_body);
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
    assert_eq!(
        app.world().get::<Velocity>(receiver).unwrap().linear,
        Vec3::ZERO
    );

    app.world_mut().remove::<RigidBody>(receiver);
    let reference = coast_reference(&app, 4);
    app.update();
    rejected(&app, source, GrabIssue::InvalidReceiver);
    matches_motion(&app, &reference, &[body(&app, target)]);
    app.world_mut().insert(receiver, (changed,));
    app.update();
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());

    app.world_mut().despawn(receiver);
    let replacement = spawn(&mut app, -2.0);
    assert_eq!(replacement.index(), receiver.index());
    assert_ne!(replacement.generation(), receiver.generation());
    for _ in 0..2 {
        let reference = coast_reference(&app, 4);
        app.update();
        rejected(&app, source, GrabIssue::InvalidReceiver);
        matches_motion(&app, &reference, &[body(&app, target)]);
        assert_eq!(
            app.world().get::<Velocity>(replacement).unwrap().linear,
            Vec3::ZERO
        );
    }
    let before = *app.world().get::<Velocity>(target).unwrap();
    let input = EcsGrabDrive::soft(target, snap_goal(replacement, Vec3::X, -Vec3::X));
    app.world_mut().insert(source, (input,));
    let reference = snap_reference(&app, input, 4);
    app.update();
    matches_reference(
        &app,
        &reference,
        &[body(&app, target), body(&app, replacement)],
    );
    assert!(app.world().get::<Velocity>(target).unwrap().linear.x < before.linear.x);
}

#[test]
fn ordinary_merge_rejects_distinct_entities_sharing_proxy_then_split_recovers() {
    let mut app = app();
    let [target, receiver] = merged_pair(&mut app);
    let input = EcsGrabDrive::soft(target, snap_goal(receiver, Vec3::X, -Vec3::X));
    let source = app.world_mut().spawn((input,));
    let proxy = body(&app, target);
    let before = pose(app.world().resource::<PhysicsWorldResource>(), proxy);
    substeps(&mut app, 8);
    for _ in 0..2 {
        app.update();
        rejected(&app, source, GrabIssue::InvalidReceiver);
        assert_eq!(body(&app, receiver), proxy);
        let physics = app.world().resource::<PhysicsWorldResource>();
        assert_eq!(pose(physics, proxy), before);
        assert_eq!(physics.bodies.linear_velocity(proxy), Some(Vec3::ZERO));
        assert_eq!(physics.bodies.angular_velocity(proxy), Some(Vec3::ZERO));
    }
    // Pause only integration while the real Sync request reconstructs bodies.
    substeps(&mut app, 0);
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .split(target);
    app.update();
    assert!(app
        .world()
        .resource::<AssemblyDiagnostics>()
        .issues
        .is_empty());
    assert_ne!(body(&app, target), body(&app, receiver));
    let reference = snap_reference(&app, input, 8);
    substeps(&mut app, 8);
    app.update();
    matches_reference(
        &app,
        &reference,
        &[body(&app, target), body(&app, receiver)],
    );
    assert!(app.world().get::<Velocity>(target).unwrap().linear.x > 0.0);
}

#[test]
fn pending_release_target_never_drives_proxy_and_recovers_after_split_retry() {
    let mut app = app();
    let members = merged_pair(&mut app);
    let proxy = body(&app, members[0]);
    let before = pose(app.world().resource::<PhysicsWorldResource>(), proxy);
    let source = app
        .world_mut()
        .spawn((EcsGrabDrive::soft(members[0], pose_goal(5.0)),));
    // Public low-level graph mutation makes the actual requested split fail;
    // the ECS bridge must retain ownership while marking release pending.
    assert!(app
        .world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .assemblies
        .remove_body(proxy));
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .split(members[0]);
    substeps(&mut app, 4);
    for attempt in 0..2 {
        app.update();
        rejected(&app, source, GrabIssue::MissingTarget);
        assert!(app
            .world()
            .resource::<AssemblyDiagnostics>()
            .issues
            .iter()
            .any(|diagnostic| {
                if attempt == 0 {
                    matches!(diagnostic.issue, AssemblyIssue::SplitRejected(_))
                } else {
                    matches!(diagnostic.issue, AssemblyIssue::MemberLostSplitRejected(_))
                }
            }));
        for member in members {
            assert_eq!(body(&app, member), proxy);
        }
        let physics = app.world().resource::<PhysicsWorldResource>();
        assert_eq!(pose(physics, proxy), before);
        assert_eq!(physics.bodies.linear_velocity(proxy), Some(Vec3::ZERO));
        assert_eq!(physics.bodies.angular_velocity(proxy), Some(Vec3::ZERO));
    }
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .assemblies
        .add_body(proxy);
    app.update();
    assert!(app
        .world()
        .resource::<AssemblyDiagnostics>()
        .issues
        .is_empty());
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
    assert_ne!(body(&app, members[0]), body(&app, members[1]));
    assert_ne!(body(&app, members[0]), proxy);
    assert!(app.world().get::<Velocity>(members[0]).unwrap().linear.x > 0.0);
    assert!(app
        .world()
        .resource::<PhysicsWorldResource>()
        .external_forces
        .is_empty());
}
