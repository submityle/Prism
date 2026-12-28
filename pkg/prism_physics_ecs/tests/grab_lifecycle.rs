//! Force-based ECS grabbing through the real fixed-step ownership pipeline.
use std::time::Duration;

use prism_app::{App, TimeUpdateStrategy};
use prism_ecs::prelude::*;
use prism_physics_ecs::core::dynamics::assembly::{solve_snap, GrabDrive, Pose};
use prism_physics_ecs::core::{BodyHandle, DistanceJoint, JointKind, Solver};
use prism_physics_ecs::*;
use prism_transform::Transform;

const DT: f32 = 0.01;

fn app(substeps: u32) -> App {
    let mut app = App::new();
    app.set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::from_millis(10)))
        .set_fixed_timestep(Duration::from_millis(10))
        .add_plugins(PrismPhysicsPlugin);
    let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
    physics.config.gravity = Vec3::ZERO;
    physics.config.default_substeps = substeps;
    app
}

fn spawn(app: &mut App, x: f32) -> Entity {
    app.world_mut().spawn((
        RigidBody::dynamic(),
        Transform::from_xyz(x, 0.0, 0.0),
        Velocity::default(),
    ))
}

fn handle(app: &App, entity: Entity) -> BodyHandle {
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

fn goal(x: f32) -> GrabGoal {
    GrabGoal::Pose(Pose {
        position: Vec3::new(x, 0.0, 0.0),
        orientation: Quat::IDENTITY,
    })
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

fn near(actual: Vec3, expected: Vec3) {
    assert!(
        actual.abs_diff_eq(expected, 2e-5),
        "{actual:?} != {expected:?}"
    );
}

fn matches(app: &App, reference: &PhysicsWorldResource, body: BodyHandle) {
    let actual = app.world().resource::<PhysicsWorldResource>();
    near(
        actual.bodies.position(body).unwrap(),
        reference.bodies.position(body).unwrap(),
    );
    near(
        actual.bodies.linear_velocity(body).unwrap(),
        reference.bodies.linear_velocity(body).unwrap(),
    );
    near(
        actual.bodies.angular_velocity(body).unwrap(),
        reference.bodies.angular_velocity(body).unwrap(),
    );
    assert!(
        actual
            .bodies
            .orientation(body)
            .unwrap()
            .dot(reference.bodies.orientation(body).unwrap())
            .abs()
            > 1.0 - 2e-6
    );
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
}

#[test]
fn resamples_pose_and_velocity_each_substep_instead_of_repeating_a_tick_wrench() {
    for substeps in [1, 4, 8] {
        let mut app = app(0);
        let target = spawn(&mut app, 0.0);
        app.update();
        let body = handle(&app, target);
        let mut input = EcsGrabDrive::soft(target, goal(0.1));
        input.max_force = 17.0;
        input.goal = GrabGoal::Pose(Pose {
            position: Vec3::new(0.1, 0.2, -0.1),
            orientation: Quat::from_rotation_y(0.4),
        });
        app.world_mut().spawn((input,));
        app.world_mut()
            .resource_mut::<PhysicsWorldResource>()
            .config
            .default_substeps = substeps;
        let mut reference =
            PhysicsWorldResource(app.world().resource::<PhysicsWorldResource>().0.clone());
        let mut solver = app.world().resource::<PhysicsSolver>().0.clone();
        let GrabGoal::Pose(goal) = input.goal else {
            unreachable!()
        };
        let h = DT / substeps as f32;
        for _ in 0..substeps {
            assert!(reference.apply_grab_drive(&core_drive(input, body, goal), h));
            solver.step(&mut reference, h, 1);
        }
        app.update();
        matches(&app, &reference, body);
        let p = app
            .world()
            .resource::<PhysicsWorldResource>()
            .bodies
            .position(body)
            .unwrap();
        assert!(
            p.length() > 0.0 && p.length() < 0.01,
            "drive must not teleport: {p:?}"
        );
    }
}

#[test]
fn live_snap_tracks_receiver_translation_and_rotation_every_substep() {
    let mut app = app(0);
    let target = spawn(&mut app, 0.0);
    let receiver = spawn(&mut app, 2.0);
    app.world_mut().insert(
        receiver,
        (Velocity {
            linear: Vec3::Y * 3.0,
            angular: Vec3::Z * 2.0,
        },),
    );
    app.update();
    let body = handle(&app, target);
    let receiving = handle(&app, receiver);
    let input = EcsGrabDrive::soft(
        target,
        GrabGoal::Snap {
            receiver,
            local_position: Vec3::X * 0.25,
            local_normal: Vec3::X,
            receiver_position: Vec3::Y * 0.5,
            receiver_normal: -Vec3::X,
        },
    );
    app.world_mut().spawn((input,));
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 8;
    let mut reference =
        PhysicsWorldResource(app.world().resource::<PhysicsWorldResource>().0.clone());
    let mut solver = app.world().resource::<PhysicsSolver>().0.clone();
    for _ in 0..8 {
        let receiving = pose(&reference, receiving);
        let goal = solve_snap(
            pose(&reference, body),
            Vec3::X * 0.25,
            Vec3::X,
            receiving.position + receiving.orientation * (Vec3::Y * 0.5),
            receiving.orientation * -Vec3::X,
        )
        .unwrap()
        .pose;
        assert!(reference.apply_grab_drive(&core_drive(input, body, goal), DT / 8.0));
        solver.step(&mut reference, DT / 8.0, 1);
    }
    app.update();
    matches(&app, &reference, body);
}

#[test]
fn edits_removal_and_source_despawn_do_not_leave_persistent_drives() {
    let mut app = app(4);
    let target = spawn(&mut app, 0.0);
    let source = app
        .world_mut()
        .spawn((EcsGrabDrive::soft(target, goal(2.0)),));
    app.update();
    let vx = app.world().get::<Velocity>(target).unwrap().linear.x;
    assert!(vx > 0.0);
    app.world_mut()
        .get_mut::<EcsGrabDrive>(source)
        .unwrap()
        .goal = goal(-2.0);
    app.update();
    assert!(app.world().get::<Velocity>(target).unwrap().linear.x < vx);
    app.world_mut().remove::<EcsGrabDrive>(source);
    let before = *app.world().get::<Velocity>(target).unwrap();
    app.update();
    assert_eq!(*app.world().get::<Velocity>(target).unwrap(), before);
    app.world_mut()
        .insert(source, (EcsGrabDrive::soft(target, goal(2.0)),));
    app.update();
    let before = *app.world().get::<Velocity>(target).unwrap();
    app.world_mut().despawn(source);
    app.update();
    assert_eq!(*app.world().get::<Velocity>(target).unwrap(), before);
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
}

#[test]
fn body_rebuild_resolves_new_handle_and_stale_entity_never_drives_replacement() {
    let mut app = app(4);
    let target = spawn(&mut app, 0.0);
    app.world_mut()
        .spawn((EcsGrabDrive::soft(target, goal(2.0)),));
    app.update();
    let old = handle(&app, target);
    let mut changed = *app.world().get::<RigidBody>(target).unwrap();
    changed.mass.inv_mass = 0.25;
    app.world_mut().insert(target, (changed,));
    app.update();
    assert_ne!(handle(&app, target), old);
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
    app.world_mut().despawn(target);
    let replacement = spawn(&mut app, 0.0);
    assert_ne!(replacement, target);
    app.update();
    assert_eq!(
        app.world().get::<Velocity>(replacement).unwrap().linear,
        Vec3::ZERO
    );
    assert_eq!(
        app.world().resource::<GrabDiagnostics>().issues[0].issue,
        GrabIssue::MissingTarget
    );
}

#[test]
fn rejects_static_kinematic_invalid_goals_and_missing_receivers_once_per_tick() {
    let mut app = app(8);
    let mut expected = Vec::new();
    for kind in [RigidBody::fixed(), RigidBody::kinematic()] {
        let target = app
            .world_mut()
            .spawn((kind, Transform::IDENTITY, Velocity::default()));
        let source = app
            .world_mut()
            .spawn((EcsGrabDrive::soft(target, goal(2.0)),));
        expected.push(GrabDiagnostic {
            source,
            issue: GrabIssue::NonDynamicTarget,
        });
    }
    let target = spawn(&mut app, 0.0);
    for value in [f32::NAN, -1.0] {
        let mut input = EcsGrabDrive::soft(target, goal(2.0));
        input.max_force = value;
        let source = app.world_mut().spawn((input,));
        expected.push(GrabDiagnostic {
            source,
            issue: GrabIssue::InvalidDrive,
        });
    }
    let source = app.world_mut().spawn((EcsGrabDrive::soft(
        target,
        GrabGoal::Pose(Pose {
            position: Vec3::ZERO,
            orientation: Quat::from_xyzw(0.0, 0.0, 0.0, 2.0),
        }),
    ),));
    expected.push(GrabDiagnostic {
        source,
        issue: GrabIssue::InvalidDrive,
    });
    let absent = app.world_mut().spawn(());
    let source = app.world_mut().spawn((EcsGrabDrive::soft(
        target,
        GrabGoal::Snap {
            receiver: absent,
            local_position: Vec3::ZERO,
            local_normal: Vec3::X,
            receiver_position: Vec3::ZERO,
            receiver_normal: Vec3::X,
        },
    ),));
    expected.push(GrabDiagnostic {
        source,
        issue: GrabIssue::InvalidReceiver,
    });
    expected.sort_unstable_by_key(|d| d.source);
    for _ in 0..2 {
        app.update();
        assert_eq!(app.world().resource::<GrabDiagnostics>().issues, expected);
        assert_eq!(
            app.world().get::<Velocity>(target).unwrap().linear,
            Vec3::ZERO
        );
    }
}

#[test]
fn zero_drive_preserves_sleep_and_idle_timer_without_queued_wrenches() {
    let mut app = app(0);
    let target = spawn(&mut app, 0.0);
    app.world_mut()
        .spawn((EcsGrabDrive::soft(target, goal(0.0)),));
    app.update();
    let body = handle(&app, target);
    {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        physics.config.default_substeps = 4;
        let view = physics.bodies.solver_view_mut();
        view.sleeping[body.index() as usize] = true;
        view.sleep_timers[body.index() as usize] = 1.25;
    }
    app.update();
    let physics = app.world().resource::<PhysicsWorldResource>();
    assert_eq!(physics.bodies.is_sleeping(body), Some(true));
    assert_eq!(physics.bodies.sleep_timer(body), Some(1.25));
    assert!(physics.external_forces.is_empty());
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
}

#[test]
fn assembly_member_goal_maps_full_local_frame_to_proxy_com() {
    let mut app = app(0);
    let members = [spawn(&mut app, 0.0), spawn(&mut app, 2.0)];
    app.world_mut()
        .get_mut::<Transform>(members[1])
        .unwrap()
        .rotation = prism_math::Quat::from_rotation_z(0.7);
    for member in members {
        app.world_mut().insert(member, (Collider::sphere(0.2),));
    }
    app.update();
    let handles = members.map(|entity| handle(&app, entity));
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
    let body = handle(&app, members[1]);
    assert_eq!(body, handle(&app, members[0]));
    let physics = app.world().resource::<PhysicsWorldResource>();
    let current = pose(physics, body);
    let authored = app.world().get::<Transform>(members[1]).unwrap();
    let local_p = current.orientation.conjugate()
        * (Vec3::new(
            authored.translation.x,
            authored.translation.y,
            authored.translation.z,
        ) - current.position);
    let local_q = current.orientation.conjugate() * Quat::from_array(authored.rotation.to_array());
    let desired = Pose {
        position: Vec3::new(4.0, 1.0, 0.0),
        orientation: Quat::from_rotation_y(0.6),
    };
    let q = (desired.orientation * local_q.conjugate()).normalize();
    let com_goal = Pose {
        position: desired.position - q * local_p,
        orientation: q,
    };
    let input = EcsGrabDrive::soft(members[1], GrabGoal::Pose(desired));
    app.world_mut().spawn((input,));
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 4;
    let mut reference =
        PhysicsWorldResource(app.world().resource::<PhysicsWorldResource>().0.clone());
    let mut solver = app.world().resource::<PhysicsSolver>().0.clone();
    for _ in 0..4 {
        assert!(reference.apply_grab_drive(&core_drive(input, body, com_goal), DT / 4.0));
        solver.step(&mut reference, DT / 4.0, 1);
    }
    app.update();
    matches(&app, &reference, body);
}

#[test]
fn capped_grab_keeps_collision_response_instead_of_teleporting_through_obstacle() {
    let mut app = app(8);
    let target = spawn(&mut app, 0.0);
    app.world_mut().insert(target, (Collider::sphere(0.2),));
    app.world_mut().spawn((
        RigidBody::fixed(),
        Transform::from_xyz(1.0, 0.0, 0.0),
        Collider::sphere(0.2),
    ));
    let mut input = EcsGrabDrive::soft(target, goal(3.0));
    input.max_force = 10.0;
    input.max_linear_speed = 2.0;
    app.world_mut().spawn((input,));
    for _ in 0..200 {
        app.update();
        let x = app.world().get::<Transform>(target).unwrap().translation.x;
        assert!(x < 0.62, "body crossed obstacle: {x}");
        assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
    }
    assert!(app.world().get::<Transform>(target).unwrap().translation.x > 0.5);
}

#[test]
fn snap_between_members_of_the_same_compound_is_rejected_without_a_wrench() {
    let mut app = app(0);
    let members = [spawn(&mut app, 0.0), spawn(&mut app, 2.0)];
    for member in members {
        app.world_mut().insert(member, (Collider::sphere(0.2),));
    }
    app.update();
    let bodies = members.map(|member| handle(&app, member));
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .connect_assembly(
            bodies[0],
            bodies[1],
            None,
            JointKind::Distance(DistanceJoint::rigid(2.0)),
            None,
        )
        .unwrap();
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(members);
    app.update();
    assert_eq!(handle(&app, members[0]), handle(&app, members[1]));
    let source = app.world_mut().spawn((EcsGrabDrive::soft(
        members[0],
        GrabGoal::Snap {
            receiver: members[1],
            local_position: Vec3::ZERO,
            local_normal: Vec3::X,
            receiver_position: Vec3::ZERO,
            receiver_normal: -Vec3::X,
        },
    ),));
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 8;
    app.update();
    assert_eq!(
        app.world().resource::<GrabDiagnostics>().issues,
        vec![GrabDiagnostic {
            source,
            issue: GrabIssue::InvalidReceiver
        }]
    );
    for member in members {
        assert_eq!(
            *app.world().get::<Velocity>(member).unwrap(),
            Velocity::default()
        );
    }
    assert!(app
        .world()
        .resource::<PhysicsWorldResource>()
        .external_forces
        .is_empty());
}

#[test]
fn snap_receiver_generation_cannot_alias_a_new_body_and_can_be_retargeted() {
    let mut app = app(4);
    let target = spawn(&mut app, 0.0);
    let receiver = spawn(&mut app, 0.0);
    let source = app.world_mut().spawn((EcsGrabDrive::soft(
        target,
        GrabGoal::Snap {
            receiver,
            local_position: Vec3::ZERO,
            local_normal: Vec3::X,
            receiver_position: Vec3::ZERO,
            receiver_normal: -Vec3::X,
        },
    ),));
    app.update();
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
    app.world_mut().despawn(receiver);
    let replacement = spawn(&mut app, 2.0);
    assert_ne!(receiver, replacement);
    app.update();
    assert_eq!(
        app.world().resource::<GrabDiagnostics>().issues,
        vec![GrabDiagnostic {
            source,
            issue: GrabIssue::InvalidReceiver
        }]
    );
    assert_eq!(
        *app.world().get::<Velocity>(target).unwrap(),
        Velocity::default()
    );
    let mut input = app.world_mut().get_mut::<EcsGrabDrive>(source).unwrap();
    let GrabGoal::Snap { receiver, .. } = &mut input.goal else {
        unreachable!()
    };
    *receiver = replacement;
    app.update();
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
    assert!(app.world().get::<Velocity>(target).unwrap().linear.x > 0.0);
}

#[test]
fn invalid_snap_normals_and_caps_never_apply_partial_linear_or_angular_loads() {
    let mut app = app(8);
    let target = spawn(&mut app, 0.0);
    let receiver = spawn(&mut app, 2.0);
    let mut expected = Vec::new();
    for (local_normal, receiver_normal) in [
        (Vec3::ZERO, Vec3::X),
        (Vec3::X, Vec3::ZERO),
        (Vec3::splat(f32::NAN), Vec3::X),
        (Vec3::X, Vec3::splat(f32::INFINITY)),
    ] {
        let source = app.world_mut().spawn((EcsGrabDrive::soft(
            target,
            GrabGoal::Snap {
                receiver,
                local_position: Vec3::Y,
                local_normal,
                receiver_position: Vec3::Z,
                receiver_normal,
            },
        ),));
        expected.push(GrabDiagnostic {
            source,
            issue: GrabIssue::InvalidDrive,
        });
    }
    // A valid translational request must not be queued before discovering an
    // invalid angular cap. Rejection is atomic across both wrench components.
    let mut input = EcsGrabDrive::soft(target, goal(5.0));
    input.max_torque = -1.0;
    let source = app.world_mut().spawn((input,));
    expected.push(GrabDiagnostic {
        source,
        issue: GrabIssue::InvalidDrive,
    });
    expected.sort_unstable_by_key(|diagnostic| diagnostic.source);
    app.update();
    assert_eq!(app.world().resource::<GrabDiagnostics>().issues, expected);
    assert_eq!(
        *app.world().get::<Velocity>(target).unwrap(),
        Velocity::default()
    );
    assert_eq!(
        *app.world().get::<Transform>(target).unwrap(),
        Transform::IDENTITY
    );
    assert!(app
        .world()
        .resource::<PhysicsWorldResource>()
        .external_forces
        .is_empty());
}

#[test]
fn high_speed_grab_uses_ccd_instead_of_crossing_a_thin_obstacle() {
    for ccd in [false, true] {
        let mut app = app(1);
        let target = spawn(&mut app, 0.0);
        app.world_mut().get_mut::<RigidBody>(target).unwrap().ccd = ccd;
        app.world_mut().insert(target, (Collider::sphere(0.1),));
        app.world_mut().spawn((
            RigidBody::fixed(),
            Transform::from_xyz(1.0, 0.0, 0.0),
            Collider::sphere(0.1),
        ));
        let mut input = EcsGrabDrive::soft(target, goal(10.0));
        input.linear_compliance = 0.0;
        input.max_force = 1e6;
        input.max_linear_speed = 1000.0;
        app.world_mut().spawn((input,));
        app.update();
        let x = app.world().get::<Transform>(target).unwrap().translation.x;
        if ccd {
            assert!((0.79..0.81).contains(&x), "CCD missed a driven sweep: {x}");
        } else {
            assert!(x > 9.0, "control must actually tunnel without CCD: {x}");
        }
        assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
    }
}
