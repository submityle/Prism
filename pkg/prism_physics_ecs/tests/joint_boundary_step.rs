//! ECS effort/accounting at a retained joint boundary, not a structural-stress
//! model. The fault injector temporarily reuses a collapsed edge's identity on
//! a live external constraint so XPBD measures a real projection load. It does
//! NOT infer the disabled internal edge's stress from the proxy's total force.
use std::time::Duration;

use prism_app::{App, TimeUpdateStrategy};
use prism_ecs::prelude::Entity;
use prism_physics_ecs::core::dynamics::assembly::{BreakLimit, GrabDrive, Pose};
use prism_physics_ecs::core::{
    BodyDesc, BodyHandle, DistanceJoint, Joint, JointAnchor, JointDesc, JointHandle, JointKind,
    PhysicsWorld, Solver, XpbdSolver,
};
use prism_physics_ecs::field_runtime::{FieldStepError, GpuFieldRuntime};
use prism_physics_ecs::*;
use prism_physics_gpu::context::GpuContext;
use prism_transform::Transform;

const DT: f32 = 0.01;
const H: f32 = DT / 4.0;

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

fn handle(app: &App, entity: Entity) -> BodyHandle {
    app.world()
        .resource::<PhysicsBindings>()
        .body(entity)
        .unwrap()
}

fn goal() -> Pose {
    Pose {
        position: Vec3::new(0.5, 20.2, 0.0),
        orientation: Quat::from_rotation_z(0.1),
    }
}

fn force() -> ExternalForce {
    ExternalForce {
        force: Vec3::X * 4.0,
        torque: Vec3::Z * 2.0,
    }
}

fn driven(app: &mut App) -> (Entity, BodyHandle) {
    let entity = app.world_mut().spawn((
        RigidBody::dynamic(),
        Transform::from_xyz(0.0, 20.0, 0.0),
        Velocity::default(),
        force(),
    ));
    app.world_mut()
        .spawn(EcsGrabDrive::soft(entity, GrabGoal::Pose(goal())));
    app.update();
    (entity, handle(app, entity))
}

fn connect(physics: &mut PhysicsWorld, members: [BodyHandle; 2]) -> JointHandle {
    let desc = JointDesc::distance(
        members[0],
        Vec3::ZERO,
        members[1],
        Vec3::ZERO,
        DistanceJoint::rigid(2.0),
    );
    let joint = physics.joints.insert(desc);
    physics
        .connect_assembly(
            members[0],
            members[1],
            Some(joint),
            desc.kind,
            Some(BreakLimit::new(10.0, 10.0)),
        )
        .unwrap();
    joint
}

fn unowned_proxy(physics: &mut PhysicsWorld) -> (BodyHandle, JointHandle) {
    let members = [-1.0, 1.0].map(|x| physics.spawn(BodyDesc::dynamic_at(Vec3::X * x)));
    let joint = connect(physics, members);
    (physics.merge_assembly(&members).unwrap(), joint)
}

// Public-API fault injection: the saved disabled internal joint is restored
// before another ECS Sync. No hand-authored submit_joint_loads are involved.
fn projection_fault(
    physics: &mut PhysicsWorld,
    proxy: BodyHandle,
    joint: JointHandle,
    max_distance: f32,
) -> Joint {
    let saved = *physics.joints.get(joint).unwrap();
    assert!(!saved.enabled);
    let anchor = physics.spawn(BodyDesc::static_at(-Vec3::X));
    let live = physics.joints.get_mut(joint).unwrap();
    live.anchor_a = JointAnchor::at_center(proxy);
    live.anchor_b = JointAnchor::at_center(anchor);
    live.kind = JointKind::Distance(DistanceJoint::range(0.0, max_distance));
    live.enabled = true;
    assert!(physics.assemblies.remove_body(proxy));
    saved
}

fn pending(physics: &mut PhysicsWorld, proxy: BodyHandle, joint: JointHandle) {
    let saved = projection_fault(physics, proxy, joint, 0.5);
    XpbdSolver::new().step(physics, H, 1);
    assert!(
        physics.joint_boundary_failure().is_some(),
        "fault must reach the automatic boundary"
    );
    *physics.joints.get_mut(joint).unwrap() = saved;
}

fn effort(
    physics: &mut PhysicsWorld,
    body: BodyHandle,
    wrench: ExternalForce,
    drive: Option<Pose>,
) {
    let position = physics.bodies.position(body).unwrap();
    assert!(physics.apply_force(body, wrench.force, position));
    assert!(physics.apply_torque(body, wrench.torque));
    if let Some(pose) = drive {
        assert!(physics.apply_grab_drive(&GrabDrive::soft(body, pose), H));
    }
}

fn same_body(actual: &PhysicsWorld, expected: &PhysicsWorld, body: BodyHandle) {
    assert_eq!(actual.bodies.position(body), expected.bodies.position(body));
    assert_eq!(
        actual.bodies.orientation(body),
        expected.bodies.orientation(body)
    );
    assert_eq!(
        actual.bodies.linear_velocity(body),
        expected.bodies.linear_velocity(body)
    );
    assert_eq!(
        actual.bodies.angular_velocity(body),
        expected.bodies.angular_velocity(body)
    );
    assert_eq!(
        actual.bodies.is_sleeping(body),
        expected.bodies.is_sleeping(body)
    );
    assert_eq!(
        actual.bodies.sleep_timer(body),
        expected.bodies.sleep_timer(body)
    );
}

fn boundary_status(app: &App, gpu: bool, completed: u32) {
    let fields = app.world().resource::<FieldRuntimeDiagnostics>();
    let physics = app.world().resource::<PhysicsDiagnostics>();
    assert_eq!(fields.gpu_authority, gpu);
    assert_eq!(fields.requested_substeps, 4);
    assert_eq!(fields.completed_substeps, completed);
    assert_eq!(physics.simulated_dt, H * completed as f32);
    assert!(matches!(&fields.error, Some(FieldStepError::JointBoundary {
        completed_substeps, source,
    }) if *completed_substeps == completed && *source == app.world()
        .resource::<PhysicsWorldResource>().joint_boundary_failure().unwrap().error));
    assert_eq!(
        physics
            .issues
            .iter()
            .filter(|d| d.issue == PhysicsIssue::JointBoundaryFailed)
            .count(),
        1
    );
    assert!(!physics
        .issues
        .iter()
        .any(|d| d.issue == PhysicsIssue::FieldSamplingFailed));
}

fn gpu() -> Option<FieldRuntimeResource> {
    let Some(context) = GpuContext::try_headless() else {
        assert!(
            std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
            "real GPU required"
        );
        eprintln!("no usable GPU adapter; skipping joint boundary GPU regression");
        return None;
    };
    Some(FieldRuntimeResource(GpuFieldRuntime::new(context).unwrap()))
}

fn blocked_effort_then_retry(runtime: Option<FieldRuntimeResource>) {
    let is_gpu = runtime.is_some();
    let mut app = app();
    let (_, target) = driven(&mut app);
    if let Some(runtime) = runtime {
        app.world_mut().insert_resource(runtime);
    }
    let proxy = {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        let (proxy, joint) = unowned_proxy(physics);
        pending(physics, proxy, joint);
        assert!(physics.apply_force(target, Vec3::Y * 5.0, Vec3::ZERO));
        assert!(physics.apply_torque(target, Vec3::Z * 7.0));
        let view = physics.bodies.solver_view_mut();
        view.sleeping[target.index() as usize] = true;
        view.sleep_timers[target.index() as usize] = 0.875;
        physics.config.default_substeps = 4;
        proxy
    };
    let before = app.world().resource::<PhysicsWorldResource>().0.clone();
    for _ in 0..3 {
        app.update();
        boundary_status(&app, is_gpu, 0);
        let actual = app.world().resource::<PhysicsWorldResource>();
        same_body(actual, &before, target);
        assert_eq!(actual.external_forces, before.external_forces);
        assert_eq!(
            actual.joint_boundary_failure(),
            before.joint_boundary_failure()
        );
    }
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .assemblies
        .add_body(proxy);
    let mut expected = app.world().resource::<PhysicsWorldResource>().0.clone();
    expected.retry_joint_boundary().unwrap();
    for _ in 0..4 {
        effort(&mut expected, target, force(), Some(goal()));
        XpbdSolver::new().step(&mut expected, H, 1);
    }
    app.update();
    let actual = app.world().resource::<PhysicsWorldResource>();
    same_body(actual, &expected, target);
    assert!(actual.external_forces.is_empty());
    assert!(actual.joint_boundary_failure().is_none());
    assert!(!actual.bodies.contains(proxy));
    assert_eq!(
        app.world().resource::<PhysicsDiagnostics>().simulated_dt,
        DT
    );
    assert_eq!(
        app.world()
            .resource::<FieldRuntimeDiagnostics>()
            .completed_substeps,
        4
    );
    assert!(app
        .world()
        .resource::<FieldRuntimeDiagnostics>()
        .error
        .is_none());
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
}

#[test]
fn cpu_pending_boundary_precedes_effort_wake_and_time_and_repair_applies_once() {
    blocked_effort_then_retry(None);
}

#[test]
fn real_gpu_pending_boundary_precedes_effort_checkpoint_and_sampling() {
    let Some(runtime) = gpu() else {
        return;
    };
    blocked_effort_then_retry(Some(runtime));
}

fn completed_prefix(runtime: Option<FieldRuntimeResource>) {
    let is_gpu = runtime.is_some();
    let mut app = app();
    let (_, target) = driven(&mut app);
    if let Some(runtime) = runtime {
        app.world_mut().insert_resource(runtime);
    }
    let (proxy, joint, saved) = {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        let (proxy, joint) = unowned_proxy(physics);
        // First predicted separation is 1.0025, second is 1.005. Only
        // the second substep projects, so the rejected boundary follows 2*h.
        let saved = projection_fault(physics, proxy, joint, 1.00375);
        assert!(physics.bodies.set_linear_velocity(proxy, Vec3::X));
        physics.config.default_substeps = 4;
        (proxy, joint, saved)
    };
    let mut expected = app.world().resource::<PhysicsWorldResource>().0.clone();
    for step in 0..2 {
        effort(&mut expected, target, force(), Some(goal()));
        XpbdSolver::new().step(&mut expected, H, 1);
        assert_eq!(expected.joint_boundary_failure().is_some(), step == 1);
    }
    app.update();
    boundary_status(&app, is_gpu, 2);
    let actual = app.world().resource::<PhysicsWorldResource>();
    same_body(actual, &expected, target);
    same_body(actual, &expected, proxy);
    assert_eq!(actual.external_forces, expected.external_forces);
    assert_eq!(
        actual.joint_boundary_failure(),
        expected.joint_boundary_failure()
    );
    *app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .joints
        .get_mut(joint)
        .unwrap() = saved;
    app.update();
    boundary_status(&app, is_gpu, 0);
    let actual = app.world().resource::<PhysicsWorldResource>();
    same_body(actual, &expected, target);
    assert_eq!(actual.external_forces, expected.external_forces);
}

#[test]
fn cpu_new_boundary_failure_keeps_exact_two_substep_prefix_then_blocks_without_reapplication() {
    completed_prefix(None);
}

#[test]
fn real_gpu_new_boundary_failure_keeps_integrated_prefix_without_restoring_consumed_effort() {
    let Some(runtime) = gpu() else {
        return;
    };
    completed_prefix(Some(runtime));
}

fn rebound_members(runtime: Option<FieldRuntimeResource>) {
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
    let originals = entities.map(|e| handle(&app, e));
    let joint = connect(
        app.world_mut().resource_mut::<PhysicsWorldResource>(),
        originals,
    );
    app.world_mut()
        .resource_mut::<AssemblyRequestQueue>()
        .merge(entities);
    app.update();
    let proxy = handle(&app, entities[0]);
    assert_eq!(handle(&app, entities[1]), proxy);
    app.world_mut().insert(entities[0], (force(),));
    app.world_mut()
        .spawn(EcsGrabDrive::soft(entities[1], GrabGoal::Pose(goal())));
    if let Some(runtime) = runtime {
        app.world_mut().insert_resource(runtime);
    }
    {
        let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
        pending(physics, proxy, joint);
        physics.assemblies.add_body(proxy);
        physics.config.default_substeps = 4;
    }
    let mut expected = app.world().resource::<PhysicsWorldResource>().0.clone();
    expected.retry_joint_boundary().unwrap();
    let reports = expected.drain_assembly_split_reports();
    assert_eq!(reports.len(), 1);
    let restored = originals.map(|original| {
        reports[0]
            .members
            .iter()
            .find(|m| m.original == original)
            .unwrap()
            .current
    });
    for _ in 0..4 {
        effort(&mut expected, restored[0], force(), None);
        assert!(expected.apply_grab_drive(&GrabDrive::soft(restored[1], goal()), H));
        XpbdSolver::new().step(&mut expected, H, 1);
    }
    app.update();
    assert_eq!(entities.map(|e| handle(&app, e)), restored);
    let actual = app.world().resource::<PhysicsWorldResource>();
    for body in restored {
        same_body(actual, &expected, body);
    }
    assert!(!actual.bodies.contains(proxy));
    assert_eq!(actual.external_forces.pending(proxy), None);
    assert!(actual.external_forces.is_empty());
    assert!(actual.joint_boundary_failure().is_none());
    assert!(app
        .world()
        .resource::<AssemblyDiagnostics>()
        .issues
        .is_empty());
    assert!(app.world().resource::<GrabDiagnostics>().issues.is_empty());
    assert!(app
        .world()
        .resource::<FieldRuntimeDiagnostics>()
        .error
        .is_none());
    assert_eq!(
        app.world().resource::<PhysicsDiagnostics>().simulated_dt,
        DT
    );
    assert!(app
        .world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .drain_assembly_split_reports()
        .is_empty());
    // No stale authored pose/velocity may replay over the new handles next Sync.
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 0;
    app.update();
    assert_eq!(entities.map(|e| handle(&app, e)), restored);
    for body in restored {
        same_body(
            app.world().resource::<PhysicsWorldResource>(),
            &expected,
            body,
        );
    }
}

#[test]
fn cpu_repaired_boundary_rebinds_member_effort_and_grab_before_integration() {
    rebound_members(None);
}

#[test]
fn real_gpu_repaired_boundary_rebinds_members_before_checkpoint_and_prepare() {
    let Some(runtime) = gpu() else {
        return;
    };
    rebound_members(Some(runtime));
}
