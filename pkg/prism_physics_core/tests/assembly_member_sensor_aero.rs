//! Sensor and aerodynamic semantics of merged (welded) assembly members.
//!
//! A merged assembly collapses several bodies into one physical proxy. Two
//! member-level properties therefore have to be resolved explicitly instead of
//! silently inheriting one member's value:
//!
//! * **Sensors.** A proxy that is a trigger volume must stay a trigger volume:
//!   it receives events but no contact response and carries no mass, so it
//!   cannot enter the solver or island partitioning. Members whose sensor flags
//!   disagree are physically incoherent to weld and are rejected atomically.
//! * **Aerodynamics.** A welded body must present one aero model. Member
//!   reference areas add and member coefficients are area-weighted, then the
//!   reduction is evaluated by the ordinary aero path at the assembly centre of
//!   mass in the proxy frame.

use glam::Vec3;
use prism_physics_core::aero::{
    compute_aero_wrench, AeroAggregationError, AeroBodyConfig, AeroField, AeroSurface, WindField,
};
use prism_physics_core::collider::compound::CompoundLeafPolicy;
use prism_physics_core::collider::{CompoundChild, CompoundColliderError};
use prism_physics_core::events::PhysicsEvent;
use prism_physics_core::joint::{DistanceJoint, JointKind};
use prism_physics_core::snapshot::FullStateSnapshot;
use prism_physics_core::solver::{Solver, XpbdSolver};
use prism_physics_core::state::body::MassProperties;
use prism_physics_core::world::AssemblyWorldError;
use prism_physics_core::{BodyDesc, BodyHandle, ColliderShape, Isometry, PhysicsWorld};

const FRAME: u64 = 11;
const DT: f32 = 1.0 / 60.0;
const AIR_DENSITY: f32 = 1.225;

fn solid_desc(position: Vec3) -> BodyDesc {
    BodyDesc::dynamic_at(position).with_mass_properties(MassProperties {
        inv_mass: 1.0,
        inv_inertia: Vec3::ONE,
    })
}

/// Two unit-mass dynamic bodies two metres apart with a rigid distance weld.
fn welded_pair() -> (PhysicsWorld, BodyHandle, BodyHandle) {
    let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
    let a = world.spawn(solid_desc(-Vec3::X));
    let b = world.spawn(solid_desc(Vec3::X));
    world
        .connect_assembly(
            a,
            b,
            None,
            JointKind::Distance(DistanceJoint::rigid(2.0)),
            None,
        )
        .expect("weldable pair");
    (world, a, b)
}

fn aero_surface(area: f32, drag_normal: f32) -> AeroSurface {
    let mut surface = AeroSurface::new(Vec3::ZERO, Vec3::Y, Vec3::X, area);
    surface.drag_normal = drag_normal;
    surface
}

fn aero_config(area: f32, drag_normal: f32) -> AeroBodyConfig {
    AeroBodyConfig::default().with_surface(aero_surface(area, drag_normal))
}

fn world_hash(world: &PhysicsWorld) -> prism_physics_core::snapshot::world_hash::WorldHash {
    FullStateSnapshot::capture(FRAME, world)
        .state_hash()
        .expect("hashable world")
}

#[test]
fn all_sensor_members_merge_into_a_massless_sensor_proxy() {
    let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
    let sphere = world.shapes.insert(ColliderShape::Sphere { radius: 0.5 });
    let sensor = |position| solid_desc(position).with_collider(sphere).with_sensor(true);
    let a = world.spawn(sensor(Vec3::new(-0.3, 0.0, 0.0)));
    let b = world.spawn(sensor(Vec3::new(0.3, 0.0, 0.0)));
    world
        .connect_assembly(
            a,
            b,
            None,
            JointKind::Distance(DistanceJoint::rigid(0.6)),
            None,
        )
        .expect("weldable sensor pair");

    let proxy = world.merge_assembly(&[a, b]).expect("all-sensor merge");
    assert_eq!(world.bodies.is_sensor(proxy), Some(true));
    assert_eq!(
        world.bodies.mass_properties(proxy),
        Some(MassProperties::zero()),
        "a sensor proxy must not acquire inverse mass or inertia"
    );

    // A solid probe overlapping the trigger volume reports a trigger, not a
    // contact, and receives no impulse.
    let probe_shape = world.shapes.insert(ColliderShape::Sphere { radius: 0.2 });
    let probe = world.spawn(
        BodyDesc::dynamic_at(Vec3::ZERO)
            .with_collider(probe_shape)
            .with_linear_velocity(Vec3::X)
            .with_mass_properties(MassProperties {
                inv_mass: 1.0,
                inv_inertia: Vec3::ONE,
            }),
    );
    let events = world.drain_contact_events();
    assert!(
        events.iter().any(|event| matches!(
            event,
            PhysicsEvent::TriggerEntered { sensor, other } if *sensor == proxy && *other == probe
        )),
        "expected a trigger enter for the sensor proxy, got {events:?}"
    );
    assert!(
        events.iter().all(|event| !event.is_collision()),
        "a sensor proxy must never emit collision events, got {events:?}"
    );

    XpbdSolver::new().step(&mut world, DT, 1);
    let probe_velocity = world.bodies.linear_velocity(probe).expect("live probe");
    assert!(
        probe_velocity.distance(Vec3::X) <= 1.0e-5,
        "a sensor proxy must not receive contact impulses, got {probe_velocity:?}"
    );
    assert_eq!(
        world.bodies.linear_velocity(proxy),
        Some(Vec3::ZERO),
        "a sensor proxy must not be accelerated by the solver"
    );
    assert!(
        world.drain_contact_events().is_empty(),
        "a steady trigger overlap must not emit duplicate events"
    );

    // Snapshot round trip keeps sensordom and masslessness of the proxy.
    let snapshot = FullStateSnapshot::capture(FRAME, &world);
    let mut restored = PhysicsWorld::with_gravity(Vec3::ZERO);
    snapshot.restore_into(&mut restored);
    assert_eq!(restored.bodies.is_sensor(proxy), Some(true));
    assert_eq!(
        restored.bodies.mass_properties(proxy),
        Some(MassProperties::zero())
    );

    // Unmerging restores every member's authored sensor flag and mass.
    let members = world.split_assembly(proxy).expect("split");
    assert_eq!(members.len(), 2);
    for member in members {
        assert_eq!(world.bodies.is_sensor(member), Some(true));
        assert_eq!(
            world
                .bodies
                .mass_properties(member)
                .map(|props| props.inv_mass),
            Some(1.0)
        );
    }
}

#[test]
fn mixed_sensor_and_rigid_members_are_rejected_atomically() {
    let (mut world, a, b) = welded_pair();
    assert!(world.bodies.set_sensor(b, true));

    let before = world_hash(&world);
    let error = world
        .merge_assembly(&[a, b])
        .expect_err("a mixed sensor/rigid component cannot be welded");
    assert_eq!(
        error,
        AssemblyWorldError::MixedSensorMembers {
            sensor: b,
            rigid: a,
            sensor_members: 1,
        }
    );

    // The rejected merge must not have touched allocation, shapes, graph or
    // aero registrations: the full world hash is unchanged.
    assert_eq!(before, world_hash(&world));
    assert!(world.bodies.contains(a));
    assert!(world.bodies.contains(b));
    assert_eq!(world.bodies.is_sensor(b), Some(true));

    // Retrying with a coherent request succeeds.
    assert!(world.bodies.set_sensor(b, false));
    let proxy = world.merge_assembly(&[a, b]).expect("solid merge");
    assert_eq!(world.bodies.is_sensor(proxy), Some(false));
}

#[test]
fn leaf_policy_sensor_overrides_reach_the_proxy_and_stay_per_member() {
    let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
    let leaf = world.shapes.insert(ColliderShape::Sphere { radius: 0.5 });
    let compound = world
        .shapes
        .insert_compound(&[
            CompoundChild {
                collider: leaf,
                local_pose: Isometry::from_translation(Vec3::new(0.0, 0.5, 0.0)),
            },
            CompoundChild {
                collider: leaf,
                local_pose: Isometry::from_translation(Vec3::new(0.0, -0.5, 0.0)),
            },
        ])
        .expect("valid compound");
    let a = world.spawn(solid_desc(-Vec3::X).with_collider(compound));
    let b = world.spawn(solid_desc(Vec3::X).with_collider(leaf));
    world
        .connect_assembly(
            a,
            b,
            None,
            JointKind::Distance(DistanceJoint::rigid(2.0)),
            None,
        )
        .expect("weldable pair");

    let sensor = CompoundLeafPolicy {
        sensor: Some(true),
        ..CompoundLeafPolicy::default()
    };
    // One policy per expanded leaf: two leaves for `a`, one for `b`.
    let proxy = world
        .merge_assembly_with_leaf_policies(&[a, b], &[sensor, sensor, sensor])
        .expect("policy merge");
    assert_eq!(world.bodies.is_sensor(proxy), Some(true));
    assert_eq!(
        world.bodies.mass_properties(proxy),
        Some(MassProperties::zero())
    );

    // Policy overrides resolve the proxy; they do not rewrite member bodies.
    let members = world.split_assembly(proxy).expect("split");
    for member in members {
        assert_eq!(world.bodies.is_sensor(member), Some(false));
    }
}

#[test]
fn conflicting_sensor_overrides_on_one_member_are_rejected() {
    let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
    let leaf = world.shapes.insert(ColliderShape::Sphere { radius: 0.5 });
    let compound = world
        .shapes
        .insert_compound(&[
            CompoundChild {
                collider: leaf,
                local_pose: Isometry::from_translation(Vec3::new(0.0, 0.5, 0.0)),
            },
            CompoundChild {
                collider: leaf,
                local_pose: Isometry::from_translation(Vec3::new(0.0, -0.5, 0.0)),
            },
        ])
        .expect("valid compound");
    let a = world.spawn(solid_desc(-Vec3::X).with_collider(compound));
    let b = world.spawn(solid_desc(Vec3::X).with_collider(leaf));
    world
        .connect_assembly(
            a,
            b,
            None,
            JointKind::Distance(DistanceJoint::rigid(2.0)),
            None,
        )
        .expect("weldable pair");

    let on = CompoundLeafPolicy {
        sensor: Some(true),
        ..CompoundLeafPolicy::default()
    };
    let off = CompoundLeafPolicy {
        sensor: Some(false),
        ..CompoundLeafPolicy::default()
    };
    let before = world_hash(&world);
    let error = world
        .merge_assembly_with_leaf_policies(&[a, b], &[on, off, on])
        .expect_err("leaves of one member must agree on sensordom");
    assert_eq!(
        error,
        AssemblyWorldError::ConflictingSensorLeaves { member: a }
    );
    assert_eq!(before, world_hash(&world));
}

#[test]
fn registered_leaf_sensor_overrides_resolve_a_plain_merge() {
    let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
    let leaf = world.shapes.insert(ColliderShape::Sphere { radius: 0.5 });
    let sensor = CompoundLeafPolicy {
        sensor: Some(true),
        ..CompoundLeafPolicy::default()
    };
    let compound = world
        .shapes
        .insert_compound_with_policies(
            &[
                CompoundChild {
                    collider: leaf,
                    local_pose: Isometry::from_translation(Vec3::new(0.0, 0.5, 0.0)),
                },
                CompoundChild {
                    collider: leaf,
                    local_pose: Isometry::from_translation(Vec3::new(0.0, -0.5, 0.0)),
                },
            ],
            &[sensor, sensor],
        )
        .expect("agreeing sensor leaves");
    // `a`'s body flag stays solid; its registered leaves declare the trigger.
    let a = world.spawn(solid_desc(-Vec3::X).with_collider(compound));
    let b = world.spawn(solid_desc(Vec3::X).with_collider(leaf).with_sensor(true));
    world
        .connect_assembly(
            a,
            b,
            None,
            JointKind::Distance(DistanceJoint::rigid(2.0)),
            None,
        )
        .expect("weldable pair");

    // Without explicit policies the registered leaf overrides decide, so the
    // component is coherently all-sensor even though `a`'s flag is solid.
    let proxy = world.merge_assembly(&[a, b]).expect("all-sensor merge");
    assert_eq!(world.bodies.is_sensor(proxy), Some(true));
    assert_eq!(
        world.bodies.mass_properties(proxy),
        Some(MassProperties::zero())
    );

    // Member bodies keep their authored flags: the override described the weld.
    let members = world.split_assembly(proxy).expect("split");
    assert_eq!(world.bodies.is_sensor(members[0]), Some(false));
    assert_eq!(world.bodies.is_sensor(members[1]), Some(true));
}

#[test]
fn disagreeing_sensor_leaves_cannot_be_registered() {
    let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
    let leaf = world.shapes.insert(ColliderShape::Sphere { radius: 0.5 });
    let on = CompoundLeafPolicy {
        sensor: Some(true),
        ..CompoundLeafPolicy::default()
    };
    let off = CompoundLeafPolicy {
        sensor: Some(false),
        ..CompoundLeafPolicy::default()
    };
    let children = [
        CompoundChild {
            collider: leaf,
            local_pose: Isometry::from_translation(Vec3::new(0.0, 0.5, 0.0)),
        },
        CompoundChild {
            collider: leaf,
            local_pose: Isometry::from_translation(Vec3::new(0.0, -0.5, 0.0)),
        },
    ];
    assert_eq!(
        world
            .shapes
            .insert_compound_with_policies(&children, &[on, off]),
        Err(CompoundColliderError::InvalidPolicy),
        "a compound bound to one body cannot mix sensor and solid leaves"
    );
}

#[test]
fn merged_aero_sums_member_areas_under_a_fixed_wind() {
    let (mut world, a, b) = welded_pair();
    // Identical coefficients: the welded model must reduce to the sum of the
    // member areas, applied at the assembly centre of mass.
    let config = aero_config(2.0, 1.0);
    world
        .register_aero_body(a, config.clone())
        .expect("live member");
    world.register_aero_body(b, config).expect("live member");

    let wind = Vec3::new(6.0, 9.0, 0.0); // ~56° incidence, drag and lift both live
    world.set_aero_field(WindField::new(wind));
    let member_a = world.sample_aero_body(a, 0.0).expect("registered member");
    let member_b = world.sample_aero_body(b, 0.0).expect("registered member");

    let proxy = world.merge_assembly(&[a, b]).expect("solid merge");
    assert!(
        world.aero_body(a).is_none() && world.aero_body(b).is_none(),
        "member registrations must be absorbed by the proxy"
    );
    let merged = world
        .sample_aero_body(proxy, 0.0)
        .expect("registered proxy");

    // One shared evaluator: an explicit reference config with the summed area
    // (2 + 2) and the (identical) member coefficient must produce the same
    // wrench.
    let reference = aero_config(4.0, 1.0);
    let expected = compute_aero_wrench(
        &merged.state,
        &reference.surfaces,
        &reference.thrusters,
        &reference.buoyancy,
        &world.aero_field,
        &reference.model,
        0.0,
    );
    let scale = expected.force.length().max(1.0) * 1.0e-4;
    assert!(
        (merged.wrench.force - expected.force).length() <= scale,
        "merged drag/lift must equal the summed-area reference: {:?} vs {:?}",
        merged.wrench.force,
        expected.force
    );
    assert!((merged.wrench.torque - expected.torque).length() <= scale);

    // Additivity: with identical coefficients the aggregate is the sum of the
    // independent member wrenches, evaluated at the assembly centre of mass.
    let sum = member_a.wrench.force + member_b.wrench.force;
    assert!(
        (merged.wrench.force - sum).length() <= scale,
        "merged force must be the sum of member forces: {:?} vs {:?}",
        merged.wrench.force,
        sum
    );
}

#[test]
fn merged_aero_weights_member_coefficients_by_area() {
    let (mut world, a, b) = welded_pair();
    world
        .register_aero_body(a, aero_config(2.0, 1.0))
        .expect("live member");
    world
        .register_aero_body(b, aero_config(4.0, 0.5))
        .expect("live member");
    world.set_aero_field(WindField::new(Vec3::new(0.0, 10.0, 0.0)));

    let proxy = world.merge_assembly(&[a, b]).expect("solid merge");
    let merged = world
        .sample_aero_body(proxy, 0.0)
        .expect("registered proxy");

    // Drag along the surface normal: q * A * drag_normal with
    // drag_normal = (2*1.0 + 4*0.5) / 6 = 4/6 and A = 6.
    let q = 0.5 * AIR_DENSITY * 10.0 * 10.0;
    let expected = q * (2.0 * 1.0 + 4.0 * 0.5);
    assert!(
        (merged.wrench.force.length() - expected).abs() <= expected * 1.0e-5,
        "area-weighted drag magnitude: {:?} vs {expected}",
        merged.wrench.force
    );
    assert!((merged.wrench.force.x.abs()) <= expected * 1.0e-6);
    assert!((merged.wrench.force.z.abs()) <= expected * 1.0e-6);
    // Force is applied at the centre of mass, so it cannot create torque.
    assert!(merged.wrench.torque.length() <= expected * 1.0e-6);

    // Snapshot round trip keeps the welded model and the recoverable member
    // models, so a restored world still unmerges to independent aero.
    let snapshot = FullStateSnapshot::capture(FRAME, &world);
    let mut restored_world = PhysicsWorld::with_gravity(Vec3::ZERO);
    snapshot.restore_into(&mut restored_world);
    assert_eq!(
        restored_world.aero_body(proxy),
        world.aero_body(proxy),
        "a restored world keeps the welded aero model"
    );
    let restored_members = restored_world
        .split_assembly(proxy)
        .expect("restored split");
    assert_eq!(
        restored_world.aero_body(restored_members[0]),
        Some(&aero_config(2.0, 1.0))
    );
    assert_eq!(
        restored_world.aero_body(restored_members[1]),
        Some(&aero_config(4.0, 0.5))
    );

    // Unmerge restores each member's own independent aero model.
    let members = world.split_assembly(proxy).expect("split");
    assert!(world.aero_body(proxy).is_none());
    assert_eq!(world.aero_body(members[0]), Some(&aero_config(2.0, 1.0)));
    assert_eq!(world.aero_body(members[1]), Some(&aero_config(4.0, 0.5)));
    let restored_a = world
        .sample_aero_body(members[0], 0.0)
        .expect("restored member");
    let q_area = 0.5 * AIR_DENSITY * 100.0 * 2.0 * 1.0;
    assert!(
        (restored_a.wrench.force.length() - q_area).abs() <= q_area * 1.0e-5,
        "an unmerged member keeps its own area and coefficient"
    );
}

#[test]
fn invalid_member_aero_rejects_the_whole_merge_atomically() {
    let (mut world, a, b) = welded_pair();
    world
        .register_aero_body(a, aero_config(2.0, 1.0))
        .expect("live member");
    let mut broken = aero_config(4.0, 0.5);
    broken.surfaces[0].area = -1.0;
    world.register_aero_body(b, broken).expect("live member");

    let before = world_hash(&world);
    let error = world
        .merge_assembly(&[a, b])
        .expect_err("invalid member aero must fail the merge");
    assert_eq!(
        error,
        AssemblyWorldError::Aero(AeroAggregationError::NegativeValue {
            member: b,
            field: AeroField::Area,
        })
    );
    assert_eq!(before, world_hash(&world));
    assert!(world.aero_body(a).is_some());

    // Repaired member aero merges cleanly.
    world
        .register_aero_body(b, aero_config(4.0, 0.5))
        .expect("live member");
    let proxy = world.merge_assembly(&[a, b]).expect("repaired merge");
    assert!(world.aero_body(proxy).is_some());
}

#[test]
fn merge_mass_inertia_and_com_are_invariant_to_aero_and_sensor_paths() {
    let merged_mass = |aero: bool, sensor: bool| {
        let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
        let desc = |position| {
            let desc = solid_desc(position);
            if sensor {
                desc.with_sensor(true)
            } else {
                desc
            }
        };
        let a = world.spawn(desc(-Vec3::X));
        let b = world.spawn(desc(Vec3::X));
        world
            .connect_assembly(
                a,
                b,
                None,
                JointKind::Distance(DistanceJoint::rigid(2.0)),
                None,
            )
            .expect("weldable pair");
        if aero {
            let config = aero_config(3.0, 1.0);
            world
                .register_aero_body(a, config.clone())
                .expect("live member");
            world.register_aero_body(b, config).expect("live member");
        }
        let proxy = world.merge_assembly(&[a, b]).expect("merge");
        (
            world.bodies.mass_properties(proxy).expect("live proxy"),
            world.bodies.position(proxy).expect("live proxy"),
        )
    };

    let (plain, plain_com) = merged_mass(false, false);
    assert!((plain.inv_mass - 0.5).abs() <= 1.0e-6);
    assert!(plain_com.distance(Vec3::ZERO) <= 1.0e-6);

    let (with_aero, aero_com) = merged_mass(true, false);
    assert_eq!(
        plain, with_aero,
        "aero registration must not change assembly mass or inertia"
    );
    assert_eq!(plain_com, aero_com);

    let (with_sensor, sensor_com) = merged_mass(false, true);
    assert_eq!(
        with_sensor,
        MassProperties::zero(),
        "a sensor proxy must not acquire mass properties"
    );
    assert_eq!(
        sensor_com, plain_com,
        "sensordom must not move the centre of mass"
    );
}
