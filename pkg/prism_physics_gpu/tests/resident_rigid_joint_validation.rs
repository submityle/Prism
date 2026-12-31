//! Joint authoring rejection for the resident rigid world, exercised without a
//! device.
//!
//! Every joint rejection the constructor can produce on the host is pinned here,
//! so a caller learns about a bad articulation before paying for adapter setup
//! and so the documented joint domain cannot silently widen. The positive cases
//! matter as much as the negative ones: they are what "authored at construction"
//! means, and they keep a future tightening of the checks from rejecting scenes
//! that were always legal.

#![expect(
    clippy::print_stdout,
    reason = "this test is a measurement harness: it prints the numbers the operator audits"
)]

use glam::Vec3;
use prism_physics_gpu::rigid::resident::{
    ResidentBody, ResidentJoint, ResidentJointMotor, ResidentRigidError, ResidentWorldConfig,
    validate_scene_with_joints,
};

/// The default ground, an immovable halfspace.
fn ground() -> ResidentBody {
    ResidentBody::halfspace(Vec3::Y, 0.0)
}

/// A dynamic sphere at `(x, 1, 0)`.
fn sphere(x: f32) -> ResidentBody {
    ResidentBody::solid_sphere(Vec3::new(x, 1.0, 0.0), 0.5, 1000.0)
}

/// A ball joint between two bodies with anchors at their centres.
fn ball(body_a: u32, body_b: u32) -> ResidentJoint {
    ResidentJoint::Ball {
        body_a,
        body_b,
        anchor_a: Vec3::ZERO,
        anchor_b: Vec3::ZERO,
        cone_limit: None,
    }
}

/// The default configuration with joint headroom for `joints` joints.
fn config_with_joints(joints: u32) -> ResidentWorldConfig {
    ResidentWorldConfig {
        joint_capacity: joints,
        ..ResidentWorldConfig::default()
    }
}

#[test]
fn the_default_capacity_rejects_every_joint() {
    // The feature is off by default, and "off" must be a typed rejection rather
    // than a silently dropped articulation.
    let error = validate_scene_with_joints(
        &[sphere(0.0), sphere(1.0), ground()],
        &[ball(0, 1)],
        ResidentWorldConfig::default(),
    )
    .expect_err("the default capacity is zero joints");
    assert!(
        matches!(
            error,
            ResidentRigidError::JointCapacityExceeded {
                joints: 1,
                capacity: 0
            }
        ),
        "unexpected error {error}"
    );
}

#[test]
fn a_capacity_short_of_the_authored_list_is_rejected() {
    let error = validate_scene_with_joints(
        &[sphere(0.0), sphere(1.0), sphere(2.0), ground()],
        &[ball(0, 1), ball(1, 2)],
        config_with_joints(1),
    )
    .expect_err("two joints do not fit in a capacity of one");
    assert!(
        matches!(
            error,
            ResidentRigidError::JointCapacityExceeded {
                joints: 2,
                capacity: 1
            }
        ),
        "unexpected error {error}"
    );
    println!("capacity rejection: {error}");
}

#[test]
fn a_joint_naming_a_body_outside_the_scene_is_rejected() {
    let error = validate_scene_with_joints(
        &[sphere(0.0), sphere(1.0), ground()],
        &[ball(0, 7)],
        config_with_joints(1),
    )
    .expect_err("body 7 does not exist");
    assert!(
        matches!(
            error,
            ResidentRigidError::JointBodyOutOfRange {
                joint: 0,
                body: 7,
                bodies: 3
            }
        ),
        "unexpected error {error}"
    );
}

#[test]
fn a_joint_between_two_immovable_bodies_is_rejected() {
    // An immovable joint constrains nothing, so it is an authoring mistake the
    // solver must not be asked to iterate on.
    let error = validate_scene_with_joints(
        &[
            ground(),
            ResidentBody::static_sphere(Vec3::new(0.0, 2.0, 0.0), 0.5),
            sphere(0.0),
        ],
        &[ball(0, 1)],
        config_with_joints(1),
    )
    .expect_err("two static bodies cannot be jointed");
    assert!(
        matches!(
            error,
            ResidentRigidError::JointBetweenStaticBodies {
                joint: 0,
                body_a: 0,
                body_b: 1
            }
        ),
        "unexpected error {error}"
    );
}

#[test]
fn a_joint_to_the_ground_is_accepted() {
    // The useful case: a dynamic body pinned to the world.
    validate_scene_with_joints(
        &[sphere(0.0), ground()],
        &[ball(0, 1)],
        config_with_joints(1),
    )
    .expect("a ball joint to an immovable body is a legal articulation");
}

#[test]
fn a_revolute_axis_with_no_direction_is_rejected() {
    let error = validate_scene_with_joints(
        &[sphere(0.0), sphere(1.0), ground()],
        &[ResidentJoint::Revolute {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            axis: Vec3::ZERO,
            limit: None,
            motor: None,
        }],
        config_with_joints(1),
    )
    .expect_err("a zero axis has no hinge direction");
    assert!(
        matches!(error, ResidentRigidError::DegenerateJointAxis { joint: 0 }),
        "unexpected error {error}"
    );
}

#[test]
fn a_non_finite_revolute_axis_is_rejected() {
    let error = validate_scene_with_joints(
        &[sphere(0.0), sphere(1.0), ground()],
        &[ResidentJoint::Revolute {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            axis: Vec3::new(f32::NAN, 0.0, 0.0),
            limit: None,
            motor: None,
        }],
        config_with_joints(1),
    )
    .expect_err("a NaN axis cannot be normalised");
    assert!(
        matches!(error, ResidentRigidError::DegenerateJointAxis { joint: 0 }),
        "unexpected error {error}"
    );
}

#[test]
fn a_non_finite_anchor_is_rejected() {
    for anchor_a in [Vec3::new(f32::INFINITY, 0.0, 0.0), Vec3::splat(f32::NAN)] {
        let error = validate_scene_with_joints(
            &[sphere(0.0), sphere(1.0), ground()],
            &[ResidentJoint::Ball {
                body_a: 0,
                body_b: 1,
                anchor_a,
                anchor_b: Vec3::ZERO,
                cone_limit: None,
            }],
            config_with_joints(1),
        )
        .expect_err("a non-finite anchor would poison the solve");
        assert!(
            matches!(
                error,
                ResidentRigidError::JointInvalid {
                    joint: 0,
                    what: "joint anchor on body a",
                    ..
                }
            ),
            "unexpected error {error} for anchor {anchor_a}"
        );
    }
}

#[test]
fn a_ball_cone_limit_outside_zero_to_pi_is_rejected() {
    for cone in [-0.1, 3.5, f32::NAN] {
        let error = validate_scene_with_joints(
            &[sphere(0.0), sphere(1.0), ground()],
            &[ResidentJoint::Ball {
                body_a: 0,
                body_b: 1,
                anchor_a: Vec3::ZERO,
                anchor_b: Vec3::ZERO,
                cone_limit: Some(cone),
            }],
            config_with_joints(1),
        )
        .expect_err("a cone half-angle is measured in radians, [0, PI]");
        assert!(
            matches!(
                error,
                ResidentRigidError::JointInvalid {
                    joint: 0,
                    what: "ball cone limit",
                    ..
                }
            ),
            "unexpected error {error} for cone {cone}"
        );
    }
}

#[test]
fn a_ball_cone_limit_at_the_extremes_is_accepted() {
    // Zero is a locked ball joint and PI is no limit at all; both are legal and
    // the solver is expected to handle them, so neither may be rejected.
    for cone in [0.0, core::f32::consts::PI] {
        validate_scene_with_joints(
            &[sphere(0.0), sphere(1.0), ground()],
            &[ResidentJoint::Ball {
                body_a: 0,
                body_b: 1,
                anchor_a: Vec3::ZERO,
                anchor_b: Vec3::ZERO,
                cone_limit: Some(cone),
            }],
            config_with_joints(1),
        )
        .expect("the closed cone interval is legal");
    }
}

#[test]
fn a_revolute_limit_with_lower_above_upper_is_rejected() {
    let error = validate_scene_with_joints(
        &[sphere(0.0), sphere(1.0), ground()],
        &[ResidentJoint::Revolute {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            axis: Vec3::Y,
            limit: Some((0.75, -0.75)),
            motor: None,
        }],
        config_with_joints(1),
    )
    .expect_err("an inverted stop interval is empty");
    assert!(
        matches!(
            error,
            ResidentRigidError::JointInvalid {
                joint: 0,
                what: "revolute limit",
                ..
            }
        ),
        "unexpected error {error}"
    );
}

#[test]
fn a_revolute_limit_spanning_more_than_a_turn_is_rejected() {
    // A span over one turn means the lower stop is unreachable: the hinge would
    // wrap past it and the limit would never engage, which is a silent no-op.
    let error = validate_scene_with_joints(
        &[sphere(0.0), sphere(1.0), ground()],
        &[ResidentJoint::Revolute {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            axis: Vec3::Y,
            limit: Some((-1.0, 6.0)),
            motor: None,
        }],
        config_with_joints(1),
    )
    .expect_err("a limit wider than one turn is ambiguous");
    assert!(
        matches!(
            error,
            ResidentRigidError::JointInvalid {
                joint: 0,
                what: "revolute limit",
                ..
            }
        ),
        "unexpected error {error}"
    );
}

#[test]
fn a_revolute_limit_with_non_finite_stops_is_rejected() {
    for limit in [
        (f32::NEG_INFINITY, 0.0),
        (0.0, f32::INFINITY),
        (f32::NAN, f32::NAN),
    ] {
        let error = validate_scene_with_joints(
            &[sphere(0.0), sphere(1.0), ground()],
            &[ResidentJoint::Revolute {
                body_a: 0,
                body_b: 1,
                anchor_a: Vec3::ZERO,
                anchor_b: Vec3::ZERO,
                axis: Vec3::Y,
                limit: Some(limit),
                motor: None,
            }],
            config_with_joints(1),
        )
        .expect_err("a non-finite stop cannot be compared against a hinge angle");
        assert!(
            matches!(
                error,
                ResidentRigidError::JointInvalid {
                    joint: 0,
                    what: "revolute limit",
                    ..
                }
            ),
            "unexpected error {error} for limit {limit:?}"
        );
    }
}

#[test]
fn a_motor_with_a_non_finite_target_or_negative_effort_is_rejected() {
    for motor in [
        ResidentJointMotor {
            target_velocity: f32::NAN,
            max_effort: 1.0,
        },
        ResidentJointMotor {
            target_velocity: 1.0,
            max_effort: -1.0,
        },
        ResidentJointMotor {
            target_velocity: 1.0,
            max_effort: f32::INFINITY,
        },
    ] {
        let error = validate_scene_with_joints(
            &[sphere(0.0), sphere(1.0), ground()],
            &[ResidentJoint::Revolute {
                body_a: 0,
                body_b: 1,
                anchor_a: Vec3::ZERO,
                anchor_b: Vec3::ZERO,
                axis: Vec3::Y,
                limit: None,
                motor: Some(motor),
            }],
            config_with_joints(1),
        )
        .expect_err("a motor must have a finite target and a finite effort cap");
        assert!(
            matches!(
                error,
                ResidentRigidError::JointInvalid { joint: 0, what, .. }
                    if what.starts_with("motor")
            ),
            "unexpected error {error} for motor {motor:?}"
        );
    }
}

#[test]
fn a_zero_effort_motor_is_accepted() {
    // A motor that cannot exert torque is a legal (if useless) authoring, and it
    // is exactly the configuration a "brake until commanded" test needs.
    validate_scene_with_joints(
        &[sphere(0.0), sphere(1.0), ground()],
        &[ResidentJoint::Revolute {
            body_a: 0,
            body_b: 1,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            axis: Vec3::Y,
            limit: None,
            motor: Some(ResidentJointMotor {
                target_velocity: 0.0,
                max_effort: 0.0,
            }),
        }],
        config_with_joints(1),
    )
    .expect("zero effort is a legal cap");
}

#[test]
fn a_full_ball_and_revolute_pair_is_accepted() {
    // The happy path over three dynamic bodies and a ground, with both kinds and
    // every optional feature populated at once.
    validate_scene_with_joints(
        &[sphere(0.0), sphere(1.0), sphere(2.0), ground()],
        &[
            ResidentJoint::Ball {
                body_a: 0,
                body_b: 1,
                anchor_a: Vec3::new(0.5, 0.0, 0.0),
                anchor_b: Vec3::new(-0.5, 0.0, 0.0),
                cone_limit: Some(0.75),
            },
            ResidentJoint::Revolute {
                body_a: 1,
                body_b: 2,
                anchor_a: Vec3::new(0.5, 0.0, 0.0),
                anchor_b: Vec3::new(-0.5, 0.0, 0.0),
                axis: Vec3::Z,
                limit: Some((-1.5, 1.5)),
                motor: Some(ResidentJointMotor {
                    target_velocity: 4.0,
                    max_effort: 25.0,
                }),
            },
        ],
        config_with_joints(2),
    )
    .expect("a ball and a revolute joint over a ground are a supported scene");
}

#[test]
fn a_joint_capacity_above_the_indirect_range_is_rejected() {
    // 65_535 * 64 is one 16-byte argument block's worth of workgroups; a larger
    // capacity would silently truncate every joint dispatch.
    let config = ResidentWorldConfig {
        joint_capacity: 65_535 * 64 + 1,
        ..ResidentWorldConfig::default()
    };
    let error = validate_scene_with_joints(&[sphere(0.0), ground()], &[], config)
        .expect_err("a capacity the indirect block cannot express is a config error");
    assert!(
        matches!(
            error,
            ResidentRigidError::InvalidInput {
                what: "joint capacity",
                ..
            }
        ),
        "unexpected error {error}"
    );
}

#[test]
fn the_base_scene_checks_still_run() {
    // The joint entry point must not become a way to bypass body validation.
    let error = validate_scene_with_joints(&[ground()], &[], config_with_joints(0))
        .expect_err("one body is not a scene, joints or not");
    assert!(
        matches!(error, ResidentRigidError::TooFewBodies { bodies: 1 }),
        "unexpected error {error}"
    );
}
