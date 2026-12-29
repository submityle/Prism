//! Scene validation for the resident rigid world, exercised without a device.
//!
//! Every rejection the constructor can produce on the host is pinned here, so a
//! caller learns about an unsupported scene before paying for adapter setup and
//! so the documented support matrix cannot silently widen or narrow.


#![expect(
    clippy::print_stdout,
    reason = "this test is a measurement harness: it prints the numbers the operator audits"
)]

use glam::{Quat, Vec3};
use prism_physics_gpu::rigid::resident::{
    ResidentBody, ResidentRigidError, ResidentWorldConfig, validate_scene,
};

/// A dynamic sphere at height `y`.
fn sphere(y: f32) -> ResidentBody {
    ResidentBody::solid_sphere(Vec3::new(0.0, y, 0.0), 0.5, 1000.0)
}

/// The default ground.
fn ground() -> ResidentBody {
    ResidentBody::halfspace(Vec3::Y, 0.0)
}

/// A dynamic box.
fn boxed(y: f32) -> ResidentBody {
    ResidentBody::solid_box(
        Vec3::new(0.0, y, 0.0),
        Quat::IDENTITY,
        Vec3::splat(0.5),
        1000.0,
    )
}

#[test]
fn a_lone_body_is_rejected() {
    let error = validate_scene(&[ground()], ResidentWorldConfig::default())
        .expect_err("a hierarchy needs two primitives");
    assert!(
        matches!(error, ResidentRigidError::TooFewBodies { bodies: 1 }),
        "unexpected error {error}"
    );
}

#[test]
fn an_empty_scene_is_rejected() {
    let error = validate_scene(&[], ResidentWorldConfig::default())
        .expect_err("an empty scene has nothing to step");
    assert!(matches!(error, ResidentRigidError::TooFewBodies { bodies: 0 }));
}

#[test]
fn spheres_over_a_halfspace_are_supported() {
    validate_scene(&[sphere(2.0), sphere(4.0), ground()], ResidentWorldConfig::default())
        .expect("sphere/sphere and sphere/halfspace both have exact kernels");
}

#[test]
fn a_single_box_over_a_halfspace_is_supported() {
    // One box of a kind must not be compared against itself: a body never pairs
    // with its own kind unless a second body of that kind exists.
    validate_scene(&[boxed(2.0), ground()], ResidentWorldConfig::default())
        .expect("box/halfspace has an exact manifold kernel");
}

#[test]
fn a_box_mixed_with_a_sphere_is_supported() {
    validate_scene(&[sphere(2.0), boxed(2.0), ground()], ResidentWorldConfig::default())
        .expect("sphere/box resolves through the closest-point kernel");
}

#[test]
fn two_boxes_are_supported() {
    validate_scene(&[boxed(2.0), boxed(4.0), ground()], ResidentWorldConfig::default())
        .expect("box/box resolves through the clipped-face kernel");
}

#[test]
fn two_halfspaces_are_rejected() {
    // The last unsupported pair: the broad phase never emits it and there is no
    // bounded contact patch between two infinite planes.
    let error = validate_scene(
        &[ResidentBody::halfspace(Vec3::Y, 0.0), ResidentBody::halfspace(Vec3::NEG_Y, 0.0)],
        ResidentWorldConfig::default(),
    )
    .expect_err("halfspace/halfspace has no resident kernel");
    match error {
        ResidentRigidError::UnsupportedPair { a, b } => {
            println!("rejected pair {a}/{b}");
            assert_eq!(a, b, "the rejection names the same kind twice");
        }
        other => panic!("unexpected error {other}"),
    }
}

#[test]
fn a_non_positive_time_step_is_rejected() {
    let config = ResidentWorldConfig {
        time_step: 0.0,
        ..ResidentWorldConfig::default()
    };
    let error = validate_scene(&[sphere(2.0), ground()], config)
        .expect_err("a zero time step cannot advance anything");
    assert!(matches!(error, ResidentRigidError::InvalidInput { .. }));
}

#[test]
fn a_non_finite_time_step_is_rejected() {
    let config = ResidentWorldConfig {
        time_step: f32::NAN,
        ..ResidentWorldConfig::default()
    };
    assert!(matches!(
        validate_scene(&[sphere(2.0), ground()], config),
        Err(ResidentRigidError::InvalidInput { .. })
    ));
}

#[test]
fn zero_substeps_are_rejected() {
    let config = ResidentWorldConfig {
        substeps: 0,
        ..ResidentWorldConfig::default()
    };
    assert!(matches!(
        validate_scene(&[sphere(2.0), ground()], config),
        Err(ResidentRigidError::InvalidInput { .. })
    ));
}

#[test]
fn a_contact_stiffness_beyond_the_stable_limit_is_rejected() {
    // A hertz above half the substep rate cannot be integrated by the soft
    // constraint without blowing up, so it is a construction error.
    let config = ResidentWorldConfig {
        contact_hertz: 600.0,
        ..ResidentWorldConfig::default()
    };
    let error = validate_scene(&[sphere(2.0), ground()], config)
        .expect_err("600 Hz cannot be integrated at a 1/240 s substep");
    assert!(matches!(error, ResidentRigidError::InvalidInput { .. }));
}

#[test]
fn a_movable_halfspace_is_rejected() {
    // Defensive: no constructor produces one, but the kernel assumes a
    // halfspace is immovable, so a hand-built body must not slip through.
    let mut body = ground();
    body.inverse_mass = 1.0;
    assert!(matches!(
        validate_scene(&[sphere(2.0), body], ResidentWorldConfig::default()),
        Err(ResidentRigidError::InvalidInput { .. })
    ));
}

#[test]
fn a_degenerate_quaternion_is_rejected() {
    let mut body = sphere(2.0);
    body.orientation = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    assert!(matches!(
        validate_scene(&[body, ground()], ResidentWorldConfig::default()),
        Err(ResidentRigidError::InvalidInput { .. })
    ));
}

#[test]
fn a_negative_friction_is_rejected() {
    let body = sphere(2.0).with_friction(-1.0);
    assert!(matches!(
        validate_scene(&[body, ground()], ResidentWorldConfig::default()),
        Err(ResidentRigidError::InvalidInput { .. })
    ));
}

#[test]
fn an_out_of_range_restitution_is_rejected() {
    let body = sphere(2.0).with_restitution(1.5);
    assert!(matches!(
        validate_scene(&[body, ground()], ResidentWorldConfig::default()),
        Err(ResidentRigidError::InvalidInput { .. })
    ));
}

#[test]
fn a_negative_radius_is_rejected() {
    let body = ResidentBody::sphere(Vec3::new(0.0, 2.0, 0.0), -0.5, 1.0, 1.0);
    assert!(matches!(
        validate_scene(&[body, ground()], ResidentWorldConfig::default()),
        Err(ResidentRigidError::InvalidInput { .. })
    ));
}

#[test]
fn a_zero_pair_capacity_is_rejected() {
    let config = ResidentWorldConfig {
        pair_capacity: Some(0),
        ..ResidentWorldConfig::default()
    };
    assert!(matches!(
        validate_scene(&[sphere(2.0), ground()], config),
        Err(ResidentRigidError::InvalidInput { .. })
    ));
}

#[test]
fn the_support_matrix_matches_the_documented_one() {
    // Every unordered pair of dynamic kinds, over a ground, against the matrix
    // the module docs promise: every combination of sphere, box and halfspace
    // except halfspace/halfspace.
    let cases = [
        (sphere(2.0), sphere(4.0), true, "sphere/sphere"),
        (boxed(2.0), boxed(4.0), true, "box/box"),
        (sphere(2.0), boxed(2.0), true, "sphere/box"),
        (sphere(2.0), ground(), true, "sphere/halfspace"),
        (boxed(2.0), ground(), true, "box/halfspace"),
    ];
    for (a, b, supported, label) in cases {
        let accepted = validate_scene(&[a, b], ResidentWorldConfig::default()).is_ok();
        assert_eq!(accepted, supported, "{label} should be supported={supported}");
        println!("{label}: accepted={accepted}");
    }
}
