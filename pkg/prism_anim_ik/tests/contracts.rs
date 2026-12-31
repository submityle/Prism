//! Cross-module contract tests for the procedural post chain.
//!
//! These exercise the composition the design prescribes (§9.2): `TwoBoneIk` on
//! the limb, then `FootPlacement` for the planted contact, then a re-solve so
//! the translated ankle does not leave the leg stretched. Unit-level behaviour
//! lives beside each module; this file checks the seams.
//!
//! Run with `--nocapture` to see the measured solver errors.

#![allow(
    clippy::print_stdout,
    reason = "acceptance harness prints the measured solver errors"
)]

use prism_anim_core::{Joint, JointIndex, JointTransform, Pose, Skeleton, Tick};
use prism_anim_ik::{
    Aim, BendLimit, ContactKind, ContactMarker, ContactState, FlatGround, FootPlacement,
    FootPlacementConfig, LimbLengths, ModelSpace, TwoBoneIk,
};
use prism_math::{Quat, Vec3};

const ANKLE: JointIndex = JointIndex::new(2);
const THIGH: JointIndex = JointIndex::new(1);
const HIPS: JointIndex = JointIndex::new(0);

fn leg_skeleton() -> Skeleton {
    let joints = vec![
        Joint::new(None, "hips", JointTransform::IDENTITY),
        Joint::new(
            Some(HIPS),
            "knee",
            JointTransform::from_parts(Vec3::new(0.0, -0.44, 0.0), Quat::IDENTITY, Vec3::ONE),
        ),
        Joint::new(
            Some(THIGH),
            "ankle",
            JointTransform::from_parts(Vec3::new(0.0, -0.44, 0.0), Quat::IDENTITY, Vec3::ONE),
        ),
    ];
    match Skeleton::new(joints) {
        Ok(skeleton) => skeleton,
        Err(error) => panic!("leg skeleton rejected: {error:?}"),
    }
}

fn plant_marker(joint: JointIndex) -> ContactMarker {
    match ContactMarker::new(joint, Tick::ZERO, Tick::from_seconds(1.0), ContactKind::Plant) {
        Ok(marker) => marker,
        Err(error) => panic!("valid marker rejected: {error:?}"),
    }
}

#[test]
fn full_leg_chain_plant_resolve() {
    let skeleton = leg_skeleton();
    let mut pose = Pose::from_skeleton(&skeleton);
    let solver = TwoBoneIk::new()
        .with_bend_limit(BendLimit::new(0.0, 2.6).unwrap());
    let foot = FootPlacement::new(FootPlacementConfig::default())
        .unwrap()
        .with_toe_offset(Vec3::new(0.0, -0.08, 0.05))
        .unwrap();

    let target = Vec3::new(0.12, -0.42, 0.18);
    let first = solver
        .solve_pose(&mut pose, &skeleton, [HIPS, THIGH, ANKLE], target, Vec3::Z)
        .unwrap();
    println!(
        "leg: requested {:.4} m, achieved {:.4} m, ik error {:.3e} m, bend {:.3} rad",
        first.requested_distance, first.achieved_distance, first.end_error, first.bend_angle
    );
    assert!(first.end_error < 1.0e-4, "ik error {}", first.end_error);

    // The toe sits 1.3 cm above a ground plane at -0.52 m, so the foot drops.
    // Measure first: `solve` is read-only, which keeps the leg chain rigid.
    let markers = [plant_marker(ANKLE)];
    let ground = FlatGround::new(-0.52);
    let correction = foot
        .solve(
            &ModelSpace::from_pose(&skeleton, &pose).unwrap(),
            &skeleton,
            ANKLE,
            &markers,
            &ground,
            Tick::new(100),
        )
        .unwrap();
    println!(
        "foot: state {:?}, contact {:.4} -> {:.4} m, delta {:.4} m, applied {}",
        correction.state,
        correction.current_height,
        correction.target_height,
        correction.correction.y,
        correction.applied
    );
    assert_eq!(correction.state, ContactState::Planted);
    assert!(correction.applied);
    assert!(!correction.clamped);

    // Fold the measured correction into the limb target and re-solve: the leg
    // keeps every authored bone length, so no stretch is baked in.
    let again = solver
        .solve_pose(
            &mut pose,
            &skeleton,
            [HIPS, THIGH, ANKLE],
            target + correction.correction,
            Vec3::Z,
        )
        .unwrap();
    let residual = foot
        .solve(&ModelSpace::from_pose(&skeleton, &pose).unwrap(), &skeleton, ANKLE, &markers, &ground, Tick::new(100))
        .unwrap();
    let model = ModelSpace::from_pose(&skeleton, &pose).unwrap();
    let knee_to_ankle = (model.position(ANKLE).unwrap() - model.position(THIGH).unwrap()).length();
    println!(
        "reeval: ik error {:.3e} m, lower bone {:.6} m (authored 0.44), toe {:.6} m, residual {:.3e} m",
        again.end_error,
        knee_to_ankle,
        residual.current_height,
        residual.correction.y
    );
    assert!((knee_to_ankle - 0.44).abs() < 1.0e-4, "lower bone {knee_to_ankle}");
    assert!(again.end_error < 1.0e-4, "ik error {}", again.end_error);
    assert!(
        (residual.current_height + 0.52).abs() < 0.01,
        "toe {:.6}",
        residual.current_height
    );
}

#[test]
fn airborne_contact_leaves_the_whole_chain_alone() {
    let skeleton = leg_skeleton();
    let mut pose = Pose::from_skeleton(&skeleton);
    let lifted = match ContactMarker::new(
        ANKLE,
        Tick::ZERO,
        Tick::from_seconds(1.0),
        ContactKind::Lift,
    ) {
        Ok(marker) => marker,
        Err(error) => panic!("valid marker rejected: {error:?}"),
    };
    let foot = FootPlacement::new(FootPlacementConfig::default())
        .unwrap()
        .with_toe_offset(Vec3::new(0.0, -0.08, 0.05))
        .unwrap();
    // A pose authored half a metre above the ground: air time must survive.
    let raised = TwoBoneIk::new()
        .solve(
            LimbLengths::new(0.44, 0.44).unwrap(),
            Vec3::ZERO,
            Vec3::new(0.0, -0.5, 0.0),
            Vec3::Z,
        )
        .unwrap();
    assert!(raised.end_error < 1.0e-5);
    let before = pose.clone();
    let correction = foot
        .apply(
            &mut pose,
            &skeleton,
            ANKLE,
            &[lifted],
            &FlatGround::at_origin(),
            Tick::new(100),
        )
        .unwrap();
    println!(
        "airborne: state {:?}, applied {}, correction {:?}",
        correction.state, correction.applied, correction.correction
    );
    assert_eq!(correction.state, ContactState::Airborne);
    assert!(!correction.applied);
    assert_eq!(pose, before);
}

#[test]
fn aim_inside_and_outside_the_cone() {
    let skeleton = leg_skeleton();
    let pose = Pose::from_skeleton(&skeleton);
    let model = ModelSpace::from_pose(&skeleton, &pose).unwrap();
    let aim = Aim::new(core::f32::consts::FRAC_PI_4, core::f32::consts::FRAC_PI_6).unwrap();

    let inside = aim
        .solve(model.rotation(HIPS).unwrap(), Vec3::new(0.2, 0.2, 1.0))
        .unwrap();
    let outside = aim
        .solve(model.rotation(HIPS).unwrap(), Vec3::new(1.0, 0.0, 0.0))
        .unwrap();
    println!(
        "aim: inside error {:.3e} rad (clamped {}), outside error {:.4} rad (clamped {}), yaw {:.4}",
        inside.error, inside.clamped, outside.error, outside.clamped, outside.yaw
    );
    assert!(!inside.clamped);
    assert!(inside.error < 1.0e-5, "inside error {}", inside.error);
    assert!(outside.clamped);
    let residual = core::f32::consts::FRAC_PI_2 - aim.max_yaw();
    assert!((outside.error - residual).abs() < 1.0e-4, "outside error {}", outside.error);
    assert!((outside.yaw - aim.max_yaw()).abs() < 1.0e-6);
}

#[test]
fn reach_and_pole_error_measurements() {
    let lengths = LimbLengths::new(0.44, 0.44).unwrap();
    let solver = TwoBoneIk::new();
    let far = solver
        .solve(lengths, Vec3::ZERO, Vec3::new(3.0, 0.0, 0.0), Vec3::Z)
        .unwrap();
    println!(
        "reach: requested 3.0 m, achieved {:.6} m, end error {:.6} m, reach-clamped {}",
        far.achieved_distance, far.end_error, far.reach_clamped
    );
    assert!((far.achieved_distance - 0.88).abs() < 1.0e-5);

    let inside = solver
        .solve(lengths, Vec3::ZERO, Vec3::ZERO, Vec3::Y)
        .unwrap();
    println!(
        "root target: end error {:.3e} m, bend {:.4} rad",
        inside.end_error, inside.bend_angle
    );
    assert!(inside.mid.is_finite() && inside.end.is_finite());

    let target = Vec3::new(0.7, 0.0, 0.0);
    let mut previous = Vec3::ZERO;
    let mut worst_mid = 0.0_f32;
    let mut worst_end = 0.0_f32;
    let aim = Vec3::X;
    let mut skipped = 0;
    for step in 0..=128 {
        let angle = 0.4 + step as f32 / 128.0 * core::f32::consts::TAU;
        let pole = Vec3::new(prism_math::ops::cos(angle), prism_math::ops::sin(angle), 0.0);
        let solution = solver.solve(lengths, Vec3::ZERO, target, pole).unwrap();
        // A pole parallel to the aim axis leaves the bend plane undefined; that
        // single sample is the documented singularity, not a solver defect.
        if step > 0 && aim.dot(pole).abs() < 0.999 {
            worst_mid = worst_mid.max((solution.mid - previous).length());
            worst_end = worst_end.max((solution.end - target).length());
        } else if step > 0 {
            skipped += 1;
        }
        previous = solution.mid;
    }
    println!(
        "pole sweep: worst mid step {:.4} m over {} samples ({} at the parallel-pole singularity), worst end error {:.3e} m",
        worst_mid,
        129 - skipped,
        skipped,
        worst_end
    );
    assert!(worst_mid < 0.05, "mid step {worst_mid}");
    assert!(worst_end < 1.0e-5, "end error {worst_end}");
}

#[test]
fn the_whole_chain_is_bit_deterministic() {
    let skeleton = leg_skeleton();
    let markers = [plant_marker(ANKLE)];
    let ground = FlatGround::at_origin();
    let run = || {
        let mut pose = Pose::from_skeleton(&skeleton);
        let ik = TwoBoneIk::new().with_bend_limit(BendLimit::new(0.0, 2.6).unwrap());
        let foot = FootPlacement::new(FootPlacementConfig::default())
            .unwrap()
            .with_toe_offset(Vec3::new(0.0, -0.08, 0.05))
            .unwrap();
        let aim = Aim::new(core::f32::consts::FRAC_PI_4, core::f32::consts::FRAC_PI_6).unwrap();
        ik.solve_pose(
            &mut pose,
            &skeleton,
            [HIPS, THIGH, ANKLE],
            Vec3::new(0.12, -0.42, 0.18),
            Vec3::Z,
        )
        .unwrap();
        aim.solve_pose(&mut pose, &skeleton, THIGH, Vec3::new(0.0, 2.0, 0.3))
            .unwrap();
        ik.solve_pose(
            &mut pose,
            &skeleton,
            [HIPS, THIGH, ANKLE],
            Vec3::new(0.12, -0.42, 0.18),
            Vec3::Z,
        )
        .unwrap();
        foot.apply(&mut pose, &skeleton, ANKLE, &markers, &ground, Tick::new(250))
            .unwrap();
        pose
    };
    let first = run();
    let second = run();
    assert_eq!(first, second);
    for index in 0..3 {
        let joint = JointIndex::new(index);
        let a = first.get(joint).unwrap();
        let b = second.get(joint).unwrap();
        assert_eq!(
            a.rotation.to_array().map(f32::to_bits),
            b.rotation.to_array().map(f32::to_bits)
        );
        assert_eq!(
            a.translation.to_array().map(f32::to_bits),
            b.translation.to_array().map(f32::to_bits)
        );
    }
}
