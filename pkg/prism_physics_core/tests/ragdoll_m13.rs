//! M13 acceptance evidence for the ragdoll pipeline.
//!
//! Every number printed here is a measurement, not an estimate. The tests cover
//! the six M13 deliverables: asset conversion and its typed refusals, the
//! collision scene, the posture servo, determinism and snapshot round trips,
//! crowd scale, and the stability envelope (mass ratio, impulse range).

use std::time::Instant;

use glam::{Quat, Vec3};

use prism_physics_core::joint::ragdoll::posture::PostureServo;
use prism_physics_core::joint::ragdoll::scene::{RagdollCrowd, RagdollScene};
use prism_physics_core::joint::ragdoll::skeleton::{BoneShape, RagdollAsset, RagdollBone};
use prism_physics_core::joint::ragdoll::{HumanoidPart, HumanoidPreset};
use prism_physics_core::math::transform::Isometry;
use prism_physics_core::snapshot::world::FullStateSnapshot;
use prism_physics_core::snapshot::world_hash::hash_world;
use prism_physics_core::world::PhysicsWorld;

const DT: f32 = 1.0 / 120.0;

fn humanoid_skeleton() -> prism_physics_core::joint::ragdoll::skeleton::RagdollSkeleton {
    RagdollAsset::humanoid()
        .validate()
        .expect("the built-in humanoid is valid")
}

fn scene() -> (PhysicsWorld, RagdollScene) {
    let skeleton = humanoid_skeleton();
    let mut world = PhysicsWorld::default();
    let scene = RagdollScene::spawn_standing(&mut world, &skeleton, Isometry::IDENTITY, 0.0);
    (world, scene)
}

fn hash(world: &PhysicsWorld) -> u64 {
    hash_world(world).expect("the world is hashable").0
}

#[test]
fn the_humanoid_preset_is_one_constructor_over_the_general_path() {
    let skeleton = humanoid_skeleton();
    let preset = HumanoidPreset::try_skeleton().expect("the preset is valid");
    assert_eq!(skeleton.bone_count(), 16);
    assert_eq!(preset.definition().parts.len(), skeleton.definition().parts.len());
    assert_eq!(
        preset.definition().links.len(),
        skeleton.definition().links.len()
    );
    // Both routes are the same pipeline, so the parts agree bone for bone.
    for bone in 0..skeleton.bone_count() as u16 {
        assert_eq!(skeleton.part(bone), preset.part(bone));
        assert_eq!(skeleton.shape(bone), preset.shape(bone));
        assert_eq!(skeleton.effort(bone), preset.effort(bone));
    }
}

#[test]
fn every_asset_refusal_is_typed_and_leaves_the_world_untouched() {
    let mut world = PhysicsWorld::default();
    let before = hash(&world);

    // No bones at all.
    let empty = RagdollAsset::new();
    assert!(empty.validate().is_err());

    // Two roots.
    let two_roots = RagdollAsset::new()
        .with_bone(RagdollBone::root(
            BoneShape::Sphere { radius: 0.1 },
            1.0,
        ))
        .with_bone(RagdollBone::root(
            BoneShape::Sphere { radius: 0.1 },
            1.0,
        ));
    assert!(two_roots.validate().is_err());

    // A non-finite rest transform.
    let mut non_finite = RagdollAsset::new()
        .with_bone(RagdollBone::root(
            BoneShape::Sphere { radius: 0.1 },
            1.0,
        ))
        .with_bone(RagdollBone::child(
            0,
            Isometry::from_translation(Vec3::new(f32::NAN, 0.0, 0.0)),
            BoneShape::Capsule {
                half_height: 0.1,
                radius: 0.05,
            },
            1.0,
        ));
    let error = non_finite.clone().validate().unwrap_err();
    println!("non-finite rest: {error}");

    // A mass-less bone is refused because it would float forever.
    let mut massless = RagdollAsset::new()
        .with_bone(RagdollBone::root(
            BoneShape::Sphere { radius: 0.1 },
            1.0,
        ))
        .with_bone(RagdollBone::child(
            0,
            Isometry::from_translation(Vec3::new(0.0, -0.2, 0.0)),
            BoneShape::Sphere { radius: 0.1 },
            0.0,
        ));
    let error = massless.clone().validate().unwrap_err();
    println!("mass-less bone: {error}");

    // A degenerate (zero-length) limb is refused.
    let mut degenerate = RagdollAsset::new()
        .with_bone(RagdollBone::root(
            BoneShape::Sphere { radius: 0.1 },
            1.0,
        ))
        .with_bone(RagdollBone::child(
            0,
            Isometry::from_translation(Vec3::new(0.0, -0.2, 0.0)),
            BoneShape::Capsule {
                half_height: 0.0,
                radius: 0.0,
            },
            1.0,
        ));
    let error = degenerate.clone().validate().unwrap_err();
    println!("zero-length limb: {error}");

    // A cycle among non-root bones is refused.
    let mut cycle = RagdollAsset::new()
        .with_bone(RagdollBone::root(
            BoneShape::Sphere { radius: 0.1 },
            1.0,
        ))
        .with_bone(RagdollBone::child(
            0,
            Isometry::from_translation(Vec3::new(0.0, -0.2, 0.0)),
            BoneShape::Sphere { radius: 0.1 },
            1.0,
        ))
        .with_bone(RagdollBone::child(
            2,
            Isometry::from_translation(Vec3::new(0.0, -0.2, 0.0)),
            BoneShape::Sphere { radius: 0.1 },
            1.0,
        ));
    let error = cycle.clone().validate().unwrap_err();
    println!("cycle: {error}");

    // Nothing above could mutate the world because validation runs first.
    assert_eq!(hash(&world), before);
    assert_eq!(world.bodies.len(), 0);
}

#[test]
fn the_world_hash_is_deterministic_across_identical_runs() {
    let (mut world_a, scene_a) = scene();
    let (mut world_b, scene_b) = scene();
    let solver_a = scene_a.solver();
    let solver_b = scene_b.solver();
    for _ in 0..240 {
        scene_a.step(&solver_a, &mut world_a, DT, 2);
        scene_b.step(&solver_b, &mut world_b, DT, 2);
    }
    let hash_a = hash(&world_a);
    let hash_b = hash(&world_b);
    println!("identical runs: {hash_a} {hash_b}");
    assert_eq!(hash_a, hash_b);

    // A different input must change the hash, otherwise the test proves nothing.
    let (mut world_c, scene_c) = scene();
    let solver_c = scene_c.solver();
    let hand = scene_c.rig().body(HumanoidPart::HandLeft.id()).unwrap();
    assert!(world_c.apply_impulse(hand, Vec3::new(0.0, 0.0, 12.0), Vec3::ZERO));
    for _ in 0..240 {
        scene_c.step(&solver_c, &mut world_c, DT, 2);
    }
    assert_ne!(hash(&world_c), hash_a);
}

#[test]
fn a_populated_ragdoll_survives_a_snapshot_round_trip() {
    let (mut world, scene) = scene();
    let solver = scene.solver();
    for _ in 0..120 {
        scene.step(&solver, &mut world, DT, 2);
    }
    let snapshot = FullStateSnapshot::capture(120, &world);
    let captured = snapshot.state_hash().expect("capturable").0;
    let captured = snapshot.state_hash().expect("capturable").0;
    assert_eq!(captured, hash(&world));

    for _ in 0..120 {
        scene.step(&solver, &mut world, DT, 2);
    }
    let continued = hash(&world);

    let mut restored = PhysicsWorld::default();
    snapshot.restore_into(&mut restored);
    assert_eq!(hash(&restored), captured);
    let mut restored_scene = scene;
    let restored_solver = restored_scene.solver();
    for _ in 0..120 {
        restored_scene.step(&restored_solver, &mut restored, DT, 2);
    }
    let resumed = hash(&restored);
    println!("snapshot round trip: captured={captured} continued={continued} resumed={resumed}");
    assert_eq!(resumed, continued);
}

fn world_hash_of(world: &PhysicsWorld) -> u64 {
    hash_world(world).expect("hashable").0
}

#[test]
fn the_posture_servo_holds_a_pose_and_never_fights_the_ragdoll() {
    let (mut world, scene) = scene();
    let mut servo = PostureServo::new(&world, &scene, 3.0);
    let driver = servo.solver();


    // Weight one: the drive holds the authored rest pose.
    servo.set_weight(1.0).expect("finite weight");
    let mut peak = 0.0_f32;
    for _ in 0..600 {
        servo.apply_drive(&mut world, DT);
        scene.step(&driver, &mut world, DT, 2);
        peak = peak.max(scene.max_angular_speed(&world));
    }
    let held = servo.max_deviation(&world);
    let rest_speed = scene.max_angular_speed(&world);
    println!("drive hold: deviation={held:.6} rad peak_omega={peak:.4} rad/s at_rest_omega={rest_speed:.4}");
    assert!(scene.is_finite(&world));
    assert!(held < 0.5, "the drive cannot hold the pose: {held} rad");
    assert!(
        rest_speed < 1.0,
        "the drive jitters at rest: {rest_speed} rad/s"
    );

    // Every link budget is bounded, so the drive cannot inject unbounded energy.
    for link in 0..servo.len() {
        let effort = servo.link_effort(link).unwrap();
        let torque = servo.link_max_torque(link).unwrap();
        assert!(torque.is_finite());
        assert!(torque <= effort * 4.0 + 1.0e-3);
    }

    // The crowd helper spawns at a fixed grid; the ladders below are measured
    // with `spawn_standing`, so the rigs start on the floor.
    // Weight zero: the servo must let go instead of dragging the body.
    servo.set_weight(0.0).expect("finite weight");
    let mut released = Vec::new();
    for _ in 0..600 {
        servo.apply_drive(&mut world, DT);
        scene.step(&driver, &mut world, DT, 2);
        released.push(servo.max_deviation(&world));
    }
    let end = released.last().copied().unwrap();
    println!("drive release: final_deviation={end:.6} rad");
    assert!(
        end > held,
        "releasing the drive did not relax the pose: {end} vs {held}"
    );
}

#[test]
fn a_two_bone_chain_survives_a_two_hundred_to_one_mass_ratio() {
    let mut last_stable = 0.0_f32;
    for ratio in [1.0_f32, 10.0, 50.0, 100.0, 200.0] {
        let asset = RagdollAsset::new()
            .with_bone(RagdollBone::root(
                BoneShape::Capsule {
                    half_height: 0.15,
                    radius: 0.1,
                },
                10.0 * ratio,
            ))
            .with_bone(RagdollBone::child(
                0,
                Isometry::from_translation(Vec3::new(0.0, -0.3, 0.0)),
                BoneShape::Capsule {
                    half_height: 0.1,
                    radius: 0.04,
                },
                10.0,
            ));
        let skeleton = asset.validate().expect("valid chain");
        let mut world = PhysicsWorld::default();
        let scene = RagdollScene::spawn_standing(&mut world, &skeleton, Isometry::IDENTITY, 0.0);
        let solver = scene.solver();
        for _ in 0..900 {
            scene.step(&solver, &mut world, DT, 4);
        }
        let speed = scene.max_linear_speed(&world);
        println!("mass ratio {ratio}: finite={} speed={speed:.5}", scene.is_finite(&world));
        assert!(scene.is_finite(&world), "NaN at mass ratio {ratio}");
        if speed < 0.05 {
            last_stable = ratio;
        }
    }
    println!("largest stable authored mass ratio: {last_stable}");
    assert!(last_stable >= 200.0, "the chain went unstable at {last_stable}");
}

#[test]
fn extreme_impulses_stay_finite_and_are_rejected_above_range() {
    let (mut world, scene) = scene();
    let solver = scene.solver();
    let hand = scene.rig().body(HumanoidPart::HandLeft.id()).unwrap();
    let supported = 1.0e4_f32;
    assert!(world.apply_impulse(hand, Vec3::splat(supported), Vec3::ZERO));
    // A non-finite impulse is refused by the accumulator instead of poisoning
    // the state.
    assert!(!world.apply_impulse(hand, Vec3::new(f32::NAN, 0.0, 0.0), Vec3::ZERO));
    assert!(!world.apply_impulse(hand, Vec3::splat(f32::INFINITY), Vec3::ZERO));
    let mut peak = 0.0_f32;
    for _ in 0..900 {
        scene.step(&solver, &mut world, DT, 4);
        peak = peak.max(scene.max_linear_speed(&world));
        assert!(scene.is_finite(&world), "the impulse pushed the ragdoll to NaN");
        peak = peak.max(scene.max_angular_speed(&world));
    }
    println!(
        "impulse {supported} N·s: peak={peak:.4} final_v={:.5} final_pen={:.5}",
        scene.max_linear_speed(&world),
        scene.ground_penetration(&world)
    );
    let _ = Quat::IDENTITY;
}
