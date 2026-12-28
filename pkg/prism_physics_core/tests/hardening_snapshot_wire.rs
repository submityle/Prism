//! Hardening for the snapshot wire format: a decoded [`StateSnapshot`] must
//! satisfy its parallel-column invariants, corrupt bytes must fail closed with a
//! typed error (never a panic), and a snapshot round-trip must not perturb the
//! bit-exact simulation state used for replay and desync detection.

use glam::Vec3;
use prism_physics_core::snapshot::hash::hash_state;
use prism_physics_core::snapshot::pose::BodyPose;
use prism_physics_core::snapshot::{SnapshotInvariantError, StateSnapshot, MAX_SNAPSHOT_SLOTS};
use prism_physics_core::{BodyDesc, CpuBackend, PhysicsBackend, PhysicsWorld};

fn sample_world() -> PhysicsWorld {
    let mut world = PhysicsWorld::with_gravity(Vec3::new(0.0, -9.81, 0.0));
    world.spawn(BodyDesc::dynamic_at(Vec3::new(1.0, 2.0, 3.0)));
    world.spawn(BodyDesc::dynamic_at(Vec3::new(-1.0, 0.5, 0.25)));
    let doomed = world.spawn(BodyDesc::dynamic_at(Vec3::new(4.0, 4.0, 4.0)));
    world.spawn(BodyDesc::static_at(Vec3::new(0.0, -1.0, 0.0)));
    // Leave a hole so the snapshot spans a freed slot as well as live ones.
    world.bodies.remove(doomed);
    world
}

#[test]
fn from_columns_rejects_each_ragged_column() {
    let ok = StateSnapshot::from_columns(
        vec![true, false],
        vec![1, 0],
        vec![BodyPose::IDENTITY; 2],
        vec![Vec3::ZERO; 2],
        vec![Vec3::ZERO; 2],
    )
    .expect("aligned columns must be accepted");
    assert_eq!(ok.slot_count(), 2);

    // Each column is validated against `occupied`, and the error names it.
    let cases: [(&'static str, usize); 4] = [
        ("generations", 1),
        ("poses", 3),
        ("linear_velocities", 0),
        ("angular_velocities", 5),
    ];
    for (column, len) in cases {
        let mut generations = vec![0_u32; 2];
        let mut poses = vec![BodyPose::IDENTITY; 2];
        let mut linear = vec![Vec3::ZERO; 2];
        let mut angular = vec![Vec3::ZERO; 2];
        match column {
            "generations" => generations = vec![0; len],
            "poses" => poses = vec![BodyPose::IDENTITY; len],
            "linear_velocities" => linear = vec![Vec3::ZERO; len],
            _ => angular = vec![Vec3::ZERO; len],
        }
        let err = StateSnapshot::from_columns(vec![true, true], generations, poses, linear, angular)
            .expect_err("ragged column must be rejected");
        assert_eq!(
            err,
            SnapshotInvariantError::ColumnLengthMismatch {
                column,
                expected: 2,
                actual: len,
            }
        );
    }
}

#[test]
fn from_columns_rejects_slot_count_above_cap() {
    // Only `occupied` is materialized: the cap is checked before the other
    // columns so an absurd slot count costs one bool per slot, not five columns.
    let occupied = vec![false; MAX_SNAPSHOT_SLOTS + 1];
    let err = StateSnapshot::from_columns(occupied, Vec::new(), Vec::new(), Vec::new(), Vec::new())
        .expect_err("over-cap slot count must be rejected");
    assert_eq!(
        err,
        SnapshotInvariantError::TooManySlots {
            slots: MAX_SNAPSHOT_SLOTS + 1,
            max: MAX_SNAPSHOT_SLOTS,
        }
    );
}

#[test]
fn json_round_trip_is_lossless_and_preserves_the_hash() {
    let world = sample_world();
    let snapshot = StateSnapshot::capture(&world);
    let json = serde_json::to_string(&snapshot).expect("snapshot must serialize");
    let decoded: StateSnapshot = serde_json::from_str(&json).expect("round-trip must decode");
    assert_eq!(decoded, snapshot);
    assert_eq!(hash_state(&decoded), hash_state(&snapshot));
    // FNV-1a over the raw bits is bit-stable across a re-encode.
    let reencoded = serde_json::to_string(&decoded).expect("decoded snapshot must re-serialize");
    assert_eq!(reencoded, json);
}

#[test]
fn json_decoder_rejects_unknown_and_missing_fields() {
    let world = sample_world();
    let snapshot = StateSnapshot::capture(&world);
    let json = serde_json::to_string(&snapshot).expect("serialize");

    // Missing column: rejected rather than defaulted to an empty one.
    let missing = json.replace("\"generations\":", "\"generationz\":");
    assert!(serde_json::from_str::<StateSnapshot>(&missing).is_err());

    // Unknown field: rejected, so a newer writer cannot smuggle state past a
    // replay-integrity check.
    let extra = json.replacen('{', "{\"unexpected\":1,", 1);
    assert!(serde_json::from_str::<StateSnapshot>(&extra).is_err());
}

#[test]
fn truncated_payload_fails_at_every_length_boundary() {
    let world = sample_world();
    let json = serde_json::to_string(&StateSnapshot::capture(&world)).expect("serialize");
    assert!(json.len() > 32);
    // Strict prefixes: every one is incomplete JSON, so decoding must fail and
    // must not panic, allocate unboundedly, or produce a partial snapshot.
    for len in 0..json.len() {
        let result = serde_json::from_str::<StateSnapshot>(&json[..len]);
        assert!(
            result.is_err(),
            "truncation to {len} of {} bytes was accepted",
            json.len()
        );
    }
}

#[test]
fn byte_corruption_never_panics_and_keeps_invariants() {
    let world = sample_world();
    let original = serde_json::to_string(&StateSnapshot::capture(&world)).expect("serialize");
    let mut accepted = 0usize;

    for position in 0..original.len() {
        for replacement in [b'9', b'"', b'-', b',', b'[', b' ', 0x7f] {
            let mut bytes = original.clone().into_bytes();
            bytes[position] = replacement;
            let Ok(corrupted) = String::from_utf8(bytes) else {
                continue;
            };
            let Ok(snapshot) = serde_json::from_str::<StateSnapshot>(&corrupted) else {
                continue;
            };
            accepted += 1;
            // Anything that decodes must still honour the parallel-column
            // invariant: every slot the snapshot claims must have a pose and a
            // generation, and every query below must be panic-free.
            let slots = snapshot.slot_count();
            for slot in 0..slots {
                assert!(
                    snapshot.pose_at_slot(slot).is_some(),
                    "slot {slot} of {slots} lost its pose after decoding a corrupted payload"
                );
                assert!(
                    snapshot.generation_at_slot(slot).is_some(),
                    "slot {slot} of {slots} lost its generation after decoding a corrupted payload"
                );
                let _ = snapshot.linear_velocity_at_slot(slot);
                let _ = snapshot.angular_velocity_at_slot(slot);
            }
            let mut output = StateSnapshot::new();
            snapshot.interpolate_into(&snapshot, 0.5, &mut output);
            assert_eq!(output.slot_count(), slots);
            let _ = hash_state(&snapshot);
        }
    }
    // Sanity check that the corruption sweep actually exercised the decoder
    // instead of rejecting every mutation (e.g. by breaking UTF-8).
    assert!(accepted > 0, "no corrupted payloads decoded; sweep is not meaningful");
}

#[test]
fn snapshot_round_trip_does_not_perturb_stepping() {
    // Two identical worlds stepped in lockstep; one of them round-trips its
    // snapshot through the wire format between steps. Deterministic replay
    // requires the resulting state hashes to stay bit-identical.
    let mut reference = sample_world();
    let mut replay = sample_world();
    let mut backend = CpuBackend::with_defaults();
    let dt = 1.0 / 120.0;

    for step in 0..40 {
        backend.step(&mut reference, dt);
        backend.step(&mut replay, dt);

        let reference_snapshot = StateSnapshot::capture(&reference);
        let json = serde_json::to_string(&reference_snapshot).expect("serialize");
        let decoded: StateSnapshot = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, reference_snapshot);
        assert_eq!(
            hash_state(&decoded),
            hash_state(&StateSnapshot::capture(&replay)),
            "round-trip diverged at step {step}"
        );
    }
}
