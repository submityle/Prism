//! Unit tests for the scatter wind placement ABI, packer and kernel source.
//!
//! Invariants under test:
//!
//! * the record and pose side-band layout is exactly the documented ABI (no
//!   guessed stride, no implicit padding),
//! * the WGSL kernel type-checks and validates without a device, so a shader
//!   break fails in CI even on a machine without a GPU,
//! * quantisation is integer-only, stays inside the residency pose contract,
//!   rejects out-of-contract leans instead of clamping them,
//! * packing is a pure per-row function (order independence) and every budget
//!   fails closed *before* the staging buffer is replaced,
//! * the golden twin in `text/reference/` reproduces the shader's documented
//!   numbers, which is what the physical-GPU readback test then compares
//!   against on real hardware.
//!
//! Tests that need wind poses use the real residency scatter and pose kernels
//! rather than hand-built `ScatterWindPose` values, except where a test is
//! explicitly about a single quantisation edge.

#[path = "../reference/scatter_wind_placement.rs"]
mod reference;

use prism_world_residency::{
    pose_scatter_instances, scatter, ScatterBudget, ScatterConfig, ScatterRegion,
    ScatterWindBudget, ScatterWindConfig, ScatterWindField, ScatterWindInstance, ScatterWindOutput,
    ScatterWindPose, ScatterWindPoseConfig,
};

use super::{
    ScatterWindPlacementBudget, ScatterWindPlacementError, ScatterWindPoseScratch,
    ScatterWindPoseWord, SCATTER_WIND_MAX_TILT_MILLI_DEG, SCATTER_WIND_PLACEMENT_NORMAL_WORD,
    SCATTER_WIND_PLACEMENT_RECORD_BYTES, SCATTER_WIND_PLACEMENT_RECORD_WORDS,
    SCATTER_WIND_PLACEMENT_TILT_WORD, SCATTER_WIND_PLACEMENT_WGSL, SCATTER_WIND_POSE_BYTES,
    SCATTER_WIND_POSE_FLAG_BEND, SCATTER_WIND_POSE_FLAG_STILL, SCATTER_WIND_POSE_WORDS,
};

/// Real scatter points used as stable instance identities.
fn source_points() -> Vec<prism_world_residency::ScatterPoint> {
    let config = ScatterConfig {
        seed: 7,
        version: 3,
        salt: 11,
        grid_spacing_mm: 100,
        min_distance_mm: 0,
    };
    let region = ScatterRegion::new([0, 0, 0], [500, 100, 500]).expect("scatter region");
    let budget = ScatterBudget {
        max_candidate_evaluations: 100_000,
        max_output_points: 1_000,
        max_output_bytes: 1 << 20,
    };
    scatter(config, region, budget)
        .expect("scatter points")
        .points
}

/// Steady one metre per second along +X, so every instance leans toward +X.
fn steady_wind() -> ScatterWindField {
    ScatterWindField::new(ScatterWindConfig {
        seed: 1,
        version: 1,
        direction_milli: [1000, 0],
        base_speed_mm_s: 1000,
        gust_amplitude_mm_s: 0,
        gust_period_ms: 1000,
        turbulence_amplitude_mm_s: 0,
        turbulence_cell_mm: 100,
        ground_height_mm: 0,
        height_attenuation_mm: 100,
    })
    .expect("wind field")
}

/// Pose configuration used by every residency-driven test: a 30 degree clamp,
/// a one kilogram reference mass and a 40 mm bend clamp.
fn pose_config() -> ScatterWindPoseConfig {
    ScatterWindPoseConfig {
        time_ms: 1_234,
        max_tilt_milli_deg: 30_000,
        reference_mass_g: 1_000,
        max_bend_mm: 40,
    }
}

fn wind_budget() -> ScatterWindBudget {
    ScatterWindBudget {
        max_instances: 1_000,
        max_pose_bytes: 1 << 20,
        max_instance_work: 1_000,
        max_total_work: 1 << 20,
        max_interactions: 8,
        max_interaction_work: 1 << 16,
    }
}

/// Runs the residency pose kernel over real scatter points.
fn posed_output() -> ScatterWindOutput {
    let points = source_points();
    let instances: Vec<ScatterWindInstance> = points
        .iter()
        .map(|point| ScatterWindInstance::from_point(*point, 900, 250, 0).expect("wind instance"))
        .collect();
    pose_scatter_instances(steady_wind(), pose_config(), &instances, wind_budget())
        .expect("posed output")
}

/// The record layout is a published ABI: 116 bytes, 29 words, normal at 18 and
/// the v2 lean magnitude at 28. The pose side-band is one tightly packed
/// `vec4<u32>`, so `#[repr(C)]` must not add padding.
#[test]
fn abi_layout_is_exact() {
    assert_eq!(SCATTER_WIND_PLACEMENT_RECORD_BYTES, 116);
    assert_eq!(SCATTER_WIND_PLACEMENT_RECORD_WORDS, 29);
    assert_eq!(SCATTER_WIND_PLACEMENT_NORMAL_WORD + 3, 21);
    assert_eq!(SCATTER_WIND_PLACEMENT_TILT_WORD, 28);
    assert_eq!(SCATTER_WIND_POSE_BYTES, 16);
    assert_eq!(SCATTER_WIND_POSE_WORDS, 4);
    assert_eq!(
        core::mem::size_of::<ScatterWindPoseWord>() as u64,
        SCATTER_WIND_POSE_BYTES
    );
    assert_eq!(core::mem::align_of::<ScatterWindPoseWord>(), 4);
    assert_eq!(SCATTER_WIND_MAX_TILT_MILLI_DEG, 90_000);
}

/// The kernel must type-check and validate with no adapter present. This is the
/// device-free half of the shader gate; the physical-GPU half is the readback
/// test in `text/integration/scatter_wind_placement_gpu.rs`.
#[test]
fn kernel_source_validates_without_a_device() {
    let module = wgpu::naga::front::wgsl::parse_str(SCATTER_WIND_PLACEMENT_WGSL)
        .expect("scatter wind placement WGSL must parse");
    let mut validator = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    );
    validator
        .validate(&module)
        .expect("scatter wind placement WGSL must validate");
}

/// A still pose is the exact identity: no lean, no load, and the `STILL` flag,
/// which is how a consumer tells "not tilted" from "wind never applied".
#[test]
fn still_pose_is_the_identity() {
    let word = ScatterWindPoseWord::from_tilt([0, 0], 0, 0).expect("still pose");
    assert!(word.is_still());
    assert_eq!(word.tilt_milli_deg(), 0);
    assert_eq!(word.axis_q15(), [0, 0]);
    assert_eq!(word.strength01(), 0);
    assert_eq!(
        word.flags() & SCATTER_WIND_POSE_FLAG_STILL,
        SCATTER_WIND_POSE_FLAG_STILL
    );
    let (normal, applied) = reference::tilted_normal(word.words(), [0.0, 1.0, 0.0]);
    assert_eq!(normal, [0.0, 1.0, 0.0]);
    assert_eq!(applied, 0);
}

/// `Q1.15` review: a pure +X lean stores the maximum positive axis, a pure -X
/// lean the maximum negative one, and a mixed lean stores the direction with at
/// most one LSB of rounding per component.
#[test]
fn lean_quantisation_round_trips() {
    let positive = ScatterWindPoseWord::from_tilt([30_000, 0], 0, 0).expect("+X lean");
    assert_eq!(positive.axis_q15(), [32_767, 0]);
    assert_eq!(positive.tilt_milli_deg(), 30_000);

    let negative = ScatterWindPoseWord::from_tilt([-90_000, 0], 0, 0).expect("-X lean");
    assert_eq!(negative.axis_q15(), [-32_767, 0]);
    assert_eq!(negative.tilt_milli_deg(), 90_000);

    let mixed = ScatterWindPoseWord::from_tilt([30_000, 40_000], 0, 0).expect("diagonal lean");
    assert_eq!(mixed.tilt_milli_deg(), 50_000);
    let axis = mixed.axis_q15();
    assert!((axis[0] - 19_660).abs() <= 1, "axis X {}", axis[0]);
    assert!((axis[1] - 26_214).abs() <= 1, "axis Z {}", axis[1]);
}

/// Out-of-contract leans are rejected, never clamped: clamping would silently
/// change the rendered silhouette an author asked for.
#[test]
fn out_of_contract_lean_fails_closed() {
    assert_eq!(
        ScatterWindPoseWord::from_tilt([90_001, 0], 0, 0),
        Err(ScatterWindPlacementError::TiltOutOfRange { component: 90_001 })
    );
    assert_eq!(
        ScatterWindPoseWord::from_tilt([0, -90_001], 0, 0),
        Err(ScatterWindPlacementError::TiltOutOfRange { component: -90_001 })
    );
    assert_eq!(
        ScatterWindPoseWord::from_tilt([90_000, 90_000], 0, 0),
        Err(ScatterWindPlacementError::TiltMagnitudeOutOfRange { magnitude: 127_279 })
    );
}

/// The bend offset is not shipped in this ABI, so the flag word must say so
/// rather than pretending the pose is complete.
#[test]
fn bend_offset_is_reported_but_not_uploaded() {
    let posed = ScatterWindPose {
        tilt_milli_deg: [0, 0],
        bend_offset_mm: [0, 0, 7],
        strength01: 0,
    };
    let word = ScatterWindPoseWord::from_pose(&posed).expect("bend pose");
    assert_eq!(
        word.flags() & SCATTER_WIND_POSE_FLAG_BEND,
        SCATTER_WIND_POSE_FLAG_BEND
    );
    assert!(!word.is_still());
    assert_eq!(word.tilt_milli_deg(), 0);
}

/// Direction error is bounded by half an LSB of the `Q1.15` axis on each
/// component: `0.5 * sqrt(2) / 32767 = 2.158e-5 rad = 1.236` milli-degrees. The
/// test sweeps the quadrant so a sign or ordering mistake cannot hide.
#[test]
fn direction_error_stays_within_half_an_lsb() {
    let mut worst = 0.0f64;
    for x in (-90_000i32..=90_000).step_by(7_500) {
        for z in (-90_000i32..=90_000).step_by(7_500) {
            let magnitude =
                ((i64::from(x) * i64::from(x) + i64::from(z) * i64::from(z)) as f64).sqrt();
            if magnitude > 90_000.0 {
                continue;
            }
            let word = ScatterWindPoseWord::from_tilt([x, z], 0, 0).expect("in-contract lean");
            if word.is_still() {
                continue;
            }
            let error =
                reference::axis_error_milli_deg([i64::from(x), i64::from(z)], word.axis_q15());
            worst = worst.max(error);
            // The integer square root floors the magnitude, so it can shrink by
            // at most one milli-degree on top of the direction quantisation.
            assert!(
                (f64::from(word.tilt_milli_deg()) - magnitude).abs() <= 1.0,
                "magnitude {} vs {magnitude}",
                word.tilt_milli_deg()
            );
        }
    }
    // Half an LSB per component is 1.2365 milli-degrees; the 1.2375 ceiling
    // leaves room for the f64 measurement itself, not for the packer.
    assert!(
        worst <= 1.2375,
        "worst direction error {worst} milli-degrees exceeds half an LSB"
    );
}

/// Golden-twin check of the documented shader arithmetic: a 30 degree lean
/// toward +X on an up normal is exactly `(sin 30, cos 30, 0)`.
#[test]
fn known_lean_tilts_the_normal_by_the_documented_angle() {
    let word = ScatterWindPoseWord::from_tilt([30_000, 0], 0, 0).expect("30 degree lean");
    let (normal, applied) = reference::tilted_normal(word.words(), [0.0, 1.0, 0.0]);
    assert_eq!(applied, 30_000);
    assert!((normal[0] - 0.5).abs() < 1e-6, "x {}", normal[0]);
    assert!((normal[1] - 0.866_025_4).abs() < 1e-6, "y {}", normal[1]);
    assert!(normal[2].abs() < 1e-6, "z {}", normal[2]);
    let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    assert!((length - 1.0).abs() < 1e-6, "normal length {length}");
}

/// Packing the same residency output twice must yield identical words, and
/// packing rows in reverse order must only reverse the rows: the packer is a
/// pure per-row function with no cross-instance state.
#[test]
fn packing_is_row_pure_and_order_independent() {
    let mut output = posed_output();
    assert!(output.instances.len() > 4, "need several instances");

    let budget = ScatterWindPlacementBudget::for_instances(output.instances.len());
    let mut scratch = ScatterWindPoseScratch::new(budget);
    assert_eq!(
        scratch.pack_output(&output).expect("pack"),
        output.instances.len()
    );
    let forward: Vec<u32> = scratch
        .poses()
        .iter()
        .flat_map(|word| word.words())
        .collect();

    let mut again = ScatterWindPoseScratch::new(budget);
    assert_eq!(
        again.pack_output(&output).expect("repack"),
        output.instances.len()
    );
    let repeated: Vec<u32> = again.poses().iter().flat_map(|word| word.words()).collect();
    assert_eq!(forward, repeated, "packing must be bit-identical on replay");

    output.instances.reverse();
    let mut reversed = ScatterWindPoseScratch::new(budget);
    assert_eq!(
        reversed.pack_output(&output).expect("pack reversed"),
        forward.len() / 4
    );
    for (index, word) in reversed.poses().iter().enumerate() {
        let mirrored = forward.len() / 4 - 1 - index;
        assert_eq!(
            word.words(),
            [
                forward[mirrored * 4],
                forward[mirrored * 4 + 1],
                forward[mirrored * 4 + 2],
                forward[mirrored * 4 + 3],
            ],
            "row {index} must mirror row {mirrored}"
        );
    }
}

/// Every budget fails closed *before* the staging buffer is replaced, so a
/// rejected batch cannot leave a partial upload behind.
#[test]
fn budgets_fail_closed_before_staging() {
    let output = posed_output();
    assert!(output.instances.len() > 2);

    let mut scratch = ScatterWindPoseScratch::new(ScatterWindPlacementBudget::for_instances(2));
    let error = scratch.pack_output(&output).expect_err("instance budget");
    assert_eq!(
        error,
        ScatterWindPlacementError::InstanceLimitExceeded {
            required: output.instances.len(),
            limit: 2,
        }
    );
    assert_eq!(scratch.instance_count(), 0);
    assert_eq!(scratch.bytes(), 0);

    let mut byte_limited = ScatterWindPoseScratch::new(ScatterWindPlacementBudget {
        max_instances: 1_000,
        max_pose_bytes: 16,
    });
    let error = byte_limited.pack_output(&output).expect_err("byte budget");
    assert!(matches!(
        error,
        ScatterWindPlacementError::PoseByteBudgetExceeded { .. }
    ));
    assert_eq!(byte_limited.instance_count(), 0);

    // A rejected batch must not disturb an already staged one.
    let budget = ScatterWindPlacementBudget::for_instances(output.instances.len());
    let mut staged = ScatterWindPoseScratch::new(budget);
    staged.pack_output(&output).expect("first batch");
    let staged_before = staged.poses().to_vec();
    let mut reduced = posed_output();
    reduced.instances.truncate(1);
    reduced.instances[0].combined = ScatterWindPose {
        tilt_milli_deg: [90_001, 0],
        bend_offset_mm: [0, 0, 0],
        strength01: 0,
    };
    assert!(staged.pack_output(&reduced).is_err());
    assert_eq!(staged.poses(), staged_before.as_slice());
}

/// The scratch is reusable: repeated batches of the same size must not grow the
/// allocation, which is the "no per-instance allocation" contract.
#[test]
fn scratch_reuses_its_allocation() {
    let output = posed_output();
    let budget = ScatterWindPlacementBudget::for_instances(output.instances.len());
    let mut scratch = ScatterWindPoseScratch::new(budget);
    scratch.pack_output(&output).expect("first pack");
    let capacity = scratch.capacity();
    for _ in 0..4 {
        scratch.pack_output(&output).expect("repack");
        assert_eq!(scratch.capacity(), capacity, "capacity must not grow");
        assert_eq!(scratch.instance_count(), output.instances.len());
    }
    assert_eq!(
        scratch.bytes(),
        output.instances.len() as u64 * SCATTER_WIND_POSE_BYTES
    );
}
