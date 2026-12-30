//! Unit tests for the deterministic wind field and interaction overlay.
//!
//! The invariants under test are the publication contract of `scatter_wind`:
//! zero wind is the exact identity pose, replay is bit-identical and order
//! independent, tilt/bend clamps and interaction locality hold, every budget
//! fails closed without a partial result, and the underlying hash noise is
//! centered rather than one-sided. Tests build instances from real scatter
//! points so keys stay valid source identities.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    pose_scatter_instances, scatter, ScatterBudget, ScatterCandidateKey, ScatterConfig,
    ScatterInteraction, ScatterInteractionSet, ScatterPoint, ScatterRegion, ScatterWindBudget,
    ScatterWindConfig, ScatterWindError, ScatterWindField, ScatterWindInstance, ScatterWindPose,
    ScatterWindPoseConfig, WindSample, POSE_WORK_PER_INSTANCE, SCATTER_WIND_VERSION,
};

/// Source points used as stable instance identities; never regenerated ad hoc.
fn source_points() -> Vec<ScatterPoint> {
    let config = ScatterConfig {
        seed: 7,
        version: 3,
        salt: 11,
        grid_spacing_mm: 100,
        min_distance_mm: 0,
    };
    let region = ScatterRegion::new([0, 0, 0], [500, 100, 500]).unwrap();
    let budget = ScatterBudget {
        max_candidate_evaluations: 100_000,
        max_output_points: 1000,
        max_output_bytes: 1 << 20,
    };
    scatter(config, region, budget).unwrap().points
}

/// Builds instances with uniform rigidity; positions stay at the source point.
fn instances(
    points: &[ScatterPoint],
    height_mm: u32,
    mass_g: u32,
    compliance01: u16,
) -> Vec<ScatterWindInstance> {
    points
        .iter()
        .map(|point| {
            ScatterWindInstance::from_point(*point, height_mm, mass_g, compliance01).unwrap()
        })
        .collect()
}

/// Moving air: one metre per second along +X with no gusts or turbulence.
fn steady_wind(base_speed_mm_s: u32) -> ScatterWindField {
    ScatterWindField::new(ScatterWindConfig {
        seed: 1,
        version: 1,
        direction_milli: [1000, 0],
        base_speed_mm_s,
        gust_amplitude_mm_s: 0,
        gust_period_ms: 1000,
        turbulence_amplitude_mm_s: 0,
        turbulence_cell_mm: 100,
        ground_height_mm: 0,
        height_attenuation_mm: 100,
    })
    .unwrap()
}

/// Turbulent air used for the distribution assertion; base speed dominates so
/// the non-negative speed rectification never clips the noise samples.
fn turbulent_wind() -> ScatterWindField {
    ScatterWindField::new(ScatterWindConfig {
        seed: 19,
        version: 2,
        direction_milli: [1000, 0],
        base_speed_mm_s: 2000,
        gust_amplitude_mm_s: 0,
        gust_period_ms: 1000,
        turbulence_amplitude_mm_s: 500,
        turbulence_cell_mm: 250,
        ground_height_mm: 0,
        height_attenuation_mm: 100,
    })
    .unwrap()
}

/// Pose limits wide enough that clamping is observable but not universal.
fn pose_config(time_ms: u64) -> ScatterWindPoseConfig {
    ScatterWindPoseConfig {
        time_ms,
        max_tilt_milli_deg: 45_000,
        reference_mass_g: 1000,
        max_bend_mm: 400,
    }
}

/// Generous limits; individual tests narrow exactly the dimension under test.
fn budget() -> ScatterWindBudget {
    ScatterWindBudget {
        max_instances: 4096,
        max_pose_bytes: 1 << 22,
        max_instance_work: POSE_WORK_PER_INSTANCE,
        max_total_work: 1 << 20,
        max_interactions: 64,
        max_interaction_work: 1 << 20,
    }
}

#[test]
fn zero_wind_output_is_bit_identical_to_the_identity_baseline() {
    // A field whose amplitudes are all zero must not perturb any byte of the
    // scatter-derived identity, position or pose.
    let zero = ScatterWindField::new(ScatterWindConfig {
        seed: 5,
        version: 1,
        direction_milli: [0, 1000],
        base_speed_mm_s: 0,
        gust_amplitude_mm_s: 0,
        gust_period_ms: 500,
        turbulence_amplitude_mm_s: 0,
        turbulence_cell_mm: 64,
        ground_height_mm: -50,
        height_attenuation_mm: 10,
    })
    .unwrap();
    assert_eq!(zero.max_speed_mm_s(), 0);
    for point in [[0, 0, 0], [-7, 1000, 3], [i64::MAX, i64::MIN, 5]] {
        for time in [0u64, 1, 12_345, u64::MAX] {
            assert_eq!(zero.sample(point, time), WindSample::STILL);
        }
    }

    let points = source_points();
    let input = instances(&points, 800, 250, 65_535);
    let output = pose_scatter_instances(zero, pose_config(777), &input, budget()).unwrap();
    assert_eq!(output.len(), input.len());
    for (pose, instance) in output.instances.iter().zip(&input) {
        assert_eq!(pose.key, instance.key);
        assert_eq!(pose.position_mm, instance.position_mm);
        assert_eq!(pose.height_mm, instance.height_mm);
        assert_eq!(pose.wind, ScatterWindPose::still());
        assert_eq!(pose.interaction, ScatterWindPose::still());
        assert_eq!(pose.combined, ScatterWindPose::still());
    }
    assert!(output.cache_key.interactions.is_none());
    assert_eq!(output.cache_key.wind_version, SCATTER_WIND_VERSION);
}

#[test]
fn sampling_and_posing_replay_bit_identically() {
    // Recorded inputs must reproduce identical bits on a second call, including
    // the reported work counters and the complete cache key.
    let field = turbulent_wind();
    let points = source_points();
    let input = instances(&points, 900, 400, 40_000);
    let first = pose_scatter_instances(field, pose_config(1234), &input, budget()).unwrap();
    let second = pose_scatter_instances(field, pose_config(1234), &input, budget()).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.instance_samples, input.len() as u64);
    assert_eq!(
        first.pose_work,
        (input.len() as u64) * POSE_WORK_PER_INSTANCE
    );
    let sample = field.sample([137, 500, -42], 9_999);
    assert_eq!(sample, field.sample([137, 500, -42], 9_999));
    assert!(!sample.is_still());
    assert_eq!(sample.velocity_mm_s[1], 0);
}

#[test]
fn instance_slice_order_does_not_change_the_output() {
    // Output order is the structural key order, so permuting the input slice
    // must not change a single pose.
    let field = steady_wind(1500);
    let points = source_points();
    let input = instances(&points, 700, 300, 30_000);
    let mut reversed = input.clone();
    reversed.reverse();
    let forward = pose_scatter_instances(field, pose_config(42), &input, budget()).unwrap();
    let backward = pose_scatter_instances(field, pose_config(42), &reversed, budget()).unwrap();
    assert_eq!(forward, backward);
    assert!(forward
        .instances
        .windows(2)
        .all(|pair| pair[0].key < pair[1].key));
}

#[test]
fn duplicate_instance_keys_are_rejected() {
    // Identity is the full structural key; two poses for one key are an error,
    // not an arbitrary winner.
    let field = steady_wind(1000);
    let points = source_points();
    let first = points[0];
    let input = vec![
        ScatterWindInstance::from_point(first, 500, 200, 0).unwrap(),
        ScatterWindInstance::from_point(first, 600, 200, 0).unwrap(),
    ];
    assert_eq!(
        pose_scatter_instances(field, pose_config(0), &input, budget()),
        Err(ScatterWindError::DuplicateInstanceKey(first.key))
    );
}

#[test]
fn tilt_and_bend_are_clamped_at_the_configured_limits() {
    // Extreme load, minimal mass and maximal compliance must still land inside
    // the hard clamps, for the wind layer and the combined layer.
    let field = steady_wind(1_500_000);
    let points = source_points();
    // Two instances above the height ramp so the wind layer reaches its own
    // limit, and a brush placed downwind of them so both layers lean toward +X
    // and their sum provably exceeds the clamp.
    let input = vec![
        ScatterWindInstance::new(points[0].key, [1000, 500, 50], 4000, 1, 65_535).unwrap(),
        ScatterWindInstance::new(points[1].key, [1500, 500, -50], 4000, 1, 65_535).unwrap(),
    ];
    let config = ScatterWindPoseConfig {
        time_ms: 0,
        max_tilt_milli_deg: 30_000,
        reference_mass_g: 1_000,
        max_bend_mm: 250,
    };
    let mut output = pose_scatter_instances(field, config, &input, budget()).unwrap();
    let max_tilt = config.max_tilt_milli_deg as i32;
    for pose in &output.instances {
        assert!(
            pose.wind.tilt_magnitude_milli_deg() <= max_tilt,
            "wind tilt {} exceeds clamp",
            pose.wind.tilt_magnitude_milli_deg()
        );
        assert!(pose.wind.bend_magnitude_mm() <= i64::from(config.max_bend_mm));
    }
    assert!(output
        .instances
        .iter()
        .any(|pose| pose.wind.tilt_magnitude_milli_deg() > 0));

    let hits: Vec<ScatterInteraction> = (0..8)
        .map(|id| ScatterInteraction::sphere(id, [0, 500, 0], 20_000, 65_535, 0).unwrap())
        .collect();
    let set = ScatterInteractionSet::new(hits, budget()).unwrap();
    output.apply_interactions(&set, budget()).unwrap();
    // Both layers push toward +X, so the summed lean exceeds the limit and the
    // composed pose must land back on the clamp rather than beyond it.
    let mut clamped = false;
    for pose in &output.instances {
        assert!(pose.combined.tilt_magnitude_milli_deg() <= max_tilt);
        assert!(pose.combined.bend_magnitude_mm() <= i64::from(config.max_bend_mm));
        assert!(pose.interaction.tilt_milli_deg[0] > 0);
        assert!(pose.wind.tilt_milli_deg[0] > 0);
        assert!(
            pose.wind.tilt_magnitude_milli_deg() + pose.interaction.tilt_magnitude_milli_deg()
                > max_tilt
        );
        assert!(pose.combined.tilt_magnitude_milli_deg() >= max_tilt - 1);
        clamped = true;
    }
    assert!(clamped, "the combined clamp must be exercised");
}

#[test]
fn interaction_falloff_is_local_and_far_instances_stay_at_baseline() {
    // A single spherical brush must deform only instances inside its radius;
    // everything else keeps bit-identical wind bytes.
    let field = steady_wind(1200);
    let points = source_points();
    let input = instances(&points, 900, 300, 40_000);
    let mut output = pose_scatter_instances(field, pose_config(9), &input, budget()).unwrap();
    let baseline: Vec<_> = output.instances.iter().map(|pose| pose.wind).collect();

    let brush = ScatterInteraction::sphere(3, [250, 50, 250], 300, 65_535, 9).unwrap();
    let set = ScatterInteractionSet::new(vec![brush], budget()).unwrap();
    output.apply_interactions(&set, budget()).unwrap();

    let mut touched = 0usize;
    let mut untouched = 0usize;
    for (pose, wind) in output.instances.iter().zip(&baseline) {
        let mut distance_sq = 0i128;
        for axis in 0..3 {
            let delta = i128::from(pose.position_mm[axis]) - i128::from([250, 50, 250][axis]);
            distance_sq += delta * delta;
        }
        let inside = distance_sq < 300i128 * 300;
        assert_eq!(pose.wind, *wind, "wind baseline must never change");
        if inside {
            touched += 1;
            assert!(!pose.interaction.is_still());
            assert_ne!(pose.combined, pose.wind);
        } else {
            untouched += 1;
            assert_eq!(pose.interaction, ScatterWindPose::still());
            assert_eq!(pose.combined, *wind);
        }
    }
    assert!(touched > 0, "brush must reach at least one instance");
    assert!(untouched > 0, "request must contain far instances");
    assert_eq!(output.cache_key.interactions.as_ref(), Some(&set));
}

#[test]
fn interaction_sets_are_canonical_and_reject_duplicate_ids() {
    // Composition order comes from the stable id, never from Vec order.
    let field = steady_wind(900);
    let points = source_points();
    let input = instances(&points, 600, 200, 20_000);
    let brush_a = ScatterInteraction::sphere(2, [400, 50, 400], 250, 40_000, 5).unwrap();
    let brush_b = ScatterInteraction::capsule(1, [0, 0, 0], [0, 0, 500], 200, 60_000, 5).unwrap();
    let forward = ScatterInteractionSet::new(vec![brush_a, brush_b], budget()).unwrap();
    let backward = ScatterInteractionSet::new(vec![brush_b, brush_a], budget()).unwrap();
    assert_eq!(forward, backward);
    assert_eq!(forward.interactions()[0].id, 1);

    let mut first = pose_scatter_instances(field, pose_config(5), &input, budget()).unwrap();
    first.apply_interactions(&forward, budget()).unwrap();
    let mut second = pose_scatter_instances(field, pose_config(5), &input, budget()).unwrap();
    second.apply_interactions(&backward, budget()).unwrap();
    assert_eq!(first, second);

    assert_eq!(
        ScatterInteractionSet::new(vec![brush_a, brush_a], budget()),
        Err(ScatterWindError::DuplicateInteractionId(2))
    );
    assert_eq!(
        ScatterInteraction::sphere(9, [0; 3], 0, 1, 0),
        Err(ScatterWindError::InvalidInteractionRadius)
    );
}

#[test]
fn clearing_interactions_restores_the_wind_baseline_exactly() {
    // Undo is an assignment from the retained baseline, so the restored output
    // is equal to the pre-interaction output including its cache key.
    let field = turbulent_wind();
    let points = source_points();
    let input = instances(&points, 850, 500, 50_000);
    let original = pose_scatter_instances(field, pose_config(321), &input, budget()).unwrap();
    let brush = ScatterInteraction::sphere(4, [200, 40, 200], 400, 65_535, 321).unwrap();
    let set = ScatterInteractionSet::new(vec![brush], budget()).unwrap();

    let mut output = original.clone();
    output.apply_interactions(&set, budget()).unwrap();
    assert_ne!(output, original);
    output.clear_interactions();
    assert_eq!(output, original);
    assert!(output.cache_key.interactions.is_none());
    for pose in &output.instances {
        assert_eq!(pose.combined, pose.wind);
        assert_eq!(pose.interaction, ScatterWindPose::still());
    }
}

#[test]
fn generation_budgets_fail_closed_without_partial_output() {
    // Every generation limit rejects the whole request; the caller keeps no
    // truncated prefix and no budget-dependent subset.
    let field = steady_wind(1000);
    let points = source_points();
    let input = instances(&points, 500, 200, 0);
    assert!(input.len() > 1);

    let mut narrow = budget();
    narrow.max_instances = input.len() - 1;
    assert_eq!(
        pose_scatter_instances(field, pose_config(0), &input, narrow),
        Err(ScatterWindError::InstanceBudgetExceeded {
            required: input.len(),
            limit: input.len() - 1,
        })
    );

    let mut narrow = budget();
    narrow.max_pose_bytes = 1;
    assert!(matches!(
        pose_scatter_instances(field, pose_config(0), &input, narrow),
        Err(ScatterWindError::PoseBytesBudgetExceeded { .. })
    ));

    let mut narrow = budget();
    narrow.max_total_work = POSE_WORK_PER_INSTANCE - 1;
    assert!(matches!(
        pose_scatter_instances(field, pose_config(0), &input, narrow),
        Err(ScatterWindError::WorkBudgetExceeded { .. })
    ));

    let mut narrow = budget();
    narrow.max_instance_work = POSE_WORK_PER_INSTANCE - 1;
    assert!(matches!(
        pose_scatter_instances(field, pose_config(0), &input, narrow),
        Err(ScatterWindError::WorkBudgetExceeded { .. })
    ));
}

#[test]
fn interaction_work_budget_is_checked_before_any_write() {
    // An over-budget overlay must leave the previous output untouched, so a
    // failed frame cannot publish a partially deformed result.
    let field = steady_wind(1000);
    let points = source_points();
    let input = instances(&points, 500, 200, 0);
    let mut output = pose_scatter_instances(field, pose_config(1), &input, budget()).unwrap();
    let brush = ScatterInteraction::sphere(1, [0; 3], 10_000, 65_535, 1).unwrap();
    let set = ScatterInteractionSet::new(vec![brush], budget()).unwrap();
    let before = output.clone();

    let mut narrow = budget();
    narrow.max_interaction_work = 0;
    assert_eq!(
        output.apply_interactions(&set, narrow),
        Err(ScatterWindError::InteractionWorkBudgetExceeded {
            required: input.len() as u64,
            limit: 0,
        })
    );
    assert_eq!(output, before);

    let mut narrow = budget();
    narrow.max_interactions = 0;
    assert_eq!(
        output.apply_interactions(&set, narrow),
        Err(ScatterWindError::InteractionBudgetExceeded {
            required: 1,
            limit: 0,
        })
    );
    assert_eq!(output, before);
}

#[test]
fn turbulence_noise_is_centered_around_the_steady_speed() {
    // The hash noise must be two-sided: a one-sided or systematically biased
    // generator would shift every instance the same way. The base speed is set
    // above the turbulence amplitude so the non-negative speed rule never clips.
    let field = turbulent_wind();
    let direction = field.direction_milli();
    assert_eq!(direction, [1000, 0]);
    let mut samples = Vec::new();
    for x in (0..4000).step_by(137) {
        for z in (0..4000).step_by(211) {
            for time in [0u64, 97, 194, 291] {
                samples.push(field.sample([x, 1000, z], time));
            }
        }
    }
    let count = samples.len() as i64;
    assert!(count > 300);
    let mean = samples
        .iter()
        .map(|sample| i64::from(sample.velocity_mm_s[0]))
        .sum::<i64>()
        / count;
    let minimum = samples
        .iter()
        .map(|sample| sample.velocity_mm_s[0])
        .min()
        .unwrap();
    let maximum = samples
        .iter()
        .map(|sample| sample.velocity_mm_s[0])
        .max()
        .unwrap();
    // Analytic speed is 2000 mm/s; turbulence adds at most 500 mm/s each way.
    assert!((1900..=2100).contains(&mean), "biased mean {mean}");
    assert!(minimum < 1600, "no negative excursion: {minimum}");
    assert!(maximum > 2400, "no positive excursion: {maximum}");
    assert!(samples
        .iter()
        .all(|sample| sample.velocity_mm_s[2] == 0 && sample.velocity_mm_s[1] == 0));
    // The reported strength must track the actual horizontal magnitude.
    for sample in &samples {
        let magnitude = i64::from(sample.velocity_mm_s[0]).abs();
        let expected = (magnitude * i64::from(u16::MAX) / 2500).min(i64::from(u16::MAX)) as u16;
        assert_eq!(sample.strength01, expected);
    }
}

#[test]
fn gust_envelope_is_periodic_and_zero_amplitude_stays_steady() {
    // One configured period must reproduce the same gust phase, and a zero gust
    // amplitude must not contribute even when the period is short.
    let gusty = ScatterWindField::new(ScatterWindConfig {
        seed: 3,
        version: 1,
        direction_milli: [0, 1000],
        base_speed_mm_s: 1000,
        gust_amplitude_mm_s: 800,
        gust_period_ms: 400,
        turbulence_amplitude_mm_s: 0,
        turbulence_cell_mm: 50,
        ground_height_mm: 0,
        height_attenuation_mm: 10,
    })
    .unwrap();
    let point = [123, 50, -456];
    assert_eq!(gusty.sample(point, 0), gusty.sample(point, 400));
    assert_eq!(gusty.sample(point, 133), gusty.sample(point, 533));
    assert_ne!(gusty.sample(point, 0), gusty.sample(point, 200));

    let steady = steady_wind(1000);
    for time in 0..64 {
        assert_eq!(
            steady.sample(point, time),
            steady.sample(point, time + 1000)
        );
    }
    assert!(!steady.sample(point, 0).is_still());
}

#[test]
fn ground_plane_is_calm_and_full_strength_above_the_attenuation_height() {
    // The height ramp is a hard zero at or below the ground plane, so no
    // instance is blown through the terrain surface.
    let field = steady_wind(1000);
    assert!(field.sample([0, 0, 0], 0).is_still());
    assert!(field.sample([0, -5000, 0], 0).is_still());
    let full = field.sample([0, 100, 0], 0);
    assert_eq!(full.velocity_mm_s, [1000, 0, 0]);
    assert_eq!(full.strength01, u16::MAX);
    let ramped = field.sample([0, 50, 0], 0);
    assert_eq!(ramped.velocity_mm_s[0], 500);
}

#[test]
fn capsule_falloff_matches_the_radius_and_span() {
    // The capsule projects onto its segment: points beside the segment are
    // inside the radius, points past the cap are outside.
    let field = steady_wind(1000);
    let points = source_points();
    let input = instances(&points, 500, 200, 0);
    let mut output = pose_scatter_instances(field, pose_config(2), &input, budget()).unwrap();
    let capsule = ScatterInteraction::capsule(7, [0, 0, 0], [0, 0, 500], 180, 65_535, 2).unwrap();
    let set = ScatterInteractionSet::new(vec![capsule], budget()).unwrap();
    output.apply_interactions(&set, budget()).unwrap();
    for pose in &output.instances {
        let on_segment = (0..=500).contains(&pose.position_mm[2]);
        let polar = pose.position_mm[0].abs().max(pose.position_mm[1].abs());
        let inside = on_segment && polar < 180;
        if inside {
            assert!(!pose.interaction.is_still());
        } else if polar >= 180 {
            assert_eq!(pose.combined, pose.wind);
        }
    }
}

#[test]
fn wind_field_rejects_unusable_author_parameters() {
    // Validation is explicit rather than silently substituting defaults.
    let base = ScatterWindConfig {
        seed: 0,
        version: 0,
        direction_milli: [1000, 0],
        base_speed_mm_s: 10,
        gust_amplitude_mm_s: 0,
        gust_period_ms: 100,
        turbulence_amplitude_mm_s: 0,
        turbulence_cell_mm: 10,
        ground_height_mm: 0,
        height_attenuation_mm: 10,
    };
    assert_eq!(
        ScatterWindField::new(ScatterWindConfig {
            direction_milli: [0, 0],
            ..base
        }),
        Err(ScatterWindError::InvalidDirection)
    );
    assert_eq!(
        ScatterWindField::new(ScatterWindConfig {
            gust_period_ms: 0,
            ..base
        }),
        Err(ScatterWindError::InvalidGustPeriod)
    );
    assert_eq!(
        ScatterWindField::new(ScatterWindConfig {
            turbulence_amplitude_mm_s: 5,
            turbulence_cell_mm: 0,
            ..base
        }),
        Err(ScatterWindError::InvalidTurbulenceCell)
    );
    assert_eq!(
        ScatterWindField::new(ScatterWindConfig {
            height_attenuation_mm: 0,
            ..base
        }),
        Err(ScatterWindError::InvalidHeightAttenuation)
    );
    assert!(ScatterWindField::new(base).is_ok());

    let points = source_points();
    let input = instances(&points, 100, 100, 0);
    assert_eq!(
        pose_scatter_instances(
            steady_wind(10),
            ScatterWindPoseConfig {
                max_tilt_milli_deg: 90_001,
                ..pose_config(0)
            },
            &input,
            budget()
        ),
        Err(ScatterWindError::InvalidMaxTilt)
    );
    assert_eq!(
        pose_scatter_instances(
            steady_wind(10),
            ScatterWindPoseConfig {
                reference_mass_g: 0,
                ..pose_config(0)
            },
            &input,
            budget()
        ),
        Err(ScatterWindError::InvalidReferenceMass)
    );
    assert_eq!(
        ScatterWindInstance::new(
            ScatterCandidateKey {
                kernel_version: 1,
                seed: 0,
                version: 0,
                salt: 0,
                grid_spacing_mm: 1,
                grid: crate::SectorCoord::new(0, 0, 0),
            },
            [0; 3],
            10,
            0,
            0
        ),
        Err(ScatterWindError::InvalidInstanceMass)
    );
}

#[test]
fn mass_and_compliance_reduce_and_increase_the_lean() {
    // Rigidity must be monotonic: heavier leans less, softer leans more, and a
    // rigid instance keeps the exact identity pose under moderate wind.
    let field = steady_wind(1200);
    let points = source_points();
    let point = points[0];
    let config = pose_config(0);
    let light = pose_scatter_instances(
        field,
        config,
        &[ScatterWindInstance::from_point(point, 800, 100, 65_535).unwrap()],
        budget(),
    )
    .unwrap();
    let heavy = pose_scatter_instances(
        field,
        config,
        &[ScatterWindInstance::from_point(point, 800, 3000, 65_535).unwrap()],
        budget(),
    )
    .unwrap();
    let rigid = pose_scatter_instances(
        field,
        config,
        &[ScatterWindInstance::from_point(point, 800, 100, 0).unwrap()],
        budget(),
    )
    .unwrap();
    assert!(
        light.instances[0].wind.tilt_magnitude_milli_deg()
            > heavy.instances[0].wind.tilt_magnitude_milli_deg()
    );
    assert_eq!(rigid.instances[0].wind.tilt_magnitude_milli_deg(), 0);
    assert_eq!(rigid.instances[0].wind.bend_magnitude_mm(), 0);
    assert_eq!(rigid.instances[0].combined, rigid.instances[0].wind);
    assert!(light.instances[0].wind.bend_offset_mm[0] > 0);
}
