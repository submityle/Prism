// The CPU oracle is the only place where the one-bounce GI estimate can be
// checked against hand arithmetic: the GPU candidate radiance is already the
// evaluator's full response, so these tests pin the *reference* formula
// `albedo_hit/π · Σ E_i · max(N_hit·L_i, 0) · visibility_i` and its guards.

use super::*;
use crate::lighting::{
    ExtractedLightingInputs, LightingAreaInput, LightingDirectionalInput, LightingPunctualInput,
};

const PI: f32 = core::f32::consts::PI;

/// Fixture recap: hit at `[0,0,-1]` with shading normal `+Z`, primary surface
/// normal `-Z` and albedo `[0.8, 0.5, 0.25]`, emission `[4, 2, 1]`.
fn single_candidate(incident: Option<&GiHitIncident<'_>>) -> (LightingGiCandidateInput, [f32; 3]) {
    let (scene, ray, hit) = candidate_fixture();
    let (surfaces, ids, radiance) = candidate_inputs();
    let batches = match incident {
        Some(incident) => build_gi_candidates_reference_with_incident(
            &scene,
            &[ray],
            &[hit],
            &surfaces,
            &ids,
            7,
            &radiance,
            incident,
        ),
        None => build_gi_candidates_reference(&scene, &[ray], &[hit], &surfaces, &ids, 7, &radiance),
    }
    .expect("fixture is a valid GI candidate batch");
    (batches[0][0], radiance[0])
}

fn analytic<'a>(
    inputs: &'a ExtractedLightingInputs,
    albedo: &'a [[f32; 3]],
) -> GiHitIncident<'a> {
    GiHitIncident {
        albedo,
        lighting: NativeGiIncidentLighting::Analytic(inputs),
    }
}

fn luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Primary-surface diffuse contribution of one directional light, i.e. what the
/// direct lane on the primary surface sees. Deliberately computed with the
/// primary normal and primary albedo, never the hit point.
fn primary_direct(inputs: &ExtractedLightingInputs, primary_albedo: [f32; 3]) -> f32 {
    let light = inputs.directionals[0];
    let length = light
        .direction_to_light
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    let direction = light.direction_to_light.map(|v| v / length);
    // The primary surface faces the incoming ray: normal -Z, ray direction -Z.
    let cosine = (-direction[2]).max(0.0);
    luminance([
        primary_albedo[0] * light.illuminance[0] * light.visibility * cosine / PI,
        primary_albedo[1] * light.illuminance[1] * light.visibility * cosine / PI,
        primary_albedo[2] * light.illuminance[2] * light.visibility * cosine / PI,
    ])
}

/// Regression guard: no incident publication means the emission-only reference,
/// bit for bit. Adding the new parameter must not perturb one ULP of a scene
/// that publishes no lights.
#[test]
fn emission_only_incident_is_bit_identical_to_the_emission_reference() {
    let (legacy, emission) = single_candidate(None);
    let empty = ExtractedLightingInputs::default();
    let albedo = [[0.5, 0.5, 0.5]];
    let (with_empty, _) = single_candidate(Some(&analytic(&empty, &albedo)));
    assert_eq!(legacy.radiance.map(f32::to_bits), emission.map(f32::to_bits));
    assert_eq!(
        legacy.position.map(f32::to_bits),
        with_empty.position.map(f32::to_bits)
    );
    assert_eq!(
        legacy.normal.map(f32::to_bits),
        with_empty.normal.map(f32::to_bits)
    );
    assert_eq!(
        legacy.radiance.map(f32::to_bits),
        with_empty.radiance.map(f32::to_bits)
    );
    assert_eq!(legacy.target_pdf.to_bits(), with_empty.target_pdf.to_bits());
    assert_eq!(legacy.source_pdf.to_bits(), with_empty.source_pdf.to_bits());
    assert_eq!(
        legacy.selection_u01.to_bits(),
        with_empty.selection_u01.to_bits()
    );
    assert_eq!(
        legacy.visibility.to_bits(),
        with_empty.visibility.to_bits()
    );
}

/// One directional light facing the hit point contributes `albedo/π · E · cos`
/// with the *hit* normal and the *hit* albedo; the same light from behind
/// contributes exactly zero (not a negative cosine).
#[test]
fn directional_incident_uses_hit_normal_and_hit_albedo() {
    let hit_albedo = [[0.5, 0.25, 0.125]];
    let mut inputs = ExtractedLightingInputs::default();
    // Deliberately not unit length: the oracle must normalize, as the shader does.
    inputs.directionals = vec![LightingDirectionalInput {
        direction_to_light: [0.0, 0.0, 3.0],
        illuminance: [2.0, 4.0, 8.0],
        visibility: 0.5,
        _padding: 0.0,
    }];
    let (front, emission) = single_candidate(Some(&analytic(&inputs, &hit_albedo)));
    for channel in 0..3 {
        // Hand arithmetic: cos = dot([0,0,1], [0,0,1]) = 1.
        let expected =
            hit_albedo[0][channel] * inputs.directionals[0].illuminance[channel] * 0.5 / PI;
        assert!(
            (front.radiance[channel] - (emission[channel] + expected)).abs()
                <= 1.0e-6 * expected.abs().max(1.0),
            "channel {channel}: {} vs {}",
            front.radiance[channel],
            emission[channel] + expected
        );
    }
    // The candidate target is the primary surface's Lambert integrand of that
    // hit radiance, so it must move with the incident term.
    let primary_albedo = [0.8, 0.5, 0.25];
    let (dark, _) = single_candidate(None);
    assert!(front.target_pdf > dark.target_pdf);

    inputs.directionals[0].direction_to_light = [0.0, 0.0, -1.0];
    let (back, back_emission) = single_candidate(Some(&analytic(&inputs, &hit_albedo)));
    assert_eq!(
        back.radiance.map(f32::to_bits),
        back_emission.map(f32::to_bits),
        "a back-facing light must contribute an exact zero, never a negative cosine"
    );
    assert_eq!(back.normal, [0.0, 0.0, 1.0], "hit normal, not primary normal");
    assert_ne!(
        primary_direct(&inputs, primary_albedo).to_bits(),
        0.0f32.to_bits(),
        "the same light still lights the primary surface through the direct lane"
    );
}

/// Punctual and spot lights use the composite constants: `1/max(d², 1e-4)`, the
/// range window `(1 - min(d²/range², 1)²)²`, and `cone²` of the scaled spot
/// cosine. Inside/outside each window must be exact, not approximately zero.
#[test]
fn punctual_and_spot_incident_respect_range_and_cone() {
    let hit_albedo = [[1.0, 1.0, 1.0]];
    // Hit is [0,0,-1]; this light sits at [0,0,1] so d² = 4, L = +Z, cos = 1.
    let mut inputs = ExtractedLightingInputs::default();
    inputs.punctuals = vec![LightingPunctualInput {
        position: [0.0, 0.0, 1.0],
        range: 0.0,
        intensity: [6.0, 9.0, 12.0],
        visibility: 0.7,
        ..Default::default()
    }];
    let (open, emission) = single_candidate(Some(&analytic(&inputs, &hit_albedo)));
    for channel in 0..3 {
        let expected = inputs.punctuals[0].intensity[channel] * 0.25 * 0.7 / PI;
        assert!(
            (open.radiance[channel] - (emission[channel] + expected)).abs() <= 1.0e-6 * expected,
            "channel {channel}: {} vs {}",
            open.radiance[channel],
            emission[channel] + expected
        );
    }

    // Range 3: d² = 4 sits inside the window; the window is not unity there.
    inputs.punctuals[0].range = 3.0;
    let (windowed, windowed_emission) = single_candidate(Some(&analytic(&inputs, &hit_albedo)));
    let ratio = (4.0_f32 / 9.0).min(1.0);
    let window = (1.0 - ratio * ratio).max(0.0);
    let expected = 6.0 * 0.25 * window * window * 0.7 / PI;
    assert!((windowed.radiance[0] - (windowed_emission[0] + expected)).abs() <= 1.0e-6 * expected);

    // Range 1: d² = 4 is outside the window, so the light contributes exactly 0.
    inputs.punctuals[0].range = 1.0;
    let (outside, outside_emission) = single_candidate(Some(&analytic(&inputs, &hit_albedo)));
    assert_eq!(
        outside.radiance.map(f32::to_bits),
        outside_emission.map(f32::to_bits)
    );

    // Spot pointing back at the hit point: cone cosine 1 → cone² = 1.
    inputs.punctuals[0].range = 0.0;
    inputs.punctuals[0].direction = [0.0, 0.0, -1.0];
    inputs.punctuals[0].spot_scale = 1.0;
    inputs.punctuals[0].spot_offset = 0.0;
    let (inside_cone, inside_emission) = single_candidate(Some(&analytic(&inputs, &hit_albedo)));
    let expected = 6.0 * 0.25 * 0.7 / PI;
    assert!((inside_cone.radiance[0] - (inside_emission[0] + expected)).abs() <= 1.0e-6 * expected);

    // Spot pointing away: cone cosine clamps to 0 → cone² = 0, exactly zero.
    inputs.punctuals[0].direction = [0.0, 0.0, 1.0];
    let (outside_cone, cone_emission) = single_candidate(Some(&analytic(&inputs, &hit_albedo)));
    assert_eq!(
        outside_cone.radiance.map(f32::to_bits),
        cone_emission.map(f32::to_bits)
    );
}

/// Unavailable is an error, never "no light". Malformed publications keep the
/// same failure surface as the upload path, and an uncovered albedo table is
/// rejected instead of panicking or silently skipping the term.
#[test]
fn unavailable_or_malformed_incident_is_rejected_not_zero() {
    let (scene, ray, hit) = candidate_fixture();
    let (surfaces, ids, radiance) = candidate_inputs();
    let albedo = [[1.0, 1.0, 1.0]];
    let run = |incident: &GiHitIncident<'_>| {
        build_gi_candidates_reference_with_incident(
            &scene,
            &[ray],
            &[hit],
            &surfaces,
            &ids,
            7,
            &radiance,
            incident,
        )
        .unwrap_err()
    };
    assert_eq!(
        run(&GiHitIncident {
            albedo: &albedo,
            lighting: NativeGiIncidentLighting::Unavailable,
        }),
        GiCandidateReferenceError::InvalidIncidentLighting(TraceGpuError::IncidentLightingUnavailable)
    );
    // Area emitters are a supported publication, but a malformed one is still
    // rejected at capture instead of being skipped sample by sample.
    let mut inputs = ExtractedLightingInputs::default();
    inputs.areas.push(LightingAreaInput {
        shape_kind: [3, 1, 0, 0],
        ..Default::default()
    });
    assert_eq!(
        run(&analytic(&inputs, &albedo)),
        GiCandidateReferenceError::InvalidIncidentLighting(TraceGpuError::UnsupportedIncidentLighting)
    );
    // A well-formed emitter with zero measure contributes exactly nothing, and
    // an area publication is no longer a hard error.
    let mut flat = ExtractedLightingInputs::default();
    flat.areas.push(Default::default());
    let (with_flat, _) = single_candidate(Some(&analytic(&flat, &albedo)));
    let (without, _) = single_candidate(Some(&analytic(
        &ExtractedLightingInputs::default(),
        &albedo,
    )));
    assert_eq!(
        with_flat.radiance.map(f32::to_bits),
        without.radiance.map(f32::to_bits),
        "a zero-measure emitter must not add energy"
    );
    let empty = ExtractedLightingInputs::default();
    assert_eq!(
        run(&analytic(&empty, &[])),
        GiCandidateReferenceError::IncidentAlbedoCountMismatch {
            expected: 1,
            actual: 0,
        }
    );
    let negative = [[1.0, -1.0, 1.0]];
    assert_eq!(
        run(&analytic(&empty, &negative)),
        GiCandidateReferenceError::InvalidIncidentAlbedo(0)
    );
    assert!(gi_incident_diffuse_radiance(
        [1.0; 3],
        [0.0; 3],
        [0.0, 0.0, 1.0],
        &NativeGiIncidentLighting::Unavailable,
    )
    .is_err());
}

/// The direct lane and the GI lane never double count the same photon: a light
/// behind the primary surface reaches only the direct lane's cosine window, a
/// light in front of the hit surface reaches only the GI term. Each light moves
/// exactly one of the two numbers.
#[test]
fn direct_and_gi_lanes_do_not_double_count_one_light() {
    let hit_albedo = [[1.0, 1.0, 1.0]];
    let primary_albedo = [0.8, 0.5, 0.25];
    // Behind the primary surface (-Z side): lights the primary, misses the hit.
    let mut behind = ExtractedLightingInputs::default();
    behind.directionals = vec![LightingDirectionalInput {
        direction_to_light: [0.0, 0.0, -1.0],
        illuminance: [1.0, 1.0, 1.0],
        visibility: 1.0,
        _padding: 0.0,
    }];
    let (behind_gi, emission) = single_candidate(Some(&analytic(&behind, &hit_albedo)));
    assert_eq!(
        behind_gi.radiance.map(f32::to_bits),
        emission.map(f32::to_bits),
        "a light behind the hit point adds nothing to the bounced radiance"
    );
    let direct_only = primary_direct(&behind, primary_albedo);
    assert!(direct_only > 0.0, "the direct lane still sees that light");
    assert_eq!(
        behind_gi.target_pdf.to_bits(),
        single_candidate(None).0.target_pdf.to_bits(),
        "no scattered energy means no change to the primary estimate"
    );

    // In front of the hit surface (+Z side): lights the hit, misses the primary.
    let mut front = ExtractedLightingInputs::default();
    front.directionals = vec![LightingDirectionalInput {
        direction_to_light: [0.0, 0.0, 1.0],
        illuminance: [1.0, 1.0, 1.0],
        visibility: 1.0,
        _padding: 0.0,
    }];
    let (front_gi, front_emission) = single_candidate(Some(&analytic(&front, &hit_albedo)));
    assert!(front_gi.radiance[0] > front_emission[0]);
    assert_eq!(
        primary_direct(&front, primary_albedo).to_bits(),
        0.0f32.to_bits(),
        "that same light is beyond the primary surface's cosine window"
    );

    // The GI target is the primary's Lambert integrand of the *hit* radiance, so
    // its increment matches the hand-computed one-bounce contribution exactly.
    let increment =
        luminance(front_gi.radiance) - luminance(front_emission);
    let expected =
        luminance([1.0 / PI, 1.0 / PI, 1.0 / PI]);
    assert!((increment - expected).abs() <= 1.0e-6 * expected);
}
