//! Unit tests for the volumetric slab reference
//! (`reference_pt::medium_stack`).
//!
//! Every test here states a physical number: a closed-form `Beer-Lambert`
//! transmittance, a `Fresnel` reflectance, an energy sum, a phase-function mean,
//! or a monotone ordering over ten mean free paths. The point of the module is
//! to be checkable, so the tests check it against quantities that can be
//! re-derived by hand.

use super::*;
use crate::reference_pt::sampler::Rng;

/// A unit direction at the given cosine to the slab normal, in the `xz` plane.
fn incident_at(cosine: f32) -> Vec3 {
    let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
    Vec3::new(sine, 0.0, cosine)
}

fn normal_incidence() -> Vec3 {
    Vec3::new(0.0, 0.0, 1.0)
}

/// A non-scattering absorbing slab: `sigma_a = 5`, `d = 0.1`, `n = 1.5` in air.
fn absorbing_slab(interfaces: SlabInterfaces, exit: SlabExit) -> SlabMedium {
    SlabMedium::new(SlabMediumConfig {
        sigma_a: Vec3::splat(5.0),
        sigma_s: Vec3::ZERO,
        anisotropy: 0.0,
        thickness: 0.1,
        ior: 1.5,
        exterior_ior: 1.0,
        interfaces,
        exit,
    })
    .expect("valid absorbing slab")
}

/// A slab whose albedo is one and whose absorption is zero: a white furnace.
fn white_furnace(anisotropy: f32) -> SlabMedium {
    SlabMedium::new(SlabMediumConfig {
        sigma_a: Vec3::ZERO,
        sigma_s: Vec3::splat(1.0),
        anisotropy,
        thickness: 1.0,
        ior: 1.5,
        exterior_ior: 1.0,
        interfaces: SlabInterfaces::Fresnel,
        exit: SlabExit::Transmissive,
    })
    .expect("valid white furnace")
}

fn budget(walks: u32) -> MediumWalkBudget {
    MediumWalkBudget {
        max_events: 1024,
        max_draws: 8_000_000,
        evaluation_walks: walks,
    }
}

/// Asserts `value` is within `tolerance` of `expected` and reports both.
fn close(value: f32, expected: f32, tolerance: f32, what: &str) {
    assert!(
        (value - expected).abs() <= tolerance,
        "{what}: got {value}, expected {expected} +/- {tolerance}"
    );
}

#[test]
fn non_scattering_slab_matches_the_internal_reflection_series() {
    // At normal incidence through n = 1.5: F = 0.04 exactly, so
    //   E = exp(-5 * 0.1) = exp(-0.5) = 0.60653066
    //   T = 0.96^2 * E / (1 - 0.04^2 * E^2) = 0.559308
    //   R = 0.04 + 0.96^2 * 0.04 * E^2 / (1 - 0.04^2 * E^2) = 0.053569
    let slab = absorbing_slab(SlabInterfaces::Fresnel, SlabExit::Transmissive);
    let analytic = slab.analytic(normal_incidence()).expect("analytic");
    close(
        analytic.interface_reflectance,
        0.04,
        1.0e-6,
        "F at normal incidence",
    );
    close(analytic.cosine_inside, 1.0, 1.0e-6, "cosine inside");
    close(analytic.optical_depth.x, 0.5, 1.0e-6, "optical depth");
    close(analytic.transmittance.x, 0.559_308, 1.0e-5, "analytic T");
    close(analytic.reflectance.x, 0.053_569, 1.0e-5, "analytic R");

    let transport = slab
        .evaluate(normal_incidence(), budget(16_384), &mut Rng::seed(11))
        .expect("evaluation");
    // A standard error of a 0.56-probability estimator over 16384 walks is
    // about 0.004, so a 0.01 tolerance is roughly 2.5 sigma and the walk must
    // also agree with its own error bar.
    close(
        transport.transmitted.x,
        analytic.transmittance.x,
        0.01,
        "walked T",
    );
    close(
        transport.reflected.x,
        analytic.reflectance.x,
        0.01,
        "walked R",
    );
    assert!(
        (transport.transmitted.x - analytic.transmittance.x).abs()
            <= 5.0 * transport.transmitted_error.x,
        "walked T {} vs error bar {}",
        transport.transmitted.x,
        transport.transmitted_error.x
    );
    assert!(transport.is_finite(), "transport must be finite");
    close(transport.walks as f32, 16_384.0, 0.0, "walk count");
}

#[test]
fn oblique_response_matches_the_series_at_sixty_percent_cosine() {
    // cos_exterior = 0.6 through n = 1.5: sin^2 inside = 0.64/2.25 = 0.284444,
    // so cos_inside = sqrt(0.715556) = 0.845905. The unpolarized Fresnel
    // reflectance there is 0.064525 (rs = -0.357896, rp = 0.030982, mean of the
    // squares), not the normal-incidence 0.04.
    let slab = absorbing_slab(SlabInterfaces::Fresnel, SlabExit::Transmissive);
    let analytic = slab.analytic(incident_at(0.6)).expect("analytic");
    close(analytic.cosine_inside, 0.845_905, 1.0e-5, "cosine inside");
    close(
        analytic.interface_reflectance,
        0.064_525,
        1.0e-5,
        "F at 0.6",
    );
    close(
        analytic.optical_depth.x,
        0.591_083,
        1.0e-5,
        "optical depth at 0.6",
    );
    // E = exp(-0.591083) = 0.553727; T = (1-F)^2 E / (1 - F^2 E^2) = 0.485194,
    // R = F + (1-F)^2 F E^2 / (1 - F^2 E^2) = 0.081861.
    close(analytic.transmittance.x, 0.485_194, 1.0e-5, "analytic T");
    close(analytic.reflectance.x, 0.081_861, 1.0e-5, "analytic R");

    let transport = slab
        .evaluate(incident_at(0.6), budget(16_384), &mut Rng::seed(12))
        .expect("evaluation");
    close(
        transport.transmitted.x,
        analytic.transmittance.x,
        0.012,
        "walked T",
    );
    close(
        transport.reflected.x,
        analytic.reflectance.x,
        0.012,
        "walked R",
    );
}

#[test]
fn non_reflecting_interface_is_exactly_beer_lambert() {
    // Index-matched faces (no reflection, no bending) and sigma_a = (1, 2, 4)
    // over d = 1 give T = exp(-1), exp(-2), exp(-4) = 0.367879, 0.135335,
    // 0.018316 with R = 0. This is the configuration where "transmittance is
    // Beer-Lambert" is exact rather than approximate.
    let slab = SlabMedium::new(SlabMediumConfig {
        sigma_a: Vec3::new(1.0, 2.0, 4.0),
        sigma_s: Vec3::ZERO,
        anisotropy: 0.0,
        thickness: 1.0,
        ior: 1.0,
        exterior_ior: 1.0,
        interfaces: SlabInterfaces::NonReflecting,
        exit: SlabExit::Transmissive,
    })
    .expect("valid slab");
    let analytic = slab.analytic(normal_incidence()).expect("analytic");
    close(analytic.reflectance.x, 0.0, 0.0, "R is zero");
    close(analytic.transmittance.x, 0.367_879, 1.0e-6, "T red");
    close(analytic.transmittance.y, 0.135_335, 1.0e-6, "T green");
    close(analytic.transmittance.z, 0.018_316, 1.0e-6, "T blue");
    close(
        analytic.single_pass_transmittance.z,
        analytic.transmittance.z,
        0.0,
        "single pass equals series without interfaces",
    );

    let transport = slab
        .evaluate(normal_incidence(), budget(16_384), &mut Rng::seed(13))
        .expect("evaluation");
    close(transport.transmitted.x, 0.367_879, 0.006, "walked T red");
    close(transport.transmitted.y, 0.135_335, 0.006, "walked T green");
    close(transport.transmitted.z, 0.018_316, 0.004, "walked T blue");
    close(transport.reflected.x, 0.0, 0.0, "walked R red");
}

#[test]
fn white_furnace_conserves_energy_with_scattering() {
    // albedo = 1 and no absorption: every photon that enters must eventually
    // leave through one of the two faces, so R + T = 1 for any g and any
    // thickness, independent of the interface model.
    for anisotropy in [-0.5, 0.0, 0.5] {
        let slab = white_furnace(anisotropy);
        let transport = slab
            .evaluate(normal_incidence(), budget(8_192), &mut Rng::seed(21))
            .expect("evaluation");
        let total = transport.total();
        close(total.x, 1.0, 0.01, "white furnace R+T (g)");
        assert!(
            (total.x - 1.0).abs()
                <= 5.0 * (transport.reflected_error.x + transport.transmitted_error.x),
            "energy {total:?} outside the error bars for g = {anisotropy}"
        );
    }
}

#[test]
fn then_all_energy_is_accounted_for_in_a_lossless_slab() {
    // sigma_a = sigma_s = 0 is the degenerate no-medium case: only the two
    // interfaces act, and the analytic series gives R + T = 1 exactly
    // (T = (1-F)/(1+F) = 0.923077, R = 2F/(1+F) = 0.076923 at F = 0.04).
    let slab = SlabMedium::new(SlabMediumConfig {
        sigma_a: Vec3::ZERO,
        sigma_s: Vec3::ZERO,
        anisotropy: 0.0,
        thickness: 0.5,
        ior: 1.5,
        exterior_ior: 1.0,
        interfaces: SlabInterfaces::Fresnel,
        exit: SlabExit::Transmissive,
    })
    .expect("valid slab");
    let analytic = slab.analytic(normal_incidence()).expect("analytic");
    close(analytic.transmittance.x, 0.923_077, 1.0e-5, "analytic T");
    close(analytic.reflectance.x, 0.076_923, 1.0e-5, "analytic R");
    close(
        (analytic.reflectance.x + analytic.transmittance.x),
        1.0,
        1.0e-6,
        "R + T",
    );

    let transport = slab
        .evaluate(normal_incidence(), budget(8_192), &mut Rng::seed(22))
        .expect("evaluation");
    close(
        transport.reflected.x + transport.transmitted.x,
        1.0,
        0.005,
        "walked R + T",
    );
}

#[test]
fn single_interface_limit_has_no_internal_reflection() {
    // An absorbing far face removes the internal reflection series entirely, so
    // the reflected fraction is exactly the entry Fresnel term (0.04 at normal
    // incidence) and nothing is transmitted. This is the "one interface, one
    // absorbing volume" boundary case the material IR describes, and it is
    // deterministic: sigma_s = 0 leaves the photon's direction fixed, so it can
    // never turn back toward the entry face.
    let slab = absorbing_slab(SlabInterfaces::Fresnel, SlabExit::Absorbing);
    let analytic = slab.analytic(normal_incidence()).expect("analytic");
    close(analytic.reflectance.x, 0.04, 1.0e-6, "analytic R");
    close(analytic.transmittance.x, 0.0, 0.0, "analytic T");

    let transport = slab
        .evaluate(normal_incidence(), budget(512), &mut Rng::seed(23))
        .expect("evaluation");
    close(transport.reflected.x, 0.04, 1.0e-5, "walked R");
    close(transport.transmitted.x, 0.0, 0.0, "walked T");
}

#[test]
fn absorbing_exit_is_not_a_mirror_while_scattering_can_turn_light_back() {
    // With scattering, photons can return to the entry face, so the absorbed
    // far face still reflects more than F: the exit is an absorber, not a
    // dielectric mirror, and the extra reflection comes from the volume.
    let slab = SlabMedium::new(SlabMediumConfig {
        sigma_a: Vec3::splat(0.05),
        sigma_s: Vec3::splat(2.0),
        anisotropy: 0.0,
        thickness: 1.0,
        ior: 1.5,
        exterior_ior: 1.0,
        interfaces: SlabInterfaces::Fresnel,
        exit: SlabExit::Absorbing,
    })
    .expect("valid scattering slab");
    let transport = slab
        .evaluate(normal_incidence(), budget(8_192), &mut Rng::seed(24))
        .expect("evaluation");
    assert!(
        transport.reflected.x > 0.2,
        "volume backscatter should exceed F = 0.04, got {}",
        transport.reflected.x
    );
    close(
        transport.transmitted.x,
        0.0,
        0.0,
        "no transmission past an absorber",
    );
    assert!(
        transport.reflected.x + transport.transmitted.x < 1.0,
        "an absorbing exit cannot conserve energy, got {:?}",
        transport.total()
    );
}

#[test]
fn internal_reflection_strictly_exceeds_the_single_pass_answer() {
    // T_series / T_single = 1 / (1 - F^2 E^2) > 1 and R_series > F, so the
    // single-pass values are a strict lower bound whenever energy can bounce
    // back into the slab. At F = 0.04, E = exp(-0.5) the ratio is
    // 1/0.999411 = 1.000589.
    let slab = absorbing_slab(SlabInterfaces::Fresnel, SlabExit::Transmissive);
    let analytic = slab.analytic(normal_incidence()).expect("analytic");
    assert!(
        analytic.transmittance.x > analytic.single_pass_transmittance.x,
        "series T {} must exceed single pass {}",
        analytic.transmittance.x,
        analytic.single_pass_transmittance.x
    );
    close(
        analytic.transmittance.x / analytic.single_pass_transmittance.x,
        1.000_589,
        1.0e-5,
        "series to single-pass ratio",
    );
    assert!(
        analytic.reflectance.x > analytic.interface_reflectance,
        "series R {} must exceed F {}",
        analytic.reflectance.x,
        analytic.interface_reflectance
    );
}

#[test]
fn transmittance_decreases_monotonically_across_ten_mean_free_paths() {
    // One mean free path is d = 1 / sigma_t = 1 m here; over ten of them the
    // walked transmittance must fall strictly and match exp(-d) at each step.
    let mut previous = f32::INFINITY;
    for step in 1..=10 {
        let thickness = step as f32;
        let slab = SlabMedium::new(SlabMediumConfig {
            sigma_a: Vec3::splat(1.0),
            sigma_s: Vec3::ZERO,
            anisotropy: 0.0,
            thickness,
            ior: 1.0,
            exterior_ior: 1.0,
            interfaces: SlabInterfaces::NonReflecting,
            exit: SlabExit::Transmissive,
        })
        .expect("valid slab");
        let transport = slab
            .evaluate(normal_incidence(), budget(8_192), &mut Rng::seed(30 + step))
            .expect("evaluation");
        let transmitted = transport.transmitted.x;
        assert!(
            transmitted < previous,
            "T at {thickness} m ({transmitted}) must be below {previous}"
        );
        close(
            transmitted,
            (-thickness).exp(),
            0.02,
            "walked T against exp(-d)",
        );
        previous = transmitted;
    }
    // Ten mean free paths leave exp(-10) = 4.54e-5, so the tail is optically
    // thin and the last value must be far below the first.
    assert!(previous < 1.0e-3, "ten mfp transmittance is {previous}");
}

#[test]
fn phase_function_mean_cosine_equals_anisotropy() {
    // The Henyey-Greenstein inverse must reproduce <cos theta> = g for every g,
    // and g = 0 must be indistinguishable from the isotropic branch.
    for anisotropy in [-0.9, -0.5, 0.0, 1.0e-4, 0.5, 0.9] {
        let mut source = Rng::seed(40);
        let reference = Vec3::new(0.0, 0.0, 1.0);
        let walks = 40_000;
        let mut sum = 0.0f64;
        let mut sum_squares = 0.0f64;
        for _ in 0..walks {
            let sampled = sample_phase(reference, anisotropy, &mut source);
            let cosine = f64::from(sampled.dot(reference));
            sum += cosine;
            sum_squares += cosine * cosine;
        }
        let mean = sum / f64::from(walks);
        let variance = (sum_squares / f64::from(walks)) - mean * mean;
        let error = (variance / f64::from(walks)).max(0.0).sqrt();
        assert!(
            (mean - f64::from(anisotropy)).abs() <= 5.0 * error + 0.002,
            "mean cosine {mean} should be g = {anisotropy} (se {error})"
        );
    }
}

#[test]
fn isotropic_branch_matches_the_zero_anisotropy_limit() {
    // |g| below the epsilon takes the uniform-cosine branch; it must agree in
    // distribution with the g = 0.0005 inverted formula.
    let reference = Vec3::new(0.0, 0.0, 1.0);
    let mut isotropic = Rng::seed(41);
    let mut tiny = Rng::seed(41);
    let mut difference = 0.0f64;
    let samples = 4_000;
    for _ in 0..samples {
        let a = sample_phase(reference, 0.0, &mut isotropic);
        let b = sample_phase(reference, 0.0005, &mut tiny);
        difference += f64::from((a.dot(reference) - b.dot(reference)).abs());
    }
    let average = difference / f64::from(samples);
    assert!(
        average < 0.01,
        "g = 0 and g = 5e-4 mean absolute cosine difference {average}"
    );
}

#[test]
fn overrunning_the_event_budget_is_a_structured_error() {
    // A thick scattering slab needs many events; with a budget of one event the
    // walk stops immediately instead of looping.
    let slab = white_furnace(0.5);
    let error = slab
        .evaluate(
            normal_incidence(),
            MediumWalkBudget {
                max_events: 1,
                max_draws: 1_000,
                evaluation_walks: 4,
            },
            &mut Rng::seed(50),
        )
        .expect_err("one event cannot resolve a scattering slab");
    assert_eq!(error, MediumReferenceError::EventBudgetExceeded);
    assert_eq!(
        error.to_string(),
        "medium reference failed: EventBudgetExceeded"
    );
}

#[test]
fn overrunning_the_draw_budget_is_a_structured_error() {
    let slab = white_furnace(0.0);
    let error = slab
        .evaluate(
            normal_incidence(),
            MediumWalkBudget {
                max_events: 1024,
                max_draws: 1,
                evaluation_walks: 4,
            },
            &mut Rng::seed(51),
        )
        .expect_err("one draw cannot resolve a walk");
    assert_eq!(error, MediumReferenceError::DrawBudgetExceeded);
}

#[test]
fn degenerate_budgets_and_inputs_are_rejected() {
    let slab = white_furnace(0.0);
    assert_eq!(
        slab.evaluate(
            normal_incidence(),
            MediumWalkBudget {
                max_events: 0,
                max_draws: 8,
                evaluation_walks: 4,
            },
            &mut Rng::seed(52),
        )
        .expect_err("zero events"),
        MediumReferenceError::InvalidBudget
    );
    assert_eq!(
        slab.evaluate(
            normal_incidence(),
            MediumWalkBudget {
                max_events: 8,
                max_draws: 8,
                evaluation_walks: 1,
            },
            &mut Rng::seed(52),
        )
        .expect_err("one walk has no standard error"),
        MediumReferenceError::InvalidBudget
    );
    // A direction pointing away from the slab, a non-unit direction, and a
    // direction with zero z are all rejected before any work starts.
    for direction in [
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::splat(0.0),
        Vec3::new(0.0, 0.0, 2.0),
    ] {
        assert_eq!(
            slab.evaluate(direction, budget(8), &mut Rng::seed(53))
                .expect_err("invalid incident"),
            MediumReferenceError::InvalidIncidentDirection
        );
    }
}

#[test]
fn invalid_configurations_are_rejected() {
    let base = SlabMediumConfig {
        sigma_a: Vec3::splat(1.0),
        sigma_s: Vec3::splat(1.0),
        anisotropy: 0.0,
        thickness: 1.0,
        ior: 1.5,
        exterior_ior: 1.0,
        interfaces: SlabInterfaces::Fresnel,
        exit: SlabExit::Transmissive,
    };
    assert_eq!(
        SlabMedium::new(SlabMediumConfig { ior: 0.0, ..base }).expect_err("zero ior"),
        MediumReferenceError::InvalidIor
    );
    assert_eq!(
        SlabMedium::new(SlabMediumConfig {
            exterior_ior: f32::NAN,
            ..base
        })
        .expect_err("NaN exterior"),
        MediumReferenceError::InvalidIor
    );
    assert_eq!(
        SlabMedium::new(SlabMediumConfig {
            thickness: 0.0,
            ..base
        })
        .expect_err("zero thickness"),
        MediumReferenceError::InvalidThickness
    );
    assert_eq!(
        SlabMedium::new(SlabMediumConfig {
            anisotropy: 0.95,
            ..base
        })
        .expect_err("anisotropy out of range"),
        MediumReferenceError::InvalidAnisotropy
    );
    assert_eq!(
        SlabMedium::new(SlabMediumConfig {
            sigma_a: Vec3::new(-1.0, 0.0, 0.0),
            ..base
        })
        .expect_err("negative absorption"),
        MediumReferenceError::InvalidCoefficient
    );
    assert_eq!(
        SlabMedium::new(SlabMediumConfig {
            sigma_s: Vec3::new(0.0, f32::INFINITY, 0.0),
            ..base
        })
        .expect_err("infinite scattering"),
        MediumReferenceError::InvalidCoefficient
    );
    assert!(
        SlabMedium::new(base).is_ok(),
        "the base configuration must validate"
    );
}

#[test]
fn analytic_rejects_a_scattering_medium() {
    let slab = white_furnace(0.0);
    let error = slab
        .analytic(normal_incidence())
        .expect_err("no closed form with scattering");
    assert_eq!(error, MediumReferenceError::ScatteringNotAnalytic);
}

#[test]
fn the_same_seed_reproduces_the_same_estimate() {
    let slab = white_furnace(0.3);
    let first = slab
        .evaluate(normal_incidence(), budget(256), &mut Rng::with_stream(7, 3))
        .expect("evaluation");
    let second = slab
        .evaluate(normal_incidence(), budget(256), &mut Rng::with_stream(7, 3))
        .expect("evaluation");
    assert_eq!(first.reflected.to_array(), second.reflected.to_array());
    assert_eq!(first.transmitted.to_array(), second.transmitted.to_array());
    assert_eq!(first.draws, second.draws);
    assert_eq!(first.events, second.events);
    assert!(first.draws > 0, "an evaluation must consume samples");
    assert!(first.events > 0, "an evaluation must cross faces");
}

#[test]
fn a_hostile_random_source_is_rejected() {
    struct BadSource;
    impl SampleSource for BadSource {
        fn next_f32(&mut self) -> f32 {
            f32::NAN
        }
    }
    let error = white_furnace(0.0)
        .evaluate(normal_incidence(), budget(4), &mut BadSource)
        .expect_err("NaN samples must be refused");
    assert_eq!(error, MediumReferenceError::InvalidRandomSource);
}

#[test]
fn a_parallel_ray_inside_a_clear_slab_is_reported() {
    // An index-matched, non-extinguishing slab cannot resolve a ray travelling
    // exactly parallel to its faces: no free flight is long enough to reach a
    // face, so the reference reports it rather than spinning.
    let slab = SlabMedium::new(SlabMediumConfig {
        sigma_a: Vec3::ZERO,
        sigma_s: Vec3::ZERO,
        anisotropy: 0.0,
        thickness: 1.0,
        ior: 1.0,
        exterior_ior: 1.0,
        interfaces: SlabInterfaces::NonReflecting,
        exit: SlabExit::Transmissive,
    })
    .expect("valid slab");
    // The entry direction is nearly parallel: refraction cannot fix it because
    // the indices match exactly.
    let grazing = Vec3::new(1.0, 0.0, 0.0);
    let error = slab
        .evaluate(grazing, budget(8), &mut Rng::seed(60))
        .expect_err("a parallel ray has no face to reach");
    assert_eq!(error, MediumReferenceError::InvalidIncidentDirection);
}
