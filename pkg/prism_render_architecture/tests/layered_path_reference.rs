//! Physical reference tests for the independent plane-parallel layered path
//! (`reference_pt::layered_path`) and for the rough dielectric BSDF it builds
//! on. The analytic formulas below are derived independently of the walk (two
//! port power network + Lambert internal-return geometric series), so a
//! regression in the reference cannot silently agree with itself.

use prism_render_architecture::reference_pt::{
    bsdf::Bsdf,
    layered_path::{LayeredPath, LayeredPathBudget, PathLayer, ReflectiveSubstrate},
    sampler::Rng,
    Vec3,
};

const N: Vec3 = Vec3::new(0.0, 0.0, 1.0);
const PI: f32 = core::f32::consts::PI;

fn diffuse(albedo: Vec3) -> ReflectiveSubstrate {
    ReflectiveSubstrate::new(Bsdf::Lambert { albedo }).expect("valid Lambert substrate")
}

fn layer(ior: f32, roughness: f32, absorption: Vec3, thickness: f32) -> PathLayer {
    PathLayer {
        ior,
        roughness,
        absorption,
        thickness,
    }
}

fn direction(theta_deg: f32, phi_deg: f32) -> Vec3 {
    let theta = theta_deg.to_radians();
    let phi = phi_deg.to_radians();
    Vec3::new(
        theta.sin() * phi.cos(),
        theta.sin() * phi.sin(),
        theta.cos(),
    )
}

fn budget(walks: u32) -> LayeredPathBudget {
    // Keep roulette out of the deterministic energy tests: roulette scales a
    // surviving path by `1/p`, so per-sample weights legitimately exceed one
    // even for a lossless stack. Paths here terminate by transmission long
    // before `roulette_start`.
    LayeredPathBudget {
        max_events: 4096,
        roulette_start: 4096,
        evaluation_walks: walks,
        max_draws: 4_000_000,
    }
}

// --- independent analytic helpers -------------------------------------------

/// Fresnel power transmission of one air->medium interface (`eta = n_t/n_i`).
fn interface_transmission(cos_i: f32, eta: f32) -> f32 {
    let sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if sin2_t >= 1.0 {
        return 0.0;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    let rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    1.0 - 0.5 * (rs * rs + rp * rp)
}

/// Fresnel power reflectance of medium->air (`ior = n_medium / n_air`).
fn internal_reflectance(cos_medium: f32, ior: f32) -> f32 {
    let sin2_t = ior * ior * (1.0 - cos_medium * cos_medium);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let rs = (ior * cos_medium - cos_t) / (ior * cos_medium + cos_t);
    let rp = (cos_medium - ior * cos_t) / (cos_medium + ior * cos_t);
    0.5 * (rs * rs + rp * rp)
}

fn medium_cosine(cos_external: f32, ior: f32) -> f32 {
    let sin2_t = (1.0 - cos_external * cos_external) / (ior * ior);
    (1.0 - sin2_t).sqrt()
}

/// `E_c[R_in(c) * att(c)^2]` for a cosine-distributed internal direction `c`.
/// A round trip after the Lambert bounce reflects at the top interface with
/// `R_in(c)` and crosses the medium twice, absorbing `exp(-2 sigma d / c)`.
fn internal_round_trip_factor(ior: f32, sigma: Vec3, thickness: f32) -> Vec3 {
    const STEPS: usize = 512;
    let mut sum = Vec3::ZERO;
    for i in 0..STEPS {
        let c = (i as f32 + 0.5) / STEPS as f32;
        let r = internal_reflectance(c, ior);
        let att = Vec3::new(
            (-2.0 * sigma.x * thickness / c).exp(),
            (-2.0 * sigma.y * thickness / c).exp(),
            (-2.0 * sigma.z * thickness / c).exp(),
        );
        sum = sum.add(att.scale(r * 2.0 * c / STEPS as f32));
    }
    sum
}

/// Continuous BSDF of one smooth layer over a Lambert substrate, including all
/// internal reflections, for `wo`/`wi` on the exterior side.
fn analytic_smooth_slab_lambert(
    wo: Vec3,
    wi: Vec3,
    ior: f32,
    sigma: Vec3,
    thickness: f32,
    rho: Vec3,
) -> Vec3 {
    let cos_v = wo.z;
    let cos_l = wi.z;
    let t_v = interface_transmission(cos_v, ior);
    let t_l = interface_transmission(cos_l, ior);
    let ct_v = medium_cosine(cos_v, ior);
    let ct_l = medium_cosine(cos_l, ior);
    let att_v = Vec3::new(
        (-sigma.x * thickness / ct_v).exp(),
        (-sigma.y * thickness / ct_v).exp(),
        (-sigma.z * thickness / ct_v).exp(),
    );
    let att_l = Vec3::new(
        (-sigma.x * thickness / ct_l).exp(),
        (-sigma.y * thickness / ct_l).exp(),
        (-sigma.z * thickness / ct_l).exp(),
    );
    let round_trip = internal_round_trip_factor(ior, sigma, thickness);
    let first = att_v.mul(att_l).scale(t_v * t_l / (ior * ior));
    let scale = 1.0 / PI;
    let channels = [0, 1, 2].map(|c| {
        let rho_c = [rho.x, rho.y, rho.z][c];
        let e_c = [round_trip.x, round_trip.y, round_trip.z][c];
        let first_c = [first.x, first.y, first.z][c];
        first_c * rho_c * scale / (1.0 - rho_c * e_c)
    });
    Vec3::new(channels[0], channels[1], channels[2])
}

/// Independent stream estimates of `evaluate` -> (mean, standard error).
fn evaluate_stats(material: &LayeredPath, wo: Vec3, wi: Vec3, seeds: &[u64]) -> (Vec3, Vec3) {
    let mut sums = [0.0f64; 3];
    let mut sq = [0.0f64; 3];
    for &seed in seeds {
        let mut rng = Rng::with_stream(seed, 1);
        let value = material
            .evaluate(wo, wi, N, &mut rng)
            .expect("valid evaluation query");
        let a = value.to_array();
        for c in 0..3 {
            sums[c] += f64::from(a[c]);
            sq[c] += f64::from(a[c]) * f64::from(a[c]);
        }
    }
    let count = seeds.len() as f64;
    let mean = sums.map(|s| (s / count) as f32);
    let variance = [0usize, 1, 2].map(|c| {
        let m = sums[c] / count;
        ((sq[c] / count - m * m).max(0.0) / (count - 1.0) / count).sqrt() as f32
    });
    (Vec3::from_array(mean), Vec3::from_array(variance))
}

fn rel_error(actual: Vec3, expected: Vec3) -> f32 {
    let a = actual.to_array();
    let e = expected.to_array();
    (0..3)
        .map(|c| (a[c] - e[c]).abs() / e[c].abs().max(1.0e-4))
        .fold(0.0f32, f32::max)
}

// --- analytic smooth slab ---------------------------------------------------

#[test]
fn smooth_slab_over_lambert_matches_analytic_internal_reflection_series() {
    let rho = Vec3::splat(0.6);
    let pairs = [
        (0.0, 0.0),
        (30.0, 0.0),
        (0.0, 45.0),
        (50.0, 65.0),
        (70.0, 20.0),
        (85.0, 40.0),
    ];
    let stacks = [
        (1.2, Vec3::ZERO, 0.05),
        (1.5, Vec3::ZERO, 0.05),
        (2.0, Vec3::ZERO, 0.05),
        (1.5, Vec3::new(0.8, 0.4, 0.15), 0.25),
    ];
    let seeds = [11u64, 23, 37, 41, 59];
    for (ior, sigma, thickness) in stacks {
        let material = LayeredPath::new(
            1.0,
            vec![layer(ior, 0.0, sigma, thickness)],
            diffuse(rho),
            budget(4096),
        )
        .expect("valid smooth stack");
        for (tv, tl) in pairs {
            let wo = direction(tv, 0.0);
            let wi = direction(tl, 90.0);
            let (mean, se) = evaluate_stats(&material, wo, wi, &seeds);
            let expected = analytic_smooth_slab_lambert(wo, wi, ior, sigma, thickness, rho);
            let error = rel_error(mean, expected);
            let tolerance = 0.02 + 4.0 * (se.x.max(se.y).max(se.z) / expected.x.max(1.0e-4));
            eprintln!(
                "smooth slab ior={ior} sigma={sigma:?} d={thickness} view={tv} light={tl}: \
                 walk={mean:?} analytic={expected:?} se={se:?} rel={error:.5}"
            );
            assert!(
                error <= tolerance,
                "smooth slab diverged from the analytic two-port/geometric series: \
                 ior={ior} sigma={sigma:?} d={thickness} view={tv} light={tl} \
                 walk={mean:?} analytic={expected:?} rel={error} tolerance={tolerance}"
            );
        }
    }
}

#[test]
fn smooth_slab_internal_reflection_factor_is_what_single_pass_omits() {
    // The realtime single-pass model keeps only the first term. The reference
    // must be larger by exactly 1/(1 - rho * E[R_in]) at every direction.
    let ior = 1.5;
    let rho = Vec3::splat(0.6);
    let material = LayeredPath::new(
        1.0,
        vec![layer(ior, 0.0, Vec3::ZERO, 0.05)],
        diffuse(rho),
        budget(4096),
    )
    .expect("valid smooth stack");
    let round_trip = internal_round_trip_factor(ior, Vec3::ZERO, 0.05).x;
    let expected_factor = 1.0 / (1.0 - rho.x * round_trip);
    let seeds = [101u64, 103, 107, 109, 113];
    for (tv, tl) in [(0.0, 0.0), (30.0, 30.0), (60.0, 60.0)] {
        let wo = direction(tv, 0.0);
        let wi = direction(tl, 0.0);
        let (mean, _) = evaluate_stats(&material, wo, wi, &seeds);
        let cos_v = wo.z;
        let cos_l = wi.z;
        let t_v = interface_transmission(cos_v, ior);
        let t_l = interface_transmission(cos_l, ior);
        let single_pass = t_v * t_l * rho.x / (ior * ior) / PI;
        let ratio = mean.x / single_pass;
        eprintln!("single-pass ratio view={tv} light={tl}: {ratio} (analytic {expected_factor})");
        assert!(
            (ratio - expected_factor).abs() <= 0.03 * expected_factor,
            "internal-reflection series factor drifted: ratio={ratio} expected={expected_factor}"
        );
    }
}

// --- white furnace / energy conservation ------------------------------------

#[test]
fn lossless_smooth_stacks_preserve_white_furnace_energy() {
    let stacks: [(&str, Vec<PathLayer>); 3] = [
        ("single 1.5", vec![layer(1.5, 0.0, Vec3::ZERO, 0.05)]),
        (
            "two smooth",
            vec![
                layer(1.3, 0.0, Vec3::ZERO, 0.02),
                layer(1.7, 0.0, Vec3::ZERO, 0.07),
            ],
        ),
        (
            "smooth absorbing but lossless? (sigma=0)",
            vec![layer(1.5, 0.0, Vec3::ZERO, 0.4)],
        ),
    ];
    let seeds = [5u64, 7, 11, 13, 17, 19, 23, 29];
    let samples = 20_000u32;
    for (name, layers) in stacks {
        let material =
            LayeredPath::new(1.0, layers, diffuse(Vec3::ONE), budget(8)).expect("valid stack");
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut delta_sum = 0.0f64;
        let mut max_weight = 0.0f32;
        let mut count = 0u64;
        for &seed in &seeds {
            let mut rng = Rng::with_stream(seed, 1);
            for _ in 0..samples {
                if let Some(sample) = material.sample(N, N, &mut rng).expect("valid sample") {
                    let w = sample.weight.x;
                    assert!(w.is_finite() && w >= 0.0, "{name}: bad weight {w}");
                    max_weight = max_weight.max(w);
                    sum += f64::from(w);
                    sum_sq += f64::from(w) * f64::from(w);
                    if sample.delta {
                        delta_sum += f64::from(w);
                    }
                    count += 1;
                }
            }
        }
        let total = seeds.len() as u64 * u64::from(samples);
        let mean = sum / total as f64;
        let var = (sum_sq / total as f64 - mean * mean).max(0.0);
        let se = (var / total as f64).sqrt();
        let delta_mean = delta_sum / total as f64;
        eprintln!(
            "white furnace {name}: mean={mean:.5} se={se:.5} delta_mean={delta_mean:.5} \
             non_delta={:.5} max_weight={max_weight} returned={count}/{total}",
            mean - delta_mean
        );
        assert!(
            max_weight <= 1.0 + 1.0e-4,
            "{name}: weight above one: {max_weight}"
        );
        assert!(
            (mean - 1.0).abs() <= 4.0 * se + 0.004,
            "{name}: lossless white furnace should be one: mean={mean} se={se}"
        );
    }
}

#[test]
fn lossless_rough_stack_never_exceeds_unit_energy() {
    // Single-scatter GGX reference intentionally loses multi-scatter energy;
    // it must still never exceed the lossless bound.
    let material = LayeredPath::new(
        1.0,
        vec![layer(1.5, 0.5, Vec3::ZERO, 0.05)],
        diffuse(Vec3::ONE),
        budget(8),
    )
    .expect("valid rough stack");
    let mut rng = Rng::seed(31);
    let mut sum = 0.0f64;
    let mut max_weight = 0.0f32;
    let count = 20_000u32;
    for _ in 0..count {
        if let Some(sample) = material.sample(N, N, &mut rng).expect("valid sample") {
            let w = sample.weight.x;
            max_weight = max_weight.max(w);
            sum += f64::from(w);
        }
    }
    let mean = sum / f64::from(count);
    eprintln!("rough white furnace (single scatter): mean={mean:.5} max={max_weight}");
    assert!(
        max_weight <= 1.0 + 1.0e-4,
        "rough sample weight above one: {max_weight}"
    );
    assert!(
        mean <= 1.0,
        "rough stack must not create energy: mean={mean}"
    );
}

#[test]
fn continuous_evaluation_energy_matches_non_delta_sample_energy() {
    // Integral over wi of f(wo, wi) cos(theta_i) domega_i is the non-delta
    // hemispherical reflectance measured by sampling.
    let material = LayeredPath::new(
        1.0,
        vec![layer(1.5, 0.0, Vec3::ZERO, 0.05)],
        diffuse(Vec3::splat(0.6)),
        budget(2048),
    )
    .expect("valid stack");
    let wo = N;
    // Cosine-weighted quadrature in theta, uniform in phi (isotropic stack).
    const THETA_STEPS: usize = 48;
    let mut integral = 0.0f64;
    for i in 0..THETA_STEPS {
        let cos_theta = (i as f32 + 0.5) / THETA_STEPS as f32;
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let wi = Vec3::new(sin_theta, 0.0, cos_theta);
        let mut rng = Rng::with_stream(0xE0 + i as u64, 1);
        let f = material
            .evaluate(wo, wi, N, &mut rng)
            .expect("valid evaluate")
            .x;
        // domega = 2*pi * d(cos_theta); integrand f * cos_theta.
        integral += f64::from(f * cos_theta * 2.0 * PI) * (1.0 / THETA_STEPS as f64);
    }
    let mut rng = Rng::with_stream(0x5A_4D, 1);
    let mut sample_sum = 0.0f64;
    let samples = 40_000u32;
    for _ in 0..samples {
        if let Some(sample) = material.sample(wo, N, &mut rng).expect("valid sample") {
            if !sample.delta {
                sample_sum += f64::from(sample.weight.x);
            }
        }
    }
    let sampled = sample_sum / f64::from(samples);
    eprintln!("evaluate quadrature non-delta R={integral:.5} sample non-delta R={sampled:.5}");
    assert!(
        (integral - sampled).abs() <= 0.03 * sampled,
        "continuous evaluation integral {integral} does not match sampled {sampled}"
    );
}

// --- reciprocity ------------------------------------------------------------

#[test]
fn continuous_evaluation_is_reciprocal() {
    // Smooth stacks: the delta prefix carries no continuous interface lobe, so
    // the continuous BSDF is the refracted Lambert substrate plus its internal
    // reflection series, and evaluates with low variance.
    let smooth = LayeredPath::new(
        1.0,
        vec![
            layer(1.4, 0.0, Vec3::new(0.1, 0.05, 0.02), 0.02),
            layer(1.5, 0.0, Vec3::new(0.05, 0.02, 0.01), 0.1),
        ],
        diffuse(Vec3::splat(0.6)),
        budget(4096),
    )
    .expect("valid stack");
    let smooth_seeds = [201u64, 203, 205, 207, 211];
    let pairs = [
        (direction(20.0, 0.0), direction(55.0, 90.0)),
        (direction(45.0, 10.0), direction(70.0, 200.0)),
        (direction(75.0, 30.0), direction(30.0, 170.0)),
    ];
    for (a, b) in pairs {
        let (ab, se_ab) = evaluate_stats(&smooth, a, b, &smooth_seeds);
        let (ba, se_ba) = evaluate_stats(&smooth, b, a, &smooth_seeds);
        let difference = rel_error(ab, ba);
        let tolerance = 0.02 + 4.0 * (se_ab.x + se_ba.x) / ab.x.max(1.0e-4);
        eprintln!(
            "smooth reciprocity a={a:?} b={b:?}: ab={ab:?} ba={ba:?} rel={difference:.5} tol={tolerance:.5}"
        );
        assert!(
            difference <= tolerance,
            "reference continuous BSDF is not reciprocal: ab={ab:?} ba={ba:?} rel={difference}"
        );
    }

    // One rough interface over Lambert: the connector is the rough interface
    // itself, so the evaluation estimator includes the sharp GGX reflection
    // peak and needs many more walks than the smooth stacks.
    let rough = LayeredPath::new(
        1.0,
        vec![layer(1.5, 0.4, Vec3::ZERO, 0.05)],
        diffuse(Vec3::splat(0.6)),
        budget(32768),
    )
    .expect("valid stack");
    let rough_seeds = [201u64, 203, 205];
    let rough_pairs = [
        (direction(20.0, 0.0), direction(55.0, 90.0)),
        (direction(45.0, 10.0), direction(70.0, 200.0)),
    ];
    for (a, b) in rough_pairs {
        let (ab, se_ab) = evaluate_stats(&rough, a, b, &rough_seeds);
        let (ba, se_ba) = evaluate_stats(&rough, b, a, &rough_seeds);
        let difference = rel_error(ab, ba);
        let tolerance = 0.08 + 4.0 * (se_ab.x + se_ba.x) / ab.x.max(1.0e-4);
        eprintln!(
            "rough reciprocity a={a:?} b={b:?}: ab={ab:?} ba={ba:?} rel={difference:.5} tol={tolerance:.5}"
        );
        assert!(
            difference <= tolerance,
            "reference rough BSDF is not reciprocal: ab={ab:?} ba={ba:?} rel={difference}"
        );
    }
}

// --- rough dielectric regression (sample/evaluate/pdf, both hemispheres) ----

fn rough_dielectric(roughness: f32) -> Bsdf {
    Bsdf::RoughDielectric {
        ior: 1.5,
        reflectance: Vec3::ONE,
        transmittance: Vec3::ONE,
        roughness,
    }
}

#[test]
fn rough_dielectric_sample_matches_evaluate_and_pdf_on_both_sides() {
    let bsdf = rough_dielectric(0.5);
    let views = [
        N,
        Vec3::new(0.3, 0.0, 0.95).normalize_or_zero(),
        N.negate(),
        Vec3::new(0.3, 0.0, -0.95).normalize_or_zero(),
    ];
    for wo in views {
        let mut rng = Rng::seed(0xD1_00 + 1);
        let mut reflected = 0u32;
        let mut transmitted = 0u32;
        let mut rejected = 0u32;
        let mut worst = 0.0f32;
        for _ in 0..4000 {
            let Some(sample) = bsdf.sample(wo, N, &mut rng) else {
                rejected += 1;
                continue;
            };
            assert!(sample.pdf > 0.0, "sample pdf must be positive");
            let value = bsdf.evaluate(wo, sample.direction, N);
            let pdf = bsdf.pdf(wo, sample.direction, N);
            let scale = value.x.abs().max(sample.value.x.abs()).max(1.0e-4);
            worst = worst.max((value.x - sample.value.x).abs() / scale);
            worst = worst.max((pdf - sample.pdf).abs() / sample.pdf.max(1.0e-6));
            if N.dot(sample.direction) * N.dot(wo) > 0.0 {
                reflected += 1;
            } else {
                transmitted += 1;
            }
        }
        eprintln!(
            "rough dielectric wo={wo:?}: reflected={reflected} transmitted={transmitted} rejected={rejected} worst_rel={worst:.6}"
        );
        assert!(
            reflected > 0 && transmitted > 0,
            "both branches must be sampled on both sides"
        );
        assert!(
            worst <= 2.0e-3,
            "sample/value/pdf mismatch on wo={wo:?}: worst relative error {worst}"
        );
    }
}

#[test]
fn rough_dielectric_evaluate_is_reciprocal_on_both_sides() {
    let bsdf = rough_dielectric(0.4);
    let above_a = Vec3::new(0.35, 0.1, 0.93).normalize_or_zero();
    let above_b = Vec3::new(-0.2, 0.45, 0.87).normalize_or_zero();
    let below_a = Vec3::new(0.35, 0.1, -0.93).normalize_or_zero();
    let below_b = Vec3::new(-0.2, 0.45, -0.87).normalize_or_zero();
    // Reciprocity is asserted for same-side scattering. Across the interface
    // the BSDF carries the radiance-transport factor (n_t/n_i)^2 by design,
    // so a transmitted pair is not expected to be symmetric.
    let cases = [
        (
            N,
            Vec3::new(0.5, 0.0, 0.86).normalize_or_zero(),
            "above reflect",
        ),
        (
            N.negate(),
            Vec3::new(0.5, 0.0, -0.86).normalize_or_zero(),
            "below reflect",
        ),
        (above_a, above_b, "oblique above"),
        (below_a, below_b, "oblique below"),
    ];
    for (wo, wi, label) in cases {
        let forward = bsdf.evaluate(wo, wi, N);
        let backward = bsdf.evaluate(wi, wo, N);
        let scale = forward.x.abs().max(backward.x.abs()).max(1.0e-5);
        let rel = (forward.x - backward.x).abs() / scale;
        eprintln!(
            "rough dielectric reciprocity {label}: f={} r={} rel={rel:.6}",
            forward.x, backward.x
        );
        assert!(
            rel <= 1.0e-4,
            "non-reciprocal rough dielectric {label}: {forward:?} vs {backward:?}"
        );
    }
}

#[test]
fn rough_dielectric_multiscatter_stays_consistent_on_both_sides() {
    let bsdf = Bsdf::RoughDielectricMultiscatter {
        ior: 1.5,
        reflectance: Vec3::ONE,
        transmittance: Vec3::ONE,
        roughness: 0.6,
    };
    for wo in [
        N,
        N.negate(),
        Vec3::new(0.35, 0.0, -0.94).normalize_or_zero(),
    ] {
        let mut rng = Rng::seed(0xD1_00 + 7);
        let mut worst = 0.0f32;
        let mut rejected = 0u32;
        for _ in 0..4000 {
            let Some(sample) = bsdf.sample(wo, N, &mut rng) else {
                rejected += 1;
                continue;
            };
            let value = bsdf.evaluate(wo, sample.direction, N);
            let pdf = bsdf.pdf(wo, sample.direction, N);
            let scale = value.x.abs().max(sample.value.x.abs()).max(1.0e-4);
            worst = worst.max((value.x - sample.value.x).abs() / scale);
            worst = worst.max((pdf - sample.pdf).abs() / sample.pdf.max(1.0e-6));
        }
        eprintln!("multiscatter dielectric wo={wo:?}: rejected={rejected} worst_rel={worst:.6}");
        assert!(
            worst <= 2.0e-3,
            "multiscatter sample/value/pdf mismatch on wo={wo:?}: {worst}"
        );
    }
}
