//! Spectral colour and hero-wavelength sampling tests.
//!
//! These pin three separate things, in increasing order of importance:
//!
//! 1. the colour data itself (table shape, published checkpoints, equal-energy
//!    white, the D65 `sRGB` matrix pair),
//! 2. the new spectral film path (furnace test, energy bounds, agreement with
//!    the three-channel path where the three-channel path is adequate, and
//!    *disagreement* where it is not — that disagreement is the reason this
//!    module exists),
//! 3. the general-wavelength refactor of [`crate::thin_film`] being
//!    bit-preserving: [`crate::thin_film::film_response_at`] at 650 / 550 /
//!    450 nm must reproduce [`crate::thin_film::film_reflectance`] exactly, and
//!    the three-channel wrapper must be the identity on it.

use super::*;
use crate::optical::ThinFilm;
use crate::thin_film::{
    film_reflectance, film_reflectance_at, film_transmittance, film_transmittance_at,
    FILM_CHANNEL_WAVELENGTHS_NM,
};
use prism_math::ops::exp;

fn film(ior: f32, thickness_nm: f32) -> ThinFilm {
    ThinFilm::new(ior, thickness_nm).unwrap()
}

/// Films whose Airy fringes are so broad that three samples per channel is
/// already a fair summary of the spectrum: thin layers of a low index.
const COARSE_FRINGE_FILMS: [(f32, f32); 4] =
    [(1.33, 60.0), (1.38, 100.0), (1.45, 140.0), (1.52, 180.0)];

/// A film that is deliberately hostile to three-channel sampling: a thick,
/// high-index layer, where several Airy fringes fit between 450 nm and 650 nm.
const STRONG_DISPERSION_FILM: (f32, f32) = (2.35, 700.0);

fn max_channel_difference(a: [f32; 3], b: [f32; 3]) -> f32 {
    let mut worst = 0.0f32;
    for channel in 0..3 {
        worst = worst.max((a[channel] - b[channel]).abs());
    }
    worst
}

/// [`xyz_to_linear_srgb`] followed by the reference-white calibration, i.e. the
/// conversion [`spectrum_to_linear_srgb`] applies to its integral.
fn calibrated_srgb(xyz: [f32; 3]) -> [f32; 3] {
    let rgb = xyz_to_linear_srgb(xyz);
    [
        rgb[0] / PERFECT_DIFFUSE_WHITE_LINEAR_SRGB[0],
        rgb[1] / PERFECT_DIFFUSE_WHITE_LINEAR_SRGB[1],
        rgb[2] / PERFECT_DIFFUSE_WHITE_LINEAR_SRGB[2],
    ]
}

/// Tristimulus values of `spectrum` from a 0.25 nm quadrature of the same CIE
/// table, normalised the same way as [`spectrum_to_xyz`].
///
/// This is the independent reference for the estimator tests: it resolves
/// features that are narrow compared with the 5 nm table step, so a Monte Carlo
/// estimate can be compared against the *integral* rather than against the
/// 5 nm trapezoid (which cannot represent a spectral feature narrower than one
/// step and therefore legitimately disagrees with the continuous answer).
fn reference_xyz(spectrum: impl Fn(f32) -> f32) -> [f32; 3] {
    const STEP_NM: f64 = 0.25;
    let steps = ((CIE_MAX_WAVELENGTH_NM - CIE_MIN_WAVELENGTH_NM) as f64 / STEP_NM) as usize;
    let mut sum = [0.0f64; 3];
    for index in 0..=steps {
        let wavelength_nm = CIE_MIN_WAVELENGTH_NM + STEP_NM as f32 * index as f32;
        let weight = if index == 0 || index == steps {
            0.5 * STEP_NM
        } else {
            STEP_NM
        };
        let value = f64::from(spectrum(wavelength_nm));
        if !value.is_finite() {
            continue;
        }
        let cmf = cie_xyz_at(wavelength_nm);
        for channel in 0..3 {
            sum[channel] += f64::from(cmf[channel]) * value * weight;
        }
    }
    let inverse_y = 1.0 / f64::from(TRISTIMULUS_INTEGRALS[1]);
    [
        (sum[0] * inverse_y) as f32,
        (sum[1] * inverse_y) as f32,
        (sum[2] * inverse_y) as f32,
    ]
}

#[test]
fn cie_table_has_the_published_shape() {
    assert_eq!(CIE_1931_2DEG_CMF.len(), CIE_SAMPLE_COUNT);
    assert_eq!(CIE_SAMPLE_COUNT, 95);
    for (index, sample) in CIE_1931_2DEG_CMF.iter().enumerate() {
        let expected = CIE_MIN_WAVELENGTH_NM + CIE_WAVELENGTH_STEP_NM * index as f32;
        assert_eq!(sample.wavelength_nm, expected, "row {index}");
        assert!(sample.x_bar >= 0.0 && sample.y_bar >= 0.0 && sample.z_bar >= 0.0);
    }
    assert_eq!(
        CIE_1931_2DEG_CMF[CIE_SAMPLE_COUNT - 1].wavelength_nm,
        CIE_MAX_WAVELENGTH_NM
    );
}

#[test]
fn cie_table_matches_published_checkpoints() {
    // 380 / 550 / 700 nm are the checkpoints the CIE 1931 2 degree observer
    // table is usually quoted at: the deep-blue toe, the luminance peak
    // neighbourhood, and the deep-red toe.
    let blue = cie_xyz_at(380.0);
    assert!((blue[0] - 0.001_368).abs() <= 1.0e-9);
    assert!((blue[1] - 0.000_039).abs() <= 1.0e-9);
    assert!((blue[2] - 0.006_450).abs() <= 1.0e-9);

    let green = cie_xyz_at(550.0);
    assert!((green[0] - 0.433_450).abs() <= 1.0e-9);
    assert!((green[1] - 0.994_950).abs() <= 1.0e-9);
    assert!((green[2] - 0.008_750).abs() <= 1.0e-9);

    let red = cie_xyz_at(700.0);
    assert!((red[0] - 0.011_359).abs() <= 1.0e-9);
    assert!((red[1] - 0.004_102).abs() <= 1.0e-9);
    assert_eq!(red[2], 0.0);

    // `y_bar` is the photopic luminous efficiency function: it peaks at exactly
    // 1.0 at 555 nm and nowhere exceeds it.
    assert_eq!(cie_xyz_at(555.0)[1], 1.0);
    for sample in CIE_1931_2DEG_CMF {
        assert!(sample.y_bar <= 1.0);
    }
    // `z_bar` peaks in the blue, at 445 nm, and is exactly zero for red light.
    let blue_peak = cie_xyz_at(445.0)[2];
    assert!((blue_peak - 1.782_600).abs() <= 1.0e-9);
    for sample in CIE_1931_2DEG_CMF {
        assert!(sample.z_bar <= blue_peak);
        if sample.wavelength_nm >= 650.0 {
            assert_eq!(sample.z_bar, 0.0);
        }
    }
}

#[test]
fn cie_lookup_interpolates_and_vanishes_outside_the_table() {
    // A half-step sample sits exactly halfway between two rows.
    let halfway = cie_xyz_at(382.5);
    let low = cie_xyz_at(380.0);
    let high = cie_xyz_at(385.0);
    for channel in 0..3 {
        let expected = 0.5 * (low[channel] + high[channel]);
        assert!((halfway[channel] - expected).abs() <= 1.0e-9);
    }
    // Off-grid samples are continuous: the limit from both sides matches.
    for probe in [360.0, 361.7, 497.3, 555.0, 700.4, 828.9, 830.0] {
        let here = cie_xyz_at(probe);
        let above = cie_xyz_at(probe + 1.0e-4);
        for channel in 0..3 {
            assert!((here[channel] - above[channel]).abs() <= 1.0e-4);
        }
    }
    // Outside the tabulated band the table contributes nothing; the lookup does
    // not clamp to the endpoint values.
    for outside in [0.0, 359.999, 200.0, -500.0, 830.001, 1000.0] {
        assert_eq!(cie_xyz_at(outside), [0.0; 3], "wavelength {outside}");
    }
    assert_eq!(cie_xyz_at(f32::NAN), [0.0; 3]);
    assert_eq!(cie_xyz_at(f32::INFINITY), [0.0; 3]);
}

#[test]
fn tristimulus_integrals_satisfy_the_equal_energy_white_condition() {
    // The defining property of the 1931 observer: the three integrals are equal
    // to within a fraction of a percent, so an equal-energy spectrum is white.
    let [sum_x, sum_y, sum_z] = TRISTIMULUS_INTEGRALS;
    assert!((sum_y - 106.857).abs() <= 0.5, "int(y_bar) = {sum_y}");
    assert!((sum_x / sum_y - 1.0).abs() <= 0.01, "int(x_bar)/int(y_bar)");
    assert!((sum_z / sum_y - 1.0).abs() <= 0.01, "int(z_bar)/int(y_bar)");

    // `Y = 1` for the reference white, and the white is near-neutral in XYZ.
    assert_eq!(PERFECT_DIFFUSE_WHITE_XYZ[1], 1.0);
    for channel in 0..3 {
        assert!((PERFECT_DIFFUSE_WHITE_XYZ[channel] - 1.0).abs() <= 0.01);
    }
    // Equal-energy white is not D65, so its linear sRGB value is not 1: the
    // calibration constant is what makes it read as 1 in
    // `spectrum_to_linear_srgb`.
    let white = PERFECT_DIFFUSE_WHITE_LINEAR_SRGB;
    assert!((white[0] - 1.204_8).abs() <= 1.0e-3, "{white:?}");
    assert!((white[1] - 0.948_4).abs() <= 1.0e-3, "{white:?}");
    assert!((white[2] - 0.908_7).abs() <= 1.0e-3, "{white:?}");
}

#[test]
fn srgb_matrix_pair_is_inverse_and_maps_d65_to_white() {
    // The D65 reference white of the sRGB matrix itself.
    let d65 = [0.950_455_9, 1.0, 1.089_057_8];
    let rgb = xyz_to_linear_srgb(d65);
    for channel in 0..3 {
        assert!((rgb[channel] - 1.0).abs() <= 1.0e-4, "{rgb:?}");
    }
    for probe in [
        [0.0f32, 0.0, 0.0],
        [0.2, 0.5, 0.1],
        [1.0, 1.0, 1.0],
        [-0.1, 0.3, 0.7],
        [0.0, 1.0, 0.0],
    ] {
        let round_trip = xyz_to_linear_srgb(linear_srgb_to_xyz(probe));
        for channel in 0..3 {
            assert!(
                (round_trip[channel] - probe[channel]).abs() <= 1.0e-6,
                "{probe:?} -> {round_trip:?}"
            );
        }
    }
}

#[test]
fn furnace_test_of_a_perfect_diffuse_white() {
    // A spectrum that is 1.0 everywhere is the reference white by definition.
    let white = spectrum_to_linear_srgb(|_| 1.0);
    for channel in 0..3 {
        assert!((white[channel] - 1.0).abs() <= 1.0e-3, "{white:?}");
    }
    // Black stays black.
    assert_eq!(spectrum_to_linear_srgb(|_| 0.0), [0.0; 3]);
    // The integrator is linear in the spectrum.
    let half = spectrum_to_linear_srgb(|_| 0.5);
    for channel in 0..3 {
        assert!((half[channel] - 0.5).abs() <= 1.0e-6, "{half:?}");
    }
    // `Y = 1` for the reference white, and `XYZ` of the white is the exported
    // constant by construction.
    let xyz = spectrum_to_xyz(|_| 1.0);
    assert!((xyz[1] - 1.0).abs() <= 1.0e-6);
    for channel in 0..3 {
        assert!((xyz[channel] - PERFECT_DIFFUSE_WHITE_XYZ[channel]).abs() <= 1.0e-7);
    }
    // A non-finite sample is skipped rather than poisoning the integral.
    let poisoned = spectrum_to_xyz(|wavelength_nm| {
        if (wavelength_nm - 550.0).abs() < 1.0e-3 {
            f32::NAN
        } else {
            1.0
        }
    });
    for channel in 0..3 {
        assert!(poisoned[channel].is_finite());
        assert!(poisoned[channel] > 0.9);
    }
}

#[test]
fn general_wavelength_entry_point_reproduces_the_three_channel_numbers() {
    // The refactor inside `thin_film` must not move a single bit of the
    // production three-channel path: evaluating the shared Airy setup at the
    // three channel wavelengths has to equal the three-channel evaluation.
    let mut cases = 0;
    for (ior, thickness_nm) in [
        (1.0, 0.0),
        (1.33, 60.0),
        (1.38, 100.0),
        (1.52, 180.0),
        (1.9, 333.0),
        (2.35, 700.0),
        (2.4, 1000.0),
    ] {
        let film = film(ior, thickness_nm);
        for (eta_a, eta_b) in [(1.0, 1.5), (1.5, 1.0), (1.0, 1.0), (2.4, 1.33)] {
            // `-0.5` is a back-facing hit: the closed path must report
            // `(0, 0)` in the general-wavelength entry point too, not the
            // `1 - R` complement of an open one.
            for cosine in [1.0f32, 0.9, 0.5, 0.2, 0.0, -0.5] {
                let reflectance = film_reflectance(eta_a, eta_b, film, cosine);
                let transmittance = film_transmittance(eta_a, eta_b, film, cosine);
                for channel in 0..3 {
                    let wavelength_nm = FILM_CHANNEL_WAVELENGTHS_NM[channel];
                    let (r, t) = film_response_at(eta_a, eta_b, film, cosine, wavelength_nm);
                    assert_eq!(
                        r.to_bits(),
                        reflectance[channel].to_bits(),
                        "ior={ior} d={thickness_nm} eta_a={eta_a} eta_b={eta_b} cos={cosine} \
                         channel={channel}"
                    );
                    assert_eq!(t.to_bits(), transmittance[channel].to_bits());
                    assert_eq!(
                        film_reflectance_at(eta_a, eta_b, film, cosine, wavelength_nm).to_bits(),
                        r.to_bits()
                    );
                    assert_eq!(
                        film_transmittance_at(eta_a, eta_b, film, cosine, wavelength_nm).to_bits(),
                        t.to_bits()
                    );
                }
                // The three-channel wrapper *is* the production path, bit for bit.
                let wrapped = three_channel_reflectance_linear_srgb(eta_a, eta_b, film, cosine);
                for channel in 0..3 {
                    assert_eq!(wrapped[channel].to_bits(), reflectance[channel].to_bits());
                }
                cases += 1;
            }
        }
    }
    assert!(cases >= 100);
    // Out-of-band wavelengths have no response; the integrator relies on this.
    let film_sample = film(1.38, 100.0);
    assert_eq!(
        film_response_at(1.0, 1.5, film_sample, 1.0, 0.0),
        (0.0, 0.0)
    );
    assert_eq!(
        film_response_at(1.0, 1.5, film_sample, 1.0, f32::NAN),
        (0.0, 0.0)
    );
}

#[test]
fn legacy_channel_values_are_pinned() {
    // Bit-exact pins of the three-channel path, which is the current production
    // behaviour: `film_reflectance` at `FILM_CHANNEL_WAVELENGTHS_NM` (650 / 550 /
    // 450 nm), written straight into red / green / blue. The numbers are
    // `f32::to_bits()` so the pin is exact rather than approximate; a change
    // here means the film model moved, which invalidates every material package
    // hash that embeds it.
    assert_eq!(FILM_CHANNEL_WAVELENGTHS_NM, [650.0, 550.0, 450.0]);
    let cases: [(f32, f32, [u32; 3]); 7] = [
        // Zero thickness reduces to the bare 1.0 -> 1.5 interface: 0.04 exactly.
        (1.38, 0.0, [1_025_758_986, 1_025_758_986, 1_025_758_986]),
        (1.33, 60.0, [1_019_588_446, 1_017_101_298, 1_012_638_270]),
        (1.38, 100.0, [1_014_964_502, 1_013_396_272, 1_015_937_140]),
        (1.45, 140.0, [1_022_600_024, 1_024_034_692, 1_025_467_087]),
        (1.52, 180.0, [1_026_079_514, 1_025_759_346, 1_026_314_302]),
        (2.0, 200.0, [1_039_671_422, 1_045_476_439, 1_039_066_122]),
        (2.35, 700.0, [1_029_774_200, 1_026_118_608, 1_048_861_870]),
    ];
    for (ior, thickness_nm, expected_bits) in cases {
        let film = film(ior, thickness_nm);
        let value = film_reflectance(1.0, 1.5, film, 1.0);
        let wrapped = three_channel_reflectance_linear_srgb(1.0, 1.5, film, 1.0);
        let transmittance = film_transmittance(1.0, 1.5, film, 1.0);
        for channel in 0..3 {
            assert_eq!(
                value[channel].to_bits(),
                expected_bits[channel],
                "ior={ior} d={thickness_nm} channel={channel} value={value:?}"
            );
            // The spectral module's three-channel entry point is the production
            // path itself, not a re-implementation of it.
            assert_eq!(wrapped[channel].to_bits(), value[channel].to_bits());
            // A lossless film still strictly complements in the 3-channel path.
            assert!((value[channel] + transmittance[channel] - 1.0).abs() <= 1.0e-6);
        }
    }
    // The zero-thickness case is the analytic Fresnel value, unmasked by any
    // film arithmetic: ((1 - 1.5) / (1 + 1.5))^2 = 0.04.
    assert_eq!(film_reflectance(1.0, 1.5, film(1.38, 0.0), 1.0), [0.04; 3]);
}

#[test]
fn spectral_film_response_stays_inside_the_physical_bounds() {
    // Per wavelength: reflectance and transmittance are probabilities, and the
    // layer is lossless, so they sum to one.
    for (ior, thickness_nm) in COARSE_FRINGE_FILMS {
        let film = film(ior, thickness_nm);
        for (eta_a, eta_b) in [(1.0, 1.5), (1.5, 1.0), (1.0, 1.0)] {
            for cosine in [1.0f32, 0.85, 0.4, 0.1] {
                let mut wavelength_nm = CIE_MIN_WAVELENGTH_NM;
                while wavelength_nm <= CIE_MAX_WAVELENGTH_NM {
                    let (r, t) = film_response_at(eta_a, eta_b, film, cosine, wavelength_nm);
                    assert!((0.0..=1.0).contains(&r), "R={r} at {wavelength_nm} nm");
                    assert!((0.0..=1.0).contains(&t), "T={t} at {wavelength_nm} nm");
                    assert!(r + t <= 1.0 + 1.0e-5, "R+T={} at {wavelength_nm} nm", r + t);
                    wavelength_nm += CIE_WAVELENGTH_STEP_NM;
                }
                // After integration the reflectance and transmittance still sum
                // to one per channel, because the integration weights are
                // non-negative and the calibrated white sums to one.
                let reflectance = film_reflectance_linear_srgb(eta_a, eta_b, film, cosine);
                let transmittance = film_transmittance_linear_srgb(eta_a, eta_b, film, cosine);
                let luminance = spectrum_to_xyz(|wavelength_nm| {
                    film_response_at(eta_a, eta_b, film, cosine, wavelength_nm).0
                })[1];
                for channel in 0..3 {
                    assert!(reflectance[channel].is_finite());
                    assert!(transmittance[channel].is_finite());
                    assert!(
                        reflectance[channel] + transmittance[channel] <= 1.0 + 1.0e-5,
                        "R+T = {} over linear sRGB channel {channel}",
                        reflectance[channel] + transmittance[channel]
                    );
                    assert!(
                        (reflectance[channel] + transmittance[channel] - 1.0).abs() <= 1.0e-4,
                        "R+T = {} over linear sRGB channel {channel}",
                        reflectance[channel] + transmittance[channel]
                    );
                }
                // Luminance is the one integrated quantity that is a convex
                // combination of per-wavelength reflectances, so it *is*
                // bounded by one. Individual linear sRGB channels are not: a
                // saturated film is out of gamut and `XYZ_TO_LINEAR_SRGB` is
                // applied unclamped, so a channel may go negative or above
                // one. That is the documented behaviour of `xyz_to_linear_srgb`
                // and the reason the bound is asserted on `Y`, not per channel.
                assert!(
                    (0.0..=1.0 + 1.0e-5).contains(&luminance),
                    "luminance Y = {luminance} for ior={ior} d={thickness_nm}"
                );
            }
        }
    }
}

#[test]
fn coarse_fringe_films_agree_between_the_two_modes() {
    // For a thin, low-index film the Airy fringe is broad compared with the
    // ~100 nm width of each sRGB band, so sampling the band at one wavelength
    // per channel is a fair summary and the two modes must agree to within 10%
    // of white in linear light.
    for (ior, thickness_nm) in COARSE_FRINGE_FILMS {
        let film = film(ior, thickness_nm);
        for cosine in [1.0f32, 0.6, 0.3] {
            let three = three_channel_reflectance_linear_srgb(1.0, 1.5, film, cosine);
            let spectral = film_reflectance_linear_srgb(1.0, 1.5, film, cosine);
            let worst = max_channel_difference(three, spectral);
            assert!(
                worst <= 0.10,
                "ior={ior} d={thickness_nm} cos={cosine}: three={three:?} spectral={spectral:?} \
                 worst={worst}"
            );
        }
    }
}

#[test]
fn strong_dispersion_film_deviates_from_the_three_channel_path() {
    // This is the case the whole module exists for: a thick high-index film puts
    // several fringes inside a single sRGB band, so one sample per channel
    // aliases the spectrum badly. If this ever starts agreeing, the spectral
    // path has been broken into a re-export of the three-channel one.
    let (ior, thickness_nm) = STRONG_DISPERSION_FILM;
    let film = film(ior, thickness_nm);
    let three = three_channel_reflectance_linear_srgb(1.0, 1.5, film, 1.0);
    let spectral = film_reflectance_linear_srgb(1.0, 1.5, film, 1.0);
    let worst = max_channel_difference(three, spectral);
    assert!(
        worst > 0.10,
        "expected the aliased case to deviate, three={three:?} spectral={spectral:?}"
    );
}

#[test]
fn hero_wavelengths_are_stratified_reproducible_and_in_band() {
    for sample_count in [1u32, 4, 17, 64] {
        let mut previous = f32::NEG_INFINITY;
        for index in 0..sample_count {
            let wavelength_nm = hero_wavelength(index, sample_count, 0x5eed);
            assert!((CIE_MIN_WAVELENGTH_NM..=CIE_MAX_WAVELENGTH_NM).contains(&wavelength_nm));
            // One sample per stratum, so the sequence is strictly increasing.
            assert!(
                wavelength_nm > previous,
                "count={sample_count} index={index}"
            );
            previous = wavelength_nm;
            // Reproducible from (index, count, seed) alone.
            assert_eq!(
                wavelength_nm.to_bits(),
                hero_wavelength(index, sample_count, 0x5eed).to_bits()
            );
            // The index is reduced modulo the count.
            assert_eq!(
                wavelength_nm.to_bits(),
                hero_wavelength(index + sample_count, sample_count, 0x5eed).to_bits()
            );
        }
    }
    // A different seed re-jitters inside the strata, but never leaves them, so
    // the ordering survives.
    let mut differing = 0;
    for index in 0..HERO_WAVELENGTH_SAMPLES {
        let a = hero_wavelength(index, HERO_WAVELENGTH_SAMPLES, 1);
        let b = hero_wavelength(index, HERO_WAVELENGTH_SAMPLES, 2);
        if a.to_bits() != b.to_bits() {
            differing += 1;
        }
    }
    assert!(differing > 0, "seed must change the jitter");
    // A zero sample count is treated as one sample rather than dividing by zero.
    let single = hero_wavelength(0, 0, 7);
    assert!(single.is_finite());
    assert!((CIE_MIN_WAVELENGTH_NM..=CIE_MAX_WAVELENGTH_NM).contains(&single));
}

#[test]
fn hero_weight_is_the_tristimulus_ratio() {
    // `w(lambda) = (x_bar, y_bar, z_bar) / pdf(lambda) / int(y_bar)` with
    // `pdf = y_bar / int(y_bar)` is exactly `(x_bar / y_bar, 1, z_bar / y_bar)`.
    // 830 nm is excluded: its `y_bar` is zero, so it has no importance weight
    // and is handled by the degenerate branch below.
    for wavelength_nm in [380.0f32, 445.0, 550.0, 600.0, 700.0, 800.0] {
        let xyz = cie_xyz_at(wavelength_nm);
        assert!(xyz[1] > 0.0);
        let weight = hero_weight(wavelength_nm);
        assert_eq!(weight[1], 1.0);
        assert!(
            (weight[0] - xyz[0] / xyz[1]).abs() <= 1.0e-5,
            "{wavelength_nm}"
        );
        assert!(
            (weight[2] - xyz[2] / xyz[1]).abs() <= 1.0e-5,
            "{wavelength_nm}"
        );
    }
    // Outside the table there is no importance to divide by.
    for outside in [0.0, 359.0, 831.0, 2000.0] {
        assert_eq!(hero_weight(outside), [0.0; 3], "{outside}");
    }
    assert_eq!(hero_weight(f32::NAN), [0.0; 3]);
    // The table's last row has `y_bar == 0`: the weight is undefined there and
    // must not divide by zero, so it reports no contribution instead.
    assert_eq!(hero_weight(CIE_MAX_WAVELENGTH_NM), [0.0; 3]);
    // One step below it `y_bar` is 1e-6, so the weight is merely huge, not
    // undefined: the deep red tail must stay finite rather than saturating.
    let tail = hero_weight(CIE_MAX_WAVELENGTH_NM - CIE_WAVELENGTH_STEP_NM);
    assert!(
        tail[1] == 1.0 && tail[0].is_finite() && tail[2].is_finite(),
        "{tail:?}"
    );
    // Averaged over the table with the `y_bar` measure, the weight reproduces the
    // reference white `XYZ`; this is the distributional statement the estimator
    // relies on.
    let mut mean = [0.0f64; 3];
    let mut mass = 0.0f64;
    for sample in CIE_1931_2DEG_CMF {
        let weight = hero_weight(sample.wavelength_nm);
        let bin = sample.y_bar as f64;
        for channel in 0..3 {
            mean[channel] += weight[channel] as f64 * bin;
        }
        mass += bin;
    }
    for channel in 0..3 {
        assert!(
            (mean[channel] / mass - PERFECT_DIFFUSE_WHITE_XYZ[channel] as f64).abs() <= 1.0e-4,
            "channel {channel}: {}",
            mean[channel] / mass
        );
    }
}

#[test]
fn hero_estimator_is_unbiased_for_a_constant_spectrum() {
    // The estimator has to reproduce the reference white in expectation. The
    // tolerance is the documented Monte Carlo error: measured over these seeds
    // at this sample count the worst channel is off by 1.2e-3, dominated by the
    // blue channel because `z_bar / y_bar` reaches ~60 in the deep blue tail.
    for seed in [0u32, 1, 0x1234_5678, 0xffff_ffff, 42] {
        let estimate = hero_estimate_linear_srgb(|_| 1.0, 16384, seed);
        for channel in 0..3 {
            assert!(
                (estimate[channel] - 1.0).abs() <= 5.0e-3,
                "seed={seed} estimate={estimate:?}"
            );
        }
    }
    // A zero sample count still produces a finite estimate.
    let single = hero_estimate_xyz(|_| 1.0, 0, 3);
    for channel in 0..3 {
        assert!(single[channel].is_finite());
    }
}

#[test]
fn hero_estimator_is_unbiased_for_a_narrow_band() {
    // A Gaussian band with a 6 nm standard deviation around the luminance peak:
    // roughly fifteen times narrower than a ~100 nm sRGB band, which is exactly
    // the regime the three-channel path cannot see, but still smooth on the
    // 5 nm grid so the deterministic quadrature and the continuous integral
    // agree. The reference is the 0.25 nm quadrature of the same table, so the
    // estimator is being checked against the integral, not against the 5 nm
    // trapezoid.
    let band = |wavelength_nm: f32| {
        let offset = (wavelength_nm - 550.0) / 6.0;
        exp(-0.5 * offset * offset)
    };
    let reference = reference_xyz(band);
    let deterministic = spectrum_to_xyz(band);
    assert!(reference[1] > 0.05, "band Y = {}", reference[1]);
    // Measured: the 5 nm trapezoid is 9e-4 off the reference on `Y`, and the
    // hero estimator is within 1e-5 relative at this sample count.
    for channel in 0..3 {
        assert!(
            (deterministic[channel] - reference[channel]).abs() <= 5.0e-3 * reference[1],
            "5 nm trapezoid {deterministic:?} vs 0.25 nm reference {reference:?}"
        );
    }
    let reference_rgb = calibrated_srgb(reference);
    for seed in [11u32, 22, 33, 0xfeed] {
        let estimate = hero_estimate_xyz(band, 8192, seed);
        for channel in 0..3 {
            assert!(
                (estimate[channel] - reference[channel]).abs() <= 5.0e-3 * reference[1],
                "seed={seed} channel={channel} estimate={estimate:?} reference={reference:?}"
            );
        }
        let estimate_rgb = hero_estimate_linear_srgb(band, 8192, seed);
        for channel in 0..3 {
            assert!(
                (estimate_rgb[channel] - reference_rgb[channel]).abs() <= 1.0e-2,
                "seed={seed} rgb estimate={estimate_rgb:?} reference={reference_rgb:?}"
            );
        }
    }
}

#[test]
fn discontinuous_band_is_limited_by_the_table_step() {
    // The deterministic integrator only has samples on the 5 nm grid, so a
    // spectral feature narrower than one step cannot be represented: a 2 nm
    // boxcar around a single node is reported as the full 5 nm cell. That is a
    // property of the sampling, documented on `spectrum_to_xyz`, not a bug, and
    // it is pinned here so the limitation stays visible. The hero estimator
    // samples continuously and therefore does *not* share it -- which is why the
    // two disagree in this regime.
    let narrow = |wavelength_nm: f32| {
        if (549.0..=551.0).contains(&wavelength_nm) {
            1.0
        } else {
            0.0
        }
    };
    let table = spectrum_to_xyz(narrow);
    let reference = reference_xyz(narrow);
    assert!(
        table[1] > 2.0 * reference[1],
        "expected the 5 nm grid to over-report a 2 nm feature: table={table:?} \
         reference={reference:?}"
    );
    // The stochastic estimator resolves the feature, because its samples are not
    // restricted to the table nodes: it lands an order of magnitude closer to the
    // reference than the table does. Its own error floor here is binomial, not
    // quadrature -- a 2 nm band carries ~2% of the `y_bar` mass, so only a few
    // hundred of the 16384 stratified samples fall inside it (~5% relative
    // standard deviation), which is why the ratio is asserted rather than an
    // absolute tolerance.
    let estimate = hero_estimate_xyz(narrow, 16384, 0x9911);
    let table_error = (table[1] - reference[1]).abs();
    let estimate_error = (estimate[1] - reference[1]).abs();
    assert!(
        estimate_error < 0.25 * table_error,
        "hero estimate={estimate:?} table={table:?} reference={reference:?}"
    );
    assert!(
        estimate_error <= 0.25 * reference[1],
        "hero estimate={estimate:?} reference={reference:?}"
    );
}

#[test]
fn hero_estimator_reproduces_a_film_response() {
    // End to end: Monte Carlo the film reflectance spectrum and compare it with
    // the deterministic spectral integral.
    for (ior, thickness_nm) in [COARSE_FRINGE_FILMS[1], STRONG_DISPERSION_FILM] {
        let film = film(ior, thickness_nm);
        let exact = film_reflectance_linear_srgb(1.0, 1.5, film, 1.0);
        let estimate = hero_estimate_linear_srgb(
            |wavelength_nm| film_response_at(1.0, 1.5, film, 1.0, wavelength_nm).0,
            8192,
            0xabcd,
        );
        let worst = max_channel_difference(exact, estimate);
        assert!(
            worst <= 0.02,
            "ior={ior} d={thickness_nm}: exact={exact:?} estimate={estimate:?} worst={worst}"
        );
    }
}

/// The photopic bake is still a *generated* table: this pins its recipe, which
/// the shipped fitted basis replaced as the film sampler but which remains the
/// documented equal-energy partition behind [`hero_wavelength`].
#[test]
fn photopic_bake_is_the_documented_recipe() {
    const PHOTOPIC_WAVELENGTHS: [f32; 4] = [513.637_4, 545.777_95, 572.979_86, 609.259_5];
    const PHOTOPIC_WEIGHTS: [[f32; 4]; 3] = [
        [-0.351_918_85, -0.074_377_42, 0.298_851_97, 1.127_444_3],
        [0.423_679_8, 0.346_790_28, 0.236_960_32, -0.007_430_379],
        [-0.064_246_07, 0.432_828_34, 0.391_992_24, 0.239_425_51],
    ];
    let (wavelengths, weights) = spectral_film_bake::<SPECTRAL_FILM_SAMPLE_COUNT>();
    for (index, (pinned, generated)) in PHOTOPIC_WAVELENGTHS.iter().zip(wavelengths.iter()).enumerate()
    {
        assert_eq!(pinned.to_bits(), generated.to_bits(), "sample {index}");
        // The samples are the mid-quantiles of the `y_bar` CDF.
        let expected = wavelength_from_cdf((index as f64 + 0.5) / 4.0);
        assert_eq!(expected.to_bits(), generated.to_bits(), "sample {index}");
        assert!(*generated > CIE_MIN_WAVELENGTH_NM && *generated < CIE_MAX_WAVELENGTH_NM);
    }
    for channel in 0..3 {
        for index in 0..SPECTRAL_FILM_SAMPLE_COUNT {
            assert_eq!(
                PHOTOPIC_WEIGHTS[channel][index].to_bits(),
                weights[channel][index].to_bits(),
                "channel {channel} sample {index}"
            );
        }
    }
    // The recipe is documented as signed: that is exactly why it was replaced.
    let signed = PHOTOPIC_WEIGHTS
        .iter()
        .flat_map(|channel| channel.iter())
        .any(|weight| *weight < 0.0);
    assert!(signed, "the photopic recipe carries signed weights");
}

/// The shipped basis is a *fitted* table: rerun the fit and pin the constants
/// against it, then hold the result to the two properties the fit exists for
/// (non-negative, sum to one) and to the accuracy it was chosen for.
#[test]
fn spectral_film_basis_fit_reproduces_the_shipped_constants() {
    let (wavelengths, weights) = spectral_film_basis_fit();
    for (index, (shipped, fitted)) in SPECTRAL_FILM_WAVELENGTHS_NM
        .iter()
        .zip(wavelengths.iter())
        .enumerate()
    {
        assert_eq!(
            shipped.to_bits(),
            fitted.to_bits(),
            "sample {index}: shipped={shipped} fitted={fitted}"
        );
    }
    for channel in 0..3 {
        let mut sum = 0.0f32;
        for index in 0..SPECTRAL_FILM_SAMPLE_COUNT {
            let shipped = SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB[channel][index];
            let fitted = weights[channel][index];
            assert!(
                (shipped - fitted).abs() <= 1.0e-6,
                "channel {channel} sample {index}: shipped={shipped} fitted={fitted}"
            );
            assert!(
                shipped >= 0.0,
                "channel {channel} sample {index}: {shipped} is negative"
            );
            sum += shipped;
        }
        assert!(
            (sum - 1.0).abs() <= 1.0e-6,
            "channel {channel} sums to {sum}, not one"
        );
    }

    // The fitted basis must beat the signed photopic recipe on the film set.
    let films = [
        (1.33f32, 60.0f32),
        (1.38, 100.0),
        (1.45, 140.0),
        (1.52, 180.0),
        (1.38, 0.0),
        (2.0, 200.0),
        (2.35, 700.0),
    ];
    let mut worst = 0.0f32;
    for (ior, thickness) in films {
        let film = film(ior, thickness);
        for cosine in [1.0f32, 0.6, 0.3] {
            let reference = film_reflectance_linear_srgb(1.0, 1.5, film, cosine);
            let sampled = film_reflectance_spectral(1.0, 1.5, film, cosine);
            worst = worst.max(max_channel_difference(reference, sampled));
        }
    }
    assert!(
        worst <= 0.065,
        "fitted basis worst film error {worst} exceeds the recorded 0.0624"
    );
}

/// A hypothetical film that reflects everything — here, total internal
/// reflection at a grazing cosine — must reconstruct to perfect white.
///
/// This is the normalisation contract of the mode: the weights sum to one per
/// channel, so the sampler is exactly unbiased for a flat response and the
/// three channels agree by construction rather than by luck.
#[test]
fn spectral_film_sampler_reconstructs_perfect_white() {
    let film = film(1.38, 275.0);
    // `cosine == 0` is the grazing limit: the Airy setup reports total
    // reflection, so every sample reflects exactly 1.
    let reflectance = film_reflectance_spectral(1.0, 1.5, film, 0.0);
    let worst = max_channel_difference(reflectance, [1.0, 1.0, 1.0]);
    assert!(
        worst <= 1.0e-4,
        "reflectance={reflectance:?} worst={worst}"
    );
    // The weights themselves, against a flat unit spectrum.
    let mut sums = [0.0f32; 3];
    for channel in 0..3 {
        for weight in SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB[channel] {
            sums[channel] += weight;
        }
        assert!(
            (sums[channel] - 1.0).abs() <= 1.0e-4,
            "channel {channel} sums to {}",
            sums[channel]
        );
    }
}

/// On films whose fringes are broad compared with the sampled band, four
/// wavelengths track the 95-sample reference integral closely.
#[test]
fn spectral_film_sampler_agrees_with_the_high_resolution_integral() {
    for (ior, thickness_nm) in COARSE_FRINGE_FILMS {
        let film = film(ior, thickness_nm);
        for cosine in [1.0, 0.6, 0.3] {
            let reference = film_reflectance_linear_srgb(1.0, 1.5, film, cosine);
            let sampled = film_reflectance_spectral(1.0, 1.5, film, cosine);
            let worst = max_channel_difference(reference, sampled);
            assert!(
                worst <= 0.02,
                "ior={ior} d={thickness_nm} cosine={cosine}: \
                 reference={reference:?} sampled={sampled:?} worst={worst}"
            );
        }
    }
}

/// The point of the mode: on a film whose fringes are narrower than the channel
/// spacing, the three-channel path is simply wrong, and the spectral sampler
/// must both (a) disagree with it and (b) be closer to the reference integral.
#[test]
fn spectral_film_sampler_resolves_the_strong_dispersion_film() {
    let (ior, thickness_nm) = STRONG_DISPERSION_FILM;
    let film = film(ior, thickness_nm);
    let reference = film_reflectance_linear_srgb(1.0, 1.5, film, 1.0);
    let sampled = film_reflectance_spectral(1.0, 1.5, film, 1.0);
    let three_channel = three_channel_reflectance_linear_srgb(1.0, 1.5, film, 1.0);

    let sampled_error = max_channel_difference(reference, sampled);
    let three_channel_error = max_channel_difference(reference, three_channel);
    let disagreement = max_channel_difference(three_channel, sampled);
    assert!(
        disagreement > 0.10,
        "expected the modes to disagree on a strong film: \
         sampled={sampled:?} three_channel={three_channel:?} disagreement={disagreement}"
    );
    assert!(
        sampled_error <= 0.08,
        "sampled={sampled:?} reference={reference:?} error={sampled_error}"
    );
    assert!(
        sampled_error < 0.4 * three_channel_error,
        "sampled_error={sampled_error} three_channel_error={three_channel_error}"
    );
}

/// The film model is lossless, and the sampler preserves that: reflectance plus
/// transmittance is one per channel even though the weights carry both signs.
#[test]
fn spectral_film_sampler_conserves_energy() {
    for (ior, thickness_nm) in COARSE_FRINGE_FILMS {
        let film = film(ior, thickness_nm);
        for cosine in [1.0, 0.6, 0.3] {
            let reflectance = film_reflectance_spectral(1.0, 1.5, film, cosine);
            let transmittance = film_transmittance_spectral(1.0, 1.5, film, cosine);
            for channel in 0..3 {
                let sum = reflectance[channel] + transmittance[channel];
                assert!(
                    (sum - 1.0).abs() <= 2.0e-4,
                    "ior={ior} d={thickness_nm} cosine={cosine} channel={channel}: \
                     r={reflectance:?} t={transmittance:?}"
                );
            }
        }
    }
}

/// The default is the historic path, bit for bit: opting in must be explicit.
#[test]
fn film_spectrum_defaults_to_the_three_channel_path() {
    assert_eq!(FilmSpectrum::default(), FilmSpectrum::ThreeChannel);
    assert!(!FilmSpectrum::default().is_spectral());
    assert!(FilmSpectrum::Spectral.is_spectral());
    for (ior, thickness_nm) in [COARSE_FRINGE_FILMS[1], STRONG_DISPERSION_FILM] {
        let film = film(ior, thickness_nm);
        for cosine in [1.0, 0.6] {
            assert_eq!(
                FilmSpectrum::ThreeChannel.reflectance(1.0, 1.5, film, cosine),
                film_reflectance(1.0, 1.5, film, cosine)
            );
            assert_eq!(
                FilmSpectrum::ThreeChannel.transmittance(1.0, 1.5, film, cosine),
                film_transmittance(1.0, 1.5, film, cosine)
            );
            assert_eq!(
                FilmSpectrum::Spectral.reflectance(1.0, 1.5, film, cosine),
                film_reflectance_spectral(1.0, 1.5, film, cosine)
            );
            assert_eq!(
                FilmSpectrum::Spectral.transmittance(1.0, 1.5, film, cosine),
                film_transmittance_spectral(1.0, 1.5, film, cosine)
            );
        }
    }
}

/// Tags are the on-disk spelling, so they must round-trip exactly and a typo
/// must be rejected instead of silently downgrading to the default path.
#[test]
fn film_spectrum_tags_round_trip_and_reject_typos() {
    assert_eq!(FilmSpectrum::ThreeChannel.as_str(), "three_channel");
    assert_eq!(FilmSpectrum::Spectral.as_str(), "spectral");
    for spectrum in [FilmSpectrum::ThreeChannel, FilmSpectrum::Spectral] {
        assert_eq!(FilmSpectrum::from_tag(spectrum.as_str()), Some(spectrum));
    }
    for typo in [
        "",
        "Spectral",
        "SPECTRAL",
        "spectrum",
        "three-channel",
        "three channel",
        "threechannel",
        "spectral ",
    ] {
        assert_eq!(
            FilmSpectrum::from_tag(typo),
            None,
            "tag {typo:?} must be rejected"
        );
    }
}

/// The mode selector is not cosmetic: on the aliased film the two modes must
/// disagree per channel for both reflectance and transmittance. The measured
/// worst deltas are asserted so the number cannot quietly drift to zero.
#[test]
fn film_spectrum_selector_changes_the_number() {
    let (ior, thickness_nm) = STRONG_DISPERSION_FILM;
    let film = film(ior, thickness_nm);
    let mut overall = 0.0f32;
    let mut weakest = f32::INFINITY;
    for cosine in [1.0f32, 0.6, 0.3] {
        let three = FilmSpectrum::ThreeChannel.reflectance(1.0, 1.5, film, cosine);
        let spectral = FilmSpectrum::Spectral.reflectance(1.0, 1.5, film, cosine);
        let worst = max_channel_difference(three, spectral);
        overall = overall.max(worst);
        weakest = weakest.min(worst);
        assert!(
            worst > 0.05,
            "cos={cosine}: reflectance three={three:?} spectral={spectral:?} worst={worst}"
        );

        let three_t = FilmSpectrum::ThreeChannel.transmittance(1.0, 1.5, film, cosine);
        let spectral_t = FilmSpectrum::Spectral.transmittance(1.0, 1.5, film, cosine);
        let worst_t = max_channel_difference(three_t, spectral_t);
        assert!(
            worst_t > 0.05,
            "cos={cosine}: transmittance three={three_t:?} spectral={spectral_t:?} \
             worst={worst_t}"
        );
        println!("cos={cosine} reflectance delta={worst} transmittance delta={worst_t}");
    }
    // The non-negative basis still separates strongly, but the peak separation is
    // narrower than the signed one (0.086 at `cos = 0.6` rather than 0.19): the
    // fit trades a little aliasing for never leaving `[0, 1]` and for sampling the
    // blue end instead of extrapolating it.
    assert!(
        overall > 0.10,
        "the modes must still separate per channel, worst delta {overall}"
    );
    assert!(
        weakest > 0.05,
        "every cosine must separate, weakest delta {weakest}"
    );
}
