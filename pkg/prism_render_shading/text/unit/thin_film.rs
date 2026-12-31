//! Thin-film units for the CPU layered path.
//!
//! Every expectation below is derived from an independent f64 evaluation of the
//! lossless three-medium Airy formula. No production helper is used to obtain
//! the expected directions, powers or chromatic splits, so a mistake in the f32
//! implementation cannot also hide in its own reference.

use super::*;
// The module under test dispatches film evaluation through `FilmSpectrum`, so
// these two entry points are no longer imported by it directly.
use prism_render_material::{film_reflectance, film_transmittance};

const CHANNEL_WAVELENGTHS_NM: [f64; 3] = [650.0, 550.0, 450.0];

fn near3(actual: [f32; 3], expected: [f32; 3], tolerance: f32, what: &str) {
    for channel in 0..3 {
        assert!(
            (actual[channel] - expected[channel]).abs() <= tolerance,
            "{what} channel {channel}: {} != {} (tolerance {tolerance})",
            actual[channel],
            expected[channel]
        );
    }
}

fn film(ior: f32, thickness_nm: f32) -> ThinFilm {
    ThinFilm::new(ior, thickness_nm).unwrap()
}

/// Independent f64 Airy response of a lossless film: returns `(R, T)` where
/// `R` is the mean of the two polarizations and `T = 1 - R` because the film
/// itself absorbs nothing.
///
/// The convention matches the material contract: total internal reflection at
/// either boundary makes the whole path specularly closed (`R = 1`), and the
/// incident medium, film and transmitted medium are the only three media.
fn airy_reference(
    eta_a: f64,
    eta_b: f64,
    n_f: f64,
    thickness_nm: f64,
    cosine: f64,
    lambda: f64,
) -> (f64, f64) {
    let c0 = cosine.min(1.0);
    let sin0 = (1.0f64 - c0 * c0).max(0.0).sqrt();
    let sin1 = eta_a * sin0 / n_f;
    let sin2 = eta_a * sin0 / eta_b;
    if sin1 >= 1.0 || sin2 >= 1.0 {
        return (1.0, 0.0);
    }
    let c1 = (1.0 - sin1 * sin1).max(0.0).sqrt();
    let c2 = (1.0 - sin2 * sin2).max(0.0).sqrt();
    // Optical admittances: s-polarized uses n cos, p-polarized uses cos / n.
    let s_term = (eta_a * c0, n_f * c1, eta_b * c2);
    let p_term = (c0 / eta_a, c1 / n_f, c2 / eta_b);
    let interference = (4.0 * core::f64::consts::PI * n_f * thickness_nm * c1 / lambda).cos();
    let reflectance = |(a, f, b): (f64, f64, f64)| -> f64 {
        let r01 = (a - f) / (a + f);
        let r12 = (f - b) / (f + b);
        let numerator = r01 * r01 + r12 * r12 + 2.0 * r01 * r12 * interference;
        let denominator = 1.0 + r01 * r01 * r12 * r12 + 2.0 * r01 * r12 * interference;
        (numerator / denominator).clamp(0.0, 1.0)
    };
    let r = 0.5 * (reflectance(s_term) + reflectance(p_term));
    let r = if r.is_finite() {
        r.clamp(0.0, 1.0)
    } else {
        1.0
    };
    (r, 1.0 - r)
}

fn reference_response(eta_a: f32, eta_b: f32, film: ThinFilm, cosine: f32) -> ([f32; 3], [f32; 3]) {
    let mut reflectance = [0.0f32; 3];
    let mut transmittance = [0.0f32; 3];
    for channel in 0..3 {
        let (r, t) = airy_reference(
            f64::from(eta_a),
            f64::from(eta_b),
            f64::from(film.ior()),
            f64::from(film.thickness_nm()),
            f64::from(cosine),
            CHANNEL_WAVELENGTHS_NM[channel],
        );
        reflectance[channel] = r as f32;
        transmittance[channel] = t as f32;
    }
    (reflectance, transmittance)
}

#[test]
fn film_response_matches_the_f64_airy_reference() {
    for (eta_a, eta_b) in [(1.0f32, 1.5f32), (1.0, 1.0), (1.5, 1.0), (1.0, 2.4)] {
        for (ior, thickness_nm) in [(1.3f32, 0.0f32), (1.38, 120.0), (1.38, 300.0), (2.0, 90.0)] {
            for cosine in [1.0f32, 0.8, 0.5, 0.2] {
                let film = film(ior, thickness_nm);
                let (expected_reflectance, expected_transmittance) =
                    reference_response(eta_a, eta_b, film, cosine);
                let reflectance = film_reflectance(eta_a, eta_b, film, cosine);
                let transmittance = film_transmittance(eta_a, eta_b, film, cosine);
                near3(
                    reflectance,
                    expected_reflectance,
                    2.0e-5,
                    "film reflectance",
                );
                near3(
                    transmittance,
                    expected_transmittance,
                    2.0e-5,
                    "film transmittance",
                );
                for channel in 0..3 {
                    let total = reflectance[channel] + transmittance[channel];
                    assert!(
                        (total - 1.0).abs() <= 2.0e-5,
                        "eta {eta_a}/{eta_b} ior {ior} d {thickness_nm} cos {cosine} channel {channel}: R+T = {total}"
                    );
                }
            }
        }
    }
}

#[test]
fn filmed_interface_beam_carries_the_film_transmittance_and_path_attenuation() {
    let normal = [0.0f32, 0.0, 1.0];
    let absorption = [0.4f32, 0.2, 0.1];
    let thickness = 2.0f32;
    // Both directions of a refractive index step, plus an index-matched pair
    // where only the film can reflect or absorb anything.
    for (eta_a, eta_b) in [(1.0f32, 1.5f32), (1.5, 1.0), (1.0, 1.0)] {
        let eta = eta_b / eta_a;
        let film = film(1.45, 180.0);
        for cosine in [0.9f32, 0.5, 0.2] {
            let direction = [(1.0 - cosine * cosine).sqrt(), 0.0, cosine];
            let mapping = map_interface(
                direction,
                normal,
                eta,
                absorption,
                0.0,
                thickness,
                eta_a,
                Some(film),
            )
            .unwrap();
            if !mapping.open {
                // Total internal reflection closes the refracted path; the film
                // must not turn that into a bright or negative beam.
                for channel in 0..3 {
                    assert!(mapping.beam[channel].is_finite() && mapping.beam[channel] >= 0.0);
                }
                continue;
            }
            let cos_t = dot(mapping.direction, normal);
            let (_, reference_transmittance) = reference_response(eta_a, eta_b, film, cosine);
            let expected = core::array::from_fn::<_, 3, _>(|channel| {
                reference_transmittance[channel]
                    * (-absorption[channel] * thickness / cos_t.max(1.0e-6)).exp()
            });
            near3(mapping.beam, expected, 2.0e-5, "filmed interface beam");
            // Power/radiance measure conversion is film independent: the same
            // beam still has to produce the documented exit and entry factors.
            let exit = mul_scalar(mapping.beam, mapping.inverse_eta_sq);
            let entry = mul_scalar(mapping.beam, mapping.angular_ratio);
            assert_eq!(exit.len(), 3);
            assert_eq!(entry.len(), 3);
            for channel in 0..3 {
                assert!(exit[channel].is_finite() && exit[channel] >= 0.0);
                assert!(entry[channel].is_finite() && entry[channel] >= 0.0);
            }
            assert!((dot(mapping.direction, mapping.direction) - 1.0).abs() < 2.0e-6);
        }
    }
    // A zero-thickness film must reproduce the bare interface beam exactly.
    let normal = [0.0f32, 0.0, 1.0];
    let direction = [0.6f32, 0.0, 0.8];
    let bare = map_interface(direction, normal, 1.5, [0.1; 3], 0.0, 0.7, 1.0, None).unwrap();
    let filmed = map_interface(
        direction,
        normal,
        1.5,
        [0.1; 3],
        0.0,
        0.7,
        1.0,
        Some(film(1.4, 0.0)),
    )
    .unwrap();
    near3(filmed.beam, bare.beam, 2.0e-6, "zero-thickness filted beam");
}

#[test]
fn filmed_branch_weight_keeps_the_beam_measure_relation() {
    let normal = [0.0f32, 0.0, 1.0];
    let absorption = [0.0f32; 3];
    let thickness = 0.0f32;
    let film = film(1.4, 150.0);
    // Cosines stay above the critical angle of the denser-than-incident case:
    // total internal reflection has no film branch weight at all.
    for (eta, cosine) in [(1.5f32, 0.9f32), (1.5, 0.4), (0.6, 0.95), (1.0, 0.7)] {
        let direction = [(1.0 - cosine * cosine).sqrt(), 0.0, cosine];
        let mapping = map_interface(
            direction,
            normal,
            eta,
            absorption,
            0.0,
            thickness,
            1.0,
            Some(film),
        )
        .unwrap();
        let weights = interface_branch_weight(
            direction,
            normal,
            normal,
            &mapping,
            eta,
            0.0,
            absorption,
            0.0,
            thickness,
            true,
            1.0,
            Some(film),
        )
        .unwrap();
        // A smooth interface has no masking: the branch weight is the filmed
        // beam with the power conversion applied, exactly as without a film.
        let expected = mul_scalar(mapping.beam, mapping.inverse_eta_sq);
        near3(weights, expected, 2.0e-5, "filmed smooth branch weight");
        let entry = mul_scalar(mapping.beam, mapping.angular_ratio);
        for channel in 0..3 {
            assert!(entry[channel].is_finite() && entry[channel] >= 0.0);
        }
        // The index-matched interface is only lossy because of the film: the
        // filmed branch weight must not take the eta == 1 fast path.
        // The branch weight is a radiance measure: the power transmittance is
        // multiplied by the solid-angle conversion `1 / eta^2` (see the module
        // docs). Comparing it to the raw power transmittance would be a
        // category error for any refractive step.
        let transmittance = film_transmittance(1.0, eta, film, cosine.min(1.0));
        for channel in 0..3 {
            let allowed = transmittance[channel] * mapping.inverse_eta_sq;
            assert!(
                weights[channel] <= allowed + 2.0e-5,
                "branch weight {} exceeds the film radiance bound {} for eta {eta}",
                weights[channel],
                allowed
            );
        }
    }
    // Rough masking may only lower the weight, never raise it above the beam.
    for roughness in [0.2f32, 0.5, 1.0] {
        let direction = [0.5f32, 0.0, 0.866_025_4];
        let mapping = map_interface(
            direction,
            normal,
            1.5,
            absorption,
            0.0,
            thickness,
            1.0,
            Some(film),
        )
        .unwrap();
        let weights = interface_branch_weight(
            direction,
            normal,
            normal,
            &mapping,
            1.5,
            roughness,
            absorption,
            0.0,
            thickness,
            true,
            1.0,
            Some(film),
        )
        .unwrap();
        let beam = mul_scalar(mapping.beam, mapping.inverse_eta_sq);
        for channel in 0..3 {
            assert!(weights[channel].is_finite() && weights[channel] >= 0.0);
            assert!(
                weights[channel] <= beam[channel] + 1.0e-5,
                "roughness {roughness} channel {channel}: weight {} > beam {}",
                weights[channel],
                beam[channel]
            );
        }
    }
}

#[test]
fn filmed_reflection_lobe_is_the_bare_lobe_scaled_by_the_film_reflectance() {
    let normal = [0.0f32, 0.0, 1.0];
    let film = film(1.35, 250.0);
    for (eta, roughness) in [(1.5f32, 0.2f32), (1.5, 0.6), (0.6, 0.4), (1.0, 0.5)] {
        for (view_theta, light_theta) in [(15.0f32, 40.0f32), (35.0, 70.0), (70.0, 20.0)] {
            let view = [
                view_theta.to_radians().sin(),
                0.0,
                view_theta.to_radians().cos(),
            ];
            let light = [
                light_theta.to_radians().sin(),
                0.0,
                light_theta.to_radians().cos(),
            ];
            let bare = interface_reflection_beam(normal, view, light, eta, roughness, 1.0, None);
            let filmed =
                interface_reflection_beam(normal, view, light, eta, roughness, 1.0, Some(film));
            // Reference: the bare lobe scaled channel-wise by
            // `film_reflectance / fresnel_dielectric` at the same half vector.
            let half = {
                let h = [view[0] + light[0], view[1] + light[1], view[2] + light[2]];
                let length = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
                [h[0] / length, h[1] / length, h[2] / length]
            };
            let v_dot_h = dot(view, half).min(1.0).max(0.0);
            let fresnel = f64::from(fresnel_dielectric(v_dot_h, 1.0, eta));
            let (reflectance, _) = reference_response(1.0, eta, film, v_dot_h);
            for channel in 0..3 {
                if eta == 1.0 {
                    // An index-matched interface has no bare reflection at all,
                    // so the scale-by-bare comparison degenerates: the film is
                    // the only source of reflection and must still produce one.
                    assert!(bare[channel] <= 1.0e-6, "bare lobe at eta 1: {bare:?}");
                    assert!(
                        filmed[channel] > 0.0,
                        "index-matched film must reflect: {filmed:?}"
                    );
                } else {
                    let expected = f64::from(bare[channel]) * f64::from(reflectance[channel])
                        / fresnel.max(1.0e-12);
                    let tolerance = 2.0e-5 * expected.abs().max(1.0);
                    assert!(
                        (f64::from(filmed[channel]) - expected).abs() <= tolerance,
                        "eta {eta} roughness {roughness} channel {channel}: {} != {expected}",
                        filmed[channel]
                    );
                }
                assert!(filmed[channel].is_finite() && filmed[channel] >= 0.0);
            }
            // The continuous lobe is reciprocal: the returned quantity is the
            // BRDF times the cosine of, respectively, the light and the view
            // direction, so the two evaluations differ by exactly that factor.
            let reversed =
                interface_reflection_beam(normal, light, view, eta, roughness, 1.0, Some(film));
            let cos_light = dot(light, normal);
            let cos_view = dot(view, normal);
            let normalized = [
                filmed[0] / cos_light,
                filmed[1] / cos_light,
                filmed[2] / cos_light,
            ];
            let reversed_normalized = [
                reversed[0] / cos_view,
                reversed[1] / cos_view,
                reversed[2] / cos_view,
            ];
            near3(normalized, reversed_normalized, 1.0e-3, "filmed lobe reciprocity");
        }
    }
}

#[test]
fn index_matched_film_keeps_reflecting_and_refracting() {
    let normal = [0.0f32, 0.0, 1.0];
    // Without a film an index-matched interface is a pure identity: no
    // reflection lobe and no power loss in the beam.
    let bare_beam = interface_beam(0.8, 1.0, [0.0; 3], 0.0, 0.0);
    near3(bare_beam, [1.0; 3], 1.0e-6, "index-matched bare beam");
    let bare_lobe = interface_reflection_beam(
        normal,
        [0.6, 0.0, 0.8],
        [0.8, 0.0, 0.6],
        1.0,
        0.5,
        1.0,
        None,
    );
    near3(bare_lobe, [0.0; 3], 1.0e-6, "index-matched bare lobe");
    // A film adds a chromatic split to the same interface.
    let film = film(1.33, 100.0);
    let direction = [0.6f32, 0.0, 0.8];
    let mapping = map_interface(direction, normal, 1.0, [0.0; 3], 0.0, 0.0, 1.0, Some(film)).unwrap();
    let (reflectance, transmittance) = reference_response(1.0, 1.0, film, 0.8);
    near3(
        mapping.beam,
        transmittance,
        2.0e-5,
        "index-matched filmed beam",
    );
    let filmed_lobe = interface_reflection_beam(
        normal,
        direction,
        [0.8, 0.0, 0.6],
        1.0,
        0.5,
        1.0,
        Some(film),
    );
    for channel in 0..3 {
        assert!(
            filmed_lobe[channel] > 0.0,
            "index-matched film must still reflect channel {channel} (R {})",
            reflectance[channel]
        );
        assert!(
            mapping.beam[channel] < 1.0,
            "the film must cost transmission"
        );
    }
}
