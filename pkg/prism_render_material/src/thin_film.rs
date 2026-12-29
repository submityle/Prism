//! Thin homogeneous dielectric films: the shared `f64` reference for the film
//! response used by the CPU layered path and, later, by the WGSL codegen path.
//!
//! # Model
//!
//! A film is a single isotropic, homogeneous, lossless dielectric layer of
//! refractive index `n_f` and physical thickness `d` (nanometres) between the
//! incident medium `eta_a` and the transmitted medium `eta_b`. The layer
//! response is the coherent single-film Airy sum of the two interface
//! amplitudes `r01` (incident -> film) and `r12` (film -> transmitted):
//!
//! ```text
//! R = (r01^2 + r12^2 + 2 r01 r12 cos(2 delta)) /
//!     (1 + r01^2 r12^2 + 2 r01 r12 cos(2 delta))
//! 2 delta = 4 pi n_f d cos(theta_f) / lambda
//! ```
//!
//! The two polarizations are carried separately, with the `s` admittance
//! `n cos(theta)` and the `p` admittance `cos(theta) / n`, and averaged:
//! `R = (R_s + R_p) / 2`. Because the film is lossless, `T = 1 - R` exactly.
//!
//! # Degenerate cases
//!
//! - `eta_a <= 0`, `eta_b <= 0`, a non-finite input, or `cosine < 0` (an
//!   interface the transport has closed, or a back-facing hit): `R = 0` and
//!   `T = 0`.
//! - `cosine == 0` is the exact grazing limit and therefore total reflection,
//!   `R = 1` and `T = 0`. That is the same limit the bare Fresnel term reaches,
//!   so a zero-thickness film agrees with direct Fresnel at every angle.
//! - Total internal reflection at either interface (`sin(theta_f) >= 1` or
//!   `sin(theta_b) >= 1`): `R = 1` and `T = 0`.
//! - A grazing-degenerate Airy denominator (`1 + r01^2 r12^2 + 2 r01 r12 c`
//!   at or below `AIRY_DENOMINATOR_EPS`): `R = 1` and `T = 0`. The exact
//!   limit is a resonance of the two interface amplitudes; reporting total
//!   reflection keeps both channels bounded and conserves energy.
//! - `thickness_nm == 0` collapses analytically to the direct Fresnel
//!   reflectance between `eta_a` and `eta_b`, per polarization and per
//!   channel.
//!
//! # Wavelength entry points
//!
//! [`film_reflectance`] and [`film_transmittance`] are the realtime path: they
//! evaluate exactly the three [`FILM_CHANNEL_WAVELENGTHS_NM`] channels. The
//! Airy model itself is a function of wavelength, so [`film_response_at`]
//! evaluates the *same* arithmetic at one arbitrary wavelength;
//! [`crate::spectral`] integrates that entry point over the CIE 1931 2 degree
//! colour matching functions. Both paths share one wavelength-independent
//! interface setup, so the three-channel numbers cannot drift when the
//! general-wavelength path changes.

use crate::optical::ThinFilm;
use prism_math::ops::{cos, sqrt};

/// Reference wavelengths, in nanometres, of the three rendered colour
/// channels, in RGB order (red, green, blue).
pub const FILM_CHANNEL_WAVELENGTHS_NM: [f32; 3] = [650.0, 550.0, 450.0];

/// Smallest Airy denominator treated as a resolvable reflectance.
///
/// The denominator is `(1 + r01 r12)^2` for `cos(2 delta) = 1`, i.e. it is a
/// squared quantity. Below this threshold the ratio is grazing-degenerate and
/// the reference reports total reflection instead.
const AIRY_DENOMINATOR_EPS: f32 = 1.0e-12;

/// Returns the per-channel reflectance of a thin film at the given cosine of
/// the incident angle.
///
/// `eta_a` is the refractive index of the incident medium, `eta_b` that of the
/// transmitted medium and `cosine` the cosine of the incident angle. The film
/// itself lives on the incident side of the interface, exactly as
/// [`ThinFilm`] documents.
///
/// The result is per channel (the three [`FILM_CHANNEL_WAVELENGTHS_NM`]
/// wavelengths), always finite, and clamped to `[0, 1]`.
pub fn film_reflectance(eta_a: f32, eta_b: f32, film: ThinFilm, cosine: f32) -> [f32; 3] {
    airy(eta_a, eta_b, film, cosine).0
}

/// Returns the per-channel transmittance of a thin film at the given cosine of
/// the incident angle.
///
/// The film is lossless, so on every open path this is exactly
/// `1 - film_reflectance(...)` per channel: the two functions are complementary
/// by construction and their sum is exactly one in `f32` arithmetic. A closed
/// path (a back-facing hit, or a non-physical input) carries no energy in
/// either direction and reports zero for both functions rather than
/// `1 - 0`.
pub fn film_transmittance(eta_a: f32, eta_b: f32, film: ThinFilm, cosine: f32) -> [f32; 3] {
    airy(eta_a, eta_b, film, cosine).1
}

/// Returns the `(reflectance, transmittance)` pair of the film at one arbitrary
/// wavelength, in nanometres.
///
/// This is the general-wavelength entry point of the model documented in the
/// module header: the same interface amplitudes, the same Airy sum, and the
/// same degenerate-case conventions as [`film_reflectance`], evaluated at
/// `wavelength_nm` instead of the three fixed channel wavelengths. The film is
/// lossless, so the two components sum to exactly one in `f32` arithmetic.
///
/// A non-finite or non-positive `wavelength_nm` names no light this model can
/// transport and reports the closed-path answer `(0.0, 0.0)`; every other
/// degenerate case reports the same total-reflection or closed-path pair the
/// three-channel path reports.
pub fn film_response_at(
    eta_a: f32,
    eta_b: f32,
    film: ThinFilm,
    cosine: f32,
    wavelength_nm: f32,
) -> (f32, f32) {
    if !wavelength_nm.is_finite() || wavelength_nm <= 0.0 {
        return (0.0, 0.0);
    }
    response_at(airy_setup(eta_a, eta_b, film, cosine), wavelength_nm)
}

/// Returns the reflectance of the film at one arbitrary wavelength.
///
/// The reflectance half of [`film_response_at`]; a caller that needs both
/// components should use that function so the Airy sum is evaluated once.
pub fn film_reflectance_at(
    eta_a: f32,
    eta_b: f32,
    film: ThinFilm,
    cosine: f32,
    wavelength_nm: f32,
) -> f32 {
    film_response_at(eta_a, eta_b, film, cosine, wavelength_nm).0
}

/// Returns the transmittance of the film at one arbitrary wavelength.
///
/// The transmittance half of [`film_response_at`].
pub fn film_transmittance_at(
    eta_a: f32,
    eta_b: f32,
    film: ThinFilm,
    cosine: f32,
    wavelength_nm: f32,
) -> f32 {
    film_response_at(eta_a, eta_b, film, cosine, wavelength_nm).1
}

/// Returns `(reflectance, transmittance)` in one pass.
///
/// [`film_reflectance`] and [`film_transmittance`] are thin wrappers so a
/// caller that needs both (the layered interface reflection lobe and its
/// transmission beam) does not evaluate the Airy sum twice.
fn airy(eta_a: f32, eta_b: f32, film: ThinFilm, cosine: f32) -> ([f32; 3], [f32; 3]) {
    let setup = airy_setup(eta_a, eta_b, film, cosine);
    let mut reflectance = [0.0f32; 3];
    let mut transmittance = [0.0f32; 3];
    for (channel, slot) in reflectance.iter_mut().enumerate() {
        let (r, t) = response_at(setup, FILM_CHANNEL_WAVELENGTHS_NM[channel]);
        *slot = r;
        transmittance[channel] = t;
    }
    (reflectance, transmittance)
}

/// Wavelength-independent part of one Airy evaluation.
///
/// The interface admittances, the two interface amplitudes `r01` / `r12`, and
/// the phase scale `4 pi n_f d cos(theta_f)` do not depend on wavelength; only
/// the final `phase = phase_scale / lambda` does. Hoisting them here keeps the
/// three-channel hot path at exactly one setup evaluation per call, and lets
/// the general-wavelength path reuse the same amplitudes instead of
/// duplicating the model.
#[derive(Clone, Copy)]
enum AirySetup {
    /// A closed or invalid path: no reflected and no transmitted energy.
    Closed,
    /// An analytic degenerate limit whose answer is total reflection.
    TotalReflection,
    /// Resolvable interface amplitudes plus the per-wavelength phase scale.
    Resolvable {
        /// Incident -> film amplitude, `s` polarization.
        r01_s: f32,
        /// Film -> transmitted amplitude, `s` polarization.
        r12_s: f32,
        /// Incident -> film amplitude, `p` polarization.
        r01_p: f32,
        /// Film -> transmitted amplitude, `p` polarization.
        r12_p: f32,
        /// `4 pi n_f d cos(theta_f)`, divided by the wavelength.
        phase_scale: f32,
    },
}

/// Evaluates every wavelength-independent term of the Airy model, including
/// the degenerate cases the module header documents.
fn airy_setup(eta_a: f32, eta_b: f32, film: ThinFilm, cosine: f32) -> AirySetup {
    let closed = (!(eta_a > 0.0) && eta_a.is_finite())
        || (!(eta_b > 0.0) && eta_b.is_finite())
        || !eta_a.is_finite()
        || !eta_b.is_finite()
        || !cosine.is_finite()
        || cosine < 0.0;
    if closed || !film.ior().is_finite() || film.ior() <= 0.0 {
        return AirySetup::Closed;
    }
    let n_f = film.ior();
    let thickness_nm = film.thickness_nm();
    if !thickness_nm.is_finite() || thickness_nm < 0.0 {
        // An invalid film never turns into a bright response: report total
        // reflection so both channels stay bounded and energy is conserved.
        return AirySetup::TotalReflection;
    }

    let c0 = cosine.min(1.0);
    if c0 <= 0.0 {
        // Exact grazing: the Airy limit and the bare Fresnel limit agree on
        // total reflection, so report it instead of a closed path.
        return AirySetup::TotalReflection;
    }
    let sin0 = sqrt((1.0 - c0 * c0).max(0.0));
    // Snell at the incident -> film and film -> transmitted interfaces.
    let sin1 = eta_a * sin0 / n_f;
    let sin2 = eta_a * sin0 / eta_b;
    if sin1 >= 1.0 || sin2 >= 1.0 {
        return AirySetup::TotalReflection;
    }
    let c1 = sqrt((1.0 - sin1 * sin1).max(0.0));
    let c2 = sqrt((1.0 - sin2 * sin2).max(0.0));

    // `s` admittance is `n cos(theta)`, `p` admittance is `cos(theta) / n`.
    let (a_s, f_s, b_s) = (eta_a * c0, n_f * c1, eta_b * c2);
    let r01_s = (a_s - f_s) / (a_s + f_s);
    let r12_s = (f_s - b_s) / (f_s + b_s);
    let (a_p, f_p, b_p) = (c0 / eta_a, c1 / n_f, c2 / eta_b);
    let r01_p = (a_p - f_p) / (a_p + f_p);
    let r12_p = (f_p - b_p) / (f_p + b_p);

    // `2 delta = 4 pi n_f d cos(theta_f) / lambda`; the phase is per channel.
    let phase_scale = 4.0 * core::f32::consts::PI * n_f * thickness_nm * c1;
    AirySetup::Resolvable {
        r01_s,
        r12_s,
        r01_p,
        r12_p,
        phase_scale,
    }
}

/// One wavelength of the Airy response, as `(reflectance, transmittance)`.
fn response_at(setup: AirySetup, wavelength_nm: f32) -> (f32, f32) {
    match setup {
        AirySetup::Closed => (0.0, 0.0),
        AirySetup::TotalReflection => (1.0, 0.0),
        AirySetup::Resolvable {
            r01_s,
            r12_s,
            r01_p,
            r12_p,
            phase_scale,
        } => {
            let phase = phase_scale / wavelength_nm;
            let interference = cos(phase);
            let reflectance_s = airy_reflectance(r01_s, r12_s, interference);
            let reflectance_p = airy_reflectance(r01_p, r12_p, interference);
            let r = 0.5 * (reflectance_s + reflectance_p);
            let reflectance = if r.is_finite() {
                r.clamp(0.0, 1.0)
            } else {
                1.0
            };
            (reflectance, 1.0 - reflectance)
        }
    }
}

/// Evaluates one polarization of the Airy reflectance.
///
/// `interference` is `cos(2 delta)`. A grazing-degenerate denominator reports
/// total reflection; see the module docs for the convention.
fn airy_reflectance(r01: f32, r12: f32, interference: f32) -> f32 {
    let r01_sq = r01 * r01;
    let r12_sq = r12 * r12;
    let cross = 2.0 * r01 * r12 * interference;
    let denominator = 1.0 + r01_sq * r12_sq + cross;
    if !(denominator > AIRY_DENOMINATOR_EPS) {
        return 1.0;
    }
    let numerator = r01_sq + r12_sq + cross;
    numerator / denominator
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optical::InvalidValueReason;

    fn film(ior: f32, thickness_nm: f32) -> ThinFilm {
        ThinFilm::new(ior, thickness_nm).unwrap()
    }

    fn direct_fresnel(eta_a: f32, eta_b: f32, cosine: f32) -> [f32; 3] {
        let c0 = cosine.min(1.0);
        let eta = eta_b / eta_a;
        let sin_t = (1.0 - c0 * c0).max(0.0).sqrt() / eta;
        if sin_t >= 1.0 || c0 <= 0.0 {
            // Grazing or total internal reflection: the bare interface is a
            // perfect mirror, which is also the zero-thickness film limit.
            return [1.0; 3];
        }
        let c_t = (1.0 - sin_t * sin_t).max(0.0).sqrt();
        let rs = (c0 - eta * c_t) / (c0 + eta * c_t);
        let rp = (eta * c0 - c_t) / (eta * c0 + c_t);
        let r = 0.5 * (rs * rs + rp * rp);
        [r, r, r]
    }

    #[test]
    fn construction_rejects_invalid_films() {
        assert_eq!(
            ThinFilm::new(f32::NAN, 100.0),
            Err(InvalidValueReason::NonFinite)
        );
        assert_eq!(
            ThinFilm::new(0.0, 100.0),
            Err(InvalidValueReason::NonPositive)
        );
        assert_eq!(ThinFilm::new(1.38, -1.0), Err(InvalidValueReason::Negative));
        assert_eq!(
            ThinFilm::new(1.38, f32::INFINITY),
            Err(InvalidValueReason::NonFinite)
        );
        let ok = film(1.38, 100.0);
        assert_eq!(ok.ior(), 1.38);
        assert_eq!(ok.thickness_nm(), 100.0);
    }

    #[test]
    fn lossless_film_conserves_energy() {
        for (eta_a, eta_b) in [(1.0, 1.5), (1.5, 1.0), (1.0, 1.0), (2.4, 1.33)] {
            for d in [0.0, 50.0, 100.0, 137.5, 250.0] {
                let f = film(1.38, d);
                for angle in 0..=850 {
                    let cosine = (angle as f32 * 0.001).min(1.0);
                    let r = film_reflectance(eta_a, eta_b, f, cosine);
                    let t = film_transmittance(eta_a, eta_b, f, cosine);
                    for channel in 0..3 {
                        assert!(r[channel].is_finite());
                        assert!(t[channel].is_finite());
                        assert!((0.0..=1.0).contains(&r[channel]));
                        assert!((0.0..=1.0).contains(&t[channel]));
                        assert!((r[channel] + t[channel] - 1.0).abs() <= 1.0e-6);
                    }
                }
            }
        }
    }

    #[test]
    fn zero_thickness_equals_direct_fresnel() {
        for (eta_a, eta_b, n_f) in [
            (1.0, 1.5, 1.38),
            (1.0, 1.52, 1.0),
            (1.5, 1.0, 1.38),
            (1.0, 4.0, 2.4),
        ] {
            let f = film(n_f, 0.0);
            for angle in [0.0f32, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] {
                let expected = direct_fresnel(eta_a, eta_b, angle);
                let actual = film_reflectance(eta_a, eta_b, f, angle);
                for channel in 0..3 {
                    assert!(
                        (actual[channel] - expected[channel]).abs() <= 1.0e-5,
                        "eta_a={eta_a} eta_b={eta_b} n_f={n_f} cos={angle}: {actual:?} != {expected:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn quarter_wave_minimum_does_not_exceed_bare_interface() {
        // n_f = sqrt(eta_a eta_b) with d = lambda / (4 n_f) is the single-layer
        // anti-reflection condition; the film must reflect less than the bare
        // interface at normal incidence in the green channel.
        let (eta_a, eta_b) = (1.0f32, 1.52f32);
        let n_f = (eta_a * eta_b).sqrt();
        let bare = direct_fresnel(eta_a, eta_b, 1.0);
        let d = FILM_CHANNEL_WAVELENGTHS_NM[1] / (4.0 * n_f);
        let f = film(n_f, d);
        let coated = film_reflectance(eta_a, eta_b, f, 1.0);
        assert!(coated[1] < bare[1]);
    }

    #[test]
    fn closed_paths_and_total_internal_reflection() {
        let f = film(1.38, 100.0);
        // Exact grazing is total reflection; a back-facing hit is closed.
        assert_eq!(film_reflectance(1.0, 1.5, f, 0.0), [1.0; 3]);
        assert_eq!(film_transmittance(1.0, 1.5, f, 0.0), [0.0; 3]);
        assert_eq!(film_reflectance(1.0, 1.5, f, -0.5), [0.0; 3]);
        assert_eq!(film_transmittance(1.0, 1.5, f, -0.5), [0.0; 3]);
        // Total internal reflection at the transmitted interface.
        let r = film_reflectance(1.5, 1.0, f, 0.5);
        assert_eq!(r, [1.0; 3]);
        assert_eq!(film_transmittance(1.5, 1.0, f, 0.5), [0.0; 3]);
        // Near grazing the Airy denominator is degenerate; the reference
        // reports total reflection instead of a cancellation-dominated ratio.
        let grazing = film_reflectance(1.0, 1.5, f, 1.0e-9);
        for channel in 0..3 {
            assert!((0.0..=1.0).contains(&grazing[channel]));
        }
    }

    #[test]
    fn identical_media_film_forms_a_cavity() {
        // An index-matched interface (`eta_a == eta_b`) is only lossless
        // without a film: the film itself is an optical cavity, so the
        // response swings between the bare value (zero) and the cavity
        // maximum. A quarter wave at the red wavelength with `n_f = 2`
        // between `n = 1` media is the anti-reflection minimum.
        let lambda = FILM_CHANNEL_WAVELENGTHS_NM[0];
        // Optical thickness `n d = lambda / 2`: the two reflections cancel.
        let antireflection = film(2.0, lambda * 0.25);
        let minimum = film_reflectance(1.0, 1.0, antireflection, 1.0);
        assert!(minimum[0] <= 1.0e-5, "anti-reflection R_red = {minimum:?}");
        // Optical thickness `n d = lambda / 4`: they add in phase instead, so
        // the cavity reflects far more than the bare (nonexistent) mismatch.
        let resonant = film(2.0, lambda * 0.125);
        let maximum = film_reflectance(1.0, 1.0, resonant, 1.0);
        assert!(maximum[0] > 0.05, "resonant R_red = {maximum:?}");
    }
}
