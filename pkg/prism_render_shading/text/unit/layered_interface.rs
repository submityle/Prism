//! Analytic dielectric checks independent of the surface-IOR helper.

use super::interface_beam;

/// At normal incidence the exact reflectance is ((eta - 1)/(eta + 1))²,
/// including eta below one and the reciprocal traversal of the same boundary.
#[test]
fn exiting_medium_keeps_the_actual_ior_ratio() {
    for eta in [0.5f32, 0.8, 1.0, 1.25, 2.0] {
        let f0 = ((eta - 1.0) / (eta + 1.0)).powi(2);
        let beam = interface_beam(1.0, eta, [0.0; 3], 0.0, 0.5);
        for lane in beam {
            assert!((lane - (1.0 - f0)).abs() < 1e-6, "eta={eta}, beam={beam:?}");
        }
        assert!((beam[0] - interface_beam(1.0, 1.0 / eta, [0.0; 3], 0.0, 0.5)[0]).abs() < 1e-6);
    }
}

/// Total internal reflection closes the beam, whereas eta=1 has no boundary
/// reflection and retains the analytic Beer path-length attenuation.
#[test]
fn critical_angle_and_absorbing_path_have_independent_analytic_limits() {
    assert_eq!(interface_beam(0.5, 0.8, [0.0; 3], 0.0, 1.0), [0.0; 3]);
    let beam = interface_beam(0.8, 1.0, [0.2, 0.4, 0.8], 0.0, 2.0);
    for (lane, absorption) in beam.into_iter().zip([0.2f32, 0.4, 0.8]) {
        let expected = (-absorption * 2.0 / 0.8).exp();
        assert!((lane - expected).abs() < 1e-6);
    }
    assert_eq!(interface_beam(0.0, 1.5, [0.0; 3], 0.0, 0.0), [0.0; 3]);
}
