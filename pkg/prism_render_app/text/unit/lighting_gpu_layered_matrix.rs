// L10 layered terminal surface matrix: CPU<->GPU parity across nontrivial
// terminal surface fields, interface smooth/rough/TIR/absorption variants,
// nonlinear Mix/Coverage static fallback, fail-closed/known-inert fields, and
// deterministic source budgets. All cases reuse the production layered
// compile/prepare/direct paths; the GPU side runs the real Metal pipeline.

use super::*;

// ---------------------------------------------------------------------------
// Shared surface fixtures
// ---------------------------------------------------------------------------

fn matrix_base_surface() -> GpuSurfaceParameters {
    GpuSurfaceParameters {
        base_color: [0.32, 0.24, 0.12, 1.0],
        base_weight: 0.7,
        base_metalness: 0.2,
        specular_roughness: 0.4,
        specular_weight: 1.0,
        specular_color: [1.0, 0.95, 0.88, 1.0],
        specular_ior: 1.5,
        ..Default::default()
    }
}

fn matrix_substrate_surface() -> GpuSurfaceParameters {
    GpuSurfaceParameters {
        base_color: [0.78, 0.46, 0.22, 1.0],
        base_metalness: 0.85,
        specular_roughness: 0.55,
        emission_color: [0.95, 0.45, 0.2, 1.0],
        emission_luminance: 0.35,
        ..Default::default()
    }
}

fn matrix_middle_surface() -> GpuSurfaceParameters {
    GpuSurfaceParameters {
        base_color: [0.08, 0.16, 0.28, 1.0],
        base_weight: 0.35,
        specular_roughness: 0.3,
        ..Default::default()
    }
}

// One-layer interface fixture used by the interface matrix. The terminal is
// deliberately field-rich (coat + sheen + thin film) so interface variants are
// exercised on top of a non-trivial terminal, not only on defaults.
fn matrix_interface_top() -> GpuSurfaceParameters {
    GpuSurfaceParameters {
        base_color: [0.42, 0.34, 0.26, 1.0],
        base_weight: 0.6,
        base_metalness: 0.15,
        specular_roughness: 0.35,
        coat_weight: 0.45,
        coat_roughness: 0.2,
        coat_ior: 1.55,
        coat_color: [0.95, 0.92, 0.88, 1.0],
        coat_darkening: 0.4,
        fuzz_weight: 0.4,
        fuzz_roughness: 0.45,
        fuzz_color: [0.85, 0.4, 0.2, 1.0],
        thin_film_weight: 0.55,
        thin_film_thickness: 0.42,
        thin_film_ior: 1.38,
        ..Default::default()
    }
}

fn matrix_interface_substrate() -> GpuSurfaceParameters {
    GpuSurfaceParameters {
        base_color: [0.2, 0.55, 0.32, 1.0],
        base_weight: 0.5,
        base_metalness: 0.4,
        specular_roughness: 0.5,
        transmission_weight: 0.3,
        thickness: 0.4,
        transmission_color: [0.85, 0.95, 0.8, 1.0],
        emission_color: [0.4, 0.8, 0.65, 1.0],
        emission_luminance: 0.5,
        ..Default::default()
    }
}

/// Terminal surfaces for the two-layer bound stack. Terminal order follows the
/// graph content hashes: 1 = top, 2 = substrate, 3 = middle (second layer top).
fn matrix_stack_terminals(top: GpuSurfaceParameters) -> Vec<DirectionalOpticalTerminal> {
    let surfaces = [top, matrix_substrate_surface(), matrix_middle_surface()];
    let beams = [[0.82, 0.78, 0.74], [0.0; 3], [0.68, 0.72, 0.65]];
    surfaces
        .into_iter()
        .zip(beams)
        .map(|(surface, beam)| DirectionalOpticalTerminal::new(surface, beam).unwrap())
        .collect()
}

const MATRIX_BOUND_ROUGHNESS: [f32; 2] = [0.35, 0.55];
const MATRIX_BOUND_ETA: [(f32, f32); 2] = [(1.0, 1.5), (1.5, 1.25)];
const MATRIX_BOUND_ABSORPTION: [[f32; 3]; 2] = [[0.12, 0.22, 0.08], [0.05, 0.1, 0.2]];
const MATRIX_BOUND_THICKNESS: [f32; 2] = [0.4, 0.25];

fn build_matrix_bound_stack() -> RoughStack {
    build_rough_stack(
        &MATRIX_BOUND_ROUGHNESS,
        &MATRIX_BOUND_ETA,
        false,
        &[
            matrix_base_surface(),
            matrix_substrate_surface(),
            matrix_middle_surface(),
        ],
        &[[0.82, 0.78, 0.74], [0.0; 3], [0.68, 0.72, 0.65]],
        &MATRIX_BOUND_ABSORPTION,
        &MATRIX_BOUND_THICKNESS,
        None,
    )
}

// ---------------------------------------------------------------------------
// Comparison helpers
// ---------------------------------------------------------------------------

/// Compare the five response triples + coverage, then add the stricter matrix
/// contract: every lane finite, direct/transmission/emission non-negative,
/// indirect-diffuse/reflection lanes exactly zero (the layered terminal graph
/// has no such channels), and lane 15 / HDR alpha stay a valid coverage.
fn compare_matrix_output(
    label: &str,
    gpu: &RoughGpuOutput,
    expected: &prism_render_shading::ResponseOutput,
    max_abs: &mut f32,
    max_rel: &mut f32,
) {
    compare_rough_output(label, gpu, expected, max_abs, max_rel);
    for (lane, value) in gpu.response.iter().enumerate() {
        assert!(
            value.is_finite(),
            "{label}: response lane {lane} must be finite, got {value}"
        );
    }
    for (lane, value) in gpu.hdr.iter().enumerate() {
        assert!(
            value.is_finite(),
            "{label}: HDR lane {lane} must be finite, got {value}"
        );
    }
    for lane in [0usize, 1, 2, 9, 10, 11, 12, 13, 14] {
        assert!(
            gpu.response[lane] >= -1.0e-5,
            "{label}: response lane {lane} must stay non-negative: {:?}",
            gpu.response
        );
    }
    let cpu_triples = [expected.direct, expected.transmission, expected.emission];
    for values in cpu_triples {
        for value in values {
            assert!(
                value.is_finite() && value >= -1.0e-5,
                "{label}: CPU response must be finite and non-negative, got {value}"
            );
        }
    }
    for lane in 3..9 {
        assert!(
            gpu.response[lane].abs() <= 1.0e-6,
            "{label}: layered terminal lane {lane} (indirect diffuse/reflection) must be zero, got {}",
            gpu.response[lane]
        );
    }
    assert!(
        expected
            .indirect_diffuse
            .iter()
            .all(|value| value.abs() <= 1.0e-6)
            && expected
                .reflection
                .iter()
                .all(|value| value.abs() <= 1.0e-6),
        "{label}: CPU indirect/reflection channels must be zero for the terminal graph"
    );
    assert!(
        (0.0..=1.0).contains(&gpu.response[15]),
        "{label}: coverage lane {} is outside [0, 1]",
        gpu.response[15]
    );
}

/// Max absolute delta over the matrix-compared lanes (direct, transmission,
/// emission, alpha). Used to prove that a field actually reaches the response
/// instead of silently doing nothing on both sides.
fn matrix_response_delta(a: &RoughGpuOutput, b: &RoughGpuOutput) -> f32 {
    [0usize, 1, 2, 9, 10, 11, 12, 13, 14, 15]
        .into_iter()
        .map(|lane| (a.response[lane] - b.response[lane]).abs())
        .fold(0.0f32, f32::max)
}

// ---------------------------------------------------------------------------
// 1. Terminal surface field matrix (bound path; one pipeline, many surfaces)
// ---------------------------------------------------------------------------

struct MatrixFieldCase {
    label: &'static str,
    surface: fn() -> GpuSurfaceParameters,
    /// This case must produce a different response from the baseline surface.
    active: bool,
    /// This case must be bit-for-bit identical to the baseline surface.
    exact_baseline: bool,
}

fn matrix_field_cases() -> Vec<MatrixFieldCase> {
    fn with(
        mut surface: GpuSurfaceParameters,
        edit: impl FnOnce(&mut GpuSurfaceParameters),
    ) -> GpuSurfaceParameters {
        edit(&mut surface);
        surface
    }

    let cases = vec![
        MatrixFieldCase {
            label: "baseline",
            surface: matrix_base_surface,
            active: false,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "thin_film_dielectric",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_metalness = 0.25;
                    s.specular_roughness = 0.18;
                    s.thin_film_weight = 0.85;
                    s.thin_film_thickness = 0.42;
                    s.thin_film_ior = 1.38;
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "thin_film_metal",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_color = [0.9, 0.6, 0.35, 1.0];
                    s.base_metalness = 1.0;
                    s.specular_roughness = 0.25;
                    s.thin_film_weight = 1.0;
                    s.thin_film_thickness = 0.6;
                    s.thin_film_ior = 1.6;
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "coat",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_metalness = 0.2;
                    s.specular_roughness = 0.35;
                    s.coat_weight = 0.8;
                    s.coat_roughness = 0.12;
                    s.coat_ior = 1.55;
                    s.coat_color = [0.92, 0.96, 1.0, 1.0];
                    s.coat_darkening = 0.35;
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "coat_anisotropic",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.specular_roughness = 0.45;
                    s.coat_weight = 0.7;
                    s.coat_roughness = 0.3;
                    s.coat_ior = 1.5;
                    s.coat_color = [1.0, 0.9, 0.8, 1.0];
                    s.coat_roughness_anisotropy = 0.65;
                    s.coat_darkening = 0.6;
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "sheen",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_weight = 0.6;
                    s.specular_roughness = 0.5;
                    s.fuzz_weight = 0.75;
                    s.fuzz_roughness = 0.45;
                    s.fuzz_color = [0.9, 0.35, 0.18, 1.0];
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "transmission",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_weight = 0.5;
                    s.specular_roughness = 0.25;
                    s.transmission_weight = 0.85;
                    s.thin_walled = 0.0;
                    s.thickness = 0.35;
                    s.transmission_color = [0.75, 0.9, 0.82, 1.0];
                    s.index_of_refraction = 1.45;
                    s.transmission_scatter = [0.12, 0.05, 0.02, 1.0];
                    s.transmission_scatter_anisotropy = 0.4;
                    s.transmission_dispersion_scale = 0.25;
                    s.transmission_dispersion_abbe_number = 35.0;
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "thin_walled_transmission",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_weight = 0.3;
                    s.specular_roughness = 0.15;
                    s.transmission_weight = 0.9;
                    s.thin_walled = 1.0;
                    s.thickness = 0.5;
                    s.transmission_color = [0.9, 0.7, 0.5, 1.0];
                    s.index_of_refraction = 1.5;
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "anisotropy",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_metalness = 0.35;
                    s.specular_roughness = 0.32;
                    s.anisotropy = 0.7;
                    s.anisotropy_rotation = 0.55;
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "subsurface",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_weight = 0.6;
                    s.base_diffuse_roughness = 0.3;
                    s.subsurface_weight = 0.6;
                    s.subsurface_color = [0.95, 0.35, 0.22, 1.0];
                    s.subsurface_radius = 0.4;
                    s.subsurface_radius_scale = [1.2, 0.6, 0.3, 1.0];
                    s.subsurface_scatter_anisotropy = 0.35;
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "base_diffuse_roughness",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_weight = 0.85;
                    s.base_diffuse_roughness = 0.85;
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "emission",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_weight = 0.4;
                    s.emission_color = [0.95, 0.3, 0.1, 1.0];
                    s.emission_luminance = 2.25;
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "coverage_alpha",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_color = [0.4, 0.3, 0.2, 0.6];
                    s.geometry_opacity = 0.75;
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "glint_inert_shape",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.glint_weight = 0.0;
                    s.glint_roughness = 0.37;
                    s.glint_density = 16.0;
                    s.glint_bin_half_width = 0.09;
                })
            },
            active: false,
            exact_baseline: true,
        },
        MatrixFieldCase {
            label: "combo_coat_sheen_thin_film",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_weight = 0.55;
                    s.specular_roughness = 0.3;
                    s.coat_weight = 0.6;
                    s.coat_roughness = 0.22;
                    s.coat_ior = 1.6;
                    s.coat_darkening = 0.45;
                    s.fuzz_weight = 0.5;
                    s.fuzz_roughness = 0.4;
                    s.fuzz_color = [0.7, 0.5, 0.3, 1.0];
                    s.thin_film_weight = 0.65;
                    s.thin_film_thickness = 0.31;
                    s.thin_film_ior = 1.45;
                })
            },
            active: true,
            exact_baseline: false,
        },
        MatrixFieldCase {
            label: "combo_aniso_coat_thin_film",
            surface: || {
                with(matrix_base_surface(), |s| {
                    s.base_metalness = 0.5;
                    s.anisotropy = 0.6;
                    s.anisotropy_rotation = 0.3;
                    s.specular_roughness = 0.36;
                    s.coat_weight = 0.5;
                    s.coat_roughness = 0.28;
                    s.coat_roughness_anisotropy = 0.5;
                    s.thin_film_weight = 0.5;
                    s.thin_film_thickness = 0.55;
                    s.thin_film_ior = 1.42;
                })
            },
            active: true,
            exact_baseline: false,
        },
    ];
    cases
}

#[test]
fn physical_gpu_layered_surface_field_matrix_matches_cpu_bound() {
    let stack = build_matrix_bound_stack();
    let base_terminals = matrix_stack_terminals(matrix_base_surface());
    // One bound pipeline: the bound WGSL reads every terminal value from the
    // parameter block, so every surface field case reuses the same shader.
    let Some((fixture, layout)) = rough_gpu_fixture(&stack.program, true, &base_terminals) else {
        return;
    };
    let layout = layout.expect("bound matrix requires a parameter layout");
    assert_eq!(
        layout.slots().len(),
        3,
        "two-layer stack must expose three terminal slots"
    );

    let baseline_gpu = rough_gpu_run(
        &fixture,
        Some(&layout),
        &stack.program,
        &base_terminals,
        &[],
        None,
    );
    let baseline_cpu = rough_cpu_response(&stack.program, &base_terminals);
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut tested = 0usize;
    let mut active = 0usize;
    for case in matrix_field_cases() {
        let terminals = matrix_stack_terminals((case.surface)());
        let gpu = rough_gpu_run(
            &fixture,
            Some(&layout),
            &stack.program,
            &terminals,
            &[],
            None,
        );
        let expected = rough_cpu_response(&stack.program, &terminals);
        compare_matrix_output(case.label, &gpu, &expected, &mut max_abs, &mut max_rel);
        assert!(
            gpu.hdr.iter().all(|value| value.is_finite()),
            "{}: HDR must stay finite",
            case.label
        );
        assert!(
            expected
                .direct
                .iter()
                .chain(expected.transmission.iter())
                .chain(expected.emission.iter())
                .any(|value| *value > 1.0e-4),
            "{}: case must carry a non-zero response",
            case.label
        );
        let delta = matrix_response_delta(&gpu, &baseline_gpu);
        if case.exact_baseline {
            assert_eq!(
                gpu.response, baseline_gpu.response,
                "{}: zero-weight glint shape fields must be an exact identity on GPU",
                case.label
            );
            assert_eq!(
                gpu.hdr, baseline_gpu.hdr,
                "{}: zero-weight glint shape fields must be an exact identity on HDR",
                case.label
            );
            let cpu_same = baseline_cpu.direct == expected.direct
                && baseline_cpu.transmission == expected.transmission
                && baseline_cpu.emission == expected.emission
                && baseline_cpu.alpha == expected.alpha;
            assert!(
                cpu_same,
                "{}: zero-weight glint shape fields must be an exact CPU identity",
                case.label
            );
        } else if case.active {
            assert!(
                delta > 1.0e-4,
                "{}: surface field had no measurable effect (delta {delta}); delta table gap?",
                case.label
            );
            active += 1;
        }
        if case.label == "coverage_alpha" {
            assert!(
                (expected.alpha - 0.45).abs() <= 1.0e-6,
                "coverage_alpha: expected geometry coverage 0.75*0.6=0.45, got {}",
                expected.alpha
            );
            assert!(
                (gpu.response[15] - 0.45).abs() <= 1.0e-6,
                "coverage_alpha: GPU coverage lane {} != 0.45",
                gpu.response[15]
            );
        }
        eprintln!(
            "[layered-matrix-fields] {} delta={delta:.6} max_abs={max_abs:.6} max_rel={max_rel:.6} ok",
            case.label
        );
        tested += 1;
    }
    assert!(active >= 12, "expected at least 12 active field cases");
    eprintln!(
        "[layered-matrix-fields] tested={tested} active={active} max_abs={max_abs:.6} max_rel={max_rel:.6}"
    );
}

// ---------------------------------------------------------------------------
// 2. Interface matrix (static path): smooth/rough/TIR/absorption thickness
// ---------------------------------------------------------------------------

#[test]
fn physical_gpu_layered_interface_matrix_static_matches_cpu() {
    struct InterfaceCase {
        label: &'static str,
        roughness: f32,
        smooth: bool,
        eta: (f32, f32),
        tilted: Option<[f32; 3]>,
        absorption: [f32; 3],
        thickness: f32,
    }
    let cases = [
        InterfaceCase {
            label: "smooth_face_transmit",
            roughness: 0.0,
            smooth: true,
            eta: (1.0, 1.5),
            tilted: None,
            absorption: [0.0; 3],
            thickness: 0.0,
        },
        InterfaceCase {
            label: "smooth_tilted_transmit",
            roughness: 0.0,
            smooth: true,
            eta: (1.5, 1.0),
            tilted: Some([0.5, 0.8660254, 0.0]),
            absorption: [0.0; 3],
            thickness: 0.0,
        },
        InterfaceCase {
            label: "smooth_tilted_tir",
            roughness: 0.0,
            smooth: true,
            eta: (1.5, 1.0),
            tilted: Some([0.9, 0.4358899, 0.0]),
            absorption: [0.0; 3],
            thickness: 0.0,
        },
        InterfaceCase {
            label: "rough_face_r0.3",
            roughness: 0.3,
            smooth: false,
            eta: (1.0, 1.5),
            tilted: None,
            absorption: [0.0; 3],
            thickness: 0.0,
        },
        InterfaceCase {
            label: "rough_face_r0.85",
            roughness: 0.85,
            smooth: false,
            eta: (1.0, 1.5),
            tilted: None,
            absorption: [0.0; 3],
            thickness: 0.0,
        },
        InterfaceCase {
            label: "rough_tilted_transmit",
            roughness: 0.55,
            smooth: false,
            eta: (1.5, 1.0),
            tilted: Some([0.5, 0.8660254, 0.0]),
            absorption: [0.0; 3],
            thickness: 0.0,
        },
        InterfaceCase {
            label: "rough_tilted_tir",
            roughness: 0.5,
            smooth: false,
            eta: (1.5, 1.0),
            tilted: Some([0.9, 0.4358899, 0.0]),
            absorption: [0.0; 3],
            thickness: 0.0,
        },
        // Absorption/thickness triple: same smooth head-on interface, only the
        // medium thickness changes, so the monotone attenuation is attributable.
        InterfaceCase {
            label: "absorption_zero_thickness",
            roughness: 0.0,
            smooth: true,
            eta: (1.0, 1.5),
            tilted: None,
            absorption: [0.9, 0.4, 0.7],
            thickness: 0.0,
        },
        InterfaceCase {
            label: "absorption_thin",
            roughness: 0.0,
            smooth: true,
            eta: (1.0, 1.5),
            tilted: None,
            absorption: [0.9, 0.4, 0.7],
            thickness: 0.35,
        },
        InterfaceCase {
            label: "absorption_thick",
            roughness: 0.0,
            smooth: true,
            eta: (1.0, 1.5),
            tilted: None,
            absorption: [0.9, 0.4, 0.7],
            thickness: 2.5,
        },
        InterfaceCase {
            label: "absorption_tilted_transmit",
            roughness: 0.0,
            smooth: true,
            eta: (1.5, 1.0),
            tilted: Some([0.5, 0.8660254, 0.0]),
            absorption: [0.9, 0.4, 0.7],
            thickness: 1.2,
        },
    ];
    let surfaces = [matrix_interface_top(), matrix_interface_substrate()];
    let beams = [[0.82, 0.78, 0.74], [0.85, 0.75, 0.6]];
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut tested = 0usize;
    let mut zero_thickness_transmission: Option<[f32; 3]> = None;
    for case in &cases {
        let stack = build_rough_stack(
            &[case.roughness],
            &[case.eta],
            case.smooth,
            &surfaces,
            &beams,
            &[case.absorption],
            &[case.thickness],
            case.tilted,
        );
        let Some((f, _)) = rough_gpu_fixture(&stack.program, false, &stack.terminals) else {
            return;
        };
        let gpu = rough_gpu_run(&f, None, &stack.program, &stack.terminals, &[], None);
        let expected = rough_cpu_response(&stack.program, &stack.terminals);
        compare_matrix_output(case.label, &gpu, &expected, &mut max_abs, &mut max_rel);
        assert!(
            expected
                .direct
                .iter()
                .chain(expected.transmission.iter())
                .chain(expected.emission.iter())
                .any(|value| *value > 1.0e-4),
            "{}: interface case must carry a non-zero response",
            case.label
        );
        if case.label == "smooth_tilted_transmit" || case.label == "smooth_face_transmit" {
            assert!(
                expected.transmission.iter().any(|value| *value > 1.0e-6),
                "{}: open smooth interface must transmit the substrate response",
                case.label
            );
        }
        if case.label == "smooth_tilted_tir" {
            // eta (1.5 -> 1.0) at ~64 degrees exceeds the critical angle:
            // the interface closes the path instead of dividing by a zero
            // refracted cosine.
            assert!(
                expected.transmission.iter().all(|value| *value <= 1.0e-6),
                "smooth_tilted_tir: total internal reflection must close transmission, got {:?}",
                expected.transmission
            );
            assert!(
                expected.direct.iter().any(|value| *value > 1.0e-4),
                "smooth_tilted_tir: reflected path must stay non-zero"
            );
        }
        if case.label == "absorption_zero_thickness" {
            zero_thickness_transmission = Some(expected.transmission);
        }
        if case.label == "absorption_thick" {
            let zero = zero_thickness_transmission.unwrap();
            for channel in 0..3 {
                assert!(
                    expected.transmission[channel] < zero[channel]
                        && (zero[channel] - expected.transmission[channel]) > 1.0e-4,
                    "absorption_thick: channel {channel} transmission {} must be strictly below \
                     zero-thickness {}",
                    expected.transmission[channel],
                    zero[channel]
                );
            }
        }
        if case.tilted.is_some() && case.eta == (1.5, 1.0) {
            assert!(
                expected.direct.iter().any(|value| *value > 1.0e-4),
                "{}: tilted interface must keep a non-zero reflected response",
                case.label
            );
        }
        eprintln!(
            "[layered-matrix-interface] {} eta={:?} rough={} smooth={} max_abs={max_abs:.6} max_rel={max_rel:.6} ok",
            case.label, case.eta, case.roughness, case.smooth
        );
        tested += 1;
    }
    eprintln!(
        "[layered-matrix-interface] tested={tested} max_abs={max_abs:.6} max_rel={max_rel:.6}"
    );
}

// ---------------------------------------------------------------------------
// 3. Nonlinear Mix/Coverage static fallback with field-rich terminals
// ---------------------------------------------------------------------------

fn matrix_dag_surfaces(topology: RoughDagTopology) -> Vec<GpuSurfaceParameters> {
    let (mut surfaces, _, _, _) = rough_dag_inputs(topology);
    let top = matrix_base_surface();
    let substrate = matrix_substrate_surface();
    match topology {
        RoughDagTopology::MixedLayers => {
            // Branch A: thin film + coat + sheen. Branch B: metal + anisotropy.
            surfaces[0] = GpuSurfaceParameters {
                base_weight: 0.5,
                coat_weight: 0.6,
                coat_roughness: 0.2,
                coat_ior: 1.55,
                coat_darkening: 0.4,
                fuzz_weight: 0.5,
                fuzz_roughness: 0.4,
                fuzz_color: [0.8, 0.45, 0.25, 1.0],
                thin_film_weight: 0.7,
                thin_film_thickness: 0.45,
                thin_film_ior: 1.4,
                ..top
            };
            surfaces[1] = substrate;
            surfaces[2] = GpuSurfaceParameters {
                base_color: [0.85, 0.55, 0.25, 1.0],
                base_metalness: 0.8,
                anisotropy: 0.65,
                anisotropy_rotation: 0.4,
                specular_roughness: 0.38,
                transmission_weight: 0.25,
                transmission_color: [0.8, 0.9, 1.0, 1.0],
                thickness: 0.3,
                ..top
            };
            surfaces[3] = GpuSurfaceParameters {
                base_color: [0.35, 0.2, 0.15, 1.0],
                base_weight: 0.4,
                base_metalness: 0.3,
                specular_roughness: 0.5,
                emission_color: [0.5, 0.25, 0.1, 1.0],
                emission_luminance: 0.3,
                ..top
            };
        }
        RoughDagTopology::CoverageStack => {
            // Outer layer: coverage/alpha + transmission. Middle: coat + sheen.
            surfaces[0] = GpuSurfaceParameters {
                base_color: [0.38, 0.3, 0.22, 0.75],
                geometry_opacity: 0.8,
                base_weight: 0.55,
                transmission_weight: 0.5,
                thickness: 0.4,
                transmission_color: [0.9, 0.8, 0.6, 1.0],
                index_of_refraction: 1.4,
                specular_roughness: 0.35,
                coat_weight: 0.3,
                coat_roughness: 0.25,
                coat_darkening: 0.5,
                ..top
            };
            surfaces[1] = GpuSurfaceParameters {
                base_weight: 0.6,
                fuzz_weight: 0.45,
                fuzz_roughness: 0.4,
                fuzz_color: [0.7, 0.5, 0.3, 1.0],
                thin_film_weight: 0.5,
                thin_film_thickness: 0.36,
                thin_film_ior: 1.45,
                anisotropy: 0.4,
                anisotropy_rotation: 0.2,
                specular_roughness: 0.42,
                ..top
            };
            surfaces[2] = substrate;
        }
        RoughDagTopology::LayerOverMix => {
            surfaces[0] = GpuSurfaceParameters {
                base_weight: 0.6,
                coat_weight: 0.55,
                coat_roughness: 0.25,
                coat_ior: 1.5,
                coat_darkening: 0.45,
                thin_film_weight: 0.45,
                thin_film_thickness: 0.4,
                thin_film_ior: 1.42,
                specular_roughness: 0.36,
                ..top
            };
            surfaces[1] = substrate;
            surfaces[2] = GpuSurfaceParameters {
                base_color: [0.86, 0.52, 0.24, 1.0],
                base_metalness: 0.75,
                anisotropy: 0.55,
                anisotropy_rotation: 0.35,
                specular_roughness: 0.4,
                fuzz_weight: 0.4,
                fuzz_roughness: 0.5,
                fuzz_color: [0.9, 0.6, 0.4, 1.0],
                emission_color: [0.3, 0.5, 0.2, 1.0],
                emission_luminance: 0.25,
                ..top
            };
        }
    }
    surfaces
}

#[test]
fn physical_gpu_layered_dag_static_fallback_with_fields_matches_cpu() {
    struct DagCase {
        label: &'static str,
        topology: RoughDagTopology,
        roughness: &'static [f32],
        eta: &'static [(f32, f32)],
        tilted: Option<[f32; 3]>,
    }
    let cases = [
        DagCase {
            label: "mix_fields_head_on",
            topology: RoughDagTopology::MixedLayers,
            roughness: &[0.4, 0.6],
            eta: &[(1.0, 1.5), (1.5, 1.2)],
            tilted: None,
        },
        DagCase {
            label: "mix_fields_tilted_tir",
            topology: RoughDagTopology::MixedLayers,
            roughness: &[0.45, 0.55],
            eta: &[(1.5, 1.0), (1.5, 1.2)],
            tilted: Some([0.9, 0.4358899, 0.0]),
        },
        DagCase {
            label: "coverage_fields_head_on",
            topology: RoughDagTopology::CoverageStack,
            roughness: &[0.3, 0.7],
            eta: &[(1.0, 1.5), (1.5, 1.0)],
            tilted: None,
        },
        DagCase {
            label: "coverage_fields_tilted_transmit",
            topology: RoughDagTopology::CoverageStack,
            roughness: &[0.35, 0.65],
            eta: &[(1.5, 1.0), (1.5, 1.2)],
            tilted: Some([0.5, 0.8660254, 0.0]),
        },
        DagCase {
            label: "layer_over_mix_fields_tilted_transmit",
            topology: RoughDagTopology::LayerOverMix,
            roughness: &[0.45],
            eta: &[(1.5, 1.0)],
            tilted: Some([0.5, 0.8660254, 0.0]),
        },
    ];
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut tested = 0usize;
    for case in &cases {
        let surfaces = matrix_dag_surfaces(case.topology);
        let (_, beams, absorption, thickness) = rough_dag_inputs(case.topology);
        let stack = build_rough_dag(
            case.topology,
            case.roughness,
            case.eta,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            case.tilted,
        );
        assert!(
            linear_layer_stack(&stack.program).is_none(),
            "{}: field-rich nonlinear DAG must use the static fallback path",
            case.label
        );
        let plan = DirectionalTransportPlan::compile(
            &stack.program,
            prism_render_material::response_source::MAX_RESPONSE_BODY_BYTES,
        )
        .unwrap();
        assert!(plan.nodes.len() <= MAX_STATIC_EXPANDED_NODES);
        assert!(plan.scopes.len() <= MAX_EXPANDED_SCOPES);
        assert!(plan
            .interface_lobes
            .values()
            .all(|lobes| ROUGH_LOBE_COUNTS.contains(lobes)));
        let Some((f, _)) = rough_gpu_fixture(&stack.program, false, &stack.terminals) else {
            return;
        };
        let gpu = rough_gpu_run(&f, None, &stack.program, &stack.terminals, &[], None);
        let expected = rough_cpu_response(&stack.program, &stack.terminals);
        compare_matrix_output(case.label, &gpu, &expected, &mut max_abs, &mut max_rel);
        assert!(
            expected
                .direct
                .iter()
                .chain(expected.transmission.iter())
                .chain(expected.emission.iter())
                .any(|value| *value > 1.0e-4),
            "{}: static fallback case must carry a non-zero response",
            case.label
        );
        if case.label == "coverage_fields_head_on" {
            // Coverage mask 0.85 * terminal coverage (0.8 * 0.75).
            let expected_alpha = 0.85 * 0.8 * 0.75;
            assert!(
                (expected.alpha - expected_alpha).abs() <= 1.0e-5,
                "{}: expected combined coverage {expected_alpha}, got {}",
                case.label,
                expected.alpha
            );
        }
        eprintln!(
            "[layered-matrix-dag] {} nodes={} scopes={} lobes={:?} max_abs={max_abs:.6} max_rel={max_rel:.6} ok",
            case.label,
            plan.nodes.len(),
            plan.scopes.len(),
            plan.interface_lobes.values().copied().collect::<Vec<_>>(),
        );
        tested += 1;
    }
    eprintln!("[layered-matrix-dag] tested={tested} max_abs={max_abs:.6} max_rel={max_rel:.6}");
}

// ---------------------------------------------------------------------------
// 4. Fail-closed / known inert terminal fields
// ---------------------------------------------------------------------------

#[test]
fn layered_terminal_matrix_fail_closed_and_inert_fields() {
    let base = matrix_base_surface();
    let mut glint = base;
    glint.glint_weight = 0.5;
    assert!(
        DirectionalOpticalTerminal::new(glint, [1.0; 3]).is_err(),
        "glint_weight != 0 must stay fail-closed in the layered terminal path"
    );
    let mut measured = base;
    measured.measured_weight = 0.5;
    assert!(
        DirectionalOpticalTerminal::new(measured, [1.0; 3]).is_err(),
        "measured_weight != 0 must stay fail-closed in the layered terminal path"
    );

    // Zero-weight glint shape fields are admitted but inert: the CPU terminal
    // and static WGSL emission both pin the footprint/cell/state and leave
    // normal_variance at zero (no authored variance in GpuSurfaceParameters).
    let mut shape = base;
    shape.glint_weight = 0.0;
    shape.glint_roughness = 0.37;
    shape.glint_density = 16.0;
    shape.glint_bin_half_width = 0.09;
    let terminal = DirectionalOpticalTerminal::new(shape, [1.0; 3]).unwrap();
    let cpu = LayeredTerminal::from_sampled_parameters(
        &terminal.parameters,
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0; 3],
    )
    .unwrap();
    assert_eq!(cpu.surface.normal_variance, 0.0);
    assert_eq!(cpu.surface.glint_footprint_area, 0.0);
    assert_eq!(cpu.surface.glint_cell, [0.0, 0.0]);

    let stack = build_rough_stack(
        &[0.0],
        &[(1.0, 1.5)],
        true,
        &[shape, matrix_substrate_surface()],
        &[[0.82, 0.78, 0.74], [0.85, 0.75, 0.6]],
        &[[0.0; 3]],
        &[0.0],
        None,
    );
    let schema = ClosureSchemaId::new(ROUGH_STACK_SCHEMA);
    let body = compile_directional_optical_response_body(
        &stack.program,
        &|schema_id: ClosureSchemaId, hash: u64| {
            if schema_id == schema {
                stack.terminals.get(hash.checked_sub(1)? as usize).copied()
            } else {
                None
            }
        },
    )
    .unwrap();
    assert!(
        body.contains("normal_variance=0.0;"),
        "static terminal emission must pin normal_variance to zero"
    );
    assert!(
        body.contains("glint_footprint_area=0.0;"),
        "static terminal emission must pin glint footprint to zero"
    );
    assert!(
        body.contains("glint_state=-1.0;"),
        "static terminal emission must pin glint state disabled"
    );
    let layout = DirectionalParameterLayout::compile(&stack.program).unwrap();
    let bound = compile_bound_directional_response_body(&stack.program, &layout).unwrap();
    // Bound path decodes the surface from the parameter block; the schema
    // itself carries no normal-variance input, so both sides stay at zero.
    assert!(
        !bound.contains("normal_variance="),
        "bound terminal decoding has no authored normal variance source"
    );
    eprintln!("[layered-matrix-inert] glint/measured rejected; normal_variance=0; footprint=0; shape inert");
}

// ---------------------------------------------------------------------------
// 5. Deterministic source budgets and cost metrics (2/3-layer bound, static
//    fallback, 56 KiB budget, hard 64 KiB limit)
// ---------------------------------------------------------------------------

#[test]
fn layered_matrix_source_budgets_and_cost_metrics_are_deterministic() {
    const SOFT_BUDGET: usize = 56 * 1024;
    const HARD_BUDGET: usize = prism_render_material::response_source::MAX_RESPONSE_BODY_BYTES;
    assert_eq!(HARD_BUDGET, 64 * 1024);

    // 2-layer and 3-layer bound stacks with field-rich terminals. The source
    // must stay linear in layer count and under the 56 KiB soft budget.
    let mut bound_sizes = Vec::new();
    for (label, layers, roughness, eta, absorption, thickness, surfaces, beams) in [
        (
            "bound-2l-fields",
            2usize,
            vec![0.35f32, 0.55],
            vec![(1.0f32, 1.5f32), (1.5, 1.25)],
            vec![[0.12f32, 0.22, 0.08], [0.05, 0.1, 0.2]],
            vec![0.4f32, 0.25],
            vec![
                GpuSurfaceParameters {
                    coat_weight: 0.6,
                    coat_roughness: 0.2,
                    fuzz_weight: 0.5,
                    fuzz_roughness: 0.4,
                    thin_film_weight: 0.65,
                    thin_film_thickness: 0.42,
                    thin_film_ior: 1.4,
                    anisotropy: 0.45,
                    anisotropy_rotation: 0.3,
                    subsurface_weight: 0.3,
                    transmission_weight: 0.35,
                    thickness: 0.4,
                    ..matrix_base_surface()
                },
                matrix_substrate_surface(),
                matrix_middle_surface(),
            ],
            vec![[0.82, 0.78, 0.74], [0.0; 3], [0.68, 0.72, 0.65]],
        ),
        (
            "bound-3l-fields",
            3usize,
            vec![0.25f32, 0.45, 0.7],
            vec![(1.0f32, 1.5f32), (1.5, 1.25), (1.2, 1.5)],
            vec![[0.1f32, 0.2, 0.15], [0.05, 0.1, 0.2], [0.08, 0.03, 0.12]],
            vec![0.35f32, 0.3, 0.2],
            vec![
                GpuSurfaceParameters {
                    coat_weight: 0.55,
                    coat_roughness: 0.18,
                    coat_roughness_anisotropy: 0.4,
                    fuzz_weight: 0.55,
                    fuzz_roughness: 0.45,
                    thin_film_weight: 0.7,
                    thin_film_thickness: 0.38,
                    thin_film_ior: 1.45,
                    anisotropy: 0.55,
                    anisotropy_rotation: 0.4,
                    subsurface_weight: 0.4,
                    emission_color: [0.8, 0.3, 0.2, 1.0],
                    emission_luminance: 0.4,
                    ..matrix_base_surface()
                },
                matrix_substrate_surface(),
                GpuSurfaceParameters {
                    base_color: [0.1, 0.22, 0.34, 1.0],
                    base_weight: 0.4,
                    base_metalness: 0.5,
                    fuzz_weight: 0.3,
                    fuzz_roughness: 0.5,
                    thin_film_weight: 0.35,
                    thin_film_thickness: 0.5,
                    thin_film_ior: 1.4,
                    specular_roughness: 0.42,
                    ..Default::default()
                },
                GpuSurfaceParameters {
                    base_color: [0.3, 0.18, 0.12, 1.0],
                    base_metalness: 0.7,
                    anisotropy: 0.5,
                    anisotropy_rotation: 0.25,
                    specular_roughness: 0.36,
                    ..Default::default()
                },
            ],
            vec![
                [0.82, 0.78, 0.74],
                [0.0; 3],
                [0.68, 0.72, 0.65],
                [0.55, 0.6, 0.62],
            ],
        ),
    ] {
        let stack = build_rough_stack(
            &roughness,
            &eta,
            false,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            None,
        );
        let layout = DirectionalParameterLayout::compile(&stack.program).unwrap();
        assert_eq!(layout.slots().len(), layers + 1);
        let body = compile_bound_directional_response_body(&stack.program, &layout).unwrap();
        let again = compile_bound_directional_response_body(&stack.program, &layout).unwrap();
        assert_eq!(body, again, "{label}: bound source must be deterministic");
        assert!(
            body.len() < HARD_BUDGET,
            "{label}: bound source {} bytes reaches the 64 KiB hard limit",
            body.len()
        );
        assert!(
            body.len() <= SOFT_BUDGET,
            "{label}: bound source {} bytes exceeds the {SOFT_BUDGET}-byte budget",
            body.len()
        );
        assert_eq!(body.matches('{').count(), body.matches('}').count());
        assert_eq!(
            body.matches("=prism_layer_prepare(").count(),
            layers + 1,
            "{label}: one prepare per layer + substrate"
        );
        assert_eq!(
            body.matches("=prism_layer_direct(").count(),
            layers + 1,
            "{label}: one direct per layer + substrate"
        );
        let plan = DirectionalTransportPlan::compile(&stack.program, HARD_BUDGET).unwrap();
        assert_eq!(
            plan.interface_lobes.len(),
            layers,
            "{label}: every rough interface must carry its lobe allocation"
        );
        assert!(plan
            .interface_lobes
            .values()
            .all(|lobes| ROUGH_LOBE_COUNTS.contains(lobes)));
        eprintln!(
            "[layered-matrix-budget] {label}: layers={layers} slots={} layout_words={} body={}B prepare={} direct={} lobes={:?}",
            layout.slots().len(),
            layout.word_count(),
            body.len(),
            body.matches("=prism_layer_prepare(").count(),
            body.matches("=prism_layer_direct(").count(),
            plan.interface_lobes.values().copied().collect::<Vec<_>>(),
        );
        bound_sizes.push((layers, body.len()));
    }
    let two = bound_sizes
        .iter()
        .find(|(layers, _)| *layers == 2)
        .unwrap()
        .1;
    let three = bound_sizes
        .iter()
        .find(|(layers, _)| *layers == 3)
        .unwrap()
        .1;
    assert!(
        three < two + 16 * 1024 && three < two * 2,
        "3-layer bound source ({three}B) must stay linear over 2 layers ({two}B)"
    );

    // Static fallback for nonlinear Mix/Coverage/LayerOverMix topologies with
    // field-rich terminals: static and bound bodies under 56 KiB / 64 KiB,
    // deterministic, and plan cost metrics inside the expansion caps.
    let mut report = String::new();
    for (label, topology, roughness, eta) in [
        (
            "static-mix-fields",
            RoughDagTopology::MixedLayers,
            vec![0.4f32, 0.6],
            vec![(1.0f32, 1.5f32), (1.5, 1.2)],
        ),
        (
            "static-coverage-fields",
            RoughDagTopology::CoverageStack,
            vec![0.3f32, 0.7],
            vec![(1.0f32, 1.5f32), (1.5, 1.0)],
        ),
        (
            "static-layer-over-mix-fields",
            RoughDagTopology::LayerOverMix,
            vec![0.45f32],
            vec![(1.5f32, 1.0f32)],
        ),
    ] {
        let surfaces = matrix_dag_surfaces(topology);
        let (_, beams, absorption, thickness) = rough_dag_inputs(topology);
        let stack = build_rough_dag(
            topology,
            &roughness,
            &eta,
            &surfaces,
            &beams,
            &absorption,
            &thickness,
            None,
        );
        assert!(
            linear_layer_stack(&stack.program).is_none(),
            "{label}: must use the static fallback path"
        );
        let plan = DirectionalTransportPlan::compile(&stack.program, HARD_BUDGET).unwrap();
        assert!(
            plan.nodes.len() <= MAX_STATIC_EXPANDED_NODES,
            "{label}: {} nodes exceed {MAX_STATIC_EXPANDED_NODES}",
            plan.nodes.len()
        );
        assert!(
            plan.scopes.len() <= MAX_EXPANDED_SCOPES,
            "{label}: {} scopes exceed {MAX_EXPANDED_SCOPES}",
            plan.scopes.len()
        );
        let mut path_branches = vec![1u64; plan.scopes.len()];
        for (index, scope) in plan.scopes.iter().enumerate().skip(1) {
            assert!(scope.parent < index);
            assert!(ROUGH_LOBE_COUNTS.contains(&scope.branch_count));
            assert!(scope.branch < scope.branch_count);
            path_branches[index] = path_branches[scope.parent] * scope.branch_count as u64;
            assert!(
                path_branches[index] <= MAX_LEAF_BRANCHES,
                "{label}: path branches {} exceed {MAX_LEAF_BRANCHES}",
                path_branches[index]
            );
        }
        assert!(
            path_branches.iter().any(|branches| *branches > 1),
            "{label}: static fallback must exercise multi-lobe branches"
        );
        assert!(plan
            .interface_lobes
            .values()
            .all(|lobes| ROUGH_LOBE_COUNTS.contains(lobes)));
        assert!(
            plan.interface_lobes.values().any(|lobes| *lobes > 1),
            "{label}: at least one rough interface must use multiple static lobes"
        );
        let schema = ClosureSchemaId::new(ROUGH_STACK_SCHEMA);
        let resolver = |schema_id: ClosureSchemaId, hash: u64| {
            if schema_id == schema {
                stack.terminals.get(hash.checked_sub(1)? as usize).copied()
            } else {
                None
            }
        };
        let static_body =
            compile_directional_optical_response_body(&stack.program, &resolver).unwrap();
        let static_again =
            compile_directional_optical_response_body(&stack.program, &resolver).unwrap();
        assert_eq!(
            static_body, static_again,
            "{label}: static source must be deterministic"
        );
        let layout = DirectionalParameterLayout::compile(&stack.program).unwrap();
        let bound_body = compile_bound_directional_response_body(&stack.program, &layout).unwrap();
        for (kind, body) in [("static", &static_body), ("bound", &bound_body)] {
            assert!(
                body.len() < HARD_BUDGET,
                "{label}: {kind} source {} bytes reaches the hard 64 KiB limit",
                body.len()
            );
            assert!(
                body.len() <= SOFT_BUDGET,
                "{label}: {kind} source {} bytes exceeds the {SOFT_BUDGET}-byte fallback budget",
                body.len()
            );
        }
        assert_eq!(
            static_body.matches('{').count(),
            static_body.matches('}').count(),
            "{label}: static braces must balance"
        );
        report.push_str(&format!(
            "{label}: nodes={}/{} scopes={}/{} leaf_branches={} lobes={:?} static={}B bound={}B\n",
            plan.nodes.len(),
            MAX_STATIC_EXPANDED_NODES,
            plan.scopes.len(),
            MAX_EXPANDED_SCOPES,
            path_branches.iter().copied().max().unwrap(),
            plan.interface_lobes.values().copied().collect::<Vec<_>>(),
            static_body.len(),
            bound_body.len(),
        ));
    }
    eprintln!("[layered-matrix-budget] {report}");
}
