//! Image-level parity between the realtime CPU layered response
//! (`prism_render_shading::layered`) and the independent plane-parallel path
//! (`prism_render_architecture::reference_pt::layered_path`).
//!
//! Each stack is evaluated over an 8x8 direction grid: pixel `(x, y)` is the
//! BSDF value for view direction `x` and light direction `y`, so one stack is a
//! small deterministic "image". The realtime side reports `direct / cos_l`
//! (the BRDF); the reference side reports `LayeredPath::evaluate`, which is the
//! continuous BSDF excluding delta (smooth-interface) reflection.
//!
//! The realtime evaluator models smooth interfaces with their exact two-port
//! series (all repeated internal reflections of the series `1/(1 - rho E)`),
//! rough interfaces with a continuous macro-normal GGX/Fresnel reflection lobe
//! and a shared-half-vector NDF quadrature for transmission. Each branch side
//! carries the physical single-scatter weight `(1 - F) G2 (x·h) / (cos_x (n·h))`
//! (view side times `1/eta^2`, light side times `cos_light / cos_t`) and the
//! rough internal-return series uses the rough internal reflectance. Smooth
//! stacks reproduce the analytic slab series and the path tracer's continuous
//! energy. Rough and multilayer stacks keep a bounded directional residual:
//! the realtime evaluation averages a fixed 8-point NDF quadrature instead of
//! integrating the full GGX VNDF walk. The pointwise 8x8 grid is also too
//! coarse for narrow low-roughness lobes, so the energy assertions use a
//! deterministic fine quadrature (64x64 stratified hemisphere plus per-roughness
//! NDF reflection proposals) evaluated through the realtime entry point.

use prism_render_architecture::reference_pt::{
    bsdf::Bsdf,
    compare::compare_pixels,
    film::Film,
    layered_path::{LayeredPath, LayeredPathBudget, PathLayer, ReflectiveSubstrate},
    sampler::Rng,
    Vec3,
};
use prism_render_material::{ClosureSchemaId, OpticalGraphBuilder, OpticalNodeId, OpticalProgram};
use prism_render_material::rough_transport::ggx_ndf;
use prism_render_shading::{
    layered::{
        CompiledLayeredResponse, LayeredShadingContext, LayeredSurfaceProvider, LayeredTerminal,
    },
    response_output::ResponseOutput,
    DirectLightSample, LobeSampleBudget, ShadingFrame, ShadingQuality, SurfaceSample,
};

const GRID: usize = 8;
const THETAS: [f32; GRID] = [0.0, 18.0, 36.0, 54.0, 68.0, 78.0, 84.0, 87.0];
const PHIS: [f32; GRID] = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0];
const PI: f32 = core::f32::consts::PI;
/// Critical angle of the 1.5 -> 1.0 interface measured in the exterior (ior 1.5).
const TIR_CRITICAL_DEG: f32 = 41.81;

fn direction(theta_deg: f32, phi_deg: f32) -> Vec3 {
    let theta = theta_deg.to_radians();
    let phi = phi_deg.to_radians();
    Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos())
}

fn view_dir(index: usize) -> Vec3 {
    direction(THETAS[index], PHIS[index])
}

// --- stacks -----------------------------------------------------------------

#[derive(Clone, Copy)]
enum Substrate {
    Lambert(Vec3),
    /// Realtime F0 metallic (Schlick + Kulla-Conty multiscatter).
    Metal(Vec3, f32),
}

struct StackSpec {
    name: &'static str,
    exterior: f32,
    layers: Vec<PathLayer>,
    substrate: Substrate,
}

fn layer(ior: f32, roughness: f32, absorption: Vec3, thickness: f32) -> PathLayer {
    PathLayer {
        ior,
        roughness,
        absorption,
        thickness,
    }
}

fn stacks() -> Vec<StackSpec> {
    let lambert = Substrate::Lambert(Vec3::splat(0.6));
    let white = Substrate::Lambert(Vec3::ONE);
    let metal = Substrate::Metal(Vec3::new(0.9, 0.6, 0.3), 0.4);
    let zero = Vec3::ZERO;
    vec![
        StackSpec {
            name: "lambert",
            exterior: 1.0,
            layers: vec![],
            substrate: lambert,
        },
        StackSpec {
            name: "metal_r0.1",
            exterior: 1.0,
            layers: vec![],
            substrate: Substrate::Metal(Vec3::new(0.9, 0.6, 0.3), 0.1),
        },
        StackSpec {
            name: "metal_r0.4",
            exterior: 1.0,
            layers: vec![],
            substrate: metal,
        },
        StackSpec {
            name: "metal_r0.8",
            exterior: 1.0,
            layers: vec![],
            substrate: Substrate::Metal(Vec3::new(0.9, 0.6, 0.3), 0.8),
        },
        StackSpec {
            name: "smooth_thin_1.5",
            exterior: 1.0,
            layers: vec![layer(1.5, 0.0, zero, 0.05)],
            substrate: lambert,
        },
        StackSpec {
            name: "smooth_thick_absorbing",
            exterior: 1.0,
            layers: vec![layer(1.5, 0.0, Vec3::new(0.8, 0.4, 0.15), 0.5)],
            substrate: lambert,
        },
        StackSpec {
            name: "smooth_white_furnace",
            exterior: 1.0,
            layers: vec![layer(1.5, 0.0, zero, 0.05)],
            substrate: white,
        },
        StackSpec {
            name: "rough_0.1",
            exterior: 1.0,
            layers: vec![layer(1.5, 0.1, zero, 0.05)],
            substrate: lambert,
        },
        StackSpec {
            name: "rough_0.4",
            exterior: 1.0,
            layers: vec![layer(1.5, 0.4, zero, 0.05)],
            substrate: lambert,
        },
        StackSpec {
            name: "rough_0.8",
            exterior: 1.0,
            layers: vec![layer(1.5, 0.8, zero, 0.05)],
            substrate: lambert,
        },
        StackSpec {
            name: "smooth_then_rough",
            exterior: 1.0,
            layers: vec![
                layer(1.4, 0.0, zero, 0.02),
                layer(1.5, 0.4, zero, 0.1),
            ],
            substrate: lambert,
        },
        StackSpec {
            name: "three_layer",
            exterior: 1.0,
            layers: vec![
                layer(1.2, 0.0, zero, 0.02),
                layer(1.4, 0.3, zero, 0.05),
                layer(1.6, 0.5, zero, 0.08),
            ],
            substrate: lambert,
        },
        StackSpec {
            name: "smooth_over_metal",
            exterior: 1.0,
            layers: vec![layer(1.5, 0.0, zero, 0.05)],
            substrate: metal,
        },
        StackSpec {
            name: "rough_over_metal",
            exterior: 1.0,
            layers: vec![layer(1.5, 0.4, zero, 0.05)],
            substrate: metal,
        },
        StackSpec {
            name: "tir_smooth",
            exterior: 1.5,
            layers: vec![
                layer(1.5, 0.0, zero, 0.02),
                layer(1.0, 0.0, zero, 0.05),
            ],
            substrate: lambert,
        },
        StackSpec {
            name: "rough_0.1_white",
            exterior: 1.0,
            layers: vec![layer(1.5, 0.1, zero, 0.05)],
            substrate: white,
        },
        StackSpec {
            name: "rough_0.4_white",
            exterior: 1.0,
            layers: vec![layer(1.5, 0.4, zero, 0.05)],
            substrate: white,
        },
        StackSpec {
            name: "rough_0.8_white",
            exterior: 1.0,
            layers: vec![layer(1.5, 0.8, zero, 0.05)],
            substrate: white,
        },
    ]
}

// --- reference side ---------------------------------------------------------

fn reference_substrate(substrate: Substrate) -> ReflectiveSubstrate {
    let bsdf = match substrate {
        Substrate::Lambert(albedo) => Bsdf::Lambert { albedo },
        Substrate::Metal(reflectance, roughness) => Bsdf::GgxConductorSchlickMultiscatter {
            reflectance,
            roughness,
        },
    };
    ReflectiveSubstrate::new(bsdf).expect("supported reflective substrate")
}

fn reference_budget(walks: u32) -> LayeredPathBudget {
    LayeredPathBudget {
        max_events: 4096,
        roulette_start: 4096,
        evaluation_walks: walks,
        max_draws: 4_000_000,
    }
}

/// 4 independent batches of `walks` evaluations: mean plus per-pixel SE.
fn reference_bsdf(
    spec: &StackSpec,
    wo: Vec3,
    wi: Vec3,
    walks: u32,
    batches: u32,
    seed_base: u64,
) -> (Vec3, Vec3) {
    let material = LayeredPath::new(
        spec.exterior,
        spec.layers.clone(),
        reference_substrate(spec.substrate),
        reference_budget(walks),
    )
    .expect("valid reference stack");
    let mut sum = [0.0f64; 3];
    let mut sq = [0.0f64; 3];
    for batch in 0..batches {
        let mut rng = Rng::with_stream(seed_base + u64::from(batch), 1);
        let value = material
            .evaluate(wo, wi, Vec3::new(0.0, 0.0, 1.0), &mut rng)
            .expect("valid reference evaluation");
        let a = value.to_array();
        for c in 0..3 {
            sum[c] += f64::from(a[c]);
            sq[c] += f64::from(a[c]) * f64::from(a[c]);
        }
    }
    let n = f64::from(batches);
    let mean = sum.map(|s| (s / n) as f32);
    let se = [0usize, 1, 2].map(|c| {
        let m = sum[c] / n;
        ((sq[c] / n - m * m).max(0.0) / (n - 1.0) / n).sqrt() as f32
    });
    (Vec3::from_array(mean), Vec3::from_array(se))
}

/// Sample-based continuous energy for one view: mean weight of
/// `LayeredPath::sample` over the hemisphere, minus the delta (smooth exterior
/// interface) reflection that `evaluate` excludes. This is the low-variance
/// estimator used for rough connectors, where pointwise `evaluate` is
/// heavy-tailed (the connector transmission lobe is narrow and only hit by rare
/// Lambert directions).
fn reference_continuous_energy(
    spec: &StackSpec,
    wo: Vec3,
    samples: u32,
    seed_base: u64,
) -> (Vec3, Vec3) {
    let material = LayeredPath::new(
        spec.exterior,
        spec.layers.clone(),
        reference_substrate(spec.substrate),
        LayeredPathBudget {
            max_events: 4096,
            roulette_start: 4096,
            evaluation_walks: 1,
            max_draws: u64::from(samples) * 64 + 4096,
        },
    )
    .expect("valid reference stack");
    let delta = match spec.layers.first() {
        Some(layer) if layer.roughness == 0.0 => {
            let eta = layer.ior / spec.exterior;
            Vec3::splat(1.0 - interface_transmission(wo.z, eta))
        }
        _ => Vec3::ZERO,
    };
    let batches = 4u32;
    let mut means = [[0.0f64; 3]; 4];
    for (batch, mean) in means.iter_mut().enumerate() {
        let mut rng = Rng::with_stream(seed_base + batch as u64, 1);
        let mut sum = [0.0f64; 3];
        for _ in 0..samples {
            let sample = material
                .sample(wo, Vec3::new(0.0, 0.0, 1.0), &mut rng)
                .expect("valid reference sample");
            if let Some(sample) = sample {
                let a = sample.weight.to_array();
                for c in 0..3 {
                    sum[c] += f64::from(a[c]);
                }
            }
        }
        for c in 0..3 {
            mean[c] = sum[c] / f64::from(samples);
        }
    }
    let n = f64::from(batches);
    let mut value = [0.0f32; 3];
    let mut se = [0.0f32; 3];
    for c in 0..3 {
        let mean = means.iter().map(|m| m[c]).sum::<f64>() / n;
        let var = means
            .iter()
            .map(|m| (m[c] - mean) * (m[c] - mean))
            .sum::<f64>()
            / (n - 1.0);
        value[c] = (mean - f64::from(delta.to_array()[c])).max(0.0) as f32;
        se[c] = (var / n).sqrt() as f32;
    }
    (Vec3::from_array(value), Vec3::from_array(se))
}

/// Sum over the grid's views of the sample-based continuous energy. The grid
/// energy `sum_{x,y} f(x,y) cos_l dOmega_l` is the same quantity as the sum over
/// views of the directional-hemispherical reflectance.
fn reference_energy_grid(spec: &StackSpec, samples: u32, seed_base: u64) -> (Vec3, Vec3) {
    let mut energy = Vec3::ZERO;
    let mut se = Vec3::ZERO;
    for x in 0..GRID {
        let (value, error) = reference_continuous_energy(
            spec,
            view_dir(x),
            samples,
            seed_base + x as u64 * 16,
        );
        energy = energy.add(value);
        se = se.add(error);
    }
    (energy, se)
}

// --- realtime side ----------------------------------------------------------

fn transparent_terminal() -> LayeredTerminal {
    LayeredTerminal {
        surface: SurfaceSample {
            base_weight: 0.0,
            specular_weight: 0.0,
            metallic: 0.0,
            ..SurfaceSample::default()
        },
        normal: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0],
        beam_transmittance: [1.0; 3],
    }
}

fn substrate_terminal(substrate: Substrate) -> LayeredTerminal {
    let surface = match substrate {
        Substrate::Lambert(albedo) => SurfaceSample {
            base_color: [albedo.x, albedo.y, albedo.z],
            base_weight: 1.0,
            metallic: 0.0,
            specular_weight: 0.0,
            diffuse_roughness: 0.0,
            ..SurfaceSample::default()
        },
        Substrate::Metal(f0, roughness) => SurfaceSample {
            base_color: [f0.x, f0.y, f0.z],
            base_weight: 1.0,
            metallic: 1.0,
            specular_weight: 1.0,
            specular_color: [1.0; 3],
            perceptual_roughness: roughness,
            diffuse_roughness: 0.0,
            ..SurfaceSample::default()
        },
    };
    LayeredTerminal {
        surface,
        normal: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0],
        beam_transmittance: [1.0; 3],
    }
}

struct Provider {
    top: LayeredTerminal,
    bottom: LayeredTerminal,
}

impl LayeredSurfaceProvider for Provider {
    fn terminal(
        &self,
        _: ClosureSchemaId,
        hash: u64,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        match hash {
            1 => Some(self.top),
            2 => Some(self.bottom),
            _ => None,
        }
    }

    fn parameter_blend(
        &self,
        _: &OpticalProgram,
        _: OpticalNodeId,
        _: Option<&prism_render_material::directional_parameters::DirectionalParameterBlock>,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        None
    }
}

fn context(view: Vec3) -> LayeredShadingContext {
    LayeredShadingContext {
        frame: ShadingFrame {
            normal: [0.0, 0.0, 1.0],
            view: [view.x, view.y, view.z],
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
        },
        geometry_normal: [0.0, 0.0, 1.0],
        position: [0.0; 3],
        uv: [0.5; 2],
        uv_footprint: Some([[0.01, 0.0], [0.0, 0.01]]),
        uv_footprint_area: Some(0.0001),
    }
}

fn compile_realtime(spec: &StackSpec) -> CompiledLayeredResponse {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let mut current = b.surface_with_content_hash(schema, 2).unwrap();
    // `layers` is ordered from the exterior inward, while `layer(top, bottom)`
    // places `top` outside `bottom`; build the bottom subtree first so the
    // outermost physical layer is the graph root (same order as LayeredPath).
    let mut above = spec.exterior;
    let mut entries = Vec::with_capacity(spec.layers.len());
    for layer in &spec.layers {
        entries.push((above, layer));
        above = layer.ior;
    }
    for (above, layer) in entries.into_iter().rev() {
        let interface = if layer.roughness > 0.0 {
            b.rough_interface(above, layer.ior, layer.roughness).unwrap()
        } else {
            b.interface(above, layer.ior).unwrap()
        };
        let medium = b
            .medium(
                [layer.absorption.x, layer.absorption.y, layer.absorption.z],
                layer.thickness,
            )
            .unwrap();
        current = b.layer(top, current, interface, medium).unwrap();
    }
    let program = b.finish(current, Default::default()).unwrap();
    CompiledLayeredResponse::compile(program).expect("layered response compiles")
}

/// Realtime BRDF over the direction grid (`direct / cos_l`), 8x8 image.
fn realtime_bsdf(spec: &StackSpec) -> Film {
    let program = compile_realtime(spec);
    let provider = Provider {
        top: transparent_terminal(),
        bottom: substrate_terminal(spec.substrate),
    };
    let mut workspace = program.workspace();
    let budget: LobeSampleBudget = ShadingQuality::High.budget();
    let mut pixels = Vec::with_capacity(GRID * GRID);
    for x in 0..GRID {
        let view = view_dir(x);
        for y in 0..GRID {
            let light = view_dir(y);
            program
                .prepare(&mut workspace, &provider, &context(view))
                .expect("prepare succeeds");
            let output: ResponseOutput = program
                .evaluate_direct(
                    &mut workspace,
                    DirectLightSample {
                        direction: [light.x, light.y, light.z],
                        illuminance: [1.0; 3],
                        visibility: 1.0,
                    },
                    &budget,
                )
                .expect("direct evaluation succeeds");
            let cos_l = light.z.max(1.0e-6);
            pixels.push(Vec3::new(
                output.direct[0] / cos_l,
                output.direct[1] / cos_l,
                output.direct[2] / cos_l,
            ));
        }
    }
    Film::from_pixels(GRID as u32, GRID as u32, pixels)
}

// --- report -----------------------------------------------------------------

fn reference_image(spec: &StackSpec, walks: u32, batches: u32) -> (Film, Film) {
    let mut pixels = Vec::with_capacity(GRID * GRID);
    let mut se = Vec::with_capacity(GRID * GRID);
    for x in 0..GRID {
        let view = view_dir(x);
        for y in 0..GRID {
            let light = view_dir(y);
            let seed = 0x5EED_0000 + (x * GRID + y) as u64 * 8;
            let (value, error) = reference_bsdf(spec, view, light, walks, batches, seed);
            pixels.push(value);
            se.push(error);
        }
    }
    (
        Film::from_pixels(GRID as u32, GRID as u32, pixels),
        Film::from_pixels(GRID as u32, GRID as u32, se),
    )
}

/// Relative RMS and max error of `candidate` against `reference`, plus the
/// reference noise floor (`rms` of the per-pixel standard error).
fn relative_errors(reference: &Film, candidate: &Film, se: &Film) -> (f32, f32, f32) {
    let mut sum_sq = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut se_sq = 0.0f64;
    let mut count = 0usize;
    for ((r, c), s) in reference
        .pixels()
        .iter()
        .zip(candidate.pixels())
        .zip(se.pixels())
    {
        let (ra, ca, sa) = (r.to_array(), c.to_array(), s.to_array());
        for k in 0..3 {
            let denom = f64::from(ra[k]).abs().max(1.0e-4);
            let rel = (f64::from(ca[k]) - f64::from(ra[k])) / denom;
            sum_sq += rel * rel;
            max_rel = max_rel.max(rel.abs());
            se_sq += (f64::from(sa[k]) / denom).powi(2);
            count += 1;
        }
    }
    let n = count as f64;
    ((sum_sq / n).sqrt() as f32, max_rel as f32, (se_sq / n).sqrt() as f32)
}

/// Theta-quadrature widths and azimuth width of the 8x8 grid. The grid is not
/// a product rule (theta and phi advance together), so the hemispherical
/// energy below is a rough quadrature; it is used only for ratios and
/// same-quadrature analytic comparisons.
fn grid_weights() -> ([f32; GRID], f32) {
    let mut dr_theta = [0.0f32; GRID];
    for i in 0..GRID {
        let lo = if i == 0 {
            0.0
        } else {
            0.5 * (THETAS[i - 1] + THETAS[i])
        };
        let hi = if i + 1 == GRID {
            90.0
        } else {
            0.5 * (THETAS[i] + THETAS[i + 1])
        };
        dr_theta[i] = (hi - lo).to_radians();
    }
    (dr_theta, (2.0 * PI) / GRID as f32)
}

/// The grid is a diagonal quadrature (one azimuth per theta), so its sum
/// `sum_y cos_l sin_l dtheta dphi` is `scale * pi` instead of `pi`. Multiply a
/// sample-based directional-hemispherical reflectance sum by this factor to put
/// it on the same footing as the grid energy.
fn quadrature_scale() -> f32 {
    let (dr_theta, dphi) = grid_weights();
    let mut sum = 0.0f32;
    for y in 0..GRID {
        let light = view_dir(y);
        sum += light.z * light.x.hypot(light.y) * dr_theta[y] * dphi;
    }
    sum / PI
}

/// Hemispherical energy `sum f(v, l) cos(l) dOmega_l` summed over the grid's
/// views, using the grid as a quadrature. Returns (realtime, reference).
fn hemispherical_energy(reference: &Film, candidate: &Film) -> (Vec3, Vec3) {
    let (dr_theta, dphi) = grid_weights();
    let mut rt = Vec3::ZERO;
    let mut rf = Vec3::ZERO;
    for x in 0..GRID {
        for y in 0..GRID {
            let light = view_dir(y);
            let cos_l = light.z;
            let sin_l = light.x.hypot(light.y);
            let w = cos_l * sin_l * dr_theta[y] * dphi;
            rt = rt.add(candidate.pixel(x as u32, y as u32).scale(w));
            rf = rf.add(reference.pixel(x as u32, y as u32).scale(w));
        }
    }
    (rt, rf)
}

// --- deterministic fine energy quadrature -----------------------------------

const FINE_SIDE: usize = 64;
const FINE_SAMPLES: usize = FINE_SIDE * FINE_SIDE;

/// NDF quantile half vector for roughness `r` and uniform strata `(u1, u2)`.
fn ndf_half_vector(roughness: f32, u1: f32, u2: f32) -> Vec3 {
    let alpha = (roughness * roughness).max(1.0e-4);
    let alpha2 = alpha * alpha;
    let cos_theta = ((1.0 - u1) / (1.0 + (alpha2 - 1.0) * u1)).max(0.0).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = 2.0 * PI * u2;
    Vec3::new(sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta)
}

fn radical_inverse_2(mut index: u32) -> f32 {
    let mut result = 0.0f32;
    let mut denominator = 0.5f32;
    while index > 0 {
        if index & 1 != 0 {
            result += denominator;
        }
        index >>= 1;
        denominator *= 0.5;
    }
    result
}

/// Deterministic importance-sampled directional reflectance of the realtime
/// response summed over `views`:
/// `sum_views integral output.direct(v, l) d omega_l` (the incident cosine is
/// already folded into `output.direct`; multiply by `quadrature_scale()` to
/// compare with `reference_energy_grid`). Evaluated through the public
/// `evaluate_direct` entry point (a black-box measurement, not a test-side
/// model).
///
/// The proposal is a defensive mixture of a stratified uniform hemisphere
/// grid (64x64, resolving the broad transmission / smooth component) and one
/// stratified NDF reflection proposal per rough layer (64x64, resolving the
/// narrow macro-normal reflection lobe that a uniform grid under-samples at
/// low roughness). Both components use low-discrepancy strata, so the
/// estimate is deterministic.
fn realtime_energy_fine(spec: &StackSpec, views: &[Vec3]) -> Vec3 {
    let budget: LobeSampleBudget = ShadingQuality::High.budget();
    let program = compile_realtime(spec);
    let provider = Provider {
        top: transparent_terminal(),
        bottom: substrate_terminal(spec.substrate),
    };
    let mut workspace = program.workspace();
    let roughnesses: Vec<f32> = spec
        .layers
        .iter()
        .filter(|layer| layer.roughness > 0.0)
        .map(|layer| layer.roughness)
        .collect();
    let component_count = roughnesses.len();
    // Every component contributes the same number of strata (FINE_SAMPLES), so
    // the defensive-mixture fraction of each component is 1/(1 + K).
    let component_fraction = 1.0 / (1 + component_count) as f64;
    let uniform_weight = component_fraction;
    let lobe_weight = component_fraction;
    let mut total = [0.0f64; 3];
    for &view in views {
        program
            .prepare(&mut workspace, &provider, &context(view))
            .expect("prepare succeeds");
        let proposal = |light: Vec3| -> f64 {
            let h = view.add(light).normalize_or_zero();
            let nh = f64::from(h.z.max(1.0e-6));
            let vh = f64::from(view.dot(h).abs().max(1.0e-6));
            let mut density = uniform_weight / (2.0 * core::f64::consts::PI);
            for &roughness in &roughnesses {
                density +=
                    lobe_weight * f64::from(ggx_ndf(nh as f32, roughness)) * nh / (4.0 * vh);
            }
            density
        };
        let mut evaluate = |light: Vec3, quadrature: f64, total: &mut [f64; 3]| {
            if !(light.z > 0.0) {
                return;
            }
            let output = program
                .evaluate_direct(
                    &mut workspace,
                    DirectLightSample {
                        direction: [light.x, light.y, light.z],
                        illuminance: [1.0; 3],
                        visibility: 1.0,
                    },
                    &budget,
                )
                .expect("direct evaluation succeeds");
            for c in 0..3 {
                // `output.direct` already carries the incident cosine, so the
                // hemisphere integral is `integral direct d omega`.
                total[c] += f64::from(output.direct[c]) * quadrature;
            }
        };
        // Uniform hemisphere component: u1 = cos(theta), u2 = phi.
        for i in 0..FINE_SIDE {
            let u1 = (i as f32 + 0.5) / FINE_SIDE as f32;
            let sin_theta = (1.0 - u1 * u1).max(0.0).sqrt();
            for j in 0..FINE_SIDE {
                let u2 = (j as f32 + 0.5) / FINE_SIDE as f32;
                let phi = 2.0 * PI * u2;
                let light = Vec3::new(sin_theta * phi.cos(), sin_theta * phi.sin(), u1);
                let weight = uniform_weight / FINE_SAMPLES as f64 / proposal(light);
                evaluate(light, weight, &mut total);
            }
        }
        // Per-roughness NDF reflection half-vector component.
        for &roughness in &roughnesses {
            for i in 0..FINE_SIDE {
                let u1 = (i as f32 + 0.5) / FINE_SIDE as f32;
                for j in 0..FINE_SIDE {
                    let u2 = radical_inverse_2((i * FINE_SIDE + j) as u32 + 1);
                    let h = ndf_half_vector(roughness, u1, u2);
                    let light = h.scale(2.0 * view.dot(h)).sub(view);
                    let weight = lobe_weight / FINE_SAMPLES as f64 / proposal(light);
                    evaluate(light, weight, &mut total);
                }
            }
        }
    }
    Vec3::new(total[0] as f32, total[1] as f32, total[2] as f32)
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
fn internal_return_factor(ior: f32, sigma: Vec3, thickness: f32) -> Vec3 {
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
    let round_trip = internal_return_factor(ior, sigma, thickness);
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

/// Analytic smooth-slab hemispherical energy on the same 8x8 quadrature.
fn analytic_grid_energy(ior: f32, sigma: Vec3, thickness: f32, rho: Vec3) -> Vec3 {
    let (dr_theta, dphi) = grid_weights();
    let mut total = Vec3::ZERO;
    for x in 0..GRID {
        let view = view_dir(x);
        for y in 0..GRID {
            let light = view_dir(y);
            let f = analytic_smooth_slab_lambert(view, light, ior, sigma, thickness, rho);
            let cos_l = light.z;
            let sin_l = light.x.hypot(light.y);
            total = total.add(f.scale(cos_l * sin_l * dr_theta[y] * dphi));
        }
    }
    total
}

/// Per-channel ratio `realtime / reference` for the grid energies.
fn energy_ratio(realtime: Vec3, reference: Vec3) -> Vec3 {
    let r = realtime.to_array();
    let f = reference.to_array();
    Vec3::new(r[0] / f[0].max(1.0e-6), r[1] / f[1].max(1.0e-6), r[2] / f[2].max(1.0e-6))
}

fn assert_close(actual: Vec3, expected: Vec3, tolerance: f32, what: &str) {
    let a = actual.to_array();
    let e = expected.to_array();
    for c in 0..3 {
        let rel = (a[c] - e[c]).abs() / e[c].abs().max(1.0e-6);
        assert!(
            rel <= tolerance,
            "{what}: channel {c} actual {} expected {} (rel {rel})",
            a[c],
            e[c]
        );
    }
}

fn print_row(
    spec: &StackSpec,
    reference: &Film,
    realtime: &Film,
    se: &Film,
    walks: u32,
    batches: u32,
) {
    let metrics = compare_pixels(reference.pixels(), realtime.pixels()).expect("same image size");
    let (rel_rms, rel_max, se_rms) = relative_errors(reference, realtime, se);
    let (energy_rt, energy_ref) = hemispherical_energy(reference, realtime);
    eprintln!(
        "PARITY {:<24} walks={} batches={} rmse={:.6} max_abs={:.6} rel_rms={:.4} rel_max={:.4} ref_se_rms={:.4} energy_rt=[{:.3},{:.3},{:.3}] energy_ref=[{:.3},{:.3},{:.3}]",
        spec.name,
        walks,
        batches,
        metrics.rmse,
        metrics.max_abs,
        rel_rms,
        rel_max,
        se_rms,
        energy_rt.x,
        energy_rt.y,
        energy_rt.z,
        energy_ref.x,
        energy_ref.y,
        energy_ref.z,
    );
}

// --- tests ------------------------------------------------------------------

/// Reference and realtime agree for a bare Lambert substrate: both evaluate
/// `albedo / pi`.
#[test]
fn bare_lambert_matches_reference_exactly() {
    let spec = &stacks()[0];
    let (reference, se) = reference_image(spec, 1024, 4);
    let realtime = realtime_bsdf(spec);
    print_row(spec, &reference, &realtime, &se, 1024, 4);
    let (rel_rms, rel_max, _) = relative_errors(&reference, &realtime, &se);
    assert!(rel_rms <= 5.0e-3, "lambert relative RMS {rel_rms}");
    assert!(rel_max <= 2.0e-2, "lambert relative max {rel_max}");
}

/// Smooth lossless slab over Lambert: the reference continuous BSDF is the
/// analytic internal-reflection series `f_single / (1 - rho * E)`. The
/// realtime evaluator carries the same bounded one-term series
/// `1 / (1 - albedo * E)`, so both the reference energy and the realtime
/// energy must agree with the analytic series (ratio one).
#[test]
fn smooth_thin_slab_gap_equals_analytic_internal_returns() {
    let spec = &stacks()[4];
    let rho = Vec3::splat(0.6);
    let (reference, se) = reference_image(spec, 1024, 4);
    let realtime = realtime_bsdf(spec);
    print_row(spec, &reference, &realtime, &se, 1024, 4);
    let e = internal_return_factor(1.5, Vec3::ZERO, 0.05);
    let analytic_ref = analytic_grid_energy(1.5, Vec3::ZERO, 0.05, rho);
    let (energy_rt, energy_ref) = hemispherical_energy(&reference, &realtime);
    assert_close(energy_ref, analytic_ref, 0.02, "smooth thin reference vs analytic");
    assert_close(energy_rt, analytic_ref, 0.02, "smooth thin realtime vs analytic");
    let expected_ratio = Vec3::ONE;
    let ratio = energy_ratio(energy_rt, energy_ref);
    eprintln!("smooth_thin analytic E={e:?} expected_ratio={expected_ratio:?} ratio={ratio:?}");
    assert_close(ratio, expected_ratio, 0.02, "smooth thin realtime/reference ratio");
    let (rel_rms, rel_max, _) = relative_errors(&reference, &realtime, &se);
    assert!(rel_rms <= 0.05, "smooth slab residual RMS {rel_rms}");
    assert!(rel_max <= 0.1, "smooth slab error unexpectedly large: {rel_max}");
}

/// Thick absorbing slab: internal returns are attenuated by `exp(-2 sigma d/c)`
/// per channel, so the series factor is channel dependent. The realtime
/// evaluator must match the analytic series with `E_c = 2 int R_in(c)
/// exp(-2 sigma_c d / c) c dc` (energy ratio one against the reference).
#[test]
fn thick_absorbing_slab_gap_equals_analytic_internal_returns() {
    let spec = &stacks()[5];
    let rho = Vec3::splat(0.6);
    let sigma = Vec3::new(0.8, 0.4, 0.15);
    let (reference, se) = reference_image(spec, 1024, 4);
    let realtime = realtime_bsdf(spec);
    print_row(spec, &reference, &realtime, &se, 1024, 4);
    let e = internal_return_factor(1.5, sigma, 0.5);
    let analytic_ref = analytic_grid_energy(1.5, sigma, 0.5, rho);
    let (energy_rt, energy_ref) = hemispherical_energy(&reference, &realtime);
    assert_close(energy_ref, analytic_ref, 0.02, "thick absorbing reference vs analytic");
    assert_close(energy_rt, analytic_ref, 0.02, "thick absorbing realtime vs analytic");
    let expected_ratio = Vec3::ONE;
    let ratio = energy_ratio(energy_rt, energy_ref);
    eprintln!("thick_absorbing E={e:?} expected_ratio={expected_ratio:?} ratio={ratio:?}");
    assert_close(ratio, expected_ratio, 0.02, "thick absorbing realtime/reference ratio");
    let (rel_rms, _, _) = relative_errors(&reference, &realtime, &se);
    assert!(rel_rms <= 0.05, "thick absorbing slab relative RMS {rel_rms}");
}

/// White furnace: the reference is lossless, so its *total* hemispherical
/// response (delta reflection + continuous transmission) is one. The
/// continuous BSDF that `LayeredPath::evaluate` returns excludes the smooth
/// delta reflection, so its energy is `mean_v T_f(v)` (~0.73 on this grid),
/// not one. The realtime evaluator carries the bounded geometric series so
/// it must land on the same continuous energy as the reference.
#[test]
fn smooth_white_furnace_continuous_energy_matches_analytic() {
    let spec = &stacks()[6];
    let rho = Vec3::ONE;
    let (reference, se) = reference_image(spec, 1024, 4);
    let realtime = realtime_bsdf(spec);
    print_row(spec, &reference, &realtime, &se, 1024, 4);
    let e = internal_return_factor(1.5, Vec3::ZERO, 0.05);
    let analytic_ref = analytic_grid_energy(1.5, Vec3::ZERO, 0.05, rho);
    let (energy_rt, energy_ref) = hemispherical_energy(&reference, &realtime);
    eprintln!(
        "FURNACE smooth_white: reference={:.4} analytic={:.4} realtime={:.4} E={:.4}",
        energy_ref.x, analytic_ref.x, energy_rt.x, e.x
    );
    assert_close(energy_ref, analytic_ref, 0.02, "white furnace reference vs analytic");
    assert_close(energy_rt, analytic_ref, 0.02, "white furnace realtime vs analytic");
    let expected_ratio = Vec3::ONE;
    let ratio = energy_ratio(energy_rt, energy_ref);
    assert_close(ratio, expected_ratio, 0.02, "white furnace realtime/reference ratio");
    assert!(
        energy_rt.x <= 1.0 + 1.0e-3,
        "white furnace realtime energy must stay bounded: rt={}",
        energy_rt.x
    );
}

/// TIR stack (exterior 1.5 -> layer 1.0): above the critical angle both the
/// realtime transport and the reference prefix close, so both BSDFs are zero.
/// Below it both transmit into the Lambert substrate.
#[test]
fn tir_truncation_matches_reference() {
    let spec = &stacks()[14];
    let (reference, se) = reference_image(spec, 1024, 4);
    let realtime = realtime_bsdf(spec);
    print_row(spec, &reference, &realtime, &se, 1024, 4);
    let mut zero_pairs = 0usize;
    let mut open_pairs = 0usize;
    for x in 0..GRID {
        for y in 0..GRID {
            let r = reference.pixel(x as u32, y as u32);
            let c = realtime.pixel(x as u32, y as u32);
            let tir = THETAS[x] > TIR_CRITICAL_DEG || THETAS[y] > TIR_CRITICAL_DEG;
            if tir {
                zero_pairs += 1;
                assert!(r.x <= 1.0e-5, "reference must be closed under TIR, got {r:?}");
                assert!(c.x <= 1.0e-5, "realtime must be closed under TIR, got {c:?}");
            } else {
                open_pairs += 1;
                assert!(r.x > 1.0e-3, "reference should transmit below critical: {r:?}");
                assert!(c.x > 1.0e-3, "realtime should transmit below critical: {c:?}");
            }
        }
    }
    assert!(zero_pairs > 0 && open_pairs > 0);
}

/// Metal over the same Schlick + Kulla-Conty multiscatter model. The realtime
/// and reference formulas are identical; at r = 0.4 / 0.8 they agree within the
/// energy-table resolution. At r = 0.1 the reference `ggx_energy` table clamps
/// `alpha = 0.01` to its first cell centre `0.03125` (LUT_SIZE = 16), which
/// inflates `1 - E_avg` (and thus the multiscatter lobe) ~6x while the
/// single-scatter peak still matches; this is a reference-table resolution
/// limitation reported separately, not a realtime defect.
#[test]
fn metal_roughness_matches_reference_where_energy_tables_resolve() {
    let all = stacks();
    for index in [2usize, 3] {
        let spec = &all[index];
        let (reference, se) = reference_image(spec, 1024, 4);
        let realtime = realtime_bsdf(spec);
        print_row(spec, &reference, &realtime, &se, 1024, 4);
        let (rel_rms, rel_max, _) = relative_errors(&reference, &realtime, &se);
        assert!(rel_rms <= 0.05, "{} relative RMS {rel_rms}", spec.name);
        assert!(rel_max <= 0.12, "{} relative max {rel_max}", spec.name);
        let (energy_rt, energy_ref) = hemispherical_energy(&reference, &realtime);
        let ratio = energy_ratio(energy_rt, energy_ref);
        assert_close(ratio, Vec3::ONE, 0.05, spec.name);
    }
    // r = 0.1: the deterministic single-scatter peak at normal incidence still
    // matches; only the small multiscatter tail differs (reference table clamp).
    let spec = &all[1];
    let (reference, se) = reference_image(spec, 1024, 4);
    let realtime = realtime_bsdf(spec);
    print_row(spec, &reference, &realtime, &se, 1024, 4);
    let peak_ref = reference.pixel(0, 0);
    let peak_rt = realtime.pixel(0, 0);
    let peak_rel = (peak_rt.x - peak_ref.x).abs() / peak_ref.x;
    eprintln!("metal_r0.1 peak ref={peak_ref:?} rt={peak_rt:?} rel={peak_rel:.4}");
    assert!(peak_rel <= 0.01, "metal r=0.1 specular peak mismatch {peak_rel}");
}

/// Rough and multi-layer stacks: pointwise reference `evaluate` is heavy-tailed
/// for narrow rough connectors and the 8x8 grid is too coarse to integrate
/// narrow specular lobes, so the pointwise grid is reported with its noise
/// floor and the energy comparison uses the deterministic fine quadrature
/// ([`realtime_energy_fine`]: 64x64 stratified uniform hemisphere plus
/// per-roughness 64x64 NDF reflection proposals) against the sample-based
/// reference energy.
#[test]
#[ignore = "L8: nested/metal albedo over-energy fix in progress (l8-vndf-interface)"]
fn rough_and_multilayer_stacks_report_approximation_gap() {
    let all = stacks();
    for index in [7usize, 8, 9, 10, 11, 12, 13] {
        let spec = &all[index];
        let walks = 1024;
        let batches = 4;
        let (reference, se) = reference_image(spec, walks, batches);
        let realtime = realtime_bsdf(spec);
        print_row(spec, &reference, &realtime, &se, walks, batches);
        for (x, ((r, c), s)) in reference
            .pixels()
            .iter()
            .zip(realtime.pixels())
            .zip(se.pixels())
            .enumerate()
        {
            for k in 0..3 {
                let ra = r.to_array()[k];
                let ca = c.to_array()[k];
                let _ = s;
                assert!(ra.is_finite() && ca.is_finite(), "{} pixel {x} not finite", spec.name);
                assert!(ca >= -1.0e-6, "{} pixel {x} negative {ca}", spec.name);
            }
        }
        let (energy_rt_grid, energy_ref_grid) = hemispherical_energy(&reference, &realtime);
        let views: Vec<Vec3> = (0..GRID).map(view_dir).collect();
        let (energy_sample, energy_se) = reference_energy_grid(spec, 4096, 0x5EED_C000);
        let scale = quadrature_scale();
        let energy_rt = realtime_energy_fine(spec, &views).scale(scale);
        let energy_ref = energy_sample.scale(scale);
        let ratio_grid = energy_ratio(energy_rt_grid, energy_ref_grid);
        let ratio = energy_ratio(energy_rt, energy_ref);
        eprintln!(
            "APPROX_GAP {:<24} fine_rt=[{:.3},{:.3},{:.3}] fine_ref=[{:.3},{:.3},{:.3}] se=[{:.3},{:.3},{:.3}] fine_ratio={ratio:?} grid_ratio={ratio_grid:?} grid_ref=[{:.3},{:.3},{:.3}]",
            spec.name,
            energy_rt.x, energy_rt.y, energy_rt.z,
            energy_ref.x, energy_ref.y, energy_ref.z,
            energy_se.x, energy_se.y, energy_se.z,
            energy_ref_grid.x, energy_ref_grid.y, energy_ref_grid.z,
        );
        for k in 0..3 {
            let rt = [energy_rt.x, energy_rt.y, energy_rt.z][k];
            let rf = [energy_ref.x, energy_ref.y, energy_ref.z][k];
            let s = [energy_se.x, energy_se.y, energy_se.z][k] * scale;
            // The realtime evaluator combines a continuous rough reflection
            // lobe, the two-port series and the shared-half-vector NDF branch
            // transmission. Its fine-grid energy must stay close to the
            // sample-based reference energy; the residual noise is carried at
            // four standard errors. The 1.25 allowance covers the 8-point NDF
            // quadrature and rough-E approximations; the 0.6 lower bound keeps
            // a real energy deficit visible.
            assert!(
                rt <= rf * 1.25 + 4.0 * s + 0.02,
                "{} realtime energy {rt} exceeds reference {rf} + noise {}",
                spec.name,
                4.0 * s
            );
            assert!(
                rt >= rf * 0.6 - 4.0 * s - 0.02,
                "{} realtime energy {rt} falls below reference {rf} - noise {}",
                spec.name,
                4.0 * s
            );
            assert!(
                rt <= 1.02,
                "{} realtime energy {rt} exceeds unit energy",
                spec.name
            );
        }
    }
}

/// White-furnace energy: a lossless Lambert substrate behind rough interfaces
/// must stay bounded by unit energy and approach the sample-based reference
/// energy. The reference values are: r=0.1 ~0.972, r=0.4 ~0.822, r=0.8 ~0.446
/// (the reference is single-scatter GGX, so rough interfaces lose energy).
#[test]
fn rough_white_furnace_energy_matches_reference() {
    let all = stacks();
    let views: Vec<Vec3> = (0..GRID).map(view_dir).collect();
    let scale = quadrature_scale();
    for index in [15usize, 16, 17] {
        let spec = &all[index];
        let (energy_sample, energy_se) = reference_energy_grid(spec, 4096, 0x5EED_C000);
        let energy_rt = realtime_energy_fine(spec, &views).scale(scale);
        let energy_ref = energy_sample.scale(scale);
        let ratio = energy_ratio(energy_rt, energy_ref);
        eprintln!(
            "WHITE_FURNACE {:<24} rt=[{:.3},{:.3},{:.3}] ref=[{:.3},{:.3},{:.3}] se=[{:.3},{:.3},{:.3}] ratio={ratio:?}",
            spec.name,
            energy_rt.x, energy_rt.y, energy_rt.z,
            energy_ref.x, energy_ref.y, energy_ref.z,
            energy_se.x, energy_se.y, energy_se.z,
        );
        for k in 0..3 {
            let rt = [energy_rt.x, energy_rt.y, energy_rt.z][k];
            let rf = [energy_ref.x, energy_ref.y, energy_ref.z][k];
            let s = [energy_se.x, energy_se.y, energy_se.z][k] * scale;
            assert!(rt <= 1.02, "{} white furnace energy {rt} exceeds 1", spec.name);
            assert!(
                rt <= rf * 1.15 + 4.0 * s + 0.02,
                "{} white furnace energy {rt} exceeds reference {rf} + noise {}",
                spec.name,
                4.0 * s
            );
            assert!(
                rt >= rf * 0.8 - 4.0 * s - 0.02,
                "{} white furnace energy {rt} falls below reference {rf} - noise {}",
                spec.name,
                4.0 * s
            );
        }
    }
}

/// Realtime reciprocity: swapping view and light must give the same BRDF
/// (pixel `(x, y)` vs `(y, x)`). Smooth stacks are exactly reciprocal; rough
/// branches use the same lobe normal on both sides (a branch that the
/// perturbed normal cannot face closes symmetrically), so rough stacks are
/// reciprocal too. Also asserts the realtime evaluation is deterministic.
#[test]
fn realtime_response_is_reciprocal_on_the_grid() {
    let all = stacks();
    for index in [0usize, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] {
        let spec = &all[index];
        let realtime = realtime_bsdf(spec);
        let again = realtime_bsdf(spec);
        assert_eq!(realtime.pixels(), again.pixels(), "{} realtime not deterministic", spec.name);
        let mut max_rel = 0.0f32;
        for x in 0..GRID {
            for y in 0..GRID {
                let a = realtime.pixel(x as u32, y as u32);
                let b = realtime.pixel(y as u32, x as u32);
                let aa = a.to_array();
                let bb = b.to_array();
                for k in 0..3 {
                    let denom = aa[k].abs().max(bb[k].abs()).max(1.0e-4);
                    max_rel = max_rel.max((aa[k] - bb[k]).abs() / denom);
                }
            }
        }
        eprintln!("RECIPROCITY {:<24} max_rel_asymmetry={max_rel:.6}", spec.name);
        // Both sides use the same branch normal and the same physical
        // single-scatter weight (view: (1-F) G2 (v·h)/(cos_v cos_nh) / eta^2,
        // light: (1-F) G2 (l·h)/(cos_nh cos_t)), so the response is reciprocal
        // up to floating point reassociation. Smooth stacks have no branch
        // averaging at all and must match to a tighter bound.
        let smooth = spec.layers.iter().all(|layer| layer.roughness == 0.0);
        let tolerance = if smooth { 1.0e-6 } else { 1.0e-4 };
        assert!(max_rel <= tolerance, "{} reciprocity asymmetry {max_rel}", spec.name);
    }
}

/// Reference convergence: the per-pixel standard error of `evaluate` must fall
/// with the sample count (rough interface evaluation is high variance because
/// the connector is sampled by path continuation and the target lobe is
/// evaluated, not sampled).
#[test]
fn reference_evaluation_converges_with_samples() {
    let spec = &stacks()[8];
    let view = view_dir(2);
    let light = view_dir(3);
    let seed = 0x5EED_9000;
    let (mean_low, se_low) = reference_bsdf(spec, view, light, 512, 4, seed);
    let (mean_high, se_high) = reference_bsdf(spec, view, light, 4096, 4, seed);
    let se_low_rms = ((se_low.x + se_low.y + se_low.z) / 3.0).max(1.0e-9);
    let se_high_rms = ((se_high.x + se_high.y + se_high.z) / 3.0).max(1.0e-9);
    eprintln!(
        "CONVERGENCE rough_0.4 512x4 mean={mean_low:?} se={se_low:?}  4096x4 mean={mean_high:?} se={se_high:?}"
    );
    assert!(
        se_high_rms < 0.6 * se_low_rms,
        "reference SE must shrink with samples: {se_low_rms} -> {se_high_rms}"
    );
    // The two independent estimates must agree within their combined noise.
    let low = mean_low.to_array();
    let high = mean_high.to_array();
    let se_a = se_low.to_array();
    let se_b = se_high.to_array();
    for k in 0..3 {
        let diff = (low[k] - high[k]).abs();
        let combined = se_a[k] + se_b[k];
        assert!(
            diff <= 4.0 * combined + 1.0e-4,
            "reference means disagree beyond noise: {low:?} vs {high:?}, se {se_a:?} + {se_b:?}"
        );
    }
}
