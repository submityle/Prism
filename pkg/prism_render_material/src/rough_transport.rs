//! Deterministic GGX rough-interface scattering and bounded interlayer
//! multiple scattering.
//!
//! The routines here are deliberately finite and deterministic: rough
//! interfaces are represented by a fixed-size GGX microfacet quadrature and
//! layer stacks are summed with a fixed direction grid and a capped scattering
//! order instead of unbounded path sampling.
//!
//! The compiled real-time directional/layered path (`directional_transport`)
//! evaluates one directional interface crossing per scope plus a bounded
//! deterministic allocation of 1/2/4/8 GGX microfacet-normal branches per
//! rough-capable interface. [`evaluate_layer_stack`] is
//! the independent multi-order reference/offline validator (Neumann series over
//! interlayer reflection/transmission) for that single-crossing path; it is
//! deliberately not invoked per pixel on the GPU path. Its `single_*` fields
//! expose the one-crossing baseline while `reflectance`/`transmittance` sum the
//! capped higher-order interlayer bounces.
//!
//! # Anisotropic interfaces
//!
//! An interface may carry an [`InterfaceAnisotropyGgx`]: the GGX lobe is
//! elongated by splitting the isotropic alpha into
//! `(alpha_t, alpha_b) = anisotropy_to_alpha(roughness, anisotropy)` (the
//! OpenPBR remap, duplicated here because the material crate cannot depend on
//! the shading crate) and by rotating the tangent frame by `rotation` radians
//! around the interface normal. The lobe-normal sampler, the NDF and the Smith
//! masking term all use that anisotropic pair, so the highlight is redistributed
//! along the anisotropy axis.
//!
//! **Deliberate approximation:** only the interface reflection lobe is
//! anisotropic. The shared per-branch energy split — the branch weights
//! ([`crate`-local `interface_branch_weight`] in `prism_render_shading`), the
//! lobe table, `internal_return_factor` and the multiple-scattering
//! gain/albedo chain — stays isotropic and is evaluated with the equivalent
//! isotropic roughness ([`InterfaceAnisotropyGgx::equivalent_isotropic_roughness`]).
//! Making those integrals anisotropic would need new shader primitives and
//! would exceed the 64 KiB generated-source budget. Anisotropy therefore
//! redistributes the highlight shape without changing the per-branch energy
//! split.

use alloc::{vec, vec::Vec};

/// Fixed number of GGX microfacet lobes used to convolve a rough interface in
/// the static directional transport plan and offline reference solver.
pub const ROUGH_LOBE_COUNT: usize = 8;

/// Allowed runtime branch counts for one rough-capable interface.
///
/// The transport compiler selects one of these deterministically from the
/// program structure so nested layer stacks stay inside the finite WGSL source
/// budget. One lobe always evaluates the macro normal.
pub const ROUGH_LOBE_COUNTS: [usize; 4] = [1, 2, 4, 8];

/// Roughness at or below which every GGX lobe collapses to the macro normal.
pub const ROUGHNESS_EPSILON: f32 = 1.0e-6;

/// Number of projected-hemisphere direction nodes used by the layer-stack
/// multiple-scattering solver.
pub const STACK_DIRECTION_COUNT: usize = 16;

/// Default number of scattering-order iterations in the layer-stack solver.
pub const DEFAULT_SCATTERING_ORDER: usize = 8;

/// Fixed microfacet sample count per incident node in the layer-stack solver.
pub const STACK_MICROFACET_SAMPLES: usize = 64;

const PI: f32 = core::f32::consts::PI;

fn finite(value: f32) -> bool {
    value.is_finite()
}

/// Converts an artist-facing roughness to the squared GGX alpha parameter.
pub fn ggx_alpha(roughness: f32) -> f32 {
    let r = roughness.clamp(0.0, 1.0);
    r * r
}

/// Evaluates the isotropic GGX normal distribution function for `n · h`.
pub fn ggx_ndf(n_dot_h: f32, roughness: f32) -> f32 {
    if n_dot_h <= 0.0 {
        return 0.0;
    }
    let alpha = ggx_alpha(roughness).max(1.0e-4);
    let alpha2 = alpha * alpha;
    let c = n_dot_h.min(1.0);
    let denominator = c * c * (alpha2 - 1.0) + 1.0;
    alpha2 / (PI * denominator * denominator).max(1.0e-8)
}

fn smith_lambda(cos_theta: f32, roughness: f32) -> f32 {
    let c = cos_theta.clamp(0.0, 1.0);
    if c <= 1.0e-6 {
        return 1.0e6;
    }
    let alpha = ggx_alpha(roughness);
    let tan2 = (1.0 - c * c) / (c * c);
    if alpha == 0.0 {
        0.0
    } else {
        0.5 * ((1.0 + alpha * alpha * tan2).sqrt() - 1.0)
    }
}

/// Smith GGX masking term for a single direction.
pub fn smith_g1(cos_theta: f32, roughness: f32) -> f32 {
    let c = cos_theta.clamp(0.0, 1.0);
    if c <= 0.0 {
        return 0.0;
    }
    1.0 / (1.0 + smith_lambda(c, roughness))
}

/// Height-correlated Smith GGX shadowing-masking term. It never exceeds
/// either single-direction masking term, so using it keeps scattered energy
/// bounded by one.
pub fn smith_g2(cos_i: f32, cos_o: f32, roughness: f32) -> f32 {
    if cos_i <= 0.0 || cos_o <= 0.0 {
        return 0.0;
    }
    1.0 / (1.0 + smith_lambda(cos_i, roughness) + smith_lambda(cos_o, roughness))
}

/// Unpolarized dielectric Fresnel reflectance for incident cosine `cos_i` and
/// media indices `eta_a` (incident side) and `eta_b` (transmitted side).
pub fn fresnel_dielectric(cos_i: f32, eta_a: f32, eta_b: f32) -> f32 {
    if !finite(cos_i) || !finite(eta_a) || !finite(eta_b) || eta_a <= 0.0 || eta_b <= 0.0 {
        return 0.0;
    }
    let c = cos_i.clamp(0.0, 1.0);
    let eta = eta_b / eta_a;
    let sin2_t = (1.0 - c * c) / (eta * eta);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let rs = (c - eta * cos_t) / (c + eta * cos_t).max(1.0e-6);
    let rp = (eta * c - cos_t) / (eta * c + cos_t).max(1.0e-6);
    0.5 * (rs * rs + rp * rp)
}

/// Builds a deterministic orthonormal tangent frame whose z axis is `normal`.
pub fn tangent_frame(normal: [f32; 3]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    let n = if length > 1.0e-12 {
        [normal[0] / length, normal[1] / length, normal[2] / length]
    } else {
        [0.0, 0.0, 1.0]
    };
    let helper = if n[2].abs() < 0.999 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    // tangent = normalize(helper × n)
    let mut t = [
        helper[1] * n[2] - helper[2] * n[1],
        helper[2] * n[0] - helper[0] * n[2],
        helper[0] * n[1] - helper[1] * n[0],
    ];
    let t_length = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    if t_length > 1.0e-12 {
        t = [t[0] / t_length, t[1] / t_length, t[2] / t_length];
    } else {
        t = [1.0, 0.0, 0.0];
    }
    let b = [
        n[1] * t[2] - n[2] * t[1],
        n[2] * t[0] - n[0] * t[2],
        n[0] * t[1] - n[1] * t[0],
    ];
    (t, b, n)
}

/// Rotates a tangent-space direction into the frame of `normal`.
pub fn perturb_normal(normal: [f32; 3], local: [f32; 3]) -> [f32; 3] {
    let (t, b, n) = tangent_frame(normal);
    let mut result = [
        t[0] * local[0] + b[0] * local[1] + n[0] * local[2],
        t[1] * local[0] + b[1] * local[1] + n[1] * local[2],
        t[2] * local[0] + b[2] * local[1] + n[2] * local[2],
    ];
    let length = (result[0] * result[0] + result[1] * result[1] + result[2] * result[2]).sqrt();
    if length > 1.0e-12 {
        result = [result[0] / length, result[1] / length, result[2] / length];
    } else {
        result = n;
    }
    result
}

/// One deterministic GGX microfacet lobe in the local tangent frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoughMicrofacetLobe {
    /// Microfacet normal in tangent space (`x` tangent, `y` bitangent,
    /// `z` macro normal).
    pub local_normal: [f32; 3],
    /// Importance weight. All lobes of an interface share equal weight.
    pub weight: f32,
}

fn radical_inverse_2(mut index: u32) -> f32 {
    // Full 32-bit bit reversal so sequential Hammersley indices 0..N cover
    // the azimuth circle instead of collapsing near phi = 0.
    index = ((index >> 1) & 0x5555_5555) | ((index & 0x5555_5555) << 1);
    index = ((index >> 2) & 0x3333_3333) | ((index & 0x3333_3333) << 2);
    index = ((index >> 4) & 0x0f0f_0f0f) | ((index & 0x0f0f_0f0f) << 4);
    index = ((index >> 8) & 0x00ff_00ff) | ((index & 0x00ff_00ff) << 8);
    index = (index >> 16) | (index << 16);
    index as f32 * 2.328_306_4e-10
}

/// Returns the fixed deterministic GGX microfacet quadrature for a rough
/// interface. Smooth interfaces collapse to a single macro-normal lobe.
pub fn ggx_microfacet_lobes(roughness: f32) -> Vec<RoughMicrofacetLobe> {
    let r = roughness.clamp(0.0, 1.0);
    if r <= ROUGHNESS_EPSILON {
        return vec![RoughMicrofacetLobe {
            local_normal: [0.0, 0.0, 1.0],
            weight: 1.0,
        }];
    }
    (0..ROUGH_LOBE_COUNT)
        .map(|index| RoughMicrofacetLobe {
            local_normal: ggx_lobe_normal(r, index, ROUGH_LOBE_COUNT),
            weight: 1.0 / ROUGH_LOBE_COUNT as f32,
        })
        .collect()
}

/// Fixed tangent-space sampling coordinates of one GGX lobe.
///
/// The GPU code generator emits the same constants so runtime roughness only
/// scales `alpha` and never changes the low-discrepancy sample sequence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GgxLobeSampling {
    /// Hammersley radial coordinate in `(0, 1)`.
    pub u1: f32,
    /// Cosine of the azimuth angle in the tangent plane.
    pub cos_phi: f32,
    /// Sine of the azimuth angle in the tangent plane.
    pub sin_phi: f32,
}

/// Deterministic Hammersley coordinates for lobe `index` of `count` lobes.
///
/// `count` is restricted to [`ROUGH_LOBE_COUNTS`] (2, 4 or 8 for nontrivial
/// sampling). Using the same bit-reversed sequence and `(index + 0.5) / count`
/// radial coordinate keeps the azimuths symmetric for every supported count.
pub fn ggx_lobe_sampling(index: usize, count: usize) -> GgxLobeSampling {
    let count = count.clamp(1, ROUGH_LOBE_COUNT) as f32;
    let u1 = ((index as f32) + 0.5) / count;
    let u1 = u1.clamp(1.0e-6, 1.0 - 1.0e-6);
    let u2 = radical_inverse_2(index as u32);
    let phi = 2.0 * PI * u2;
    GgxLobeSampling {
        u1,
        cos_phi: phi.cos(),
        sin_phi: phi.sin(),
    }
}

/// Tangent-space GGX lobe normal for a runtime roughness and branch index.
///
/// Roughness at or below [`ROUGHNESS_EPSILON`] yields the macro normal
/// `[0, 0, 1]`. The WGSL generated by `directional_codegen` performs the same
/// arithmetic in the same order so CPU and GPU branch normals agree.
pub fn ggx_lobe_normal(roughness: f32, index: usize, count: usize) -> [f32; 3] {
    let r = roughness.clamp(0.0, 1.0);
    if count <= 1 || r <= ROUGHNESS_EPSILON {
        return [0.0, 0.0, 1.0];
    }
    let alpha = ggx_alpha(r).max(1.0e-4);
    let alpha2 = alpha * alpha;
    let sampling = ggx_lobe_sampling(index, count);
    let cos_theta = ((1.0 - sampling.u1) / (1.0 + (alpha2 - 1.0) * sampling.u1)).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    [
        sin_theta * sampling.cos_phi,
        sin_theta * sampling.sin_phi,
        cos_theta,
    ]
}

/// Minimum GGX alpha used by the OpenPBR anisotropy remap.
///
/// Identical to `prism_render_shading::gi::anisotropy::ndf::MIN_ALPHA`; the
/// material crate cannot depend on the shading crate, so the value is
/// duplicated and the two formulas are pinned against the same input table by
/// a test in the shading crate.
pub const ANISOTROPY_MIN_ALPHA: f32 = 1.0e-3;

/// Minimum `alpha_b / alpha_t` aspect ratio of the anisotropy remap.
pub const ANISOTROPY_MIN_ASPECT: f32 = 1.0e-4;

/// Isotropic GGX alpha for a perceptual roughness, matching the OpenPBR remap.
pub fn roughness_to_alpha(roughness: f32) -> f32 {
    let r = roughness.clamp(0.0, 1.0);
    (r * r).max(ANISOTROPY_MIN_ALPHA)
}

/// `alpha_b / alpha_t` aspect ratio for an anisotropy in `0..=1`.
pub fn anisotropy_aspect(anisotropy: f32) -> f32 {
    let a = anisotropy.clamp(0.0, 1.0);
    (1.0 - 0.9 * a).max(ANISOTROPY_MIN_ASPECT).sqrt()
}

/// Split one GGX alpha into the tangent (along) and bitangent (across) alphas.
///
/// This is the OpenPBR `anisotropy -> (alpha_t, alpha_b)` remap from
/// `prism_render_shading::gi::anisotropy::remap::anisotropy_to_alpha`,
/// re-implemented here with the identical formula.
pub fn anisotropy_to_alpha(roughness: f32, anisotropy: f32) -> (f32, f32) {
    let alpha = roughness_to_alpha(roughness);
    let aspect = anisotropy_aspect(anisotropy);
    (
        (alpha / aspect).max(ANISOTROPY_MIN_ALPHA),
        (alpha * aspect).max(ANISOTROPY_MIN_ALPHA),
    )
}

/// Anisotropic GGX parameters of one interface lobe.
///
/// `alpha_t` runs along the anisotropy axis (the tangent frame rotated by
/// `rotation` radians around the interface normal) and `alpha_b` across it.
/// An `anisotropy` of zero keeps `alpha_t == alpha_b` and every method
/// transparently delegates to the isotropic [`ggx_ndf`]/[`smith_g2`]/
/// [`ggx_lobe_normal`] routines so isotropic interfaces stay bit-identical.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterfaceAnisotropyGgx {
    /// Perceptual GGX roughness, clamped into `0..=1`.
    pub roughness: f32,
    /// Anisotropy in `0..=1`, clamped.
    pub anisotropy: f32,
    /// Rotation of the anisotropy axis around the interface normal, radians.
    pub rotation: f32,
    /// GGX alpha along the anisotropy axis.
    pub alpha_t: f32,
    /// GGX alpha across the anisotropy axis.
    pub alpha_b: f32,
}

impl InterfaceAnisotropyGgx {
    /// Build the lobe parameters, clamping anisotropy/roughness into `0..=1`.
    pub fn new(roughness: f32, anisotropy: f32, rotation: f32) -> Self {
        let roughness = if roughness.is_finite() {
            roughness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let anisotropy = if anisotropy.is_finite() {
            anisotropy.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let rotation = if rotation.is_finite() { rotation } else { 0.0 };
        let (alpha_t, alpha_b) = anisotropy_to_alpha(roughness, anisotropy);
        Self {
            roughness,
            anisotropy,
            rotation,
            alpha_t,
            alpha_b,
        }
    }

    /// `true` when the lobe is indistinguishable from isotropic GGX.
    pub fn is_isotropic(&self) -> bool {
        self.anisotropy == 0.0
    }

    /// Equivalent isotropic roughness for the shared, non-anisotropic
    /// integrals (branch weights, lobe table, multiple scattering).
    ///
    /// `sqrt(alpha_t * alpha_b)` is the geometric-mean alpha, so this is the
    /// perceptual roughness whose isotropic lobe carries the same mean slope.
    pub fn equivalent_isotropic_roughness(&self) -> f32 {
        (self.alpha_t * self.alpha_b).sqrt().sqrt()
    }

    /// Rotate a tangent-space direction into the anisotropy axes
    /// `(along, across, normal)`.
    fn to_axes(&self, local: [f32; 3]) -> [f32; 3] {
        if self.rotation == 0.0 {
            return local;
        }
        let (sin_r, cos_r) = self.rotation.sin_cos();
        [
            local[0] * cos_r + local[1] * sin_r,
            -local[0] * sin_r + local[1] * cos_r,
            local[2],
        ]
    }

    /// Anisotropic GGX normal distribution for a tangent-space half vector.
    pub fn ndf(&self, local_h: [f32; 3]) -> f32 {
        if self.is_isotropic() {
            return ggx_ndf(local_h[2], self.roughness);
        }
        if !(local_h[2].is_finite() && local_h[0].is_finite() && local_h[1].is_finite())
            || local_h[2] <= 0.0
        {
            return 0.0;
        }
        let h = self.to_axes(local_h);
        let n = local_h[2].min(1.0);
        let at = self.alpha_t.max(1.0e-4);
        let ab = self.alpha_b.max(1.0e-4);
        let along = h[0] / at;
        let across = h[1] / ab;
        let denominator = along * along + across * across + n * n;
        let scale = PI * at * ab * denominator * denominator;
        if scale <= 1.0e-8 || !scale.is_finite() {
            return 0.0;
        }
        (1.0 / scale).max(0.0)
    }

    /// Height-correlated Smith `G2` for tangent-space view/light directions.
    pub fn smith_g2(&self, local_v: [f32; 3], local_l: [f32; 3]) -> f32 {
        if self.is_isotropic() {
            return smith_g2(local_v[2], local_l[2], self.roughness);
        }
        if local_v[2] <= 0.0 || local_l[2] <= 0.0 {
            return 0.0;
        }
        let v = self.to_axes(local_v);
        let l = self.to_axes(local_l);
        // Sum the Smith lambdas before the reciprocal so the height-correlated
        // `G2` is bit-exactly symmetric in its two directions.
        let lambdas = self.lambda(v) + self.lambda(l);
        1.0 / (1.0 + lambdas)
    }

    /// Smith lambda of one direction in the anisotropy axes.
    fn lambda(&self, axis: [f32; 3]) -> f32 {
        let n = axis[2];
        if n <= 1.0e-6 || !n.is_finite() {
            return 1.0e6;
        }
        let at = self.alpha_t.max(1.0e-4);
        let ab = self.alpha_b.max(1.0e-4);
        let along = at * axis[0];
        let across = ab * axis[1];
        let tangent = (along * along + across * across) / (n * n);
        0.5 * ((1.0 + tangent).max(0.0).sqrt() - 1.0)
    }

    /// Tangent-space anisotropic lobe normal for a branch index.
    ///
    /// Uses the same deterministic lobe coordinates as [`ggx_lobe_normal`]
    /// (`u1` for the polar angle, the bit-reversed azimuth for `u2`) mapped
    /// through the anisotropic GGX slope distribution, then rotated by
    /// `rotation`. With `anisotropy == 0` this delegates to
    /// [`ggx_lobe_normal`], which is bit-exact for every index.
    pub fn lobe_normal(&self, index: usize, count: usize) -> [f32; 3] {
        if self.is_isotropic() || self.alpha_t == self.alpha_b {
            return ggx_lobe_normal(self.roughness, index, count);
        }
        if count <= 1 || self.roughness <= ROUGHNESS_EPSILON {
            return [0.0, 0.0, 1.0];
        }
        let sampling = ggx_lobe_sampling(index, count);
        let tan_theta = (sampling.u1 / (1.0 - sampling.u1)).max(0.0).sqrt();
        let along = self.alpha_t.max(1.0e-4) * tan_theta * sampling.cos_phi;
        let across = self.alpha_b.max(1.0e-4) * tan_theta * sampling.sin_phi;
        let inverse = 1.0 / (1.0 + along * along + across * across).sqrt();
        if !inverse.is_finite() || inverse <= 0.0 {
            return [0.0, 0.0, 1.0];
        }
        let x = along * inverse;
        let y = across * inverse;
        let z = inverse;
        if self.rotation == 0.0 {
            return [x, y, z];
        }
        let (sin_r, cos_r) = self.rotation.sin_cos();
        [x * cos_r - y * sin_r, x * sin_r + y * cos_r, z]
    }
}

/// Branch selected by an interface scattering sample.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScatterBranch {
    /// Reflected back into the incident medium.
    Reflection,
    /// Transmitted into the opposite medium.
    Transmission,
}

/// One deterministic scattering result for a directional incident beam.
///
/// `cosine` is the magnitude of the direction cosine in the propagation
/// hemisphere (upward for reflection, downward for transmission).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterfaceScatterSample {
    /// Magnitude of the output direction cosine.
    pub cosine: f32,
    /// Fraction of incident flux carried by this sample. Reflection and
    /// transmission weights of all samples of one incident direction sum to
    /// at most one.
    pub weight: f32,
    /// Whether the sample reflected or transmitted.
    pub branch: ScatterBranch,
}

fn refract_travel(incident: [f32; 3], normal: [f32; 3], eta: f32) -> Option<[f32; 3]> {
    let cos_i = -(incident[0] * normal[0] + incident[1] * normal[1] + incident[2] * normal[2]);
    if cos_i <= 0.0 {
        return None;
    }
    let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
    if k < 0.0 {
        return None;
    }
    let cos_t = k.sqrt();
    let factor = eta * cos_i - cos_t;
    Some([
        eta * incident[0] + factor * normal[0],
        eta * incident[1] + factor * normal[1],
        eta * incident[2] + factor * normal[2],
    ])
}

/// Deterministic microfacet scattering of a collimated beam incident from the
/// `+z` side of a flat interface. The incident travel direction lies in the
/// x-z plane and points downward with cosine `incident_cosine`.
///
/// The GGX quadrant samples `h` from the NDF-proportional density
/// `p_h(h) = D(h) (n·h)`, so the single-scatter estimator for a reflection
/// sample is `F(h) G2(h) (w_i·h) / ((w_i·n) (n·h))` and the corresponding
/// transmission sample uses `(1 - F(h))` with the same angular/masking
/// overlap. Those raw weights are computed below (`geometry = wi·h / (mu h.z)`,
/// multiplied by Fresnel and height-correlated Smith `G2`).
///
/// Single-scatter GGX loses energy for tilted/back-facing microfacets; the
/// bounded real-time approximation redistributes that loss by normalizing the
/// valid raw reflection+transmission weights to one (a white-furnace
/// conservation factor). For a lossless dielectric the reflection+transmission
/// sum is therefore 1 at every roughness and index ratio, while in the smooth
/// limit the formula reduces exactly to `F` and `1 - F` at the macro cosine.
/// The final normalization is a hard partition of unity, never a clamp that
/// hides over-energy. Absorbing media are not represented by this single
/// lossless interface helper (the layer stack applies absorption per gap).
pub fn scatter_interface(
    incident_cosine: f32,
    eta_a: f32,
    eta_b: f32,
    roughness: f32,
    sample_count: usize,
) -> Vec<InterfaceScatterSample> {
    let mu = incident_cosine.clamp(1.0e-5, 1.0);
    let eta_a = eta_a.max(1.0e-6);
    let eta_b = eta_b.max(1.0e-6);
    let roughness = if finite(roughness) {
        roughness.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let count = sample_count.clamp(1, 4096);
    let smooth = roughness <= 1.0e-6;
    let alpha = ggx_alpha(roughness).max(1.0e-4);
    let alpha2 = alpha * alpha;
    let eta = eta_a / eta_b;
    let sin_i = (1.0 - mu * mu).max(0.0).sqrt();
    let incident = [sin_i, 0.0, -mu];
    let wi = [-sin_i, 0.0, mu];
    let mut out = Vec::with_capacity(count * 2);
    let mut raw = Vec::with_capacity(count * 2);
    for index in 0..count {
        let h = if smooth {
            [0.0, 0.0, 1.0]
        } else {
            let u1 = ((index as f32) + 0.5) / count as f32;
            let u2 = radical_inverse_2(index as u32);
            let u1 = u1.clamp(1.0e-6, 1.0 - 1.0e-6);
            let cos_theta = ((1.0 - u1) / (1.0 + (alpha2 - 1.0) * u1)).sqrt();
            let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
            let phi = 2.0 * PI * u2;
            [sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta]
        };
        let cos_ih = wi[0] * h[0] + wi[1] * h[1] + wi[2] * h[2];
        if cos_ih <= 0.0 || h[2] <= 1.0e-6 {
            continue;
        }
        let fresnel = fresnel_dielectric(cos_ih, eta_a, eta_b);
        let geometry = cos_ih / (mu * h[2]).max(1.0e-8);
        // Reflection: outgoing away direction.
        let wo = [
            2.0 * cos_ih * h[0] - wi[0],
            2.0 * cos_ih * h[1] - wi[1],
            2.0 * cos_ih * h[2] - wi[2],
        ];
        if wo[2] > 0.0 {
            let g2 = smith_g2(mu, wo[2].min(1.0), roughness);
            let reflection_weight = fresnel * g2 * geometry;
            if reflection_weight > 0.0 {
                raw.push(InterfaceScatterSample {
                    cosine: wo[2].min(1.0),
                    weight: reflection_weight,
                    branch: ScatterBranch::Reflection,
                });
            }
        }
        if let Some(transmitted) = refract_travel(incident, h, eta) {
            let cos_t = -transmitted[2];
            if cos_t > 0.0 {
                let g2 = smith_g2(mu, cos_t.min(1.0), roughness);
                let weight = (1.0 - fresnel) * g2 * geometry;
                if weight > 0.0 {
                    raw.push(InterfaceScatterSample {
                        cosine: cos_t.min(1.0),
                        weight,
                        branch: ScatterBranch::Transmission,
                    });
                }
            }
        }
    }
    let sum: f32 = raw.iter().map(|sample| sample.weight).sum();
    if !(sum > 0.0) || !sum.is_finite() {
        return out;
    }
    // Partition of unity: renormalize the single-scatter quadrature by the
    // total valid GGX overlap. Fresnel already split raw energy between
    // reflection and transmission, so this only compensates geometric masking
    // loss; it cannot invent energy above the incident flux.
    let mut total = 0.0f32;
    for mut sample in raw {
        sample.weight /= sum;
        total += sample.weight;
        out.push(sample);
    }
    // Guard against last-ulp rounding above one so the helper exposes a strict
    // upper bound without relying on a per-branch clamp.
    if total > 1.0 {
        let scale = 1.0 / total;
        for sample in &mut out {
            sample.weight *= scale;
        }
    }
    out
}

/// One planar interface of a homogeneous layer stack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StackInterface {
    /// Refractive index above the interface.
    pub eta_a: f32,
    /// Refractive index below the interface.
    pub eta_b: f32,
    /// GGX roughness of the interface in `[0, 1]`.
    pub roughness: f32,
}

/// Homogeneous medium between two stack boundaries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StackGap {
    /// Per-channel absorption coefficient.
    pub absorption: [f32; 3],
    /// Geometric thickness.
    pub thickness: f32,
}

impl StackGap {
    /// Lossless zero-thickness gap.
    pub const VACUUM: Self = Self {
        absorption: [0.0; 3],
        thickness: 0.0,
    };
}

/// Failure of layer-stack admission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StackError {
    /// No interfaces were supplied.
    EmptyStack,
    /// `gaps` must contain `interfaces.len() + 1` entries.
    InvalidGapCount,
    /// An interface index or roughness is invalid.
    InvalidInterface,
    /// A gap absorption or thickness is invalid.
    InvalidGap,
    /// Incident cosine or bottom albedo is invalid.
    InvalidInput,
}

/// Result of the bounded layer-stack multiple-scattering solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerStackResult {
    /// Total reflectance including all summed scattering orders.
    pub reflectance: [f32; 3],
    /// Total transmittance through the bottom boundary.
    pub transmittance: [f32; 3],
    /// Reflectance of the single-interaction path only.
    pub single_reflectance: [f32; 3],
    /// Direct transmission of the single-interaction path only.
    pub single_transmittance: [f32; 3],
    /// Flux still in flight after the capped scattering order.
    pub residual: [f32; 3],
    /// Number of scattering-order iterations that were actually executed.
    pub scattering_orders: usize,
}

struct DirectionGrid {
    mu: Vec<f32>,
    diffuse: Vec<f32>,
}

impl DirectionGrid {
    fn new(count: usize) -> Self {
        let count = count.max(2);
        let mu_min = 0.05f32;
        let mut mu = Vec::with_capacity(count);
        for index in 0..count {
            let t = index as f32 / (count - 1) as f32;
            mu.push(1.0 - t * (1.0 - mu_min));
        }
        let mut raw = Vec::with_capacity(count);
        for index in 0..count {
            let left = if index == 0 {
                0.0
            } else {
                0.5 * (mu[index - 1] - mu[index])
            };
            let right = if index + 1 == count {
                0.0
            } else {
                0.5 * (mu[index] - mu[index + 1])
            };
            raw.push((mu[index] * (left + right)).max(0.0));
        }
        let sum: f32 = raw.iter().sum();
        if sum > 0.0 {
            for weight in &mut raw {
                *weight /= sum;
            }
        }
        Self { mu, diffuse: raw }
    }

    fn splat(&self, cosine: f32, weight: f32, out: &mut [f32]) {
        if weight <= 0.0 || !finite(cosine) {
            return;
        }
        let count = self.mu.len();
        let c = cosine.clamp(self.mu[count - 1], self.mu[0]);
        if c >= self.mu[0] {
            out[0] += weight;
            return;
        }
        if c <= self.mu[count - 1] {
            out[count - 1] += weight;
            return;
        }
        for index in 0..count - 1 {
            let high = self.mu[index];
            let low = self.mu[index + 1];
            if c <= high && c >= low {
                let span = (high - low).max(1.0e-8);
                let t = (high - c) / span;
                out[index] += weight * (1.0 - t);
                out[index + 1] += weight * t;
                return;
            }
        }
        out[count - 1] += weight;
    }
}

struct InterfaceOperator {
    // Column-major: matrix[input * count + output]
    r_top: Vec<f32>,
    t_top: Vec<f32>,
    r_bottom: Vec<f32>,
    t_bottom: Vec<f32>,
}

impl InterfaceOperator {
    fn build(grid: &DirectionGrid, interface: &StackInterface) -> Self {
        let count = grid.mu.len();
        let mut r_top = vec![0.0; count * count];
        let mut t_top = vec![0.0; count * count];
        let mut r_bottom = vec![0.0; count * count];
        let mut t_bottom = vec![0.0; count * count];
        for input in 0..count {
            let samples = scatter_interface(
                grid.mu[input],
                interface.eta_a,
                interface.eta_b,
                interface.roughness,
                STACK_MICROFACET_SAMPLES,
            );
            for sample in samples {
                match sample.branch {
                    ScatterBranch::Reflection => grid.splat(
                        sample.cosine,
                        sample.weight,
                        &mut r_top[input * count..(input + 1) * count],
                    ),
                    ScatterBranch::Transmission => grid.splat(
                        sample.cosine,
                        sample.weight,
                        &mut t_top[input * count..(input + 1) * count],
                    ),
                }
            }
            let samples = scatter_interface(
                grid.mu[input],
                interface.eta_b,
                interface.eta_a,
                interface.roughness,
                STACK_MICROFACET_SAMPLES,
            );
            for sample in samples {
                match sample.branch {
                    ScatterBranch::Reflection => grid.splat(
                        sample.cosine,
                        sample.weight,
                        &mut r_bottom[input * count..(input + 1) * count],
                    ),
                    ScatterBranch::Transmission => grid.splat(
                        sample.cosine,
                        sample.weight,
                        &mut t_bottom[input * count..(input + 1) * count],
                    ),
                }
            }
        }
        Self {
            r_top,
            t_top,
            r_bottom,
            t_bottom,
        }
    }
}

fn apply(matrix: &[f32], input: &[[f32; 3]], output: &mut [[f32; 3]]) {
    let count = input.len();
    for source in 0..count {
        let flux = input[source];
        if flux[0] == 0.0 && flux[1] == 0.0 && flux[2] == 0.0 {
            continue;
        }
        let column = &matrix[source * count..(source + 1) * count];
        for target in 0..count {
            let weight = column[target];
            if weight != 0.0 {
                output[target][0] += weight * flux[0];
                output[target][1] += weight * flux[1];
                output[target][2] += weight * flux[2];
            }
        }
    }
}

fn attenuate(
    distribution: &mut [[f32; 3]],
    absorption: [f32; 3],
    thickness: f32,
    grid: &DirectionGrid,
) {
    if absorption == [0.0; 3] || thickness == 0.0 {
        return;
    }
    for (index, value) in distribution.iter_mut().enumerate() {
        let cosine = grid.mu[index].max(1.0e-4);
        let depth = thickness / cosine;
        for channel in 0..3 {
            value[channel] *= (-absorption[channel] * depth).exp();
        }
    }
}

fn total(distribution: &[[f32; 3]]) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    for value in distribution {
        sum[0] += value[0];
        sum[1] += value[1];
        sum[2] += value[2];
    }
    sum
}

fn diffuse_reflection(
    incident: &[[f32; 3]],
    albedo: [f32; 3],
    grid: &DirectionGrid,
) -> Vec<[f32; 3]> {
    let flux = total(incident);
    let mut out = vec![[0.0f32; 3]; grid.mu.len()];
    for (index, weight) in grid.diffuse.iter().enumerate() {
        for channel in 0..3 {
            out[index][channel] = flux[channel] * albedo[channel] * *weight;
        }
    }
    out
}

fn add_assign(target: &mut [[f32; 3]], source: &[[f32; 3]]) {
    for (target, source) in target.iter_mut().zip(source) {
        target[0] += source[0];
        target[1] += source[1];
        target[2] += source[2];
    }
}

/// Evaluates reflectance and transmittance of a planar stack of rough
/// interfaces with a bounded Neumann sum over multiple interlayer bounces.
///
/// `gaps` has one entry per boundary: `gaps[0]` is ignored (the incident
/// medium above the first interface), `gaps[i]` lies between interface `i - 1`
/// and `i`, and `gaps[last]` lies below the last interface. The bottom
/// boundary splits arriving flux into a diffuse reflection with
/// `bottom_albedo` and a transmitted exit with `1 - bottom_albedo`.
///
/// The solve sums the direct path and then propagates all reflected flux for
/// `max_order` iterations. Every operator column and every boundary split is
/// substochastic, so `reflectance + transmittance + residual <= 1` holds per
/// channel for every roughness and stack depth.
pub fn evaluate_layer_stack(
    interfaces: &[StackInterface],
    gaps: &[StackGap],
    bottom_albedo: [f32; 3],
    incident_cosine: f32,
    max_order: usize,
) -> Result<LayerStackResult, StackError> {
    if interfaces.is_empty() {
        return Err(StackError::EmptyStack);
    }
    if gaps.len() != interfaces.len() + 1 {
        return Err(StackError::InvalidGapCount);
    }
    for interface in interfaces {
        if !finite(interface.eta_a)
            || !finite(interface.eta_b)
            || interface.eta_a <= 0.0
            || interface.eta_b <= 0.0
            || !finite(interface.roughness)
            || !(0.0..=1.0).contains(&interface.roughness)
        {
            return Err(StackError::InvalidInterface);
        }
    }
    for gap in gaps {
        if !finite(gap.thickness)
            || gap.thickness < 0.0
            || gap.absorption.iter().any(|c| !finite(*c) || *c < 0.0)
        {
            return Err(StackError::InvalidGap);
        }
    }
    if !finite(incident_cosine)
        || incident_cosine <= 0.0
        || incident_cosine > 1.0
        || bottom_albedo
            .iter()
            .any(|c| !finite(*c) || !(0.0..=1.0).contains(c))
    {
        return Err(StackError::InvalidInput);
    }

    let interface_count = interfaces.len();
    let grid = DirectionGrid::new(STACK_DIRECTION_COUNT);
    let count = grid.mu.len();
    let operators: Vec<InterfaceOperator> = interfaces
        .iter()
        .map(|interface| InterfaceOperator::build(&grid, interface))
        .collect();

    let mut result = LayerStackResult {
        reflectance: [0.0; 3],
        transmittance: [0.0; 3],
        single_reflectance: [0.0; 3],
        single_transmittance: [0.0; 3],
        residual: [0.0; 3],
        scattering_orders: 0,
    };

    // Exact first interaction at the top interface.
    let first = scatter_interface(
        incident_cosine,
        interfaces[0].eta_a,
        interfaces[0].eta_b,
        interfaces[0].roughness,
        STACK_MICROFACET_SAMPLES,
    );
    let mut downward_after_first = vec![[0.0f32; 3]; count];
    let mut first_reflection = 0.0f32;
    for sample in first {
        match sample.branch {
            ScatterBranch::Reflection => first_reflection += sample.weight,
            ScatterBranch::Transmission => {
                let mut column = vec![0.0f32; count];
                grid.splat(sample.cosine, sample.weight, &mut column);
                for (index, value) in column.into_iter().enumerate() {
                    downward_after_first[index][0] += value;
                    downward_after_first[index][1] += value;
                    downward_after_first[index][2] += value;
                }
            }
        }
    }
    result.reflectance = [first_reflection; 3];
    result.single_reflectance = [first_reflection; 3];

    // Uninterrupted downward pass: every interface only transmits; every
    // reflected branch becomes an initial upward state for the bounce sum.
    let mut up_current = vec![vec![[0.0f32; 3]; count]; interface_count];
    let mut distribution = downward_after_first;
    for g in 1..interface_count {
        attenuate(&mut distribution, gaps[g].absorption, gaps[g].thickness, &grid);
        let mut reflected = vec![[0.0f32; 3]; count];
        apply(&operators[g].r_top, &distribution, &mut reflected);
        attenuate(&mut reflected, gaps[g].absorption, gaps[g].thickness, &grid);
        add_assign(&mut up_current[g - 1], &reflected);
        let mut transmitted = vec![[0.0f32; 3]; count];
        apply(&operators[g].t_top, &distribution, &mut transmitted);
        distribution = transmitted;
    }
    attenuate(
        &mut distribution,
        gaps[interface_count].absorption,
        gaps[interface_count].thickness,
        &grid,
    );
    let bottom_direct = total(&distribution);
    for channel in 0..3 {
        result.single_transmittance[channel] =
            bottom_direct[channel] * (1.0 - bottom_albedo[channel]);
        result.transmittance[channel] = result.single_transmittance[channel];
    }
    // Bottom diffuse reflection of the direct path enters the first upward
    // state through the bottom gap.
    let mut bottom_reflection = diffuse_reflection(&distribution, bottom_albedo, &grid);
    attenuate(
        &mut bottom_reflection,
        gaps[interface_count].absorption,
        gaps[interface_count].thickness,
        &grid,
    );
    add_assign(&mut up_current[interface_count - 1], &bottom_reflection);

    let mut down_current = vec![vec![[0.0f32; 3]; count]; interface_count];
    let mut steps = 0usize;
    for _ in 0..max_order {
        let mut up_next = vec![vec![[0.0f32; 3]; count]; interface_count];
        let mut down_next = vec![vec![[0.0f32; 3]; count]; interface_count];
        let mut any = false;

        for g in 0..interface_count {
            if up_current[g].iter().all(|v| v == &[0.0; 3]) {
                continue;
            }
            any = true;
            // Transmit upward through the interface.
            let mut transmitted = vec![[0.0f32; 3]; count];
            apply(&operators[g].t_bottom, &up_current[g], &mut transmitted);
            if g == 0 {
                let flux = total(&transmitted);
                for channel in 0..3 {
                    result.reflectance[channel] += flux[channel];
                }
            } else {
                attenuate(&mut transmitted, gaps[g].absorption, gaps[g].thickness, &grid);
                add_assign(&mut up_next[g - 1], &transmitted);
            }
            // Reflect downward.
            let mut reflected = vec![[0.0f32; 3]; count];
            apply(&operators[g].r_bottom, &up_current[g], &mut reflected);
            if g == interface_count - 1 {
                attenuate(
                    &mut reflected,
                    gaps[interface_count].absorption,
                    gaps[interface_count].thickness,
                    &grid,
                );
                let flux = total(&reflected);
                for channel in 0..3 {
                    result.transmittance[channel] += flux[channel] * (1.0 - bottom_albedo[channel]);
                }
                let mut forward = diffuse_reflection(&reflected, bottom_albedo, &grid);
                attenuate(
                    &mut forward,
                    gaps[interface_count].absorption,
                    gaps[interface_count].thickness,
                    &grid,
                );
                add_assign(&mut up_next[interface_count - 1], &forward);
            } else {
                attenuate(&mut reflected, gaps[g + 1].absorption, gaps[g + 1].thickness, &grid);
                add_assign(&mut down_next[g + 1], &reflected);
            }
        }

        for g in 1..interface_count {
            if down_current[g].iter().all(|v| v == &[0.0; 3]) {
                continue;
            }
            any = true;
            let mut reflected = vec![[0.0f32; 3]; count];
            apply(&operators[g].r_top, &down_current[g], &mut reflected);
            attenuate(&mut reflected, gaps[g].absorption, gaps[g].thickness, &grid);
            add_assign(&mut up_next[g - 1], &reflected);
            let mut transmitted = vec![[0.0f32; 3]; count];
            apply(&operators[g].t_top, &down_current[g], &mut transmitted);
            if g == interface_count - 1 {
                attenuate(
                    &mut transmitted,
                    gaps[interface_count].absorption,
                    gaps[interface_count].thickness,
                    &grid,
                );
                let flux = total(&transmitted);
                for channel in 0..3 {
                    result.transmittance[channel] +=
                        flux[channel] * (1.0 - bottom_albedo[channel]);
                }
                let mut forward = diffuse_reflection(&transmitted, bottom_albedo, &grid);
                attenuate(
                    &mut forward,
                    gaps[interface_count].absorption,
                    gaps[interface_count].thickness,
                    &grid,
                );
                add_assign(&mut up_next[interface_count - 1], &forward);
            } else {
                attenuate(
                    &mut transmitted,
                    gaps[g + 1].absorption,
                    gaps[g + 1].thickness,
                    &grid,
                );
                add_assign(&mut down_next[g + 1], &transmitted);
            }
        }

        up_current = up_next;
        down_current = down_next;
        steps += 1;
        if !any {
            break;
        }
    }
    result.scattering_orders = steps;
    let mut residual = [0.0f32; 3];
    for distribution in up_current.iter().chain(down_current.iter()) {
        let flux = total(distribution);
        residual[0] += flux[0];
        residual[1] += flux[1];
        residual[2] += flux[2];
    }
    result.residual = residual;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scatter_weight(samples: &[InterfaceScatterSample]) -> f32 {
        samples.iter().map(|sample| sample.weight).sum()
    }

    fn weighted_cosine_spread(samples: &[InterfaceScatterSample], center: f32) -> f32 {
        let total = scatter_weight(samples);
        if total <= 0.0 {
            return 0.0;
        }
        samples
            .iter()
            .map(|sample| sample.weight * (sample.cosine - center).abs())
            .sum::<f32>()
            / total
    }

    #[test]
    fn scatter_white_furnace_is_bounded() {
        for &cosine in &[0.15f32, 0.35, 0.7, 1.0] {
            for &roughness in &[0.0f32, 0.1, 0.35, 0.65, 1.0] {
                for &(eta_a, eta_b) in &[(1.0f32, 1.0f32), (1.0, 1.5), (1.0, 4.0), (1.5, 1.0)] {
                    let samples = scatter_interface(cosine, eta_a, eta_b, roughness, 64);
                    let total = scatter_weight(&samples);
                    assert!(
                        total.is_finite() && total <= 1.0 + 1.0e-5,
                        "eta={eta_a}/{eta_b} r={roughness} mu={cosine} total={total}"
                    );
                    assert!(
                        (total - 1.0).abs() <= 2.0e-5,
                        "lossless dielectric white furnace must close: eta={eta_a}/{eta_b} r={roughness} mu={cosine} total={total}"
                    );
                    assert!(samples.iter().all(|s| s.weight >= 0.0 && s.weight.is_finite()));
                }
            }
        }
    }

    #[test]
    fn smooth_scatter_matches_analytic_fresnel_reflectance_and_transmittance() {
        for &cosine in &[0.2f32, 0.5, 0.8, 1.0] {
            for &(eta_a, eta_b) in &[(1.0f32, 1.5f32), (1.0, 4.0), (1.5, 1.0)] {
                let samples = scatter_interface(cosine, eta_a, eta_b, 0.0, 32);
                let reflected: f32 = samples
                    .iter()
                    .filter(|s| s.branch == ScatterBranch::Reflection)
                    .map(|s| s.weight)
                    .sum();
                let transmitted: f32 = samples
                    .iter()
                    .filter(|s| s.branch == ScatterBranch::Transmission)
                    .map(|s| s.weight)
                    .sum();
                let expected_reflection = fresnel_dielectric(cosine, eta_a, eta_b);
                assert!(
                    (reflected - expected_reflection).abs() < 2.0e-5,
                    "R mismatch eta={eta_a}/{eta_b} mu={cosine}: {reflected} vs {expected_reflection}"
                );
                assert!(
                    (reflected + transmitted - 1.0).abs() < 2.0e-5,
                    "R+T mismatch: {reflected}+{transmitted}"
                );
            }
        }
    }

    #[test]
    fn roughness_widens_interface_scattering() {
        let incident_cosine = 0.6f32;
        let smooth = scatter_interface(incident_cosine, 1.0, 2.0, 0.02, 256);
        let medium = scatter_interface(incident_cosine, 1.0, 2.0, 0.35, 256);
        let rough = scatter_interface(incident_cosine, 1.0, 2.0, 0.85, 256);
        let smooth_reflection: Vec<_> = smooth
            .iter()
            .copied()
            .filter(|s| s.branch == ScatterBranch::Reflection)
            .collect();
        let medium_reflection: Vec<_> = medium
            .iter()
            .copied()
            .filter(|s| s.branch == ScatterBranch::Reflection)
            .collect();
        let rough_reflection: Vec<_> = rough
            .iter()
            .copied()
            .filter(|s| s.branch == ScatterBranch::Reflection)
            .collect();
        let smooth_spread =
            weighted_cosine_spread(&smooth_reflection, incident_cosine);
        let medium_spread =
            weighted_cosine_spread(&medium_reflection, incident_cosine);
        let rough_spread = weighted_cosine_spread(&rough_reflection, incident_cosine);
        assert!(
            smooth_spread < medium_spread && medium_spread < rough_spread,
            "spreads should grow with roughness: {smooth_spread} {medium_spread} {rough_spread}"
        );
        assert!(
            rough_spread > medium_spread * 1.2,
            "roughness widening should be significant: {medium_spread} {rough_spread}"
        );
        // The transmitted distribution must also stay energy bounded at high
        // roughness.
        for samples in [&smooth, &medium, &rough] {
            assert!(scatter_weight(samples) <= 1.0 + 2.0e-4);
        }
    }

    #[test]
    fn stack_white_furnace_and_orders_are_bounded() {
        let interfaces = [
            StackInterface {
                eta_a: 1.0,
                eta_b: 1.5,
                roughness: 0.4,
            },
            StackInterface {
                eta_a: 1.5,
                eta_b: 1.0,
                roughness: 0.2,
            },
        ];
        let gaps = [StackGap::VACUUM, StackGap::VACUUM, StackGap::VACUUM];
        for &order in &[1usize, 2, 8, 32] {
            for &albedo in &[0.0f32, 0.5, 1.0] {
                let result = evaluate_layer_stack(
                    &interfaces,
                    &gaps,
                    [albedo; 3],
                    0.65,
                    order,
                )
                .unwrap();
                for channel in 0..3 {
                    let total =
                        result.reflectance[channel] + result.transmittance[channel] + result.residual[channel];
                    assert!(
                        total.is_finite() && total <= 1.0 + 2.0e-3,
                        "order={order} albedo={albedo} channel={channel} total={total}"
                    );
                    assert!(result.reflectance[channel] >= 0.0);
                    assert!(result.transmittance[channel] >= 0.0);
                }
            }
        }
    }

    #[test]
    fn smooth_slab_matches_analytic_multiple_reflection() {
        // Independent closed-form incoherent slab reference for normal
        // incidence: a single smooth interface has Fresnel reflectance R0, and
        // summing all internal bounces gives R = 2R0 / (1 + R0),
        // T = (1 - R0) / (1 + R0).
        let eta = 4.0f32;
        let r0 = ((eta - 1.0) / (eta + 1.0)).powi(2);
        let expected_r = 2.0 * r0 / (1.0 + r0);
        let expected_t = (1.0 - r0) / (1.0 + r0);
        let interfaces = [
            StackInterface {
                eta_a: 1.0,
                eta_b: eta,
                roughness: 0.0,
            },
            StackInterface {
                eta_a: eta,
                eta_b: 1.0,
                roughness: 0.0,
            },
        ];
        let gaps = [StackGap::VACUUM, StackGap::VACUUM, StackGap::VACUUM];
        let result = evaluate_layer_stack(&interfaces, &gaps, [0.0; 3], 1.0, 64).unwrap();
        let err_multiple = (result.reflectance[0] - expected_r).abs();
        let single_err = (result.single_reflectance[0] - expected_r).abs();
        assert!(
            err_multiple < single_err * 0.5 && err_multiple < 0.03,
            "multiple {} single {} expected {} err_multiple {} err_single {}",
            result.reflectance[0],
            result.single_reflectance[0],
            expected_r,
            err_multiple,
            single_err
        );
        let t_err_multiple = (result.transmittance[0] - expected_t).abs();
        let t_err_single = (result.single_transmittance[0] - expected_t).abs();
        assert!(
            t_err_multiple < t_err_single && t_err_multiple < 0.03,
            "T multiple {} single {} expected {}",
            result.transmittance[0],
            result.single_transmittance[0],
            expected_t
        );
        assert!(result.scattering_orders >= 2);
        let energy = result.reflectance[0] + result.transmittance[0] + result.residual[0];
        assert!(energy <= 1.0 + 2.0e-3, "energy={energy}");
    }

    #[test]
    fn anisotropy_remap_matches_openpbr_table() {
        // Pinned against `prism_render_shading::gi::anisotropy::remap`; the
        // shading crate re-checks both formulas against this same table.
        let cases = [
            (0.0_f32, 0.0_f32),
            (0.0, 1.0),
            (0.05, 0.0),
            (0.05, 0.9),
            (0.1, 0.3),
            (0.5, 0.0),
            (0.5, 0.5),
            (1.0, 1.0),
        ];
        for (roughness, anisotropy) in cases {
            let alpha = (roughness.clamp(0.0, 1.0).powi(2)).max(1.0e-3);
            let aspect = (1.0 - 0.9 * anisotropy.clamp(0.0, 1.0))
                .max(1.0e-4)
                .sqrt();
            let expected = ((alpha / aspect).max(1.0e-3), (alpha * aspect).max(1.0e-3));
            let actual = anisotropy_to_alpha(roughness, anisotropy);
            assert_eq!(
                (actual.0.to_bits(), actual.1.to_bits()),
                (expected.0.to_bits(), expected.1.to_bits()),
                "roughness={roughness} anisotropy={anisotropy}"
            );
            assert!(actual.0 >= actual.1, "alpha_t must be the long axis");
        }
        assert_eq!(roughness_to_alpha(0.0), 1.0e-3);
        assert_eq!(anisotropy_aspect(0.0), 1.0);
    }

    #[test]
    fn isotropic_anisotropic_lobe_normals_are_bit_identical() {
        for roughness in [0.0_f32, 1.0e-8, 0.05, 0.1, 0.35, 0.6, 0.9, 1.0] {
            let ggx = InterfaceAnisotropyGgx::new(roughness, 0.0, 0.0);
            assert!(ggx.is_isotropic());
            for count in [1_usize, 2, 4, 8] {
                for index in 0..count {
                    let expected = ggx_lobe_normal(roughness, index, count);
                    let actual = ggx.lobe_normal(index, count);
                    assert_eq!(
                        (actual[0].to_bits(), actual[1].to_bits(), actual[2].to_bits()),
                        (expected[0].to_bits(), expected[1].to_bits(), expected[2].to_bits()),
                        "roughness={roughness} count={count} index={index}"
                    );
                }
            }
            // The isotropic NDF/Smith twins are delegated too.
            let half = [0.0, 0.0, 1.0];
            assert_eq!(
                ggx.ndf(half).to_bits(),
                ggx_ndf(1.0, roughness).to_bits()
            );
            assert_eq!(
                ggx.smith_g2(half, half).to_bits(),
                smith_g2(1.0, 1.0, roughness).to_bits()
            );
        }
    }

    #[test]
    fn anisotropic_lobes_elongate_along_the_anisotropy_axis() {
        let ggx = InterfaceAnisotropyGgx::new(0.4, 0.9, 0.0);
        let mut along = 0.0_f32;
        let mut across = 0.0_f32;
        for index in 0..ROUGH_LOBE_COUNT {
            let normal = ggx.lobe_normal(index, ROUGH_LOBE_COUNT);
            assert!((normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2] - 1.0).abs() < 1.0e-5);
            assert!(normal[2] > 0.0);
            along += normal[0] * normal[0];
            across += normal[1] * normal[1];
        }
        assert!(
            along > across * 1.2,
            "expected elongation along x: along={along} across={across}"
        );
        // Rotating the frame by half a turn swaps the axes.
        let rotated = InterfaceAnisotropyGgx::new(0.4, 0.9, core::f32::consts::FRAC_PI_2);
        let mut r_along = 0.0_f32;
        let mut r_across = 0.0_f32;
        for index in 0..ROUGH_LOBE_COUNT {
            let normal = rotated.lobe_normal(index, ROUGH_LOBE_COUNT);
            r_along += normal[0] * normal[0];
            r_across += normal[1] * normal[1];
        }
        assert!(
            r_across > r_along * 1.2,
            "expected swapped elongation: along={r_along} across={r_across}"
        );
    }

    #[test]
    fn anisotropic_ndf_and_smith_are_bounded_and_reciprocal() {
        let ggx = InterfaceAnisotropyGgx::new(0.35, 0.7, 0.4);
        let cos_i = core::f32::consts::FRAC_1_SQRT_2;
        let sin_i = core::f32::consts::FRAC_1_SQRT_2;
        let view = [sin_i, 0.0, cos_i];
        let light = [0.0, sin_i, cos_i];
        let half = {
            let raw = [
                view[0] + light[0],
                view[1] + light[1],
                view[2] + light[2],
            ];
            let length = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
            [raw[0] / length, raw[1] / length, raw[2] / length]
        };
        let ndf = ggx.ndf(half);
        assert!(ndf.is_finite() && ndf > 0.0);
        let g2 = ggx.smith_g2(view, light);
        assert!(g2.is_finite() && g2 > 0.0 && g2 <= 1.0, "G2={g2}");
        assert_eq!(
            g2.to_bits(),
            ggx.smith_g2(light, view).to_bits(),
            "height-correlated G2 must be symmetric"
        );
        // Energy of the single-scattering lobe stays bounded.
        let value = ndf * g2 / (4.0 * view[2] * light[2]);
        assert!(value.is_finite() && value >= 0.0);
        // Degenerate directions clamp instead of producing NaN/infinity.
        assert_eq!(ggx.ndf([0.0, 0.0, -1.0]), 0.0);
        assert_eq!(ggx.smith_g2([0.0, 0.0, -1.0], view), 0.0);
        assert_eq!(
            InterfaceAnisotropyGgx::new(f32::NAN, f32::NAN, f32::NAN),
            InterfaceAnisotropyGgx::new(0.0, 0.0, 0.0)
        );
    }

    #[test]
    fn equivalent_isotropic_roughness_matches_geometric_mean_alpha() {
        for roughness in [0.1_f32, 0.35, 0.6, 1.0] {
            for anisotropy in [0.0_f32, 0.3, 0.9, 1.0] {
                let ggx = InterfaceAnisotropyGgx::new(roughness, anisotropy, 0.0);
                let equivalent = ggx.equivalent_isotropic_roughness();
                if anisotropy == 0.0 {
                    assert!((equivalent - roughness).abs() < 1.0e-6);
                } else {
                    assert!(equivalent >= roughness);
                    let alpha2 = ggx.alpha_t * ggx.alpha_b;
                    assert!((equivalent * equivalent - alpha2.sqrt()).abs() < 1.0e-6);
                }
            }
        }
    }
}
