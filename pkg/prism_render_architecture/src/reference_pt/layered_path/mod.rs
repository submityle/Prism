//! Independent directional random walks through plane-parallel interfaces.
//!
//! Every boundary is sampled with its own dielectric BSDF and absolute medium
//! indices. This module does not call the realtime optical compiler/evaluator.
//! It keeps continuation throughput separate from a marginal direction PDF.
//! The continuous BSDF estimate connects at the outermost non-delta boundary;
//! a smooth prefix is integrated as a reciprocal two-port power network.
//!
//! Current geometry is a co-located, plane-parallel material with an opaque
//! reflective substrate. Participating scattering, lateral offsets, per-layer
//! normal maps, textures and transmitting substrates require separate models.

use super::{bsdf::Bsdf, sampler::SampleSource, Vec3};
use alloc::vec::Vec;

mod prefix;
mod substrate;
mod walk;
pub use substrate::ReflectiveSubstrate;

/// A dielectric interface followed by a homogeneous absorbing segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathLayer {
    /// Absolute refractive index of the medium below this boundary.
    pub ior: f32,
    /// Perceptual GGX roughness. Zero requests an exact delta interface.
    pub roughness: f32,
    /// RGB absorption coefficient, in inverse scene units.
    pub absorption: Vec3,
    /// Perpendicular distance to the next boundary/substrate, in scene units.
    pub thickness: f32,
    /// Optional thin-film coating on this boundary.
    ///
    /// Only a delta boundary can carry a film: a rough interface would need the
    /// film response inside its own microfacet quadrature. [`LayeredPath::new`]
    /// refuses the combination instead of silently evaluating the wrong model.
    pub film: Option<PathFilm>,
}

/// An idealised homogeneous thin film on a delta boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathFilm {
    /// Refractive index of the film itself (between the two media).
    pub ior: f32,
    /// Physical thickness in nanometres.
    pub thickness_nm: f32,
}

/// Explicit per-query work limits. Exhaustion returns an error, never black.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayeredPathBudget {
    /// Maximum boundary events per walk, including the substrate.
    pub max_events: u32,
    /// First event after which unbiased Russian roulette may terminate a walk.
    pub roulette_start: u32,
    /// Independent walks used for a continuous BSDF evaluation.
    pub evaluation_walks: u32,
    /// Total random draws for a query, including rejection-sampling helpers.
    pub max_draws: u64,
}
impl Default for LayeredPathBudget {
    fn default() -> Self {
        Self {
            max_events: 4096,
            roulette_start: 16,
            evaluation_walks: 8,
            max_draws: 131_072,
        }
    }
}

/// Why a reference layer could not be admitted or completely integrated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayeredPathError {
    /// A refractive index/ratio is invalid or numerically unrepresentable.
    InvalidIor,
    /// Roughness, thickness, absorption or substrate parameters are invalid.
    InvalidParameters,
    /// This model requires an opaque reflective substrate.
    UnsupportedSubstrate,
    /// A finite, nonzero, unit direction/normal was not supplied.
    InvalidDirection,
    /// At least one work budget is zero or arithmetic cannot represent it.
    InvalidBudget,
    /// A walk remains unresolved after the explicit event budget.
    EventBudgetExceeded,
    /// A sampling helper exhausted the query's random-draw budget.
    DrawBudgetExceeded,
    /// A random source returned a value outside the finite half-open unit range.
    InvalidRandomSource,
    /// A film was requested on a rough boundary, which this model cannot represent.
    FilmRequiresDeltaInterface,
    /// A BSDF or accumulation returned invalid data.
    InvalidResult,
}
impl core::fmt::Display for LayeredPathError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "layered reference path failed: {self:?}")
    }
}
impl core::error::Error for LayeredPathError {}

/// A sampled continuation. Weight already includes all PDFs, absorption and RR.
/// No product of hidden-path densities is exposed as an exterior-direction PDF.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayeredPathSample {
    /// Exterior unit direction pointing away from the material.
    pub direction: Vec3,
    /// Linear radiance throughput multiplier.
    pub weight: Vec3,
    /// True only if every scattering event in this path was a delta event.
    pub delta: bool,
    /// Number of boundary events actually visited.
    pub events: u32,
}

/// Validated immutable configuration, shared across scene triangles/queries.
#[derive(Clone, Debug, PartialEq)]
pub struct LayeredPath {
    exterior_ior: f32,
    layers: Vec<PathLayer>,
    substrate: ReflectiveSubstrate,
    budget: LayeredPathBudget,
    connector: Option<usize>,
}

impl LayeredPath {
    /// Admit a reflective stack without clamping author data or imposing a
    /// global layer count. Runtime work is explicitly bounded by `budget`.
    pub fn new(
        exterior_ior: f32,
        layers: Vec<PathLayer>,
        substrate: ReflectiveSubstrate,
        budget: LayeredPathBudget,
    ) -> Result<Self, LayeredPathError> {
        if !valid_ior(exterior_ior) {
            return Err(LayeredPathError::InvalidIor);
        }
        if budget.max_events == 0 || budget.evaluation_walks == 0 || budget.max_draws == 0 {
            return Err(LayeredPathError::InvalidBudget);
        }
        let mut previous = exterior_ior;
        let mut connector = None;
        for (index, layer) in layers.iter().enumerate() {
            if !valid_ior(layer.ior)
                || !valid_ratio(layer.ior / previous)
                || !valid_ratio(layer.ior / exterior_ior)
            {
                return Err(LayeredPathError::InvalidIor);
            }
            if !unit(layer.roughness)
                || !nonnegative(layer.absorption)
                || !layer.thickness.is_finite()
                || layer.thickness < 0.0
            {
                return Err(LayeredPathError::InvalidParameters);
            }
            if let Some(film) = layer.film {
                if !valid_ior(film.ior) || !film.thickness_nm.is_finite() || film.thickness_nm < 0.0
                {
                    return Err(LayeredPathError::InvalidParameters);
                }
                if layer.roughness > 0.0 {
                    return Err(LayeredPathError::FilmRequiresDeltaInterface);
                }
            }
            if connector.is_none() && layer.roughness > 0.0 && layer.ior != previous {
                connector = Some(index);
            }
            previous = layer.ior;
        }
        if connector.is_none() && !substrate.bsdf.is_specular() {
            connector = Some(layers.len());
        }
        Ok(Self {
            exterior_ior,
            layers,
            substrate,
            budget,
            connector,
        })
    }

    /// Authored interfaces/segments, outermost first.
    pub fn layers(&self) -> &[PathLayer] {
        &self.layers
    }
    /// Explicit work policy used by this reference.
    pub const fn budget(&self) -> LayeredPathBudget {
        self.budget
    }
    /// Whether this reflective material contains any continuous scattering.
    pub const fn has_continuous_response(&self) -> bool {
        self.connector.is_some()
    }

    /// Sample all interface events until absorption, a real exterior exit, or
    /// an explicit error. Preparation/query allocate no per-event storage.
    pub fn sample(
        &self,
        wo: Vec3,
        normal: Vec3,
        rng: &mut impl SampleSource,
    ) -> Result<Option<LayeredPathSample>, LayeredPathError> {
        validate_directions(wo, normal)?;
        let mut source = BudgetedSource::new(rng, self.budget.max_draws);
        let result = self.sample_walk(wo, normal, &mut source);
        source.check()?;
        result
    }

    /// Estimate the continuous exterior BSDF, excluding delta mass. Each walk
    /// gets independent samples from the caller. No fixed direction-hash noise
    /// or shared realtime response is used as a supposedly exact reference.
    pub fn evaluate(
        &self,
        wo: Vec3,
        wi: Vec3,
        normal: Vec3,
        rng: &mut impl SampleSource,
    ) -> Result<Vec3, LayeredPathError> {
        validate_directions(wo, normal)?;
        validate_directions(wi, normal)?;
        if normal.dot(wo) <= 0.0 {
            return if normal.dot(wi) < 0.0 {
                checked(self.substrate.bsdf.evaluate(wo, wi, normal.negate()))
            } else {
                Ok(Vec3::ZERO)
            };
        }
        if normal.dot(wi) <= 0.0 {
            return Ok(Vec3::ZERO);
        }
        let Some(connector) = self.connector else {
            return Ok(Vec3::ZERO);
        };
        let Some(target) = self.smooth_prefix(wi, normal, connector)? else {
            return Ok(Vec3::ZERO);
        };
        let mut source = BudgetedSource::new(rng, self.budget.max_draws);
        let mut result = Vec3::ZERO;
        for _ in 0..self.budget.evaluation_walks {
            result = result.add(self.evaluate_walk(wo, normal, connector, target, &mut source)?);
            source.check()?;
        }
        checked(result.scale(1.0 / self.budget.evaluation_walks as f32))
    }

    /// A deterministic positive MIS proxy, deliberately not a claimed marginal
    /// PDF. Both NEE and continuation must use this same endpoint-only proxy.
    pub fn mis_proxy(&self, wi: Vec3, normal: Vec3) -> f32 {
        normal.dot(wi).abs() * super::INV_PI
    }

    /// Per-channel scale that turns the base dielectric's Fresnel split into
    /// the film's Airy split.
    ///
    /// The base sampler already branches with the bare Fresnel probability `F`,
    /// so an unbiased estimator needs `R_c / F` on the reflected branch and
    /// `T_c / (1 - F)` on the transmitted one. Values are clamped away from the
    /// degenerate ends: at `F == 0` a reflection never happens and at `F == 1`
    /// (total internal reflection) the film is behind an evanescent gap, where
    /// the interface is a perfect mirror.
    fn film_scale(&self, index: usize, wi: Vec3, normal: Vec3) -> Option<(Vec3, Vec3)> {
        let layer = self.layers.get(index)?;
        let film = layer.film?;
        let above = if index == 0 {
            self.exterior_ior
        } else {
            self.layers[index - 1].ior
        };
        let cosine = normal.dot(wi).abs().clamp(1.0e-4, 1.0);
        let reflectance = film_reflectance(above, layer.ior, film, cosine);
        let transmittance = Vec3::ONE.sub(reflectance);
        let bare = film_reflectance(
            above,
            layer.ior,
            PathFilm {
                ior: above.max(1.0e-3),
                thickness_nm: 0.0,
            },
            cosine,
        );
        let mut reflected = Vec3::ZERO;
        let mut transmitted = Vec3::ZERO;
        for index in 0..3 {
            let f = channel(bare, index).clamp(0.0, 1.0);
            let scale_r = if f <= 1.0e-6 {
                0.0
            } else {
                (channel(reflectance, index) / f).clamp(0.0, 1.0e6)
            };
            let scale_t = if f >= 1.0 - 1.0e-6 {
                0.0
            } else {
                (channel(transmittance, index) / (1.0 - f)).clamp(0.0, 1.0e6)
            };
            reflected = with_channel(reflected, index, scale_r);
            transmitted = with_channel(transmitted, index, scale_t);
        }
        Some((reflected, transmitted))
    }

    fn lobe(&self, index: usize) -> Bsdf {
        if index == self.layers.len() {
            return self.substrate.bsdf;
        }
        let above = if index == 0 {
            self.exterior_ior
        } else {
            self.layers[index - 1].ior
        };
        let layer = self.layers[index];
        let ior = layer.ior / above;
        if layer.roughness == 0.0 || ior == 1.0 {
            Bsdf::Dielectric {
                ior,
                reflectance: Vec3::ONE,
                transmittance: Vec3::ONE,
            }
        } else {
            Bsdf::RoughDielectric {
                ior,
                reflectance: Vec3::ONE,
                transmittance: Vec3::ONE,
                roughness: layer.roughness,
            }
        }
    }
}

fn channel(v: Vec3, index: usize) -> f32 {
    match index {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

fn with_channel(mut v: Vec3, index: usize, value: f32) -> Vec3 {
    match index {
        0 => v.x = value,
        1 => v.y = value,
        _ => v.z = value,
    }
    v
}

/// Channel wavelengths of the reference film response, in nanometres.
const FILM_WAVELENGTHS_NM: [f32; 3] = [650.0, 550.0, 450.0];

/// Airy reflectance of a homogeneous film between two semi-infinite media.
///
/// Deliberately independent of the realtime implementation: the point of a
/// reference path is to disagree when one side is wrong, so this recomputes the
/// s/p averaging from scratch. `cosine` is the incidence cosine in the upper
/// medium. A total internal reflection at the lower boundary and a vanishing
/// cosine both return `[1, 1, 1]`, matching the interface limit.
fn film_reflectance(eta_a: f32, eta_b: f32, film: PathFilm, cosine: f32) -> Vec3 {
    let mut out = Vec3::ZERO;
    let n_f = film.ior;
    let cosine = cosine.clamp(-1.0, 1.0);
    if !cosine.is_finite() || cosine <= 0.0 || !n_f.is_finite() || n_f <= 0.0 {
        return Vec3::ONE;
    }
    let sin_a = (1.0 - cosine * cosine).max(0.0).sqrt();
    let sin_f = eta_a * sin_a / n_f;
    if sin_f >= 1.0 {
        return Vec3::ONE;
    }
    let cos_f = (1.0 - sin_f * sin_f).max(0.0).sqrt();
    let sin_b = eta_a * sin_a / eta_b;
    if sin_b >= 1.0 {
        return Vec3::ONE;
    }
    let cos_b = (1.0 - sin_b * sin_b).max(0.0).sqrt();
    let phase_scale = core::f32::consts::TAU * film.thickness_nm / 1.0e6;
    for (channel, wavelength) in FILM_WAVELENGTHS_NM.iter().enumerate() {
        let r01_s = (eta_a * cosine - n_f * cos_f) / (eta_a * cosine + n_f * cos_f);
        let r12_s = (n_f * cos_f - eta_b * cos_b) / (n_f * cos_f + eta_b * cos_b);
        let r01_p = (n_f * cosine - eta_a * cos_f) / (n_f * cosine + eta_a * cos_f);
        let r12_p = (eta_b * cos_f - n_f * cos_b) / (eta_b * cos_f + n_f * cos_b);
        let phase = phase_scale * n_f * cos_f / wavelength;
        let mut sum = 0.0f32;
        for (r01, r12) in [(r01_s, r12_s), (r01_p, r12_p)] {
            let cos_phase = phase.cos();
            let sin_phase = phase.sin();
            let re = r01 + r12 * cos_phase;
            let im = r12 * sin_phase;
            let den_re = 1.0 + r01 * r12 * cos_phase;
            let den_im = r01 * r12 * sin_phase;
            let den = den_re * den_re + den_im * den_im;
            if den <= 0.0 {
                sum += 1.0;
                continue;
            }
            let num = re * re + im * im;
            sum += (num / den).clamp(0.0, 1.0);
        }
        out = with_channel(out, channel, (0.5 * sum).clamp(0.0, 1.0));
    }
    out
}

fn unit(x: f32) -> bool {
    x.is_finite() && (0.0..=1.0).contains(&x)
}
fn valid_ior(x: f32) -> bool {
    x.is_finite() && x > 0.0
}
fn valid_ratio(x: f32) -> bool {
    valid_ior(x) && (x * x).is_finite() && x * x > 0.0 && (1.0 / (x * x)).is_finite()
}
fn nonnegative(v: Vec3) -> bool {
    v.is_finite() && v.x >= 0.0 && v.y >= 0.0 && v.z >= 0.0
}
fn checked(v: Vec3) -> Result<Vec3, LayeredPathError> {
    if nonnegative(v) {
        Ok(v)
    } else {
        Err(LayeredPathError::InvalidResult)
    }
}
fn validate_directions(w: Vec3, n: Vec3) -> Result<(), LayeredPathError> {
    if !w.is_finite()
        || !n.is_finite()
        || (w.length_squared() - 1.0).abs() > 1e-4
        || (n.length_squared() - 1.0).abs() > 1e-4
    {
        Err(LayeredPathError::InvalidDirection)
    } else {
        Ok(())
    }
}

struct BudgetedSource<'a, S: SampleSource> {
    inner: &'a mut S,
    left: u64,
    error: Option<LayeredPathError>,
    fallback: u32,
}
impl<'a, S: SampleSource> BudgetedSource<'a, S> {
    fn new(inner: &'a mut S, left: u64) -> Self {
        Self {
            inner,
            left,
            error: None,
            fallback: 0,
        }
    }
    fn check(&self) -> Result<(), LayeredPathError> {
        self.error.map_or(Ok(()), Err)
    }
    fn fallback(&mut self) -> f32 {
        let value = [0.25, 0.5, 0.75][self.fallback as usize];
        self.fallback = (self.fallback + 1) % 3;
        value
    }
}
impl<S: SampleSource> SampleSource for BudgetedSource<'_, S> {
    fn next_f32(&mut self) -> f32 {
        if self.error.is_some() {
            return self.fallback();
        }
        if self.left == 0 {
            self.error
                .get_or_insert(LayeredPathError::DrawBudgetExceeded);
            return self.fallback();
        }
        self.left -= 1;
        let value = self.inner.next_f32();
        if !value.is_finite() || !(0.0..1.0).contains(&value) {
            self.error
                .get_or_insert(LayeredPathError::InvalidRandomSource);
            self.fallback()
        } else {
            value
        }
    }
}

#[cfg(test)]
#[path = "../../../text/unit/reference_layered_path.rs"]
mod tests;
