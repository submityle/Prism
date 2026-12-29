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
