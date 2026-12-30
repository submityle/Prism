//! Independent volumetric transport reference for absolute medium stacks.
//!
//! This module is the ground truth for `prism_render_material`'s
//! `medium_stack` IR. It shares nothing with that IR beyond the physical
//! quantities it names: no serialized form, no validation code, no derived
//! helpers. It exists so the volumetric claims of the material system can be
//! checked against a small, readable stochastic model instead of being trusted.
//!
//! # The model
//!
//! A homogeneous, plane-parallel slab of thickness `d` with absolute refractive
//! index `n` sits in an exterior medium of absolute index `n_out`. The slab is
//! infinite in `x`/`y` and bounded by the two planes `z = 0` (the *entry* face,
//! where light arrives) and `z = d` (the *far* face). Inside, extinction is
//! `sigma_t = sigma_a + sigma_s` per channel with Henyey-Greenstein phase
//! anisotropy `g`. Radiance is traced as a single photon at a time by analog
//! free-flight sampling:
//!
//! - The free flight is `-ln(1 - u) / sigma_t`, an exact exponential draw, so
//!   the probability of reaching a face without a collision is `exp(-sigma_t d /
//!   cos)` *by construction* and no extra transmittance factor is applied at a
//!   face. That is why no `exp` appears in the walk.
//! - A collision multiplies the photon weight by the single-scattering albedo
//!   `sigma_s / sigma_t` and redraws the direction from the phase function; a
//!   weight below `WEIGHT_CUTOFF` terminates the walk (a documented truncation,
//!   not a physical absorption).
//! - A dielectric interface is handled by *weight splitting* rather than a coin
//!   flip: the reflected share `F` is booked immediately and the transmitted
//!   share `1 - F` continues. The split is deterministic, so it adds no
//!   variance; the only stochastic term is the volumetric walk.
//!
//! Directions are drawn with [`uniform_disk`] (rejection, bounded by its own
//! attempt cap) and the Henyey-Greenstein inverse `CDF`, then lifted into world
//! space through [`orthonormal_basis`]. No `sin`/`cos` is called anywhere in this
//! module, and the only transcendental is the `ln` of the free flight (and the
//! `exp` of the closed-form analytic comparison).
//!
//! # Boundary cases, stated explicitly
//!
//! [`SlabInterfaces`] has two members and they bracket the physics:
//!
//! - [`SlabInterfaces::Fresnel`] is a real smooth dielectric boundary. Light
//!   entering is partially reflected, light reaching a face from inside is
//!   partially reflected back, so the far face produces the full multiple
//!   internal reflection series. The entry and far faces see the *same*
//!   reflectance at the corresponding angles (reciprocity, both sides being the
//!   same exterior medium).
//! - [`SlabInterfaces::NonReflecting`] is an index-matched boundary: the photon
//!   crosses without reflection and without bending. This is the configuration
//!   in which "transmittance equals `Beer-Lambert`" is exactly true and the
//!   volumetric term is isolated from any interface term. A retail renderer's
//!   `exp(-sigma_a * d)` shortcut is an *approximation* of this case only.
//!
//! [`SlabExit`] describes the far face:
//!
//! - [`SlabExit::Transmissive`] refracts into the exterior, closing the slab.
//! - [`SlabExit::Absorbing`] absorbs every photon that reaches the far face. This
//!   is deliberately *not* called opaque substrate: an opaque dielectric still
//!   mirrors from inside, whereas this variant is the conservative absorber that
//!   makes the single-interface answer observable (`R = F`, `T = 0`, no internal
//!   reflection series at all).
//!
//! # What it deliberately does not model
//!
//! Roughness, polarization, dispersion, wavelength-dependent `g`, spatially
//! varying media, emission, and any layered stack of more than one homogeneous
//! slab. A stack of `N` layers is `N` sequential slabs; composing them here
//! would duplicate the interface bookkeeping the material IR already owns and
//! is out of scope for this reference.
//!
//! # Budgets
//!
//! Work is bounded by an explicit [`MediumWalkBudget`]: `max_events` bounds one
//! walk, `max_draws` bounds one evaluation, `evaluation_walks` sets the sample
//! count per channel (at least two, so a standard error is defined). Every
//! overrun is a structured [`MediumReferenceError`]; no code path loops
//! unbounded and none panics on hostile input.

use super::dielectric::{fresnel_dielectric, refract};
use super::sampler::{orthonormal_basis, uniform_disk, SampleSource};
use super::Vec3;

/// Entry face outward normal (pointing into the exterior below the slab).
const ENTRY_NORMAL: Vec3 = Vec3::new(0.0, 0.0, -1.0);

/// Far face outward normal (pointing into the exterior above the slab).
const FAR_NORMAL: Vec3 = Vec3::new(0.0, 0.0, 1.0);

/// Below this `|g|` the Henyey-Greenstein inverse is replaced by the isotropic
/// uniform cosine `1 - 2u`, avoiding the `0/0` at `g = 0`.
const HG_ISOTROPIC_EPS: f32 = 1.0e-3;

/// Largest `|g|` accepted. At `|g| = 1` the phase function is a delta and the
/// inverse formula degenerates; `0.9` is the usual practical ceiling and keeps
/// the sampled cosine well conditioned.
pub const MAX_HG_ANISOTROPY: f32 = 0.9;

/// Photon weight below which a walk is truncated as negligible.
///
/// A documented truncation bias, not a physical process: it only triggers after
/// the absorption weight has decayed, and never in a lossless medium (albedo
/// `1` leaves the weight unchanged), which is what keeps the white-furnace
/// energy check exact.
const WEIGHT_CUTOFF: f32 = 1.0e-4;

/// Direction z-components at or below this are unresolved inside the slab: a
/// perfectly parallel ray never reaches a face, so a slab model reports it
/// instead of looping.
const PARALLEL_EPS: f32 = 1.0e-6;

/// How the two slab faces respond to radiance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SlabInterfaces {
    /// Smooth dielectric boundaries with unpolarized `Fresnel` splitting and
    /// `Snell` refraction, including total internal reflection from inside.
    Fresnel,
    /// Index-matched boundaries: no reflection and no bending, so the slab
    /// isolates the volumetric term.
    NonReflecting,
}

/// What happens to radiance that reaches the far face.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SlabExit {
    /// The far face refracts into the exterior medium and the slab is closed.
    Transmissive,
    /// The far face absorbs everything that reaches it. The entry face still
    /// mirrors and refracts normally, so this is one interface plus a volume, not
    /// an opaque substrate (which would also mirror from inside).
    Absorbing,
}

/// A homogeneous slab of participating medium and its two interfaces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlabMediumConfig {
    /// Per-channel absorption coefficient `sigma_a`, in inverse metres; zero in
    /// a channel means that channel does not absorb.
    pub sigma_a: Vec3,
    /// Per-channel isotropic scattering coefficient `sigma_s`, in inverse
    /// metres.
    pub sigma_s: Vec3,
    /// Henyey-Greenstein anisotropy `g` in `[-MAX_HG_ANISOTROPY,
    /// MAX_HG_ANISOTROPY]`; `0` is isotropic, positive is forward scattering.
    pub anisotropy: f32,
    /// Slab thickness `d` in metres, strictly positive.
    pub thickness: f32,
    /// Absolute refractive index of the slab medium.
    pub ior: f32,
    /// Absolute refractive index of the exterior medium on both sides.
    pub exterior_ior: f32,
    /// Interface model of both faces.
    pub interfaces: SlabInterfaces,
    /// Behaviour of the far face.
    pub exit: SlabExit,
}

/// One validated slab.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlabMedium {
    config: SlabMediumConfig,
}

/// An evaluation budget for one [`SlabMedium::evaluate`] call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MediumWalkBudget {
    /// Maximum events (interface crossings plus volumetric collisions) in one
    /// walk. Overrunning it is [`MediumReferenceError::EventBudgetExceeded`],
    /// never a silent truncation.
    pub max_events: u32,
    /// Maximum uniform samples consumed by the whole evaluation. Overrunning it
    /// is [`MediumReferenceError::DrawBudgetExceeded`].
    pub max_draws: u64,
    /// Number of walks per channel; at least two, so a standard error is
    /// defined.
    pub evaluation_walks: u32,
}

impl MediumWalkBudget {
    /// A default budget that resolves a slab of a few mean free paths: 1024
    /// events per walk, one million samples, 4096 walks per channel.
    pub const DEFAULT: Self = Self {
        max_events: 1024,
        max_draws: 1_048_576,
        evaluation_walks: 4096,
    };
}

/// A stable, structured reason the reference rejected its input or ran out of
/// budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MediumReferenceError {
    /// A refractive index was not finite and strictly positive.
    InvalidIor,
    /// An absorption or scattering coefficient was not finite and non-negative,
    /// or their sum was not finite.
    InvalidCoefficient,
    /// The thickness was not finite and strictly positive.
    InvalidThickness,
    /// The anisotropy was not finite or exceeded [`MAX_HG_ANISOTROPY`].
    InvalidAnisotropy,
    /// The incident direction was not a unit vector pointing into the slab
    /// (positive `z`), or no transmitted angle exists for it.
    InvalidIncidentDirection,
    /// The budget had a zero bound, or fewer than two walks per channel.
    InvalidBudget,
    /// A walk exceeded [`MediumWalkBudget::max_events`].
    EventBudgetExceeded,
    /// An evaluation exceeded [`MediumWalkBudget::max_draws`].
    DrawBudgetExceeded,
    /// The random source returned a value outside `[0, 1)` or non-finite.
    InvalidRandomSource,
    /// A computed quantity was not finite and non-negative, or a ray was
    /// unresolved (parallel to the faces inside the slab).
    InvalidResult,
    /// [`SlabMedium::analytic`] was asked for a scattering medium, where no
    /// closed form exists.
    ScatteringNotAnalytic,
}

impl core::fmt::Display for MediumReferenceError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "medium reference failed: {self:?}")
    }
}

impl core::error::Error for MediumReferenceError {}

/// The stochastic answer for one incident direction.
#[derive(Clone, Copy, Debug)]
pub struct SlabTransport {
    /// Reflected fraction per channel (backward hemisphere, entry side).
    pub reflected: Vec3,
    /// Transmitted fraction per channel (far side).
    pub transmitted: Vec3,
    /// Standard error of [`Self::reflected`] per channel.
    pub reflected_error: Vec3,
    /// Standard error of [`Self::transmitted`] per channel.
    pub transmitted_error: Vec3,
    /// Walks taken per channel.
    pub walks: u32,
    /// Uniform samples consumed by the whole evaluation.
    pub draws: u64,
    /// Path events (face crossings and volumetric collisions) accumulated over
    /// every walk, which is what [`MediumWalkBudget::max_events`] bounds.
    pub events: u64,
}

impl SlabTransport {
    /// Reflected plus transmitted fraction per channel.
    ///
    /// `1` in a lossless, closed slab, and below `1` when the medium absorbs or
    /// a walk was truncated.
    #[must_use]
    pub fn total(self) -> Vec3 {
        self.reflected.add(self.transmitted)
    }

    /// `true` when every reported quantity is finite and non-negative.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.reflected.is_finite()
            && self.transmitted.is_finite()
            && self.reflected_error.is_finite()
            && self.transmitted_error.is_finite()
            && self.reflected.x >= 0.0
            && self.transmitted.x >= 0.0
            && self.reflected.y >= 0.0
            && self.transmitted.y >= 0.0
            && self.reflected.z >= 0.0
            && self.transmitted.z >= 0.0
    }
}

/// The closed-form answer for a non-scattering slab, used to check the walk.
#[derive(Clone, Copy, Debug)]
pub struct SlabAnalytic {
    /// Reflected fraction per channel from the full internal-reflection series.
    pub reflectance: Vec3,
    /// Transmitted fraction per channel from the full internal-reflection
    /// series.
    pub transmittance: Vec3,
    /// Transmitted fraction of a *single* pass, i.e. the answer with internal
    /// reflection removed: `(1 - F)^2 exp(-tau)` for
    /// [`SlabInterfaces::Fresnel`], and `exp(-tau)` for
    /// [`SlabInterfaces::NonReflecting`].
    pub single_pass_transmittance: Vec3,
    /// Unpolarized `Fresnel` reflectance of the entry face at this incidence.
    pub interface_reflectance: f32,
    /// Direction cosine inside the slab, from `Snell's` law.
    pub cosine_inside: f32,
    /// Per-channel optical depth `sigma_t * d / cos_inside`.
    pub optical_depth: Vec3,
}

impl SlabMedium {
    /// Validates and stores a slab description.
    pub fn new(config: SlabMediumConfig) -> Result<Self, MediumReferenceError> {
        validate_coefficients(config.sigma_a, config.sigma_s)?;
        if !config.thickness.is_finite() || config.thickness <= 0.0 {
            return Err(MediumReferenceError::InvalidThickness);
        }
        if !valid_ior(config.ior) || !valid_ior(config.exterior_ior) {
            return Err(MediumReferenceError::InvalidIor);
        }
        if !config.anisotropy.is_finite() || config.anisotropy.abs() > MAX_HG_ANISOTROPY {
            return Err(MediumReferenceError::InvalidAnisotropy);
        }
        Ok(Self { config })
    }

    /// The validated slab description.
    #[must_use]
    pub const fn config(self) -> SlabMediumConfig {
        self.config
    }

    /// Estimates the reflected and transmitted fractions for `incident`.
    ///
    /// `incident` is a unit propagation direction pointing into the slab through
    /// the entry face, so its `z` component is positive. `source` supplies the
    /// uniform samples; the same seed and the same order of calls reproduce the
    /// result bit for bit.
    pub fn evaluate<S: SampleSource>(
        self,
        incident: Vec3,
        budget: MediumWalkBudget,
        source: &mut S,
    ) -> Result<SlabTransport, MediumReferenceError> {
        validate_incident(incident)?;
        validate_budget(budget)?;
        let mut stats = [[Accumulator::default(); 2]; 3];
        let mut budgeted = BudgetedSource::new(source, budget.max_draws);
        let mut events = 0u64;
        for _ in 0..budget.evaluation_walks {
            for channel in 0..3 {
                let outcome = self.walk(incident, channel, &mut budgeted, budget)?;
                events += u64::from(outcome.events);
                stats[channel][0].push(outcome.reflected);
                stats[channel][1].push(outcome.transmitted);
            }
        }
        budgeted.check()?;
        let draws = budgeted.draws();
        Ok(SlabTransport {
            reflected: Vec3::new(stats[0][0].mean(), stats[1][0].mean(), stats[2][0].mean()),
            transmitted: Vec3::new(stats[0][1].mean(), stats[1][1].mean(), stats[2][1].mean()),
            reflected_error: Vec3::new(
                stats[0][0].standard_error(),
                stats[1][0].standard_error(),
                stats[2][0].standard_error(),
            ),
            transmitted_error: Vec3::new(
                stats[0][1].standard_error(),
                stats[1][1].standard_error(),
                stats[2][1].standard_error(),
            ),
            walks: budget.evaluation_walks,
            draws,
            events,
        })
    }

    /// The closed form for a **non-scattering** slab (`sigma_s == 0`).
    ///
    /// With `tau = sigma_a * d / cos_inside` and `E = exp(-tau)`:
    ///
    /// - [`SlabInterfaces::NonReflecting`]: `T = E`, `R = 0` exactly — the
    ///   `Beer-Lambert` statement, with no interface term to confound it.
    /// - [`SlabInterfaces::Fresnel`] with [`SlabExit::Transmissive`]: the
    ///   two-face series summed over internal reflections,
    ///   `T = (1 - F)^2 E / (1 - F^2 E^2)` and
    ///   `R = F + (1 - F)^2 F E^2 / (1 - F^2 E^2)`.
    /// - [`SlabInterfaces::Fresnel`] with [`SlabExit::Absorbing`]: `R = F`,
    ///   `T = 0` — one interface and one absorbing volume, no series.
    ///
    /// In every case `single_pass_transmittance` reports the same answer with
    /// internal reflection removed, which is the quantity the "no internal
    /// reflection" statement of the material IR refers to.
    ///
    /// Returns [`MediumReferenceError::ScatteringNotAnalytic`] when any channel
    /// scatters: there is no closed form for a multiple-scattering slab.
    pub fn analytic(self, incident: Vec3) -> Result<SlabAnalytic, MediumReferenceError> {
        validate_incident(incident)?;
        let config = self.config;
        if config.sigma_s.x > 0.0 || config.sigma_s.y > 0.0 || config.sigma_s.z > 0.0 {
            return Err(MediumReferenceError::ScatteringNotAnalytic);
        }
        let cos_entry = incident.z;
        let ratio = config.exterior_ior / config.ior;
        let sin2_inside = ratio * ratio * (1.0 - cos_entry * cos_entry).max(0.0);
        if sin2_inside >= 1.0 {
            return Err(MediumReferenceError::InvalidIncidentDirection);
        }
        let cosine_inside = (1.0 - sin2_inside).max(0.0).sqrt();
        let interface_reflectance = match config.interfaces {
            SlabInterfaces::Fresnel => {
                fresnel_dielectric(cos_entry, config.exterior_ior, config.ior)
            }
            SlabInterfaces::NonReflecting => 0.0,
        };
        let path = config.thickness / cosine_inside;
        let mut reflectance = Vec3::ZERO;
        let mut transmittance = Vec3::ZERO;
        let mut single_pass = Vec3::ZERO;
        let mut depths = [0.0f32; 3];
        for channel in 0..3 {
            let extinction = config.sigma_a.to_array()[channel];
            let tau = extinction * path;
            let transmission = (-tau).exp();
            depths[channel] = tau;
            let single = match config.interfaces {
                SlabInterfaces::NonReflecting => transmission,
                SlabInterfaces::Fresnel => {
                    (1.0 - interface_reflectance) * (1.0 - interface_reflectance) * transmission
                }
            };
            let (reflected, transmitted) = match (config.interfaces, config.exit) {
                (SlabInterfaces::NonReflecting, _) => (0.0, single),
                (SlabInterfaces::Fresnel, SlabExit::Absorbing) => (interface_reflectance, 0.0),
                (SlabInterfaces::Fresnel, SlabExit::Transmissive) => {
                    let f = f64::from(interface_reflectance);
                    let e = f64::from(transmission);
                    let denominator = 1.0 - f * f * e * e;
                    if denominator <= 1.0e-9 {
                        // Grazing incidence with no absorption: the series
                        // diverges and all energy is reflected.
                        (1.0, 0.0)
                    } else {
                        let transmitted = ((1.0 - f) * (1.0 - f) * e / denominator) as f32;
                        let reflected =
                            (f + (1.0 - f) * (1.0 - f) * f * e * e / denominator) as f32;
                        (reflected, transmitted)
                    }
                }
            };
            reflectance = with_channel(reflectance, channel, reflected);
            transmittance = with_channel(transmittance, channel, transmitted);
            single_pass = with_channel(single_pass, channel, single);
        }
        Ok(SlabAnalytic {
            reflectance,
            transmittance,
            single_pass_transmittance: single_pass,
            interface_reflectance,
            cosine_inside,
            optical_depth: Vec3::from_array(depths),
        })
    }

    /// Traces one photon through one channel and reports its booked shares.
    fn walk<S: SampleSource>(
        self,
        incident: Vec3,
        channel: usize,
        source: &mut BudgetedSource<'_, S>,
        budget: MediumWalkBudget,
    ) -> Result<WalkOutcome, MediumReferenceError> {
        let config = self.config;
        let sigma_a = config.sigma_a.to_array()[channel];
        let sigma_s = config.sigma_s.to_array()[channel];
        let sigma_t = sigma_a + sigma_s;
        let albedo = if sigma_t > 0.0 {
            sigma_s / sigma_t
        } else {
            0.0
        };
        let thickness = config.thickness;
        let mut reflected = 0.0f32;
        let mut transmitted = 0.0f32;
        let mut weight = 1.0f32;
        let mut direction = incident;
        if config.interfaces == SlabInterfaces::Fresnel {
            let reflectance = fresnel_dielectric(incident.z, config.exterior_ior, config.ior);
            reflected += reflectance;
            let ratio = config.exterior_ior / config.ior;
            let Some(refracted) = refract(incident.negate(), ENTRY_NORMAL, ratio) else {
                // Total internal reflection at the entry face: no photon enters.
                return Ok(WalkOutcome {
                    reflected,
                    transmitted: 0.0,
                    events: 1,
                });
            };
            direction = refracted;
            weight = 1.0 - reflectance;
        }
        let mut z = 0.0f32;
        let mut events = 1u32;
        loop {
            if events >= budget.max_events {
                return Err(MediumReferenceError::EventBudgetExceeded);
            }
            source.check()?;
            if direction.z.abs() <= PARALLEL_EPS {
                return Err(MediumReferenceError::InvalidResult);
            }
            let (face_normal, face_is_far, distance) = if direction.z > 0.0 {
                (FAR_NORMAL, true, (thickness - z) / direction.z)
            } else {
                (ENTRY_NORMAL, false, z / -direction.z)
            };
            let flight = if sigma_t > 0.0 {
                let sample = source.next_f32();
                -(1.0 - sample).ln() / sigma_t
            } else {
                f32::INFINITY
            };
            events += 1;
            if flight < distance {
                // Volumetric collision: weight the absorption, then resample.
                z += direction.z * flight;
                weight *= albedo;
                if weight < WEIGHT_CUTOFF {
                    break;
                }
                direction = sample_phase(direction, config.anisotropy, source);
                continue;
            }
            if face_is_far && config.exit == SlabExit::Absorbing {
                // The far face absorbs the photon; nothing leaves this side.
                return Ok(WalkOutcome {
                    reflected,
                    transmitted,
                    events,
                });
            }
            let leaving = match config.interfaces {
                SlabInterfaces::NonReflecting => 1.0,
                SlabInterfaces::Fresnel => {
                    1.0 - fresnel_dielectric(
                        direction.dot(face_normal),
                        config.ior,
                        config.exterior_ior,
                    )
                }
            };
            let booked = weight * leaving;
            if face_is_far {
                transmitted += booked;
            } else {
                reflected += booked;
            }
            weight -= booked;
            if weight < WEIGHT_CUTOFF {
                break;
            }
            direction = direction.reflect(face_normal);
            z = if face_is_far { thickness } else { 0.0 };
        }
        Ok(WalkOutcome {
            reflected,
            transmitted,
            events,
        })
    }
}

/// What one walk booked, plus the events it used.
struct WalkOutcome {
    reflected: f32,
    transmitted: f32,
    events: u32,
}

/// Streaming mean and standard error of one channel's estimator.
#[derive(Clone, Copy, Default)]
struct Accumulator {
    count: u32,
    sum: f64,
    sum_squares: f64,
}

impl Accumulator {
    fn push(&mut self, value: f32) {
        let value = f64::from(value);
        self.count += 1;
        self.sum += value;
        self.sum_squares += value * value;
    }

    fn mean(self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        (self.sum / f64::from(self.count)) as f32
    }

    /// Standard error of the mean, `sqrt(sample_variance / n)`.
    ///
    /// [`MediumWalkBudget`] validation guarantees at least two walks per channel,
    /// so the sample variance is always defined; a caller that constructs the
    /// budget directly still cannot observe a `NaN` because the variance is
    /// clamped at zero before the square root.
    fn standard_error(self) -> f32 {
        if self.count < 2 {
            return f32::INFINITY;
        }
        let count = f64::from(self.count);
        let mean = self.sum / count;
        let variance = ((self.sum_squares - count * mean * mean) / (count - 1.0)).max(0.0);
        (variance / count).sqrt() as f32
    }
}

/// A [`SampleSource`] that enforces a global draw budget and rejects values
/// outside `[0, 1)`.
///
/// Once the budget is exhausted (or a bad value arrives) the first error is
/// recorded and a deterministic fallback sequence keeps every downstream
/// computation finite, so work stays bounded and the caller reads the error
/// instead of a corrupted estimate.
struct BudgetedSource<'a, S: SampleSource> {
    inner: &'a mut S,
    left: u64,
    total: u64,
    error: Option<MediumReferenceError>,
    fallback: u32,
}

impl<'a, S: SampleSource> BudgetedSource<'a, S> {
    fn new(inner: &'a mut S, total: u64) -> Self {
        Self {
            inner,
            left: total,
            total,
            error: None,
            fallback: 0,
        }
    }

    fn check(&self) -> Result<(), MediumReferenceError> {
        self.error.map_or(Ok(()), Err)
    }

    fn draws(&self) -> u64 {
        self.total - self.left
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
            self.error = Some(MediumReferenceError::DrawBudgetExceeded);
            return self.fallback();
        }
        self.left -= 1;
        let value = self.inner.next_f32();
        if !value.is_finite() || !(0.0..1.0).contains(&value) {
            self.error = Some(MediumReferenceError::InvalidRandomSource);
            self.fallback()
        } else {
            value
        }
    }
}

/// Draws a Henyey-Greenstein phase direction around `direction`.
///
/// The `CDF` of the phase function is inverted in closed form,
/// `cos_theta = (1 + g^2 - s^2) / (2g)` with `s = (1 - g^2) / (1 - g + 2gu)`,
/// which uses only division and multiplies. The azimuth comes from a rejection
/// disk sample normalized to the unit circle, so no `sin`/`cos` is needed. For
/// `|g| < HG_ISOTROPIC_EPS` the isotropic uniform cosine `1 - 2u` is used, which
/// is exactly the `g = 0` limit of the same distribution.
fn sample_phase(direction: Vec3, anisotropy: f32, source: &mut impl SampleSource) -> Vec3 {
    let sample = source.next_f32();
    let cos_theta = if anisotropy.abs() < HG_ISOTROPIC_EPS {
        1.0 - 2.0 * sample
    } else {
        let square =
            (1.0 - anisotropy * anisotropy) / (1.0 - anisotropy + 2.0 * anisotropy * sample);
        ((1.0 + anisotropy * anisotropy - square * square) / (2.0 * anisotropy)).clamp(-1.0, 1.0)
    };
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let (disk_x, disk_y) = uniform_disk(source);
    let radius = (disk_x * disk_x + disk_y * disk_y).sqrt();
    let (sin_phi, cos_phi) = if radius > 1.0e-6 {
        (disk_y / radius, disk_x / radius)
    } else {
        // Degenerate disk sample (the bounded rejection fallback): pick +x.
        (0.0, 1.0)
    };
    let (tangent, bitangent) = orthonormal_basis(direction);
    tangent
        .scale(sin_theta * cos_phi)
        .add(bitangent.scale(sin_theta * sin_phi))
        .add(direction.scale(cos_theta))
        .normalize_or_zero()
}

/// Rewrites one channel of a `Vec3` without indexing the struct fields.
fn with_channel(value: Vec3, channel: usize, channel_value: f32) -> Vec3 {
    let mut array = value.to_array();
    array[channel] = channel_value;
    Vec3::from_array(array)
}

fn valid_ior(ior: f32) -> bool {
    ior.is_finite() && ior > 0.0
}

fn validate_coefficients(sigma_a: Vec3, sigma_s: Vec3) -> Result<(), MediumReferenceError> {
    let absorption = sigma_a.to_array();
    let scattering = sigma_s.to_array();
    for channel in 0..3 {
        if !absorption[channel].is_finite()
            || !scattering[channel].is_finite()
            || absorption[channel] < 0.0
            || scattering[channel] < 0.0
        {
            return Err(MediumReferenceError::InvalidCoefficient);
        }
        if !(absorption[channel] + scattering[channel]).is_finite() {
            return Err(MediumReferenceError::InvalidCoefficient);
        }
    }
    Ok(())
}

fn validate_incident(incident: Vec3) -> Result<(), MediumReferenceError> {
    if !incident.is_finite()
        || (incident.length_squared() - 1.0).abs() > 1.0e-4
        || incident.z <= 0.0
    {
        return Err(MediumReferenceError::InvalidIncidentDirection);
    }
    Ok(())
}

fn validate_budget(budget: MediumWalkBudget) -> Result<(), MediumReferenceError> {
    if budget.max_events == 0 || budget.max_draws == 0 || budget.evaluation_walks < 2 {
        return Err(MediumReferenceError::InvalidBudget);
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../text/unit/medium_stack.rs"]
mod tests;
