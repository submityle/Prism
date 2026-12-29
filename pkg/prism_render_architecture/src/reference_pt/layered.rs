//! Independent, bounded optical-composition oracle for §17.7.
//!
//! This module deliberately models a finite reference problem rather than
//! pretending to be the production material graph. A node is either an opaque
//! terminal response, an ordered parallel dielectric layer, or an area `Mix`.
//! A [`LayeredReference`] carries geometric coverage separately from the
//! optical response, so coverage never scales a BRDF/transport coefficient.
//!
//! The layer transport is the scalar, collimated adding method: every slab is
//! surrounded by the same unit-index medium, has a single normal and uses
//! Beer-Lambert absorption. It sums the slab's internal reflections and then
//! combines ordered front/back responses. This is sufficient to validate
//! Layer/Mix ordering, absorption, coverage separation, and event sampling.
//! It intentionally does not claim arbitrary rough-interface transport,
//! nested medium stacks, textured inputs, or realtime/reference image parity.

use alloc::boxed::Box;

use super::dielectric::fresnel_dielectric;
use super::sampler::SampleSource;
use super::Vec3;

/// Maximum optical-composition depth accepted by this independent oracle.
pub const MAX_LAYER_DEPTH: usize = 32;

/// Maximum number of nodes accepted by this independent oracle.
pub const MAX_NODE_COUNT: usize = 128;

const ENERGY_EPS: f32 = 1.0e-5;
const COS_EPS: f32 = 1.0e-6;

/// A single parallel dielectric slab placed in front of another response.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerSpec {
    /// Refractive index of the slab; the exterior and inter-slab medium is air.
    pub ior: f32,
    /// One-way physical thickness in scene units.
    pub thickness: f32,
    /// Per-channel absorption coefficient in inverse scene units.
    pub absorption: Vec3,
}

impl LayerSpec {
    /// Creates a non-absorbing slab.
    #[must_use]
    pub const fn clear(ior: f32, thickness: f32) -> Self {
        Self {
            ior,
            thickness,
            absorption: Vec3::ZERO,
        }
    }

    /// Creates a slab with per-channel Beer-Lambert absorption.
    #[must_use]
    pub const fn new(ior: f32, thickness: f32, absorption: Vec3) -> Self {
        Self {
            ior,
            thickness,
            absorption,
        }
    }
}

/// A two-sided dielectric interface used by an explicit composed layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterfaceSpec {
    /// Refractive index on the incident-side medium.
    pub eta_a: f32,
    /// Refractive index on the transmitted-side medium.
    pub eta_b: f32,
}

impl InterfaceSpec {
    /// Creates a dielectric interface.
    #[must_use]
    pub const fn new(eta_a: f32, eta_b: f32) -> Self {
        Self { eta_a, eta_b }
    }
}

/// A homogeneous absorbing medium between the two sides of a composed layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediumSpec {
    /// Per-channel Beer-Lambert absorption coefficient.
    pub absorption: Vec3,
    /// One-way physical thickness in scene units.
    pub thickness: f32,
}

impl MediumSpec {
    /// Creates a homogeneous medium.
    #[must_use]
    pub const fn new(absorption: Vec3, thickness: f32) -> Self {
        Self {
            absorption,
            thickness,
        }
    }
}

/// An opaque or already-resolved terminal transport response.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerminalResponse {
    /// Fraction of incident transport returned toward the incident side.
    pub reflectance: Vec3,
    /// Fraction of incident transport returned toward the far side.
    pub transmittance: Vec3,
}

impl TerminalResponse {
    /// Creates an opaque terminal response.
    #[must_use]
    pub const fn opaque(reflectance: Vec3) -> Self {
        Self {
            reflectance,
            transmittance: Vec3::ZERO,
        }
    }

    /// Creates a terminal response with explicit reflection and transmission.
    #[must_use]
    pub const fn new(reflectance: Vec3, transmittance: Vec3) -> Self {
        Self {
            reflectance,
            transmittance,
        }
    }
}

/// A statically shaped optical-composition expression.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerNode {
    /// A terminal response supplied by the independent reference fixture.
    Terminal(TerminalResponse),
    /// An ordered top slab over a bottom response.
    Layer {
        /// The slab nearest the incident side.
        top: LayerSpec,
        /// The response behind the slab.
        bottom: Box<LayerNode>,
    },
    /// An ordered composition retaining both responses, the interface, and
    /// the intervening absorbing medium.
    ComposedLayer {
        /// Response nearest the incident side.
        top: Box<LayerNode>,
        /// Response on the far side of the interface and medium.
        bottom: Box<LayerNode>,
        /// Interface separating the two responses.
        interface: InterfaceSpec,
        /// Medium traversed between the two responses.
        medium: MediumSpec,
    },
    /// A geometric coverage wrapper that leaves transport coefficients alone.
    Coverage {
        /// Transport response whose coverage is being masked.
        surface: Box<LayerNode>,
        /// Geometric coverage in `[0, 1]`.
        coverage: f32,
    },
    /// An area-weighted mixture of two responses.
    Mix {
        /// First response in the mixture.
        left: Box<LayerNode>,
        /// Second response in the mixture.
        right: Box<LayerNode>,
        /// Area fraction assigned to `right`, in `[0, 1]`.
        weight: f32,
    },
}

impl LayerNode {
    /// Creates a terminal node.
    #[must_use]
    pub const fn terminal(response: TerminalResponse) -> Self {
        Self::Terminal(response)
    }

    /// Places `top` in front of `bottom` while preserving layer order.
    #[must_use]
    pub fn layer(top: LayerSpec, bottom: Self) -> Self {
        Self::Layer {
            top,
            bottom: Box::new(bottom),
        }
    }

    /// Composes two responses while retaining the interface and medium inputs.
    #[must_use]
    pub fn composed_layer(
        top: Self,
        bottom: Self,
        interface: InterfaceSpec,
        medium: MediumSpec,
    ) -> Self {
        Self::ComposedLayer {
            top: Box::new(top),
            bottom: Box::new(bottom),
            interface,
            medium,
        }
    }

    /// Applies geometric coverage without scaling the transport response.
    #[must_use]
    pub fn coverage(surface: Self, coverage: f32) -> Self {
        Self::Coverage {
            surface: Box::new(surface),
            coverage,
        }
    }

    /// Mixes `left` and `right` by the area fraction `weight`.
    #[must_use]
    pub fn mix(left: Self, right: Self, weight: f32) -> Self {
        Self::Mix {
            left: Box::new(left),
            right: Box::new(right),
            weight,
        }
    }
}

/// The resolved optical transport of a composition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerResponse {
    /// Fraction returned toward the incident side, per channel.
    pub reflectance: Vec3,
    /// Fraction returned toward the far side, per channel.
    pub transmittance: Vec3,
    /// Fraction absorbed by the composition, per channel.
    pub absorbed: Vec3,
    /// Geometric coverage, intentionally independent of the three transport
    /// fields above.
    pub coverage: f32,
}

/// The discrete transport event selected by [`LayeredReference::sample`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportEvent {
    /// Transport returned toward the incident side.
    Reflect,
    /// Transport reached the far side.
    Transmit,
    /// Transport was absorbed inside the composition.
    Absorb,
}

/// A sampled discrete event and its unbiased per-channel contribution weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerSample {
    /// Selected transport event.
    pub event: TransportEvent,
    /// Probability of the selected event, conditional on a covered hit.
    pub pdf: f32,
    /// Event response divided by `pdf`, per channel.
    pub weight: Vec3,
    /// Geometric coverage carried separately from the event PDF.
    pub coverage: f32,
}

/// Validation or query errors for the bounded layer oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerError {
    /// The incidence cosine was not finite or was outside `(0, 1]`.
    InvalidCosine,
    /// The geometric coverage was not finite or was outside `[0, 1]`.
    InvalidCoverage,
    /// A layer IOR was not finite or positive.
    InvalidIor,
    /// A composed-layer interface IOR was not finite or positive.
    InvalidInterface,
    /// A layer thickness was not finite or non-negative.
    InvalidThickness,
    /// A layer absorption coefficient was not finite or non-negative.
    InvalidAbsorption,
    /// A `Mix` weight was not finite or was outside `[0, 1]`.
    InvalidMixWeight,
    /// A terminal response was non-finite, negative, or over unity.
    InvalidTerminalResponse,
    /// The requested optical depth overflowed finite `f32` arithmetic.
    InvalidOpticalDepth,
    /// The expression exceeded [`MAX_LAYER_DEPTH`].
    LayerDepthExceeded,
    /// The expression exceeded [`MAX_NODE_COUNT`].
    NodeCountExceeded,
}

impl core::fmt::Display for LayerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let message = match self {
            Self::InvalidCosine => "incidence cosine must be finite and in (0, 1]",
            Self::InvalidCoverage => "coverage must be finite and in [0, 1]",
            Self::InvalidIor => "layer IOR must be finite and positive",
            Self::InvalidInterface => "composed-layer interface IORs must be finite and positive",
            Self::InvalidThickness => "layer thickness must be finite and non-negative",
            Self::InvalidAbsorption => "layer absorption must be finite and non-negative",
            Self::InvalidMixWeight => "mix weight must be finite and in [0, 1]",
            Self::InvalidTerminalResponse => {
                "terminal response must be finite, non-negative, and energy bounded"
            }
            Self::InvalidOpticalDepth => "layer optical depth must remain finite",
            Self::LayerDepthExceeded => "layer expression exceeds the bounded depth",
            Self::NodeCountExceeded => "layer expression exceeds the bounded node count",
        };
        f.write_str(message)
    }
}

/// An independent layered reference with separate geometric coverage.
#[derive(Clone, Debug, PartialEq)]
pub struct LayeredReference {
    root: LayerNode,
    coverage: f32,
}

impl LayeredReference {
    /// Validates and creates a bounded optical composition.
    pub fn new(root: LayerNode, coverage: f32) -> Result<Self, LayerError> {
        validate_coverage(coverage)?;
        let mut count = 0;
        validate_node(&root, 0, &mut count)?;
        Ok(Self { root, coverage })
    }

    /// Returns the authored composition without exposing mutable graph state.
    #[must_use]
    pub fn root(&self) -> &LayerNode {
        &self.root
    }

    /// Returns the separate geometric coverage mask.
    #[must_use]
    pub const fn coverage(&self) -> f32 {
        self.coverage
    }

    /// Evaluates integrated reflectance, transmittance, and absorption at an
    /// air-side collimated incidence cosine.
    pub fn evaluate(&self, cos_i: f32) -> Result<LayerResponse, LayerError> {
        validate_cosine(cos_i)?;
        let response = evaluate_node(&self.root, cos_i)?;
        Ok(LayerResponse {
            reflectance: response.reflectance,
            transmittance: response.transmittance,
            absorbed: response.absorbed,
            coverage: (self.coverage * response.coverage).clamp(0.0, 1.0),
        })
    }

    /// Samples a reflected, transmitted, or absorbed transport event.
    ///
    /// This is a discrete transport sample, not a solid-angle direction
    /// sample. Its PDF is exactly the event probability returned by
    /// [`Self::pdf`], which makes it useful for validating layer transport
    /// independently of any production direction sampler.
    pub fn sample(
        &self,
        cos_i: f32,
        source: &mut impl SampleSource,
    ) -> Result<LayerSample, LayerError> {
        let response = self.evaluate(cos_i)?;
        let probabilities = event_probabilities(&response);
        let draw = source.next_f32();
        let (event, probability, contribution) = if draw < probabilities[0] {
            (
                TransportEvent::Reflect,
                probabilities[0],
                response.reflectance,
            )
        } else if draw < probabilities[0] + probabilities[1] {
            (
                TransportEvent::Transmit,
                probabilities[1],
                response.transmittance,
            )
        } else {
            (TransportEvent::Absorb, probabilities[2], response.absorbed)
        };
        Ok(LayerSample {
            event,
            pdf: probability,
            weight: contribution.scale(1.0 / probability.max(COS_EPS)),
            coverage: response.coverage,
        })
    }

    /// Returns the exact discrete event PDF used by [`Self::sample`].
    pub fn pdf(&self, cos_i: f32, event: TransportEvent) -> Result<f32, LayerError> {
        let response = self.evaluate(cos_i)?;
        Ok(event_probabilities(&response)[event.index()])
    }
}

impl TransportEvent {
    const fn index(self) -> usize {
        match self {
            Self::Reflect => 0,
            Self::Transmit => 1,
            Self::Absorb => 2,
        }
    }
}

fn validate_coverage(coverage: f32) -> Result<(), LayerError> {
    if coverage.is_finite() && (0.0..=1.0).contains(&coverage) {
        Ok(())
    } else {
        Err(LayerError::InvalidCoverage)
    }
}

fn validate_cosine(cos_i: f32) -> Result<(), LayerError> {
    if cos_i.is_finite() && cos_i > 0.0 && cos_i <= 1.0 {
        Ok(())
    } else {
        Err(LayerError::InvalidCosine)
    }
}

fn validate_node(node: &LayerNode, depth: usize, count: &mut usize) -> Result<(), LayerError> {
    if depth >= MAX_LAYER_DEPTH {
        return Err(LayerError::LayerDepthExceeded);
    }
    *count = count.checked_add(1).ok_or(LayerError::NodeCountExceeded)?;
    if *count > MAX_NODE_COUNT {
        return Err(LayerError::NodeCountExceeded);
    }
    match node {
        LayerNode::Terminal(response) => validate_terminal(*response),
        LayerNode::Layer { top, bottom } => {
            validate_layer(*top)?;
            validate_node(bottom, depth + 1, count)
        }
        LayerNode::ComposedLayer {
            top,
            bottom,
            interface,
            medium,
        } => {
            validate_interface(*interface)?;
            validate_medium(*medium)?;
            validate_node(top, depth + 1, count)?;
            validate_node(bottom, depth + 1, count)
        }
        LayerNode::Coverage { surface, coverage } => {
            validate_coverage(*coverage)?;
            validate_node(surface, depth + 1, count)
        }
        LayerNode::Mix {
            left,
            right,
            weight,
        } => {
            if !weight.is_finite() || !(0.0..=1.0).contains(weight) {
                return Err(LayerError::InvalidMixWeight);
            }
            validate_node(left, depth + 1, count)?;
            validate_node(right, depth + 1, count)
        }
    }
}

fn validate_layer(layer: LayerSpec) -> Result<(), LayerError> {
    if !layer.ior.is_finite() || layer.ior <= 0.0 {
        return Err(LayerError::InvalidIor);
    }
    if !layer.thickness.is_finite() || layer.thickness < 0.0 {
        return Err(LayerError::InvalidThickness);
    }
    if !layer.absorption.is_finite()
        || layer.absorption.x < 0.0
        || layer.absorption.y < 0.0
        || layer.absorption.z < 0.0
    {
        return Err(LayerError::InvalidAbsorption);
    }
    Ok(())
}

fn validate_interface(interface: InterfaceSpec) -> Result<(), LayerError> {
    if !interface.eta_a.is_finite()
        || !interface.eta_b.is_finite()
        || interface.eta_a <= 0.0
        || interface.eta_b <= 0.0
    {
        Err(LayerError::InvalidInterface)
    } else {
        Ok(())
    }
}

fn validate_medium(medium: MediumSpec) -> Result<(), LayerError> {
    if !medium.thickness.is_finite() || medium.thickness < 0.0 {
        return Err(LayerError::InvalidThickness);
    }
    if !medium.absorption.is_finite()
        || medium.absorption.x < 0.0
        || medium.absorption.y < 0.0
        || medium.absorption.z < 0.0
    {
        return Err(LayerError::InvalidAbsorption);
    }
    Ok(())
}

fn validate_terminal(response: TerminalResponse) -> Result<(), LayerError> {
    let channels = [
        (response.reflectance.x, response.transmittance.x),
        (response.reflectance.y, response.transmittance.y),
        (response.reflectance.z, response.transmittance.z),
    ];
    if channels.iter().any(|&(reflect, transmit)| {
        !reflect.is_finite()
            || !transmit.is_finite()
            || reflect < 0.0
            || transmit < 0.0
            || reflect + transmit > 1.0 + ENERGY_EPS
    }) {
        Err(LayerError::InvalidTerminalResponse)
    } else {
        Ok(())
    }
}

fn evaluate_node(node: &LayerNode, cos_i: f32) -> Result<LayerResponse, LayerError> {
    match node {
        LayerNode::Terminal(response) => {
            validate_terminal(*response)?;
            Ok(from_terminal(*response))
        }
        LayerNode::Layer { top, bottom } => {
            let front = slab_response(*top, cos_i)?;
            let back = evaluate_node(bottom, cos_i)?;
            Ok(add_layers(front, back))
        }
        LayerNode::ComposedLayer {
            top,
            bottom,
            interface,
            medium,
        } => {
            let front = evaluate_node(top, cos_i)?;
            let interface = composed_interface_response(*interface, *medium, cos_i)?;
            let back = evaluate_node(bottom, cos_i)?;
            Ok(add_layers(front, add_layers(interface, back)))
        }
        LayerNode::Coverage { surface, coverage } => {
            let mut response = evaluate_node(surface, cos_i)?;
            response.coverage = (response.coverage * *coverage).clamp(0.0, 1.0);
            Ok(response)
        }
        LayerNode::Mix {
            left,
            right,
            weight,
        } => {
            if !weight.is_finite() || !(0.0..=1.0).contains(weight) {
                return Err(LayerError::InvalidMixWeight);
            }
            let left = evaluate_node(left, cos_i)?;
            let right = evaluate_node(right, cos_i)?;
            Ok(mix_response(left, right, *weight))
        }
    }
}

fn from_terminal(terminal: TerminalResponse) -> LayerResponse {
    let absorbed = Vec3::new(
        (1.0 - terminal.reflectance.x - terminal.transmittance.x).max(0.0),
        (1.0 - terminal.reflectance.y - terminal.transmittance.y).max(0.0),
        (1.0 - terminal.reflectance.z - terminal.transmittance.z).max(0.0),
    );
    LayerResponse {
        reflectance: terminal.reflectance,
        transmittance: terminal.transmittance,
        absorbed,
        coverage: 1.0,
    }
}

fn slab_response(layer: LayerSpec, cos_i: f32) -> Result<LayerResponse, LayerError> {
    validate_layer(layer)?;
    let fresnel = fresnel_dielectric(cos_i, 1.0, layer.ior);
    let sin2_t = (1.0 - cos_i * cos_i) / (layer.ior * layer.ior);
    if sin2_t >= 1.0 {
        return Ok(LayerResponse {
            reflectance: Vec3::ONE,
            transmittance: Vec3::ZERO,
            absorbed: Vec3::ZERO,
            coverage: 1.0,
        });
    }
    let cos_t = (1.0 - sin2_t).max(0.0).sqrt();
    let optical_distance = layer.thickness / cos_t.max(COS_EPS);
    if !optical_distance.is_finite() {
        return Err(LayerError::InvalidOpticalDepth);
    }
    let optical_depth = layer.absorption.scale(optical_distance);
    if !optical_depth.is_finite() {
        return Err(LayerError::InvalidOpticalDepth);
    }
    let one_minus_fresnel = 1.0 - fresnel;
    let round_trip = fresnel * fresnel;
    let reflectance = channelwise_slab_reflectance(layer.absorption, optical_distance, fresnel);
    let transmittance = channelwise_slab_transmittance(
        layer.absorption,
        optical_distance,
        one_minus_fresnel,
        round_trip,
    );
    let response = LayerResponse {
        reflectance,
        transmittance,
        absorbed: Vec3::ZERO,
        coverage: 1.0,
    };
    Ok(with_absorbed(response))
}

/// Evaluates the explicit interface plus its absorbing medium as a bounded
/// two-boundary slab. The interface and medium remain separate in the public
/// node so an optical IR consumer cannot accidentally discard either input.
fn composed_interface_response(
    interface: InterfaceSpec,
    medium: MediumSpec,
    cos_i: f32,
) -> Result<LayerResponse, LayerError> {
    validate_interface(interface)?;
    validate_medium(medium)?;

    let sin2_t = (1.0 - cos_i * cos_i) * interface.eta_a * interface.eta_a
        / (interface.eta_b * interface.eta_b);
    if sin2_t >= 1.0 {
        return Ok(LayerResponse {
            reflectance: Vec3::ONE,
            transmittance: Vec3::ZERO,
            absorbed: Vec3::ZERO,
            coverage: 1.0,
        });
    }
    let cos_t = (1.0 - sin2_t).max(0.0).sqrt();
    let distance = medium.thickness / cos_t.max(COS_EPS);
    if !distance.is_finite() {
        return Err(LayerError::InvalidOpticalDepth);
    }
    let attenuation = absorption_transmittance(medium.absorption, distance);
    let front_fresnel = fresnel_dielectric(cos_i, interface.eta_a, interface.eta_b);
    let back_fresnel = fresnel_dielectric(cos_t, interface.eta_b, interface.eta_a);
    let round_trip = front_fresnel * back_fresnel;
    let x = interface_channel(attenuation.x, front_fresnel, back_fresnel, round_trip);
    let y = interface_channel(attenuation.y, front_fresnel, back_fresnel, round_trip);
    let z = interface_channel(attenuation.z, front_fresnel, back_fresnel, round_trip);
    Ok(with_absorbed(LayerResponse {
        reflectance: Vec3::new(x.0, y.0, z.0),
        transmittance: Vec3::new(x.1, y.1, z.1),
        absorbed: Vec3::ZERO,
        coverage: 1.0,
    }))
}

fn interface_channel(
    attenuation: f32,
    front_fresnel: f32,
    back_fresnel: f32,
    round_trip: f32,
) -> (f32, f32) {
    let round_trip_attenuation = round_trip * attenuation * attenuation;
    let denominator = (1.0 - round_trip_attenuation).max(COS_EPS);
    let reflectance = front_fresnel
        + (1.0 - front_fresnel) * (1.0 - front_fresnel) * back_fresnel * attenuation * attenuation
            / denominator;
    let transmittance = (1.0 - front_fresnel) * (1.0 - back_fresnel) * attenuation / denominator;
    (reflectance, transmittance.clamp(0.0, 1.0))
}

fn channelwise_slab_reflectance(absorption: Vec3, distance: f32, fresnel: f32) -> Vec3 {
    let transmittance = absorption_transmittance(absorption, distance);
    let round_trip = fresnel * fresnel;
    let denominator = (1.0 - round_trip * transmittance.x * transmittance.x).max(COS_EPS);
    let x = fresnel
        + (1.0 - fresnel) * (1.0 - fresnel) * fresnel * transmittance.x * transmittance.x
            / denominator;
    let denominator = (1.0 - round_trip * transmittance.y * transmittance.y).max(COS_EPS);
    let y = fresnel
        + (1.0 - fresnel) * (1.0 - fresnel) * fresnel * transmittance.y * transmittance.y
            / denominator;
    let denominator = (1.0 - round_trip * transmittance.z * transmittance.z).max(COS_EPS);
    let z = fresnel
        + (1.0 - fresnel) * (1.0 - fresnel) * fresnel * transmittance.z * transmittance.z
            / denominator;
    Vec3::new(x, y, z)
}

fn channelwise_slab_transmittance(
    absorption: Vec3,
    distance: f32,
    one_minus_fresnel: f32,
    round_trip: f32,
) -> Vec3 {
    let transmittance = absorption_transmittance(absorption, distance);
    let x = slab_transmit_channel(transmittance.x, one_minus_fresnel, round_trip);
    let y = slab_transmit_channel(transmittance.y, one_minus_fresnel, round_trip);
    let z = slab_transmit_channel(transmittance.z, one_minus_fresnel, round_trip);
    Vec3::new(x, y, z)
}

fn slab_transmit_channel(transmittance: f32, one_minus_fresnel: f32, round_trip: f32) -> f32 {
    let denominator = (1.0 - round_trip * transmittance * transmittance).max(COS_EPS);
    (one_minus_fresnel * one_minus_fresnel * transmittance / denominator).clamp(0.0, 1.0)
}

fn absorption_transmittance(absorption: Vec3, distance: f32) -> Vec3 {
    Vec3::new(
        crate::water::exp_approx(-absorption.x * distance).clamp(0.0, 1.0),
        crate::water::exp_approx(-absorption.y * distance).clamp(0.0, 1.0),
        crate::water::exp_approx(-absorption.z * distance).clamp(0.0, 1.0),
    )
}

fn add_layers(front: LayerResponse, back: LayerResponse) -> LayerResponse {
    let (reflect_x, transmit_x) = add_layer_channel(
        front.reflectance.x,
        front.transmittance.x,
        back.reflectance.x,
        back.transmittance.x,
    );
    let (reflect_y, transmit_y) = add_layer_channel(
        front.reflectance.y,
        front.transmittance.y,
        back.reflectance.y,
        back.transmittance.y,
    );
    let (reflect_z, transmit_z) = add_layer_channel(
        front.reflectance.z,
        front.transmittance.z,
        back.reflectance.z,
        back.transmittance.z,
    );
    with_absorbed(LayerResponse {
        reflectance: Vec3::new(reflect_x, reflect_y, reflect_z),
        transmittance: Vec3::new(transmit_x, transmit_y, transmit_z),
        absorbed: Vec3::ZERO,
        coverage: front.coverage * back.coverage,
    })
}

fn add_layer_channel(rf: f32, tf: f32, rb: f32, tb: f32) -> (f32, f32) {
    let denominator = (1.0 - rf * rb).max(COS_EPS);
    (rf + tf * tf * rb / denominator, tf * tb / denominator)
}

fn mix_response(left: LayerResponse, right: LayerResponse, weight: f32) -> LayerResponse {
    let left_weight = 1.0 - weight;
    let reflectance = left
        .reflectance
        .scale(left_weight)
        .add(right.reflectance.scale(weight));
    let transmittance = left
        .transmittance
        .scale(left_weight)
        .add(right.transmittance.scale(weight));
    with_absorbed(LayerResponse {
        reflectance,
        transmittance,
        absorbed: Vec3::ZERO,
        coverage: left.coverage * left_weight + right.coverage * weight,
    })
}

fn with_absorbed(mut response: LayerResponse) -> LayerResponse {
    response.reflectance = clamp_vec3(response.reflectance, 0.0, 1.0);
    response.transmittance = clamp_vec3(response.transmittance, 0.0, 1.0);
    response.absorbed = Vec3::new(
        (1.0 - response.reflectance.x - response.transmittance.x).clamp(0.0, 1.0),
        (1.0 - response.reflectance.y - response.transmittance.y).clamp(0.0, 1.0),
        (1.0 - response.reflectance.z - response.transmittance.z).clamp(0.0, 1.0),
    );
    response
}

fn clamp_vec3(value: Vec3, lower: f32, upper: f32) -> Vec3 {
    Vec3::new(
        value.x.clamp(lower, upper),
        value.y.clamp(lower, upper),
        value.z.clamp(lower, upper),
    )
}

fn event_probabilities(response: &LayerResponse) -> [f32; 3] {
    let reflect = average(response.reflectance);
    let transmit = average(response.transmittance);
    let absorb = (1.0 - reflect - transmit).max(0.0);
    let total = reflect + transmit + absorb;
    [reflect / total, transmit / total, absorb / total]
}

fn average(value: Vec3) -> f32 {
    ((value.x + value.y) + value.z) / 3.0
}

#[cfg(test)]
mod tests {
    use super::super::sampler::Rng;
    use super::*;

    const N: f32 = 1.0;

    fn clear_stack() -> LayeredReference {
        let base = LayerNode::terminal(TerminalResponse::new(Vec3::splat(0.2), Vec3::splat(0.6)));
        let coat = LayerSpec::clear(1.5, 0.01);
        LayeredReference::new(LayerNode::layer(coat, base), 0.75).expect("valid clear stack")
    }

    fn close(a: f32, b: f32, tolerance: f32) -> bool {
        (a - b).abs() <= tolerance
    }

    #[test]
    fn boundaries_preserve_identity_and_coverage_separation() {
        let terminal =
            LayerNode::terminal(TerminalResponse::new(Vec3::splat(0.2), Vec3::splat(0.3)));
        let left = LayeredReference::new(terminal.clone(), 0.0).expect("zero coverage");
        let right = LayeredReference::new(terminal, 1.0).expect("full coverage");
        let a = left.evaluate(N).expect("left response");
        let b = right.evaluate(N).expect("right response");
        assert_eq!(a.reflectance, b.reflectance);
        assert_eq!(a.transmittance, b.transmittance);
        assert_eq!(a.absorbed, b.absorbed);
        assert_eq!(a.coverage, 0.0);
        assert_eq!(b.coverage, 1.0);
    }

    #[test]
    fn mix_endpoints_are_exact_and_mix_is_not_coverage() {
        let left = LayerNode::terminal(TerminalResponse::opaque(Vec3::splat(0.2)));
        let right = LayerNode::terminal(TerminalResponse::opaque(Vec3::splat(0.8)));
        let left_end = LayeredReference::new(LayerNode::mix(left.clone(), right.clone(), 0.0), 0.4)
            .expect("left endpoint")
            .evaluate(N)
            .expect("left response");
        let right_end =
            LayeredReference::new(LayerNode::mix(left.clone(), right.clone(), 1.0), 0.4)
                .expect("right endpoint")
                .evaluate(N)
                .expect("right response");
        assert_eq!(left_end.reflectance, Vec3::splat(0.2));
        assert_eq!(right_end.reflectance, Vec3::splat(0.8));
        assert_eq!(left_end.coverage, 0.4);
        assert_eq!(right_end.coverage, 0.4);
    }

    #[test]
    fn ordered_layers_and_absorption_change_transport() {
        let base = LayerNode::terminal(TerminalResponse::new(Vec3::splat(0.2), Vec3::splat(0.6)));
        let red = LayerSpec::new(1.45, 0.03, Vec3::new(20.0, 1.0, 1.0));
        let blue = LayerSpec::new(1.65, 0.02, Vec3::new(1.0, 1.0, 20.0));
        let red_first = LayeredReference::new(
            LayerNode::layer(red, LayerNode::layer(blue, base.clone())),
            1.0,
        )
        .expect("red first")
        .evaluate(0.7)
        .expect("red-first response");
        let blue_first = LayeredReference::new(
            LayerNode::layer(blue, LayerNode::layer(red, base.clone())),
            1.0,
        )
        .expect("blue first")
        .evaluate(0.7)
        .expect("blue-first response");
        let absorbing_red = LayeredReference::new(LayerNode::layer(red, base.clone()), 1.0)
            .expect("absorbing red layer")
            .evaluate(0.7)
            .expect("absorbing-red response");
        let clear_red =
            LayeredReference::new(LayerNode::layer(LayerSpec::clear(1.45, 0.03), base), 1.0)
                .expect("clear red layer")
                .evaluate(0.7)
                .expect("clear-red response");
        assert!(
            absorbing_red.transmittance.x < clear_red.transmittance.x,
            "absorption must suppress red transport"
        );
        assert!(
            red_first.reflectance.sub(blue_first.reflectance).length() > 1.0e-4,
            "layer order must remain observable"
        );
    }

    #[test]
    fn lossless_layer_transport_conserves_energy() {
        let base = LayerNode::terminal(TerminalResponse::opaque(Vec3::ONE));
        let stack = LayeredReference::new(
            LayerNode::layer(
                LayerSpec::clear(1.5, 0.01),
                LayerNode::layer(LayerSpec::clear(1.33, 0.02), base),
            ),
            1.0,
        )
        .expect("lossless stack");
        for &cos_i in &[1.0, 0.8, 0.5, 0.1] {
            let response = stack.evaluate(cos_i).expect("finite response");
            for channel in [
                response.reflectance.x,
                response.reflectance.y,
                response.reflectance.z,
            ] {
                assert!(
                    close(channel, 1.0, 2.0e-4),
                    "opaque lossless stack R={channel}"
                );
            }
            assert!(response.transmittance.max_component() <= ENERGY_EPS);
            assert!(response.absorbed.max_component() <= ENERGY_EPS);
        }
    }

    #[test]
    fn sample_and_pdf_are_transport_consistent() {
        let stack = clear_stack();
        let response = stack.evaluate(0.8).expect("response");
        let mut rng = Rng::seed(0x51A7);
        let mut mean = Vec3::ZERO;
        let mut reflected = 0_u32;
        let mut transmitted = 0_u32;
        let sample_count = 20_000.0;
        for _ in 0..20_000 {
            let sample = stack.sample(0.8, &mut rng).expect("sample");
            let expected_pdf = stack.pdf(0.8, sample.event).expect("event pdf");
            assert!(close(sample.pdf, expected_pdf, 1.0e-7));
            mean = mean.add(sample.weight);
            match sample.event {
                TransportEvent::Reflect => reflected += 1,
                TransportEvent::Transmit => transmitted += 1,
                TransportEvent::Absorb => {}
            }
        }
        mean = mean.scale(1.0 / sample_count);
        assert!(
            (mean.x - (response.reflectance.x + response.transmittance.x + response.absorbed.x))
                .abs()
                < 0.02
        );
        assert!(
            (mean.y - (response.reflectance.y + response.transmittance.y + response.absorbed.y))
                .abs()
                < 0.02
        );
        assert!(
            (mean.z - (response.reflectance.z + response.transmittance.z + response.absorbed.z))
                .abs()
                < 0.02
        );
        assert!(reflected > 100, "reflection event was never sampled");
        assert!(transmitted > 100, "transmission event was never sampled");
    }

    #[test]
    fn invalid_inputs_and_budgets_fail_closed() {
        let terminal = LayerNode::terminal(TerminalResponse::opaque(Vec3::splat(0.2)));
        assert_eq!(
            LayeredReference::new(terminal.clone(), -0.1),
            Err(LayerError::InvalidCoverage)
        );
        assert_eq!(
            LayeredReference::new(LayerNode::mix(terminal.clone(), terminal.clone(), 1.1), 1.0),
            Err(LayerError::InvalidMixWeight)
        );
        assert_eq!(
            LayeredReference::new(LayerNode::layer(LayerSpec::clear(0.0, 1.0), terminal), 1.0),
            Err(LayerError::InvalidIor)
        );
        let mut too_deep = LayerNode::terminal(TerminalResponse::opaque(Vec3::splat(0.2)));
        for _ in 0..MAX_LAYER_DEPTH {
            too_deep = LayerNode::layer(LayerSpec::clear(1.5, 0.0), too_deep);
        }
        assert_eq!(
            LayeredReference::new(too_deep, 1.0),
            Err(LayerError::LayerDepthExceeded)
        );
        let valid = clear_stack();
        assert_eq!(valid.evaluate(0.0), Err(LayerError::InvalidCosine));
        assert_eq!(valid.evaluate(f32::NAN), Err(LayerError::InvalidCosine));
    }
}
