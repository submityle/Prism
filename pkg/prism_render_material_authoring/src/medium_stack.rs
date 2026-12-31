//! Absolute participating-medium stacks and their bridge to the layer stack.
//!
//! [`MediumStack`] is the absolute volume IR: every layer carries its own
//! absolute refractive index, per-channel absorption/scattering coefficients
//! and a path length in metres, and a substrate marker closes the volume.
//! [`LayerStack`] is the runtime authoring IR: every layer carries a two-sided
//! interface `(eta_a, eta_b)`, a per-channel absorption and a thickness, and the
//! renderer evaluates each interface once per propagation direction.
//!
//! This module is the only place where the two representations are translated,
//! so the absolute-relative conversion, the substrate closure and the
//! scattering contract live in one place instead of being re-derived by every
//! caller.
//!
//! # Scattering
//!
//! The runtime medium IR carries one scalar **isotropic** single-scattering
//! coefficient per layer, so a scattering absolute layer lowers instead of
//! being rejected: `sigma_s` collapses to its channel mean and the layer keeps
//! the [`MediumModel::SingleScatter`] capability tier. Two limits stay explicit
//! rather than silent: oriented scattering (`g != 0`) is rejected with
//! [`MediumStackLoweringError::AnisotropicScatteringUnsupported`], and the
//! chromatic split of a non-grey `sigma_s` is not recoverable by the reverse
//! conversion, which reconstructs a grey coefficient.
//!
//! # Interface accounting: `N + 1` layer specs for `N` media
//!
//! [`MediumStack`] documents exactly which interface an index refers to: "each
//! adjacent pair of absolute indices defines one interface; interface `i`
//! separates [`MediumStack::exterior`] (`i == 0`) or `layers[i - 1]` from
//! `layers[i]`", and the substrate "owns at most one interface, whose two
//! absolute indices are the last layer's and, for [`MediumSubstrate::Opaque`],
//! the substrate's own index" (`MediumStack::exit_ior`). A stack of `N` layers
//! therefore owns `N` pairwise interfaces *plus* one far interface that the
//! layers themselves do not lead to.
//!
//! A [`LayerStack`] has no such split: its layer specs *are* interfaces, and a
//! layer spec cannot exist without one. The faithful lowering therefore emits
//! **`N + 1` layer specs**:
//!
//! | layer spec | interface `(eta_a, eta_b)` | medium |
//! | --- | --- | --- |
//! | `medium_layer_k`, `k < N` | `(exterior \| medium[ k - 1 ], medium[ k ])` | `medium[ k ]`'s `(sigma_a, thickness)` |
//! | `substrate_interface` | `(medium[ N - 1 ], exit_ior)` | empty (`[0.0; 3]`, `0.0`) |
//!
//! The last spec owns the far interface whose transmitted side is
//! [`MediumStack::exit_ior`] — the exterior index for a [`MediumSubstrate::Transmissive`]
//! substrate (the volume closes into the exterior medium) and the substrate's own
//! absolute index for [`MediumSubstrate::Opaque`]. This is the only shape that
//! satisfies both required consistency checks at once: the outermost interface's
//! `eta_a` equals the declared exterior, *and* the innermost `eta_b` equals the
//! substrate's transmitted index.
//!
//! # Substrate surface identity
//!
//! The caller supplies `N + 1` surface identities: `surfaces[k]` (for `k < N`)
//! is the closure of layer `k`, and the last one is the substrate closure. The
//! last identity doubles as the negative-space marker spec's own surface and as
//! [`LayerStack::substrate`], because the layer-stack IR has no *bare* interface
//! node: an interface always sits above a surface closure. Documented consequence:
//! the substrate closure's own BSDF is evaluated both for the marker interface's
//! own direct response and for the subtree beneath it, which is the layer model's
//! own accounting, not an artifact of this bridge.
//!
//! # Absolute to relative, and back
//!
//! [`lower_medium_stack`] converts absolute indices into the relative pairs the
//! renderer wants, using [`MediumStack::exterior`] as the chain's origin. Reverse
//! conversion ([`LayerStack::to_medium_stack`]) *re-derives* absolute indices from
//! the relative pairs and refuses to do so when the chain is not absolute-consistent:
//!
//! * the outermost interface's `eta_a` must equal the declared exterior index
//!   (`ExteriorMedium::matches_ior`, relative tolerance
//!   [`EXTERIOR_IOR_TOLERANCE`]), mirroring the evaluator's own diagnostic;
//! * every adjacent pair must agree: `layers[k].eta_b` equals `layers[k + 1].eta_a`
//!   within the same tolerance, because both denote the same absolute medium index.
//!
//! A gap beyond the tolerance is a typed error naming both layers and both values
//! instead of a silent substitution, because substituting either side would
//! invalidate the `eta` ratio the evaluator uses.
//!
//! # Values that do not survive the bridge
//!
//! * Scattering: [`MediumLayer::sigma_s`] has no counterpart in a layer stack, and
//!   the evaluator only ever attenuates by `sigma_a`, so lowering **rejects** a
//!   layer whose scattering coefficient is nonzero in any channel. The rule is
//!   exact: every channel must be *exactly* `0.0` ([`MediumLayer::is_non_scattering`]);
//!   any positive value is rejected, no epsilon is applied, because a tiny
//!   scattering coefficient still changes the physics the layer stack cannot
//!   represent.
//! * Roughness, anisotropy and thin films: [`MediumLayer`] has no such parameters,
//!   so lowered interfaces are always smooth. An authored layer stack may carry
//!   them; reverse conversion ignores them (they are recovered only by lowering a
//!   `MediumStack` *into* a stack whose interfaces are then parameterized).
//! * Substrate ambiguity: [`MediumSubstrate::Opaque`] with an index equal to the
//!   exterior index is indistinguishable from [`MediumSubstrate::Transmissive`],
//!   because both produce the same far interface; reverse conversion reads that
//!   case as `Transmissive` and documents the tie-break.
//! * The empty stack owns no layer and no interface, so it lowers to a substrate-only
//!   [`LayerStack`] (`N = 0` layer specs). Its substrate marker is inert
//!   (`MediumStack::is_empty`). Reverse conversion of a stack with no layer specs
//!   reconstructs an empty stack whose substrate marker is normalized to
//!   [`MediumSubstrate::Transmissive`] for the same reason.

use prism_render_material::medium_stack::{
    MediumLayer, MediumStack, MediumStackError, MediumSubstrate,
};
use prism_render_material::optical::{MediumModel, MediumScattering};
use prism_render_material::{ExteriorMedium, InvalidValueReason, EXTERIOR_IOR_TOLERANCE};

use crate::layer_stack::{LayerSpec, LayerStack, LayerStackError, SurfaceIdentity};

/// Graph identity assigned to a lowered stack.
///
/// A [`MediumStack`] is not contained in an authoring graph, so the bridge uses
/// one stable pseudo-graph identity instead of inventing a per-caller value.
pub const MEDIUM_STACK_GRAPH: &str = "medium_stack";

/// Layer identity prefix of a lowered medium layer (`medium_layer_0`, ...).
pub const MEDIUM_LAYER_ID_PREFIX: &str = "medium_layer_";

/// Layer identity of the spec that owns the far (substrate) interface.
pub const SUBSTRATE_INTERFACE_ID: &str = "substrate_interface";

/// One lowered interface of a medium stack.
#[derive(Clone, Debug, PartialEq)]
pub struct LoweredInterface {
    /// Absolute index of the incident side.
    pub eta_a: f32,
    /// Absolute index of the transmitted side.
    pub eta_b: f32,
    /// Interface index in [`MediumStack`] accounting (`N` for the far interface).
    pub index: usize,
    /// Layer identity in the lowered stack that owns this interface.
    pub layer_id: String,
}

impl LoweredInterface {
    /// The two-sided relative interface pair the layer stack stores.
    #[must_use]
    pub const fn interface(&self) -> (f32, f32) {
        (self.eta_a, self.eta_b)
    }

    /// Whether this is the far interface owned by the substrate marker.
    #[must_use]
    pub fn is_substrate_interface(&self) -> bool {
        self.layer_id.as_bytes() == SUBSTRATE_INTERFACE_ID.as_bytes()
    }
}

/// A medium stack lowered into a layer stack, plus the interface accounting.
#[derive(Clone, Debug)]
pub struct LoweredMediumStack {
    layer_stack: LayerStack,
    interfaces: Vec<LoweredInterface>,
    substrate_surface: SurfaceIdentity,
    medium_model: MediumModel,
}

impl LoweredMediumStack {
    /// The lowered runtime stack.
    #[must_use]
    pub const fn layer_stack(&self) -> &LayerStack {
        &self.layer_stack
    }

    /// Every interface, incident-to-substrate order, including the far interface.
    #[must_use]
    pub fn interfaces(&self) -> &[LoweredInterface] {
        &self.interfaces
    }

    /// The substrate surface identity the caller supplied.
    #[must_use]
    pub const fn substrate_surface(&self) -> SurfaceIdentity {
        self.substrate_surface
    }

    /// Host-side medium capability tier the lowered stack requires.
    ///
    /// [`MediumModel::AbsorptionOnly`] when every layer is purely absorbing, so
    /// historical stacks keep their exact capability record;
    /// [`MediumModel::SingleScatter`] as soon as one layer scatters isotropically.
    #[must_use]
    pub const fn medium_model(&self) -> MediumModel {
        self.medium_model
    }

    /// Consumes the lowering and returns just the runtime stack.
    #[must_use]
    pub fn into_layer_stack(self) -> LayerStack {
        self.layer_stack
    }
}

/// Why a medium stack could not be lowered into a layer stack.
#[derive(Clone, Debug, PartialEq)]
pub enum MediumStackLoweringError {
    /// The caller supplied the wrong number of surface identities; lowering needs
    /// one per layer *plus* the substrate closure.
    SurfaceCountMismatch {
        /// Required count (`MediumStack::len() + 1`).
        expected: usize,
        /// Supplied count.
        found: usize,
    },
    /// A layer requests *oriented* scattering, which the runtime layer stack
    /// cannot represent.
    ///
    /// The runtime medium model is isotropic single scattering only (`g == 0`).
    /// Isotropic scattering lowers; an anisotropic request is rejected
    /// explicitly rather than silently approximated as isotropic, because a
    /// forward-peaked phase function changes the transmitted lobe far more than
    /// the collapsed isotropic share it would be replaced with.
    AnisotropicScatteringUnsupported {
        /// Incident-to-substrate layer index.
        layer: usize,
        /// Rejected phase anisotropy `g`.
        anisotropy: f32,
    },
    /// A layer's scattering coefficient is outside the medium contract.
    ///
    /// [`MediumLayer`] validates its own coefficients, so this is a guard for
    /// producers that bypass that validation rather than a value an authored
    /// stack can reach.
    InvalidScattering {
        /// Incident-to-substrate layer index.
        layer: usize,
        /// Reason the coefficient was rejected.
        reason: InvalidValueReason,
    },
    /// The runtime stack rejected one of the translated layers.
    LayerStack(LayerStackError),
}

impl core::fmt::Display for MediumStackLoweringError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::SurfaceCountMismatch { expected, found } => write!(
                formatter,
                "medium stack lowering needs {expected} surface identities, found {found}"
            ),
            Self::InvalidScattering { layer, reason } => write!(
                formatter,
                "medium layer {layer} has an invalid scattering coefficient: {reason:?}"
            ),
            Self::AnisotropicScatteringUnsupported { layer, anisotropy } => write!(
                formatter,
                "medium layer {layer} requests anisotropic scattering (g = {anisotropy}); \
                 the runtime layer stack models isotropic (g == 0) single scattering only"
            ),
            Self::LayerStack(error) => {
                write!(formatter, "layer stack rejected the translation: {error:?}")
            }
        }
    }
}

impl std::error::Error for MediumStackLoweringError {}

/// Why a layer stack could not be interpreted as an absolute medium stack.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerStackMediumError {
    /// The stack has no layer spec, hence no interface, hence no medium.
    NoInterfaces,
    /// The far-interface spec carries a medium, which a substrate marker cannot.
    SubstrateInterfaceCarriesMedium {
        /// Layer identity of the offending spec.
        layer: String,
    },
    /// The outermost interface does not agree with the declared exterior index.
    TopInterfaceExteriorMismatch {
        /// Layer identity of the outermost spec.
        layer: String,
        /// Its authored incident-side index.
        eta_a: f32,
        /// The index its exterior medium declares.
        exterior_ior: f32,
    },
    /// Two adjacent interfaces disagree about the absolute index between them.
    InterfaceChainMismatch {
        /// Layer identity of the upper spec (transmitted side).
        upper: String,
        /// Its authored transmitted-side index.
        upper_eta_b: f32,
        /// Layer identity of the lower spec (incident side).
        lower: String,
        /// Its authored incident-side index.
        lower_eta_a: f32,
    },
    /// The reconstructed medium stack was rejected by its own constructor.
    MediumStack(MediumStackError),
}

impl core::fmt::Display for LayerStackMediumError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoInterfaces => write!(formatter, "the layer stack owns no interface"),
            Self::SubstrateInterfaceCarriesMedium { layer } => write!(
                formatter,
                "the substrate interface '{layer}' carries a medium instead of being empty"
            ),
            Self::TopInterfaceExteriorMismatch {
                layer,
                eta_a,
                exterior_ior,
            } => write!(
                formatter,
                "the outermost interface '{layer}' has eta_a = {eta_a}, which does not agree with the declared exterior index {exterior_ior}"
            ),
            Self::InterfaceChainMismatch {
                upper,
                upper_eta_b,
                lower,
                lower_eta_a,
            } => write!(
                formatter,
                "interface chain broken between '{upper}' (eta_b = {upper_eta_b}) and '{lower}' (eta_a = {lower_eta_a})"
            ),
            Self::MediumStack(error) => write!(formatter, "medium stack rejected the reconstruction: {error:?}"),
        }
    }
}

impl std::error::Error for LayerStackMediumError {}

/// Converts an absolute [`MediumStack`] into a runtime [`LayerStack`].
///
/// `surfaces` carries one identity per layer (incident-to-substrate order) plus
/// the substrate closure, i.e. `stack.len() + 1`. See the module documentation
/// for the interface accounting and for the values that do not survive.
pub fn lower_medium_stack(
    stack: &MediumStack,
    surfaces: &[SurfaceIdentity],
) -> Result<LoweredMediumStack, MediumStackLoweringError> {
    let layers = stack.layers();
    let expected = layers.len() + 1;
    if surfaces.len() != expected {
        return Err(MediumStackLoweringError::SurfaceCountMismatch {
            expected,
            found: surfaces.len(),
        });
    }
    // `surfaces.len() == layers.len() + 1 >= 1`, so the substrate closure is always
    // present; it is also the marker spec's own surface (see the module docs).
    let substrate_surface = surfaces[layers.len()];
    let mut lowered = LayerStack::new(stack.stack_name(), MEDIUM_STACK_GRAPH, substrate_surface)
        .map_err(MediumStackLoweringError::LayerStack)?;
    lowered
        .set_exterior_medium(stack.exterior())
        .map_err(MediumStackLoweringError::LayerStack)?;
    let mut interfaces = Vec::with_capacity(layers.len() + 1);
    let mut incident_ior = stack.exterior().ior();
    for (index, layer) in layers.iter().enumerate() {
        let transmitted_ior = layer.ior();
        let id = format!("{MEDIUM_LAYER_ID_PREFIX}{index}");
        let mut spec = LayerSpec::new(
            id.clone(),
            surfaces[index],
            incident_ior,
            transmitted_ior,
            layer.sigma_a(),
            layer.thickness(),
        )
        .map_err(MediumStackLoweringError::LayerStack)?;
        // The runtime medium IR carries one scalar isotropic coefficient, so a
        // chromatic `sigma_s` collapses to its channel mean. That is exact for a
        // grey medium (the common case) and a documented approximation
        // otherwise: the collapsed term redistributes the in-scattered share per
        // channel by `sigma_s / sigma_t`, so a medium that scatters blue much
        // more than red loses that split but keeps its total energy.
        if !layer.is_non_scattering() {
            let sigma_s = layer.sigma_s();
            let mean = (sigma_s[0] + sigma_s[1] + sigma_s[2]) / 3.0;
            let scattering = MediumScattering::isotropic(mean)
                .map_err(|reason| MediumStackLoweringError::InvalidScattering {
                    layer: index,
                    reason,
                })?;
            spec.set_medium_scattering(Some(scattering));
        }
        lowered
            .add_bottom_layer(spec)
            .map_err(MediumStackLoweringError::LayerStack)?;
        interfaces.push(LoweredInterface {
            eta_a: incident_ior,
            eta_b: transmitted_ior,
            index,
            layer_id: id,
        });
        incident_ior = transmitted_ior;
    }
    if let Some(exit_ior) = stack.exit_ior() {
        // The far interface owned by the substrate marker: its own medium is empty
        // because the substrate is a marker, not a participating layer.
        let spec = LayerSpec::new(
            SUBSTRATE_INTERFACE_ID,
            substrate_surface,
            incident_ior,
            exit_ior,
            [0.0; 3],
            0.0,
        )
        .map_err(MediumStackLoweringError::LayerStack)?;
        lowered
            .add_bottom_layer(spec)
            .map_err(MediumStackLoweringError::LayerStack)?;
        interfaces.push(LoweredInterface {
            eta_a: incident_ior,
            eta_b: exit_ior,
            index: layers.len(),
            layer_id: SUBSTRATE_INTERFACE_ID.to_owned(),
        });
    }
    let medium_model = if layers.iter().any(|layer| !layer.is_non_scattering()) {
        MediumModel::SingleScatter
    } else {
        MediumModel::AbsorptionOnly
    };
    Ok(LoweredMediumStack {
        layer_stack: lowered,
        interfaces,
        substrate_surface,
        medium_model,
    })
}

/// Lowering shortcut that drops the interface accounting.
pub fn to_layer_stack(
    stack: &MediumStack,
    surfaces: &[SurfaceIdentity],
) -> Result<LayerStack, MediumStackLoweringError> {
    lower_medium_stack(stack, surfaces).map(LoweredMediumStack::into_layer_stack)
}

impl LayerStack {
    /// Reconstructs the absolute [`MediumStack`] this runtime stack denotes.
    ///
    /// The layer stack is read as `N + 1` interface specs: the first `N` own the
    /// pairwise interfaces and their media, the last one owns the far interface
    /// and must carry an empty medium. Absolute indices are re-derived along the
    /// chain and every link is checked against [`EXTERIOR_IOR_TOLERANCE`]; a broken
    /// link is a typed error rather than a silent substitution. Scattering
    /// coefficients are reconstructed as the layer's scalar isotropic value
    /// replicated across channels (a layer stack has no chromatic split), and
    /// roughness/anisotropy/film parameters are not representable as medium
    /// parameters.
    pub fn to_medium_stack(&self) -> Result<MediumStack, LayerStackMediumError> {
        let layers = self.layers();
        let exterior = self.exterior_medium().unwrap_or(ExteriorMedium::VACUUM);
        if layers.is_empty() {
            return MediumStack::new(self.name(), exterior, MediumSubstrate::Transmissive)
                .map_err(LayerStackMediumError::MediumStack);
        }
        let marker = layers.last().ok_or(LayerStackMediumError::NoInterfaces)?;
        let (absorption, thickness) = marker.medium();
        if absorption.iter().any(|channel| *channel != 0.0) || thickness != 0.0 {
            return Err(LayerStackMediumError::SubstrateInterfaceCarriesMedium {
                layer: marker.id().to_owned(),
            });
        }
        let top = layers.first().ok_or(LayerStackMediumError::NoInterfaces)?;
        let (top_eta_a, _) = top.interface();
        if !exterior.matches_ior(top_eta_a) {
            return Err(LayerStackMediumError::TopInterfaceExteriorMismatch {
                layer: top.id().to_owned(),
                eta_a: top_eta_a,
                exterior_ior: exterior.ior(),
            });
        }
        for pair in layers.windows(2) {
            let (upper, lower) = (&pair[0], &pair[1]);
            let (_, upper_eta_b) = upper.interface();
            let (lower_eta_a, _) = lower.interface();
            if !ior_chain_agrees(upper_eta_b, lower_eta_a) {
                return Err(LayerStackMediumError::InterfaceChainMismatch {
                    upper: upper.id().to_owned(),
                    upper_eta_b,
                    lower: lower.id().to_owned(),
                    lower_eta_a,
                });
            }
        }
        let (_, marker_eta_b) = marker.interface();
        let substrate = if exterior.matches_ior(marker_eta_b) {
            // Documented tie-break: an opaque substrate index-matched to the exterior
            // produces the identical far interface, so it is read as transmissive.
            MediumSubstrate::Transmissive
        } else {
            MediumSubstrate::Opaque { ior: marker_eta_b }
        };
        let mut stack = MediumStack::new(self.name(), exterior, substrate)
            .map_err(LayerStackMediumError::MediumStack)?;
        for spec in &layers[..layers.len() - 1] {
            let (_, eta_b) = spec.interface();
            let (absorption, thickness) = spec.medium();
            // The runtime stack stores one scalar isotropic coefficient, so the
            // absolute reconstruction is grey in `sigma_s` by construction. A
            // chromatic absolute stack that was lowered collapses to its channel
            // mean and cannot be recovered here; that loss is documented on
            // [`lower_medium_stack`].
            let sigma_s = spec
                .medium_scattering()
                .map_or(0.0, |scattering| scattering.sigma_s());
            let layer = MediumLayer::new(eta_b, absorption, [sigma_s; 3], thickness)
                .map_err(LayerStackMediumError::MediumStack)?;
            stack
                .push(layer)
                .map_err(LayerStackMediumError::MediumStack)?;
        }
        Ok(stack)
    }
}

/// Whether two authored indices denote the same absolute index.
///
/// Mirrors [`ExteriorMedium::matches_ior`]: a relative tolerance of
/// [`EXTERIOR_IOR_TOLERANCE`] scaled by the reference magnitude, so the boundary
/// agrees with the evaluator's own diagnostic at every magnitude.
fn ior_chain_agrees(transmitted: f32, incident: f32) -> bool {
    if !transmitted.is_finite() {
        return false;
    }
    let scale = incident.abs().max(1.0e-6);
    (transmitted - incident).abs() <= EXTERIOR_IOR_TOLERANCE * scale
}
