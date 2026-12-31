//! Typed, bounded optical-composition IR for the L0 material admission gate.
//!
//! The IR keeps parameter interpolation separate from response composition and
//! from geometric coverage.  A graph is admitted only after all reachable
//! inputs have a valid type, the dependency graph is acyclic, and its measured
//! cost fits the caller's finite budget.  The hash is derived from the
//! dependency-first topology and never from authoring node ids.

use alloc::{collections::BTreeMap, vec::Vec};
use core::fmt;

/// Version of the canonical L0 optical graph encoding.
pub const OPTICAL_IR_VERSION: u16 = 1;

/// A stable identity for the parameter schema of a terminal surface closure.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct ClosureSchemaId(u64);

impl ClosureSchemaId {
    /// Creates a schema identity. Zero is reserved and is rejected at admission.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Returns the encoded schema identity.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Stable identity of an authoring node. It is used for diagnostics only and
/// is deliberately excluded from the canonical graph hash.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct OpticalNodeId(u32);

impl OpticalNodeId {
    /// Creates a node identity.
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Returns the node identity.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The only port types admitted by the L0 optical IR.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub enum OpticalPortType {
    /// A finite scalar, used by the initial weight operators.
    Scalar,
    /// A non-negative RGB value.
    Color,
    /// A finite non-zero normal vector.
    Normal,
    /// Geometric coverage in the closed unit interval.
    Coverage,
    /// A surface response or a composited surface closure.
    SurfaceClosure,
    /// A two-sided dielectric interface.
    Interface,
    /// A homogeneous absorbing medium.
    Medium,
}

/// A typed scalar output port.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ScalarPort {
    node: OpticalNodeId,
}

/// A typed color output port.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ColorPort {
    node: OpticalNodeId,
}

/// A typed normal output port.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct NormalPort {
    node: OpticalNodeId,
}

/// A typed coverage output port.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CoveragePort {
    node: OpticalNodeId,
}

/// A typed surface-closure output port.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SurfaceClosurePort {
    node: OpticalNodeId,
    schema: Option<ClosureSchemaId>,
}

/// A typed interface output port.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct InterfacePort {
    node: OpticalNodeId,
}

/// A typed medium output port.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MediumPort {
    node: OpticalNodeId,
}

macro_rules! port_accessors {
    ($($name:ident : $ty:ty),+ $(,)?) => {
        $(
            impl $ty {
                /// Returns the node that produces this port.
                pub const fn node_id(self) -> OpticalNodeId {
                    self.node
                }

                /// Returns the statically known port type.
                pub const fn port_type(self) -> OpticalPortType {
                    OpticalPortType::$name
                }
            }
        )+
    };
}

port_accessors!(
    Scalar: ScalarPort,
    Color: ColorPort,
    Normal: NormalPort,
    Coverage: CoveragePort,
    SurfaceClosure: SurfaceClosurePort,
    Interface: InterfacePort,
    Medium: MediumPort,
);

impl SurfaceClosurePort {
    /// Returns the parameter schema when this port is still parameter-shaped.
    /// Composed responses intentionally return `None` and cannot be blended as
    /// parameters without an explicit terminal schema.
    pub const fn schema(self) -> Option<ClosureSchemaId> {
        self.schema
    }
}

/// A raw node specification accepted by the graph validator.
#[derive(Clone, Debug, PartialEq)]
pub struct OpticalNode {
    /// Diagnostic/source identity. It does not participate in hashing.
    pub id: OpticalNodeId,
    /// The operation and its input references.
    pub op: OpticalOp,
}

impl OpticalNode {
    /// Creates a raw node specification.
    pub const fn new(id: OpticalNodeId, op: OpticalOp) -> Self {
        Self { id, op }
    }
}

/// L0 optical operations and typed input references.
#[derive(Clone, Debug, PartialEq)]
pub enum OpticalOp {
    /// A scalar source. Weight consumers additionally require `[0, 1]`.
    ScalarConstant { value: f32 },
    /// A non-negative RGB source.
    ColorConstant { value: [f32; 3] },
    /// A finite non-zero normal source.
    NormalConstant { value: [f32; 3] },
    /// A geometric coverage source in `[0, 1]`.
    CoverageConstant { value: f32 },
    /// A terminal surface closure with a parameter schema and stable content key.
    SurfaceClosure {
        schema: ClosureSchemaId,
        content_hash: u64,
    },
    /// A two-sided dielectric interface.
    Interface { eta_a: f32, eta_b: f32 },
    /// A homogeneous absorbing medium with scene-space thickness.
    Medium {
        absorption: [f32; 3],
        thickness: f32,
    },
    /// Field-wise interpolation of two closures with the same parameter schema.
    ParameterBlend {
        a: OpticalNodeId,
        b: OpticalNodeId,
        weight: OpticalNodeId,
    },
    /// Area-fraction response mixture. The complete mixed PDF is retained.
    Mix {
        a: OpticalNodeId,
        b: OpticalNodeId,
        weight: OpticalNodeId,
    },
    /// Ordered interface composition: top, bottom, interface, and absorption medium.
    Layer {
        top: OpticalNodeId,
        bottom: OpticalNodeId,
        interface: OpticalNodeId,
        medium: OpticalNodeId,
    },
    /// Applies geometric coverage to a surface closure.
    Coverage {
        surface: OpticalNodeId,
        mask: OpticalNodeId,
    },
}

impl OpticalOp {
    /// Returns the fixed output port type of an operation.
    pub const fn output_type(&self) -> OpticalPortType {
        match self {
            Self::ScalarConstant { .. } => OpticalPortType::Scalar,
            Self::ColorConstant { .. } => OpticalPortType::Color,
            Self::NormalConstant { .. } => OpticalPortType::Normal,
            Self::CoverageConstant { .. } => OpticalPortType::Coverage,
            Self::SurfaceClosure { .. }
            | Self::ParameterBlend { .. }
            | Self::Mix { .. }
            | Self::Layer { .. }
            | Self::Coverage { .. } => OpticalPortType::SurfaceClosure,
            Self::Interface { .. } => OpticalPortType::Interface,
            Self::Medium { .. } => OpticalPortType::Medium,
        }
    }

    /// Returns the ordered input signature of this operation.
    pub const fn input_types(&self) -> &'static [OpticalPortType] {
        match self {
            Self::ParameterBlend { .. } | Self::Mix { .. } => &[
                OpticalPortType::SurfaceClosure,
                OpticalPortType::SurfaceClosure,
                OpticalPortType::Scalar,
            ],
            Self::Layer { .. } => &[
                OpticalPortType::SurfaceClosure,
                OpticalPortType::SurfaceClosure,
                OpticalPortType::Interface,
                OpticalPortType::Medium,
            ],
            Self::Coverage { .. } => &[OpticalPortType::SurfaceClosure, OpticalPortType::Coverage],
            _ => &[],
        }
    }

    fn dependencies(&self) -> Vec<(OpticalNodeId, &'static str)> {
        match self {
            Self::ParameterBlend { a, b, weight } | Self::Mix { a, b, weight } => {
                vec![(*a, "a"), (*b, "b"), (*weight, "weight")]
            }
            Self::Layer {
                top,
                bottom,
                interface,
                medium,
            } => vec![
                (*top, "top"),
                (*bottom, "bottom"),
                (*interface, "interface"),
                (*medium, "medium"),
            ],
            Self::Coverage { surface, mask } => {
                vec![(*surface, "surface"), (*mask, "mask")]
            }
            _ => Vec::new(),
        }
    }
}

/// Finite resource limits for L0 admission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OpticalBudget {
    /// Maximum reachable node count.
    pub max_nodes: u64,
    /// Maximum number of dependency edges.
    pub max_edges: u64,
    /// Maximum dependency depth, with a source at depth one.
    pub max_depth: u64,
    /// Maximum estimated parameter words.
    pub max_parameter_words: u64,
    /// Maximum texture bindings reserved by the program.
    pub max_texture_bindings: u64,
    /// Maximum estimated optical instruction cost.
    pub max_instruction_cost: u64,
}

impl OpticalBudget {
    /// Creates a finite budget.
    pub const fn new(
        max_nodes: u64,
        max_edges: u64,
        max_depth: u64,
        max_parameter_words: u64,
        max_texture_bindings: u64,
        max_instruction_cost: u64,
    ) -> Self {
        Self {
            max_nodes,
            max_edges,
            max_depth,
            max_parameter_words,
            max_texture_bindings,
            max_instruction_cost,
        }
    }
}

impl Default for OpticalBudget {
    fn default() -> Self {
        Self::new(256, 1_024, 64, 4_096, 128, 4_096)
    }
}

/// Measured upper-bound cost of an admitted optical program.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct OpticalCost {
    /// Reachable node count.
    pub nodes: u64,
    /// Dependency edge count.
    pub edges: u64,
    /// Maximum dependency depth.
    pub depth: u64,
    /// Estimated parameter words.
    pub parameter_words: u64,
    /// Reserved texture bindings.
    pub texture_bindings: u64,
    /// Estimated optical instruction cost.
    pub instruction_cost: u64,
}

/// Stable hash of the canonical dependency-first optical topology.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct OpticalGraphHash(u64);

impl OpticalGraphHash {
    /// Returns the hash as a portable integer.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// An explicit medium outside the authored optical stack.
///
/// The exterior medium is the medium the camera sits in: the topmost interface
/// refracts out of it and radiance leaving the stack is attenuated by its
/// absorption over an explicit path length. It is program metadata rather than
/// an [`OpticalOp`] variant so that programs which never declare one keep their
/// original topology hash and byte-identical generated shader source.
///
/// When declared, the topmost interface must have `eta_a` equal to
/// [`Self::ior`] (relative tolerance `EXTERIOR_IOR_TOLERANCE`); the reference
/// renderer, the layered CPU evaluator and WGSL codegen all diagnose a
/// mismatch instead of silently using the ratio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExteriorMedium {
    ior: f32,
    absorption: [f32; 3],
    thickness: f32,
}

/// Relative tolerance used when comparing an interface `eta_a` against the
/// declared exterior IOR. The authoring validation and every consumer share it
/// so the diagnostic boundaries agree.
pub const EXTERIOR_IOR_TOLERANCE: f32 = 1.0e-4;

impl ExteriorMedium {
    /// Vacuum (`1.0`, no absorption, zero path length).
    pub const VACUUM: Self = Self {
        ior: 1.0,
        absorption: [0.0; 3],
        thickness: 0.0,
    };

    /// Validates and creates an exterior medium.
    ///
    /// `thickness` is the length the exiting radiance travels inside the
    /// exterior medium. It is authored explicitly because the renderer has no
    /// per-point geometric distance to the camera; `0` disables the Beer
    /// attenuation exactly.
    pub fn new(ior: f32, absorption: [f32; 3], thickness: f32) -> Result<Self, OpticalError> {
        let medium = Self {
            ior,
            absorption,
            thickness,
        };
        medium.validate()?;
        Ok(medium)
    }

    /// Returns the relative index of refraction of the exterior medium.
    pub const fn ior(self) -> f32 {
        self.ior
    }

    /// Returns the per-channel exterior absorption (inverse length).
    pub const fn absorption(self) -> [f32; 3] {
        self.absorption
    }

    /// Returns the authored exit-path length inside the exterior medium.
    pub const fn thickness(self) -> f32 {
        self.thickness
    }

    /// Returns whether the exterior medium attenuates any channel.
    pub fn has_absorption(self) -> bool {
        self.thickness > 0.0 && self.absorption.iter().any(|channel| *channel > 0.0)
    }

    /// Returns `exp(-absorption * thickness)`, exactly `[1.0; 3]` at zero
    /// thickness.
    pub fn beer_transmittance(self) -> [f32; 3] {
        let mut transmittance = [1.0; 3];
        for (channel, transmittance) in transmittance.iter_mut().enumerate() {
            *transmittance = (-self.absorption[channel] * self.thickness).exp();
        }
        transmittance
    }

    /// Validates a finite positive IOR with finite non-negative absorption and
    /// path length.
    pub fn validate(self) -> Result<(), OpticalError> {
        if !self.ior.is_finite() {
            return Err(exterior_invalid("ior", InvalidValueReason::NonFinite));
        }
        if self.ior <= 0.0 {
            return Err(exterior_invalid("ior", InvalidValueReason::NonPositive));
        }
        for (index, value) in self.absorption.into_iter().enumerate() {
            if !value.is_finite() {
                return Err(exterior_invalid(
                    COMPONENT_FIELDS[index],
                    InvalidValueReason::NonFinite,
                ));
            }
            if value < 0.0 {
                return Err(exterior_invalid(
                    COMPONENT_FIELDS[index],
                    InvalidValueReason::Negative,
                ));
            }
        }
        if !self.thickness.is_finite() {
            return Err(exterior_invalid("thickness", InvalidValueReason::NonFinite));
        }
        if self.thickness < 0.0 {
            return Err(exterior_invalid("thickness", InvalidValueReason::Negative));
        }
        if !(self.absorption[0] * self.thickness).is_finite()
            || !(self.absorption[1] * self.thickness).is_finite()
            || !(self.absorption[2] * self.thickness).is_finite()
        {
            return Err(exterior_invalid("thickness", InvalidValueReason::NonFinite));
        }
        Ok(())
    }

    /// Returns whether an interface outside optical density `eta_a` matches this
    /// exterior medium within [`EXTERIOR_IOR_TOLERANCE`].
    pub fn matches_ior(self, eta_a: f32) -> bool {
        if !eta_a.is_finite() {
            return false;
        }
        let scale = self.ior.abs().max(1.0e-6);
        (eta_a - self.ior).abs() <= EXTERIOR_IOR_TOLERANCE * scale
    }
}

impl Default for ExteriorMedium {
    fn default() -> Self {
        Self::VACUUM
    }
}

/// Authored GGX anisotropy of a rough interface's microfacet distribution.
///
/// Anisotropy stretches the evaluated interface lobe along the tangent axis and
/// is rotationally symmetric otherwise: `anisotropy == 0` is the isotropic lobe
/// and reproduces it bit-exactly, so every interface authored without
/// anisotropy keeps its previous optical response *and* its previous program
/// hash. `rotation` is a turn of the interface tangent frame around the
/// interface normal, in radians.
///
/// Values are validated by [`Self::new`]: both fields must be finite and
/// `anisotropy` must lie in `[0, 1]`. `rotation` is *normalised* into
/// `(-PI, PI]` rather than rejected, because a turn of `2*PI` names the same
/// tangent frame and normalising keeps the program hash stable for equivalent
/// authoring.
///
/// Anisotropy is compile-time program metadata, not a runtime override: every
/// interface parameter word is already in use. It only participates in the
/// program hash when non-zero (marker `0xF4`, see [`hash_program`]), so
/// isotropic programs stay byte-identical.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterfaceAnisotropy {
    /// GGX anisotropy strength in `[0, 1]`; `0` is the isotropic lobe.
    pub anisotropy: f32,
    /// Tangent-frame rotation around the interface normal, in radians,
    /// normalised into `(-PI, PI]`.
    pub rotation: f32,
}

impl InterfaceAnisotropy {
    /// The isotropic default: no stretch and no rotation.
    pub const ISOTROPIC: Self = Self {
        anisotropy: 0.0,
        rotation: 0.0,
    };

    /// Creates validated interface anisotropy.
    ///
    /// Both fields must be finite; `anisotropy` must lie in `[0, 1]`. The
    /// rotation is normalised into `(-PI, PI]`.
    pub fn new(anisotropy: f32, rotation: f32) -> Result<Self, InvalidValueReason> {
        if !anisotropy.is_finite() || !rotation.is_finite() {
            return Err(InvalidValueReason::NonFinite);
        }
        if !(0.0..=1.0).contains(&anisotropy) {
            return Err(InvalidValueReason::OutsideUnitInterval);
        }
        Ok(Self {
            anisotropy,
            rotation: normalize_anisotropy_rotation(rotation),
        })
    }

    /// Returns whether this anisotropy names the isotropic lobe.
    pub fn is_isotropic(self) -> bool {
        self.anisotropy == 0.0
    }
}

impl Default for InterfaceAnisotropy {
    fn default() -> Self {
        Self::ISOTROPIC
    }
}

/// Two-scale ("glint") interface: a density-weighted mixture of the authored
/// GGX lobe and a narrowed "glitter" lobe.
///
/// A fraction `density` of the micro-surface reflects through facets whose
/// alpha is narrowed to `authored_alpha * scale` (`authored_alpha` is the
/// roughness remap of the interface, `roughness^2`), while the remaining
/// `1 - density` keeps the authored lobe. The mixture never adds energy: it is
/// a convex combination of two normalised lobes, evaluated at the *same*
/// sampled half vector, so the interface stays a single energy-bounded
/// reflection lobe.
///
/// Values are validated by [`Self::new`]: both fields must be finite, `scale`
/// must lie in `[0.01, 1.0]` and `density` in `[0, 1]`. `scale == 1.0` narrows
/// nothing, so it is *stored as no glint at all* (see [`Self::is_identity`]):
/// the two sub-lobes are then bit-identical and the interface keeps exactly
/// the single-lobe hash.
///
/// Glint is compile-time program metadata, not a runtime override: every
/// interface parameter word is already in use. It only participates in the
/// program hash when it is not the identity (marker `0xF5`, see
/// [`hash_program`]), so glint-free programs stay byte-identical.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterfaceGlint {
    /// Narrowing of the glitter sub-lobe alpha in `[0.01, 1.0]`; `1.0` keeps
    /// both sub-lobes identical.
    pub scale: f32,
    /// Fraction of the micro-surface that reflects through the narrowed
    /// glitter lobe, in `[0, 1]`; `0` is the glint-free interface.
    pub density: f32,
}

impl InterfaceGlint {
    /// The glint-free default: no glitter facets, no lobe narrowing.
    pub const IDENTITY: Self = Self {
        scale: 1.0,
        density: 0.0,
    };

    /// Creates validated interface glint.
    ///
    /// Both fields must be finite; `scale` must lie in `[0.01, 1.0]` and
    /// `density` in `[0, 1]`.
    pub fn new(scale: f32, density: f32) -> Result<Self, InvalidValueReason> {
        if !scale.is_finite() || !density.is_finite() {
            return Err(InvalidValueReason::NonFinite);
        }
        if !(0.01..=1.0).contains(&scale) {
            return Err(InvalidValueReason::OutsideUnitInterval);
        }
        if !(0.0..=1.0).contains(&density) {
            return Err(InvalidValueReason::OutsideUnitInterval);
        }
        Ok(Self { scale, density })
    }

    /// Returns whether this glint names the single-lobe interface exactly.
    ///
    /// `density == 0` selects the base lobe everywhere, and `scale == 1.0`
    /// narrows nothing, so both are the identity and are never stored: the
    /// program hash and the generated source stay byte-identical to a
    /// glint-free program.
    pub fn is_identity(self) -> bool {
        self.density == 0.0 || self.scale == 1.0
    }
}

impl Default for InterfaceGlint {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Fibre ("cloth sheen") lobe of a rough-capable interface.
///
/// A woven or brushed surface is not a mirror at the fibre scale: velvet,
/// suede and felt gather light in the fibres that stand out of the
/// macro-surface normal and scatter it back as a broad, achromatic lobe that
/// peaks at grazing incidence. Neither a GGX lobe (which concentrates around
/// the mirror direction) nor a diffuse lobe (which is cosine-flat) describes
/// that, so the interface carries an *additional* fibre lobe.
///
/// The lobe is the engine's existing cloth sheen, i.e.
/// `prism_render_shading::gi::env_brdf::sheen_clearcoat::sheen_brdf`: a Charlie
/// fibre NDF with the Λ-fitted sheen visibility (Estevez–Kulla / Zeltner). The
/// interface path therefore integrates the *same* fibre model as the surface
/// path instead of a second, incompatible one; the two stay independent
/// shaders, but they agree on the physics. It is added to the GGX lobe and
/// never replaces it, so an interface is always a dielectric mirror plus an
/// optional fibre term:
///
/// ```text
/// f_sheen(v, l) = weight * (1 - n.v)^5 * D_charlie(n.h) * V_sheen(n.v, n.l)
/// ```
///
/// The Schlick term has `F0 = 0` (a fibre is a dielectric scatterer with no
/// specular head), which keeps the lobe purely a grazing rim term, and the
/// whole response is bounded by `weight` because `(1 - n.v)^5 <= 1` and the
/// sheen visibility is normalised over the hemisphere (see
/// `sheen_clearcoat::sheen_directional_albedo` and the energy tests of
/// `layered`).
///
/// Values are validated by [`Self::new`]: `roughness` must lie in `(0, 1]`
/// (a zero-width fibre lobe has no meaning and is not the same thing as "no
/// sheen") and `weight` in `[0, 1]`. `weight == 0` is *stored as no sheen at
/// all* (see [`Self::is_identity`]): the interface then keeps exactly the
/// sheen-free program hash and the sheen-free generated source.
///
/// Sheen, like glint, is compile-time program metadata: every interface
/// parameter word is already in use, and the lobe is baked into the emitted
/// source. It participates in the program hash only when it is not the
/// identity (marker `0xF7`, see [`hash_program`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterfaceSheen {
    /// Fibre roughness in `(0, 1]`; small values give a tight fibre glint, `1`
    /// a fully diffuse cloth. `0.5` is the authored default (unused while the
    /// weight is zero).
    pub roughness: f32,
    /// Strength of the added fibre lobe in `[0, 1]`; `0` is the sheen-free
    /// interface.
    pub weight: f32,
}

impl InterfaceSheen {
    /// The sheen-free default: no fibre lobe, no added energy.
    pub const IDENTITY: Self = Self {
        roughness: 0.5,
        weight: 0.0,
    };

    /// Creates validated interface sheen.
    ///
    /// Both fields must be finite; `roughness` must lie in `(0, 1]` and
    /// `weight` in `[0, 1]`.
    pub fn new(roughness: f32, weight: f32) -> Result<Self, InvalidValueReason> {
        if !roughness.is_finite() || !weight.is_finite() {
            return Err(InvalidValueReason::NonFinite);
        }
        // A fibre lobe of zero width is not a limit of the model: the Charlie
        // NDF is only normalised for a strictly positive alpha, so this is the
        // same closed interval the glint scale uses, minus zero.
        if !(0.0..=1.0).contains(&roughness) || roughness == 0.0 {
            return Err(InvalidValueReason::OutsideUnitInterval);
        }
        if !(0.0..=1.0).contains(&weight) {
            return Err(InvalidValueReason::OutsideUnitInterval);
        }
        Ok(Self { roughness, weight })
    }

    /// Returns whether this sheen names the sheen-free interface exactly.
    ///
    /// `weight == 0` adds nothing to the reflection, so it is never stored: the
    /// program hash and the generated source stay byte-identical to a program
    /// authored before sheen existed.
    pub fn is_identity(self) -> bool {
        self.weight == 0.0
    }
}

impl Default for InterfaceSheen {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Largest Henyey-Greenstein anisotropy the material IR accepts.
///
/// A phase function sharper than this cannot be represented by the two-flux
/// delta scaling at all, so the IR rejects it instead of approximating.
pub const MAX_MEDIUM_ANISOTROPY: f32 = 0.99;

/// Single-scattering metadata of a homogeneous medium.
///
/// A medium node is otherwise a pure absorber: it attenuates the transported
/// radiance by `exp(-sigma_a * d / cos)` and never re-emits. Scattering adds a
/// scalar scattering coefficient on top of the per-channel absorption, which
/// turns the medium into a *single-scatter* participant. This is a real-time
/// approximation, not a stochastic random walk: see
/// [`MediumModel`] and the layered transport for the exact energy model and its
/// validity bounds.
///
/// Scattering carries a Henyey-Greenstein anisotropy `g` in
/// `[-MAX_MEDIUM_ANISOTROPY, MAX_MEDIUM_ANISOTROPY]`, but the emitted transport
/// is a two-flux model with no phase function: `g` is honoured through a
/// *delta scaling* of the forward share only, `sigma_s * (1 - max(g, 0))`,
/// because a fraction `g` of the collisions does not redirect the flux and must
/// not count as diffusion. Backward anisotropy (`g < 0`) is therefore carried,
/// hashed and reported, but not represented beyond what the two-flux already
/// does; the measured error of that choice is recorded in the design report.
///
/// Scattering is compile-time program metadata, not a runtime override: every
/// medium parameter word is already in use. It only participates in the
/// program hash when `sigma_s > 0` (marker `0xF6`, see [`hash_program`]), so
/// purely absorbing programs stay byte-identical.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediumScattering {
    sigma_s: f32,
    g: f32,
}

impl MediumScattering {
    /// No scattering: the historical absorption-only medium.
    pub const NONE: Self = Self { sigma_s: 0.0, g: 0.0 };

    /// Creates validated scattering with Henyey-Greenstein anisotropy.
    ///
    /// `sigma_s` must be finite and non-negative. `g` must be finite and within
    /// `+-`[`MAX_MEDIUM_ANISOTROPY`]; anything outside is
    /// [`InvalidValueReason::UnsupportedScatteringAnisotropy`] because a phase
    /// function that sharp is beyond what a two-flux model can express at all.
    pub fn new(sigma_s: f32, g: f32) -> Result<Self, InvalidValueReason> {
        if !sigma_s.is_finite() || !g.is_finite() {
            return Err(InvalidValueReason::NonFinite);
        }
        if sigma_s < 0.0 {
            return Err(InvalidValueReason::Negative);
        }
        if g.abs() > MAX_MEDIUM_ANISOTROPY {
            return Err(InvalidValueReason::UnsupportedScatteringAnisotropy);
        }
        Ok(Self { sigma_s, g })
    }

    /// Returns the scattering coefficient that survives forward delta scaling.
    ///
    /// A fraction `g` of the collisions in a forward-scattering medium leaves
    /// the direction unchanged, so only `sigma_s * (1 - g)` behaves like the
    /// diffusion a two-flux model describes. Backward anisotropy keeps the full
    /// coefficient: the two-flux `R` term already answers for it.
    pub fn forward_scattering(self) -> f32 {
        self.sigma_s * (1.0 - self.g.max(0.0))
    }

    /// Creates validated isotropic scattering from a scalar coefficient.
    pub fn isotropic(sigma_s: f32) -> Result<Self, InvalidValueReason> {
        Self::new(sigma_s, 0.0)
    }

    /// Returns the scalar scattering coefficient `sigma_s`.
    pub const fn sigma_s(self) -> f32 {
        self.sigma_s
    }

    /// Returns the Henyey-Greenstein anisotropy: `0` isotropic, positive
    /// forward, negative backward.
    pub const fn g(self) -> f32 {
        self.g
    }

    /// Returns whether this metadata names the absorption-only medium exactly.
    ///
    /// `sigma_s == 0` is the historical medium: it is never stored, so such a
    /// program keeps the exact byte stream (and hash) it had before scattering
    /// existed.
    pub fn is_none(self) -> bool {
        self.sigma_s == 0.0
    }
}

impl Default for MediumScattering {
    fn default() -> Self {
        Self::NONE
    }
}

/// Which transport model a medium node is compiled with.
///
/// This is the host-side capability tier of a medium: it is queryable so a
/// caller (budget negotiation, layer-stack preview, diagnostic) can tell a
/// purely absorbing medium from one that carries the single-scatter
/// approximation without inspecting the generated source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MediumModel {
    /// `sigma_s == 0`: Beer-Lambert attenuation of the direct transmission.
    AbsorptionOnly,
    /// `sigma_s > 0`: the direct beam is attenuated by `sigma_a + sigma_s` and
    /// the single-scattered fraction is re-emitted isotropically into the
    /// transmission lobe.
    SingleScatter,
}

impl MediumModel {
    /// Classifies a medium by its authored scattering metadata.
    pub fn of(scattering: Option<MediumScattering>) -> Self {
        match scattering {
            Some(scattering) if !scattering.is_none() => Self::SingleScatter,
            _ => Self::AbsorptionOnly,
        }
    }

    /// Returns `true` for [`Self::SingleScatter`].
    pub const fn is_single_scatter(self) -> bool {
        matches!(self, Self::SingleScatter)
    }
}

impl Default for MediumModel {
    fn default() -> Self {
        Self::AbsorptionOnly
    }
}

/// Wraps a finite rotation into `(-PI, PI]`.
///
/// A zero-anisotropy interface never stores a rotation, so wrapping can never
/// change the optical meaning of a program: it only canonicalises authoring
/// that differs by whole turns.
fn normalize_anisotropy_rotation(rotation: f32) -> f32 {
    let period = 2.0 * core::f32::consts::PI;
    let wrapped = rotation.rem_euclid(period);
    if wrapped > core::f32::consts::PI {
        wrapped - period
    } else {
        wrapped
    }
}

/// A graph that has passed structural identity checks and can be admitted with
/// a finite budget.
#[derive(Clone, Debug, PartialEq)]
pub struct OpticalGraph {
    nodes: Vec<OpticalNode>,
    root: OpticalNodeId,
    interface_roughness: BTreeMap<OpticalNodeId, f32>,
    interface_normal_variance: BTreeMap<OpticalNodeId, f32>,
    interface_anisotropy: BTreeMap<OpticalNodeId, InterfaceAnisotropy>,
    interface_glint: BTreeMap<OpticalNodeId, InterfaceGlint>,
    interface_sheen: BTreeMap<OpticalNodeId, InterfaceSheen>,
    interface_film: BTreeMap<OpticalNodeId, ThinFilm>,
    medium_scattering: BTreeMap<OpticalNodeId, MediumScattering>,
    exterior: Option<ExteriorMedium>,
}

impl OpticalGraph {
    /// Creates a graph from raw nodes. Type, cycle, and budget checks happen in
    /// [`Self::admit`] so callers can distinguish structure from admission.
    pub fn new(nodes: Vec<OpticalNode>, root: OpticalNodeId) -> Result<Self, OpticalError> {
        Self::new_with_metadata(
            nodes,
            root,
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
            None,
        )
    }

    /// Creates a graph that preserves the rough-capable interface metadata of
    /// an admitted optical program.
    pub fn from_program(program: &OpticalProgram) -> Result<Self, OpticalError> {
        Self::new_with_metadata(
            program.nodes.clone(),
            program.root,
            program.interface_roughness.clone(),
            program.interface_normal_variance.clone(),
            program.interface_anisotropy.clone(),
            program.interface_glint.clone(),
            program.interface_sheen.clone(),
            program.interface_film.clone(),
            program.medium_scattering.clone(),
            program.exterior,
        )
    }

    fn new_with_metadata(
        nodes: Vec<OpticalNode>,
        root: OpticalNodeId,
        interface_roughness: BTreeMap<OpticalNodeId, f32>,
        interface_normal_variance: BTreeMap<OpticalNodeId, f32>,
        interface_anisotropy: BTreeMap<OpticalNodeId, InterfaceAnisotropy>,
        interface_glint: BTreeMap<OpticalNodeId, InterfaceGlint>,
        interface_sheen: BTreeMap<OpticalNodeId, InterfaceSheen>,
        interface_film: BTreeMap<OpticalNodeId, ThinFilm>,
        medium_scattering: BTreeMap<OpticalNodeId, MediumScattering>,
        exterior: Option<ExteriorMedium>,
    ) -> Result<Self, OpticalError> {
        if nodes.is_empty() {
            return Err(OpticalError::EmptyGraph);
        }

        let mut ids = BTreeMap::new();
        for (index, node) in nodes.iter().enumerate() {
            if ids.insert(node.id, index).is_some() {
                return Err(OpticalError::DuplicateNodeId(node.id));
            }
        }
        if !ids.contains_key(&root) {
            return Err(OpticalError::MissingRoot(root));
        }
        // Anisotropy is metadata of a *rough-capable* interface only: it has no
        // meaning without the GGX lobe it stretches. Re-admitting a program
        // that carries it anywhere else is a contract violation.
        for (id, anisotropy) in &interface_anisotropy {
            if !ids.contains_key(id) {
                return Err(OpticalError::MissingRoot(*id));
            }
            if !interface_roughness.contains_key(id) {
                return Err(invalid(
                    *id,
                    "anisotropy",
                    InvalidValueReason::AnisotropyRequiresRoughness,
                ));
            }
            InterfaceAnisotropy::new(anisotropy.anisotropy, anisotropy.rotation)
                .map_err(|reason| invalid(*id, "anisotropy", reason))?;
        }
        // Glint is metadata of a *rough-capable* interface for the same reason:
        // it narrows the GGX lobe it shares the interface with.
        for (id, glint) in &interface_glint {
            if !ids.contains_key(id) {
                return Err(OpticalError::MissingRoot(*id));
            }
            if !interface_roughness.contains_key(id) {
                return Err(invalid(
                    *id,
                    "glint",
                    InvalidValueReason::GlintRequiresRoughness,
                ));
            }
            InterfaceGlint::new(glint.scale, glint.density)
                .map_err(|reason| invalid(*id, "glint", reason))?;
        }
        // Sheen adds a fibre lobe *on top of* the GGX lobe of the interface, so
        // it needs that lobe to exist: it is rough-capable-interface metadata
        // for the same reason glint is.
        for (id, sheen) in &interface_sheen {
            if !ids.contains_key(id) {
                return Err(OpticalError::MissingRoot(*id));
            }
            if !interface_roughness.contains_key(id) {
                return Err(invalid(
                    *id,
                    "sheen",
                    InvalidValueReason::SheenRequiresRoughness,
                ));
            }
            InterfaceSheen::new(sheen.roughness, sheen.weight)
                .map_err(|reason| invalid(*id, "sheen", reason))?;
        }
        // Scattering is metadata of a *medium* node: it re-emits the energy that
        // the slab attenuates, so it has no meaning on any other operation.
        // Values are re-validated here because this is the only door into an
        // admitted program; anisotropic scattering is rejected explicitly.
        for (id, scattering) in &medium_scattering {
            let Some(index) = ids.get(id) else {
                return Err(OpticalError::MissingRoot(*id));
            };
            if !matches!(&nodes[*index].op, OpticalOp::Medium { .. }) {
                return Err(invalid(
                    *id,
                    "scattering",
                    InvalidValueReason::ScatteringRequiresMedium,
                ));
            }
            MediumScattering::new(scattering.sigma_s, scattering.g)
                .map_err(|reason| invalid(*id, "scattering", reason))?;
        }
        // Both attributes name their identity default by *absence*: the builder
        // never stores a zero anisotropy or an identity mixture, and the
        // topology hash writes each of them behind its own marker only when the
        // map holds an entry. A caller that passes the identity explicitly
        // therefore has to end up on the same hash as one that omits it,
        // otherwise two semantically identical programs get two cache entries.
        let interface_anisotropy = interface_anisotropy
            .into_iter()
            .filter(|(_, anisotropy)| anisotropy.anisotropy != 0.0)
            .collect();
        let interface_glint = interface_glint
            .into_iter()
            .filter(|(_, glint)| !glint.is_identity())
            .collect();
        // Sheen names its identity by absence for the same reason: `weight == 0`
        // adds nothing, so an explicitly authored identity has to land on the
        // sheen-free hash.
        let interface_sheen = interface_sheen
            .into_iter()
            .filter(|(_, sheen)| !sheen.is_identity())
            .collect();
        // Zero scattering names the absorption-only medium by absence, for the
        // same reason: `sigma_s == 0` must reproduce the historical hash.
        let medium_scattering = medium_scattering
            .into_iter()
            .filter(|(_, scattering)| !scattering.is_none())
            .collect();
        Ok(Self {
            nodes,
            root,
            interface_roughness,
            interface_normal_variance,
            interface_anisotropy,
            interface_glint,
            interface_sheen,
            interface_film,
            medium_scattering,
            exterior,
        })
    }

    /// Returns the film attached to an interface node, if any.
    ///
    /// The film is authored metadata: it is absent for every interface created
    /// by [`OpticalGraphBuilder::interface`] and
    /// [`OpticalGraphBuilder::rough_interface`], and present for
    /// [`OpticalGraphBuilder::film_interface`] and
    /// [`OpticalGraphBuilder::rough_film_interface`], including a degenerate
    /// zero-thickness film.
    pub fn interface_film(&self, interface: OpticalNodeId) -> Option<ThinFilm> {
        self.interface_film.get(&interface).copied()
    }

    /// Returns the authored isotropic scattering metadata of a medium node.
    ///
    /// `None` means the medium is purely absorbing: the historical
    /// Beer-Lambert model. A `sigma_s == 0` metadata value is never stored, so
    /// it is indistinguishable from `None` here as well as in the hash.
    pub fn medium_scattering(&self, medium: OpticalNodeId) -> Option<MediumScattering> {
        self.medium_scattering.get(&medium).copied()
    }

    /// Returns which transport model a medium node is compiled with.
    pub fn medium_model(&self, medium: OpticalNodeId) -> MediumModel {
        MediumModel::of(self.medium_scattering(medium))
    }

    /// Returns the authored geometric normal variance of a rough-capable
    /// interface, or `0` for a smooth interface and for interfaces authored
    /// before normal variance existed.
    pub fn interface_normal_variance(&self, interface: OpticalNodeId) -> f32 {
        self.interface_normal_variance
            .get(&interface)
            .copied()
            .unwrap_or(0.0)
    }

    /// Returns the authored GGX anisotropy of a rough-capable interface.
    ///
    /// `None` means the interface is isotropic: either it is not rough-capable
    /// at all, or its anisotropy is zero. A zero anisotropy is never stored, so
    /// programs authored before anisotropy existed are indistinguishable from
    /// programs authored here with `anisotropy == 0`.
    pub fn interface_anisotropy(&self, interface: OpticalNodeId) -> Option<InterfaceAnisotropy> {
        self.interface_anisotropy.get(&interface).copied()
    }

    /// Returns the authored anisotropy of an interface, or the isotropic
    /// default for a smooth or zero-anisotropy interface.
    pub fn interface_anisotropy_or_isotropic(
        &self,
        interface: OpticalNodeId,
    ) -> InterfaceAnisotropy {
        self.interface_anisotropy(interface)
            .unwrap_or(InterfaceAnisotropy::ISOTROPIC)
    }

    /// Returns the authored glint of a rough-capable interface.
    ///
    /// `None` means the interface is glint-free: either it is not rough-capable
    /// at all, or its glint is the identity (`density == 0` or `scale == 1`).
    /// An identity glint is never stored, so programs authored before glint
    /// existed are indistinguishable from programs authored here with the
    /// identity.
    pub fn interface_glint(&self, interface: OpticalNodeId) -> Option<InterfaceGlint> {
        self.interface_glint.get(&interface).copied()
    }

    /// Returns the authored fibre ("cloth sheen") lobe of a rough-capable
    /// interface.
    ///
    /// `None` means the interface is sheen-free: either it is not
    /// rough-capable at all, or its sheen is the identity (`weight == 0`). An
    /// identity sheen is never stored, so programs authored before sheen
    /// existed are indistinguishable from programs authored here with the
    /// identity.
    pub fn interface_sheen(&self, interface: OpticalNodeId) -> Option<InterfaceSheen> {
        self.interface_sheen.get(&interface).copied()
    }

    /// Returns the declared exterior medium, if any.
    pub const fn exterior_medium(&self) -> Option<ExteriorMedium> {
        self.exterior
    }

    /// Returns the root node identity.
    pub const fn root(&self) -> OpticalNodeId {
        self.root
    }

    /// Admits the graph and returns its canonical, dependency-first program.
    pub fn admit(&self, budget: OpticalBudget) -> Result<OpticalProgram, OpticalError> {
        let index = self.index_by_id();
        let mut state = BTreeMap::<OpticalNodeId, VisitState>::new();
        let mut topo = Vec::new();
        let mut stack = vec![(self.root, false)];

        while let Some((id, expanded)) = stack.pop() {
            let node = &self.nodes[*index.get(&id).ok_or(OpticalError::MissingRoot(id))?];
            if expanded {
                state.insert(id, VisitState::Done);
                topo.push(id);
                continue;
            }

            match state.get(&id).copied() {
                Some(VisitState::Done) => continue,
                Some(VisitState::Active) => return Err(OpticalError::Cycle { node: id }),
                None => {}
            }
            state.insert(id, VisitState::Active);
            stack.push((id, true));

            let dependencies = node.op.dependencies();
            for (dependency, input) in dependencies.iter().rev() {
                if !index.contains_key(dependency) {
                    return Err(OpticalError::MissingInput {
                        node: id,
                        input,
                        target: *dependency,
                    });
                }
                if state.get(dependency).copied() == Some(VisitState::Active) {
                    return Err(OpticalError::Cycle { node: *dependency });
                }
                if state.get(dependency).copied() != Some(VisitState::Done) {
                    stack.push((*dependency, false));
                }
            }
        }

        let mut infos = BTreeMap::<OpticalNodeId, NodeInfo>::new();
        let mut cost = OpticalCost {
            nodes: topo.len() as u64,
            ..OpticalCost::default()
        };
        let mut canonical_index = BTreeMap::new();
        for (position, id) in topo.iter().copied().enumerate() {
            canonical_index.insert(id, position as u32);
        }

        for id in topo.iter().copied() {
            let node = &self.nodes[*index.get(&id).ok_or(OpticalError::MissingRoot(id))?];
            let info = validate_and_measure(node, &infos)?;
            cost.edges = checked_add(cost.edges, info.edges, BudgetResource::Edges)?;
            cost.parameter_words = checked_add(
                cost.parameter_words,
                info.parameter_words,
                BudgetResource::ParameterWords,
            )?;
            cost.texture_bindings = checked_add(
                cost.texture_bindings,
                info.texture_bindings,
                BudgetResource::TextureBindings,
            )?;
            cost.instruction_cost = checked_add(
                cost.instruction_cost,
                info.instruction_cost,
                BudgetResource::InstructionCost,
            )?;
            cost.depth = cost.depth.max(info.depth);
            infos.insert(id, info);
        }

        root_type(
            *infos
                .get(&self.root)
                .expect("root is always visited before admission"),
        )?;
        enforce_budget(&cost, budget)?;
        let hash = hash_program(
            &topo,
            &index,
            &canonical_index,
            &self.nodes,
            &self.interface_roughness,
            &self.interface_normal_variance,
            &self.interface_anisotropy,
            &self.interface_glint,
            &self.interface_sheen,
            &self.interface_film,
            &self.medium_scattering,
            self.exterior,
        )?;
        let nodes = topo
            .iter()
            .map(|id| self.nodes[*index.get(id).expect("topology id was indexed")].clone())
            .collect();

        Ok(OpticalProgram {
            nodes,
            root: self.root,
            hash,
            cost,
            interface_roughness: self.interface_roughness.clone(),
            interface_normal_variance: self.interface_normal_variance.clone(),
            interface_anisotropy: self.interface_anisotropy.clone(),
            interface_glint: self.interface_glint.clone(),
            interface_sheen: self.interface_sheen.clone(),
            interface_film: self.interface_film.clone(),
            medium_scattering: self.medium_scattering.clone(),
            exterior: self.exterior,
        })
    }

    fn index_by_id(&self) -> BTreeMap<OpticalNodeId, usize> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(index, node)| (node.id, index))
            .collect()
    }
}

/// A validated, budget-admitted optical program.
#[derive(Clone, Debug, PartialEq)]
pub struct OpticalProgram {
    nodes: Vec<OpticalNode>,
    root: OpticalNodeId,
    hash: OpticalGraphHash,
    cost: OpticalCost,
    interface_roughness: BTreeMap<OpticalNodeId, f32>,
    interface_normal_variance: BTreeMap<OpticalNodeId, f32>,
    interface_anisotropy: BTreeMap<OpticalNodeId, InterfaceAnisotropy>,
    interface_glint: BTreeMap<OpticalNodeId, InterfaceGlint>,
    interface_sheen: BTreeMap<OpticalNodeId, InterfaceSheen>,
    interface_film: BTreeMap<OpticalNodeId, ThinFilm>,
    medium_scattering: BTreeMap<OpticalNodeId, MediumScattering>,
    exterior: Option<ExteriorMedium>,
}

impl OpticalProgram {
    /// Returns nodes in canonical dependency-first order.
    pub fn nodes(&self) -> &[OpticalNode] {
        &self.nodes
    }

    /// Returns the root identity from the source graph.
    pub const fn root(&self) -> OpticalNodeId {
        self.root
    }

    /// Returns the stable topology hash.
    pub const fn hash(&self) -> OpticalGraphHash {
        self.hash
    }

    /// Returns the measured finite cost used for admission.
    pub const fn cost(&self) -> OpticalCost {
        self.cost
    }

    /// Returns the canonical dependency-first node identities.
    pub fn topological_order(&self) -> impl Iterator<Item = OpticalNodeId> + '_ {
        self.nodes.iter().map(|node| node.id)
    }

    /// Returns the GGX roughness attached to an interface node, or `0` for a
    /// smooth interface and for interface nodes created by legacy callers.
    pub fn interface_roughness(&self, interface: OpticalNodeId) -> f32 {
        self.interface_roughness
            .get(&interface)
            .copied()
            .unwrap_or(0.0)
    }

    /// Returns whether the interface node was declared by
    /// [`OpticalGraphBuilder::rough_interface`]. Presence in the roughness map
    /// is the topology marker for a rough-capable interface; its value is the
    /// default roughness that runtime inputs may override in `[0, 1]`.
    pub fn is_rough_capable(&self, interface: OpticalNodeId) -> bool {
        self.interface_roughness.contains_key(&interface)
    }

    /// Returns the authored geometric normal variance attached to a
    /// rough-capable interface.
    ///
    /// Variance is specular-anti-aliasing metadata: it widens the GGX lobe of
    /// the interface but never changes its topology, so it is stored beside
    /// the roughness map and only participates in the program hash when it is
    /// non-zero. Legacy programs therefore keep their exact hash.
    pub fn interface_normal_variance(&self, interface: OpticalNodeId) -> f32 {
        self.interface_normal_variance
            .get(&interface)
            .copied()
            .unwrap_or(0.0)
    }

    /// Returns the authored GGX anisotropy of a rough-capable interface, or
    /// `None` when the interface is isotropic.
    ///
    /// Anisotropy is a compile-time constant of the program: it is authored by
    /// [`OpticalGraphBuilder::anisotropic_rough_interface`] and friends and is
    /// not overridable by runtime optical inputs. Consumers that need a total
    /// value should use [`Self::interface_anisotropy_or_isotropic`].
    pub fn interface_anisotropy(&self, interface: OpticalNodeId) -> Option<InterfaceAnisotropy> {
        self.interface_anisotropy.get(&interface).copied()
    }

    /// Returns the authored anisotropy of an interface, or
    /// [`InterfaceAnisotropy::ISOTROPIC`] for a smooth or zero-anisotropy
    /// interface.
    pub fn interface_anisotropy_or_isotropic(
        &self,
        interface: OpticalNodeId,
    ) -> InterfaceAnisotropy {
        self.interface_anisotropy(interface)
            .unwrap_or(InterfaceAnisotropy::ISOTROPIC)
    }

    /// Returns the authored glint of a rough-capable interface, or `None` when
    /// the interface keeps the single authored lobe.
    ///
    /// Glint is a compile-time constant of the program: it is authored by
    /// [`OpticalGraphBuilder::glint_interface`] and friends and is not
    /// overridable by runtime optical inputs.
    pub fn interface_glint(&self, interface: OpticalNodeId) -> Option<InterfaceGlint> {
        self.interface_glint.get(&interface).copied()
    }

    /// Returns the authored fibre sheen of a rough-capable interface, or `None`
    /// when the interface keeps the plain GGX lobe.
    ///
    /// Sheen is a compile-time constant of the program, like glint: it is
    /// authored by [`OpticalGraphBuilder::layered_sheen_interface`] and is not
    /// overridable by runtime optical inputs. An identity sheen (`weight == 0`)
    /// is never stored, so it is indistinguishable from `None` here as well as
    /// in the hash.
    pub fn interface_sheen(&self, interface: OpticalNodeId) -> Option<InterfaceSheen> {
        self.interface_sheen.get(&interface).copied()
    }

    /// Returns the film attached to an interface node, if any.
    ///
    /// The film is a compile-time constant of the program: it is authored by
    /// [`OpticalGraphBuilder::film_interface`] or
    /// [`OpticalGraphBuilder::rough_film_interface`] and is not overridable by
    /// runtime optical inputs.
    pub fn interface_film(&self, interface: OpticalNodeId) -> Option<ThinFilm> {
        self.interface_film.get(&interface).copied()
    }

    /// Returns the authored isotropic scattering of a medium node, or `None`
    /// when the medium is purely absorbing.
    ///
    /// Scattering is a compile-time constant of the program: it is authored by
    /// [`OpticalGraphBuilder::medium_with_scattering`] and is not overridable by
    /// runtime optical inputs, because a medium's runtime parameter words carry
    /// absorption and thickness only.
    pub fn medium_scattering(&self, medium: OpticalNodeId) -> Option<MediumScattering> {
        self.medium_scattering.get(&medium).copied()
    }

    /// Returns which transport model a medium node is compiled with.
    ///
    /// This is the host-side capability tier of the medium: [`MediumModel`]
    /// is what a budget negotiation or a layer-stack preview reads instead of
    /// inspecting the generated source.
    pub fn medium_model(&self, medium: OpticalNodeId) -> MediumModel {
        MediumModel::of(self.medium_scattering(medium))
    }

    /// Returns whether any medium of this program carries scattering.
    ///
    /// The absorption-only fast path is the default and must stay byte
    /// identical, so code generation asks this once instead of probing every
    /// node.
    pub fn has_scattering(&self) -> bool {
        !self.medium_scattering.is_empty()
    }

    /// Returns the declared exterior medium, if any.
    ///
    /// `None` means the program was authored without an exterior medium and
    /// every consumer must keep its legacy relative-IOR behaviour unchanged.
    /// `Some(ExteriorMedium::VACUUM)` is an explicit vacuum declaration: the
    /// topmost interface must then have `eta_a == 1.0`.
    pub const fn exterior_medium(&self) -> Option<ExteriorMedium> {
        self.exterior
    }
}

/// Convenience builder whose methods expose typed ports rather than raw ids.
#[derive(Clone, Debug, Default)]
pub struct OpticalGraphBuilder {
    nodes: Vec<OpticalNode>,
    next_id: u32,
    interface_roughness: BTreeMap<OpticalNodeId, f32>,
    interface_normal_variance: BTreeMap<OpticalNodeId, f32>,
    interface_anisotropy: BTreeMap<OpticalNodeId, InterfaceAnisotropy>,
    interface_glint: BTreeMap<OpticalNodeId, InterfaceGlint>,
    interface_sheen: BTreeMap<OpticalNodeId, InterfaceSheen>,
    interface_film: BTreeMap<OpticalNodeId, ThinFilm>,
    medium_scattering: BTreeMap<OpticalNodeId, MediumScattering>,
    exterior: Option<ExteriorMedium>,
}

impl OpticalGraphBuilder {
    /// Creates an empty typed graph builder.
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            next_id: 0,
            interface_roughness: BTreeMap::new(),
            interface_normal_variance: BTreeMap::new(),
            interface_anisotropy: BTreeMap::new(),
            interface_glint: BTreeMap::new(),
            interface_sheen: BTreeMap::new(),
            interface_film: BTreeMap::new(),
            medium_scattering: BTreeMap::new(),
            exterior: None,
        }
    }

    /// Declares the medium outside the authored stack.
    ///
    /// This is program metadata, not a node: declaring it changes the program
    /// hash but not the node topology, so the parameter layout and the shader
    /// entry signature stay unchanged.
    pub fn set_exterior_medium(&mut self, exterior: ExteriorMedium) -> Result<(), OpticalError> {
        exterior.validate()?;
        self.exterior = Some(exterior);
        Ok(())
    }

    /// Returns the declared exterior medium, if any.
    pub const fn exterior_medium(&self) -> Option<ExteriorMedium> {
        self.exterior
    }

    /// Adds a scalar source.
    pub fn scalar(&mut self, value: f32) -> Result<ScalarPort, OpticalError> {
        let id = self.reserve_id()?;
        if !value.is_finite() {
            return Err(invalid(id, "value", InvalidValueReason::NonFinite));
        }
        self.nodes
            .push(OpticalNode::new(id, OpticalOp::ScalarConstant { value }));
        Ok(ScalarPort { node: id })
    }

    /// Adds a non-negative color source.
    pub fn color(&mut self, value: [f32; 3]) -> Result<ColorPort, OpticalError> {
        let id = self.reserve_id()?;
        validate_color(id, value)?;
        self.nodes
            .push(OpticalNode::new(id, OpticalOp::ColorConstant { value }));
        Ok(ColorPort { node: id })
    }

    /// Adds a finite non-zero normal source.
    pub fn normal(&mut self, value: [f32; 3]) -> Result<NormalPort, OpticalError> {
        let id = self.reserve_id()?;
        validate_normal(id, value)?;
        self.nodes
            .push(OpticalNode::new(id, OpticalOp::NormalConstant { value }));
        Ok(NormalPort { node: id })
    }

    /// Adds a geometric coverage source.
    pub fn coverage_mask(&mut self, value: f32) -> Result<CoveragePort, OpticalError> {
        let id = self.reserve_id()?;
        validate_unit(id, "coverage", value)?;
        self.nodes
            .push(OpticalNode::new(id, OpticalOp::CoverageConstant { value }));
        Ok(CoveragePort { node: id })
    }

    /// Adds a terminal surface closure with a zero content key.
    pub fn surface(&mut self, schema: ClosureSchemaId) -> Result<SurfaceClosurePort, OpticalError> {
        self.surface_with_content_hash(schema, 0)
    }

    /// Adds a terminal surface closure with an explicit stable content key.
    pub fn surface_with_content_hash(
        &mut self,
        schema: ClosureSchemaId,
        content_hash: u64,
    ) -> Result<SurfaceClosurePort, OpticalError> {
        let id = self.reserve_id()?;
        validate_schema(id, schema)?;
        self.nodes.push(OpticalNode::new(
            id,
            OpticalOp::SurfaceClosure {
                schema,
                content_hash,
            },
        ));
        Ok(SurfaceClosurePort {
            node: id,
            schema: Some(schema),
        })
    }

    /// Adds a two-sided interface.
    pub fn interface(&mut self, eta_a: f32, eta_b: f32) -> Result<InterfacePort, OpticalError> {
        self.push_interface(eta_a, eta_b, None, None, None, None)
    }

    /// Adds a two-sided rough interface with GGX roughness in `[0, 1]`.
    ///
    /// Roughness is kept as side metadata rather than a new node operation so
    /// existing smooth optical programs keep their original topology hash, but
    /// the map entry itself is the rough-capable topology marker. A default of
    /// `0` still enables runtime roughness edits.
    pub fn rough_interface(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        roughness: f32,
    ) -> Result<InterfacePort, OpticalError> {
        self.push_interface(eta_a, eta_b, Some((roughness, 0.0)), None, None, None)
    }

    /// Adds a two-sided rough interface that also carries an authored
    /// geometric normal variance in `[0, 1]`.
    ///
    /// Variance is specular-anti-aliasing metadata: it widens the GGX lobe of
    /// the interface without adding a node or a parameter word of its own. A
    /// zero variance is not stored at all, so programs authored through
    /// [`Self::rough_interface`] and programs authored here with `0.0` are
    /// indistinguishable, down to the topology hash.
    pub fn rough_interface_with_variance(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        roughness: f32,
        normal_variance: f32,
    ) -> Result<InterfacePort, OpticalError> {
        self.push_interface(
            eta_a,
            eta_b,
            Some((roughness, normal_variance)),
            None,
            None,
            None,
        )
    }

    /// Adds a two-sided rough interface whose GGX lobe is anisotropic.
    ///
    /// Anisotropy is compile-time metadata of the rough-capable interface: it
    /// stretches the evaluated lobe along the rotated tangent axis without
    /// adding a node, a parameter word, or a runtime override. A zero
    /// anisotropy stores nothing, so this constructor with
    /// [`InterfaceAnisotropy::ISOTROPIC`] is indistinguishable from
    /// [`Self::rough_interface`], down to the topology hash.
    pub fn anisotropic_rough_interface(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        roughness: f32,
        anisotropy: InterfaceAnisotropy,
    ) -> Result<InterfacePort, OpticalError> {
        self.push_interface(
            eta_a,
            eta_b,
            Some((roughness, 0.0)),
            Some(anisotropy),
            None,
            None,
        )
    }

    /// Adds an anisotropic rough interface from raw values, rotating the
    /// interface tangent frame by `rotation` radians.
    ///
    /// This is [`Self::anisotropic_rough_interface`] plus an unvalidated
    /// rotation argument; both values are validated here and the rotation is
    /// normalised into `(-PI, PI]`.
    pub fn anisotropic_rough_interface_with_rotation(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        roughness: f32,
        anisotropy: f32,
        rotation: f32,
    ) -> Result<InterfacePort, OpticalError> {
        // Diagnose against the identity this interface will receive.
        let node = OpticalNodeId::new(self.next_id);
        if !anisotropy.is_finite() {
            return Err(invalid(node, "anisotropy", InvalidValueReason::NonFinite));
        }
        if !rotation.is_finite() {
            return Err(invalid(node, "rotation", InvalidValueReason::NonFinite));
        }
        let anisotropy = InterfaceAnisotropy::new(anisotropy, rotation)
            .map_err(|reason| invalid(node, "anisotropy", reason))?;
        self.push_interface(
            eta_a,
            eta_b,
            Some((roughness, 0.0)),
            Some(anisotropy),
            None,
            None,
        )
    }

    /// Adds an anisotropic rough interface that also carries an authored
    /// geometric normal variance.
    ///
    /// This is [`Self::rough_interface_with_variance`] plus anisotropy
    /// metadata: the variance widens the lobe for specular anti-aliasing while
    /// the anisotropy redistributes it, and neither adds a parameter word.
    pub fn anisotropic_rough_interface_with_variance(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        roughness: f32,
        normal_variance: f32,
        anisotropy: InterfaceAnisotropy,
    ) -> Result<InterfacePort, OpticalError> {
        self.push_interface(
            eta_a,
            eta_b,
            Some((roughness, normal_variance)),
            Some(anisotropy),
            None,
            None,
        )
    }

    /// Adds a two-sided rough interface that carries a two-scale glint mixture.
    ///
    /// This is the runtime-editable glint constructor: the interface stays
    /// rough-capable at the authored roughness `0` (the macro-normal default,
    /// exactly like a layer stack's default layer), so a runtime roughness
    /// override drives *both* sub-lobes through the stored narrowing.
    ///
    /// An identity glint stores nothing, so this constructor with
    /// [`InterfaceGlint::IDENTITY`] is indistinguishable from
    /// [`Self::rough_interface`] at roughness `0`, down to the topology hash.
    pub fn glint_interface(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        glint: InterfaceGlint,
    ) -> Result<InterfacePort, OpticalError> {
        self.push_interface(eta_a, eta_b, Some((0.0, 0.0)), None, None, Some(glint))
    }

    /// Adds a two-sided rough interface with an authored roughness *and* a
    /// two-scale glint mixture.
    ///
    /// This is [`Self::rough_interface`] plus glint metadata: a fraction
    /// `glint.density` of the micro-surface reflects through the alpha narrowed
    /// by `glint.scale`, the rest keeps the authored lobe, and the mixture is
    /// evaluated as one energy-bounded reflection lobe.
    pub fn glint_rough_interface(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        roughness: f32,
        glint: InterfaceGlint,
    ) -> Result<InterfacePort, OpticalError> {
        self.push_interface(
            eta_a,
            eta_b,
            Some((roughness, 0.0)),
            None,
            None,
            Some(glint),
        )
    }

    /// Adds a two-sided interface that carries a thin dielectric film on its
    /// incident (`eta_a`) side.
    ///
    /// The interface is otherwise identical to [`Self::interface`]: the film is
    /// side metadata, so the node topology and every film-free program hash
    /// stay unchanged. A zero-thickness film remains a film-capable topology
    /// while its optical response equals direct Fresnel transport.
    pub fn film_interface(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        film: ThinFilm,
    ) -> Result<InterfacePort, OpticalError> {
        self.push_interface(eta_a, eta_b, None, None, Some(film), None)
    }

    /// Adds a two-sided rough interface that also carries a thin dielectric
    /// film on its incident (`eta_a`) side.
    ///
    /// This is [`Self::rough_interface`] plus film metadata: the roughness map
    /// entry keeps the rough-capable topology marker and the runtime roughness
    /// override, while the film stays a compile-time constant.
    pub fn rough_film_interface(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        roughness: f32,
        film: ThinFilm,
    ) -> Result<InterfacePort, OpticalError> {
        self.push_interface(eta_a, eta_b, Some((roughness, 0.0)), None, Some(film), None)
    }

    /// Adds a rough interface carrying every optional side-metadata attribute
    /// that a layered layer stack can author: the geometric normal variance,
    /// the static GGX anisotropy frame, a thin dielectric film, and the static
    /// two-scale glint mixture.
    ///
    /// Each attribute is stored only when it differs from its identity
    /// default (`normal_variance == 0`, `anisotropy == None`,
    /// `film == None`, `glint == None` or an identity glint), so a stack with
    /// none of them keeps the exact program hash of
    /// [`Self::rough_interface_with_variance`]. The roughness map entry always
    /// keeps the interface rough-capable, even at roughness `0`, so the runtime
    /// roughness override stays available.
    pub fn layered_rough_interface(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        roughness: f32,
        normal_variance: f32,
        anisotropy: Option<InterfaceAnisotropy>,
        film: Option<ThinFilm>,
        glint: Option<InterfaceGlint>,
    ) -> Result<InterfacePort, OpticalError> {
        self.push_interface(
            eta_a,
            eta_b,
            Some((roughness, normal_variance)),
            anisotropy,
            film,
            glint,
        )
    }

    /// Adds a rough interface carrying every optional side-metadata attribute
    /// of a layered layer stack, including the fibre sheen lobe.
    ///
    /// This is [`Self::layered_rough_interface`] plus the fourth static
    /// attribute. Sheen is appended as its own argument instead of being folded
    /// into the existing constructor so that every pre-existing call site keeps
    /// its exact argument list (and therefore its exact program bytes): an
    /// identity sheen stores nothing, so
    /// `layered_sheen_interface(.., None)` and
    /// `layered_sheen_interface(.., Some(InterfaceSheen::IDENTITY))` are both
    /// byte-identical to [`Self::layered_rough_interface`] with the same first
    /// seven arguments.
    pub fn layered_sheen_interface(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        roughness: f32,
        normal_variance: f32,
        anisotropy: Option<InterfaceAnisotropy>,
        film: Option<ThinFilm>,
        glint: Option<InterfaceGlint>,
        sheen: Option<InterfaceSheen>,
    ) -> Result<InterfacePort, OpticalError> {
        self.push_interface_with_sheen(
            eta_a,
            eta_b,
            Some((roughness, normal_variance)),
            anisotropy,
            film,
            glint,
            sheen,
        )
    }

    fn push_interface(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        rough: Option<(f32, f32)>,
        anisotropy: Option<InterfaceAnisotropy>,
        film: Option<ThinFilm>,
        glint: Option<InterfaceGlint>,
    ) -> Result<InterfacePort, OpticalError> {
        self.push_interface_with_sheen(eta_a, eta_b, rough, anisotropy, film, glint, None)
    }

    fn push_interface_with_sheen(
        &mut self,
        eta_a: f32,
        eta_b: f32,
        rough: Option<(f32, f32)>,
        anisotropy: Option<InterfaceAnisotropy>,
        film: Option<ThinFilm>,
        glint: Option<InterfaceGlint>,
        sheen: Option<InterfaceSheen>,
    ) -> Result<InterfacePort, OpticalError> {
        let id = self.reserve_id()?;
        validate_positive(id, "eta_a", eta_a)?;
        validate_positive(id, "eta_b", eta_b)?;
        if let Some((roughness, normal_variance)) = rough {
            validate_unit(id, "roughness", roughness)?;
            validate_unit(id, "normal_variance", normal_variance)?;
            if normal_variance != 0.0 {
                self.interface_normal_variance.insert(id, normal_variance);
            }
        }
        if let Some(anisotropy) = anisotropy {
            // Anisotropy stretches a GGX lobe, so it is meaningless (and a
            // contract violation) on a smooth interface.
            if rough.is_none() {
                return Err(invalid(
                    id,
                    "anisotropy",
                    InvalidValueReason::AnisotropyRequiresRoughness,
                ));
            }
            InterfaceAnisotropy::new(anisotropy.anisotropy, anisotropy.rotation)
                .map_err(|reason| invalid(id, "anisotropy", reason))?;
            // A zero anisotropy is not stored at all: it names the isotropic
            // lobe, and storing it would change nothing but the hash.
            if anisotropy.anisotropy != 0.0 {
                self.interface_anisotropy.insert(id, anisotropy);
            }
        }
        if let Some(glint) = glint {
            // Glint narrows the same GGX lobe the roughness map declares, so it
            // is meaningless (and a contract violation) on a smooth interface.
            if rough.is_none() {
                return Err(invalid(
                    id,
                    "glint",
                    InvalidValueReason::GlintRequiresRoughness,
                ));
            }
            InterfaceGlint::new(glint.scale, glint.density)
                .map_err(|reason| invalid(id, "glint", reason))?;
            // The identity is not stored at all: it names the single-lobe
            // interface, and storing it would change nothing but the hash.
            if !glint.is_identity() {
                self.interface_glint.insert(id, glint);
            }
        }
        if let Some(sheen) = sheen {
            // Sheen adds a fibre lobe to the same GGX lobe, so it is
            // meaningless (and a contract violation) on a smooth interface.
            if rough.is_none() {
                return Err(invalid(
                    id,
                    "sheen",
                    InvalidValueReason::SheenRequiresRoughness,
                ));
            }
            InterfaceSheen::new(sheen.roughness, sheen.weight)
                .map_err(|reason| invalid(id, "sheen", reason))?;
            // The identity is not stored at all: it names the sheen-free
            // interface, and storing it would change nothing but the hash.
            if !sheen.is_identity() {
                self.interface_sheen.insert(id, sheen);
            }
        }
        self.nodes
            .push(OpticalNode::new(id, OpticalOp::Interface { eta_a, eta_b }));
        if let Some((roughness, _)) = rough {
            self.interface_roughness.insert(id, roughness);
        }
        if let Some(film) = film {
            self.interface_film.insert(id, film);
        }
        Ok(InterfacePort { node: id })
    }

    /// Adds a homogeneous absorbing medium.
    ///
    /// This is the historical absorption-only medium: `sigma_s == 0` stores no
    /// scattering metadata, so the topology hash and the generated source stay
    /// bit-identical to every earlier revision. Use
    /// [`Self::medium_with_scattering`] for a participating medium.
    pub fn medium(
        &mut self,
        absorption: [f32; 3],
        thickness: f32,
    ) -> Result<MediumPort, OpticalError> {
        self.medium_with_scattering(absorption, thickness, None)
    }

    /// Adds a homogeneous participating medium with optional isotropic
    /// single scattering.
    ///
    /// `sigma_s` is a scalar because this revision supports isotropic
    /// scattering only; absorption stays per channel. Passing
    /// `Some(MediumScattering::NONE)` is the same as passing `None`: a zero
    /// scattering coefficient names the absorption-only medium by absence, so
    /// the two authoring paths land on one hash.
    pub fn medium_with_scattering(
        &mut self,
        absorption: [f32; 3],
        thickness: f32,
        scattering: Option<MediumScattering>,
    ) -> Result<MediumPort, OpticalError> {
        let id = self.reserve_id()?;
        for (index, value) in absorption.into_iter().enumerate() {
            validate_non_negative(id, COMPONENT_FIELDS[index], value)?;
        }
        validate_non_negative(id, "thickness", thickness)?;
        if let Some(scattering) = scattering {
            MediumScattering::new(scattering.sigma_s, scattering.g)
                .map_err(|reason| invalid(id, "scattering", reason))?;
            if !scattering.is_none() {
                self.medium_scattering.insert(id, scattering);
            }
        }
        self.nodes.push(OpticalNode::new(
            id,
            OpticalOp::Medium {
                absorption,
                thickness,
            },
        ));
        Ok(MediumPort { node: id })
    }

    /// Adds typed field-wise parameter interpolation.
    pub fn parameter_blend(
        &mut self,
        a: SurfaceClosurePort,
        b: SurfaceClosurePort,
        weight: ScalarPort,
    ) -> Result<SurfaceClosurePort, OpticalError> {
        let id = self.reserve_id()?;
        let (Some(a_schema), Some(b_schema)) = (a.schema, b.schema) else {
            return Err(OpticalError::ParameterBlendRequiresSchema { node: id });
        };
        if a_schema != b_schema {
            return Err(OpticalError::SchemaMismatch {
                node: id,
                input: "b",
                expected: a_schema,
                actual: b_schema,
            });
        }
        self.nodes.push(OpticalNode::new(
            id,
            OpticalOp::ParameterBlend {
                a: a.node,
                b: b.node,
                weight: weight.node,
            },
        ));
        Ok(SurfaceClosurePort {
            node: id,
            schema: Some(a_schema),
        })
    }

    /// Adds typed area-fraction response mixing.
    pub fn mix(
        &mut self,
        a: SurfaceClosurePort,
        b: SurfaceClosurePort,
        weight: ScalarPort,
    ) -> Result<SurfaceClosurePort, OpticalError> {
        let id = self.reserve_id()?;
        self.nodes.push(OpticalNode::new(
            id,
            OpticalOp::Mix {
                a: a.node,
                b: b.node,
                weight: weight.node,
            },
        ));
        Ok(SurfaceClosurePort {
            node: id,
            schema: None,
        })
    }

    /// Adds typed ordered optical layering.
    pub fn layer(
        &mut self,
        top: SurfaceClosurePort,
        bottom: SurfaceClosurePort,
        interface: InterfacePort,
        medium: MediumPort,
    ) -> Result<SurfaceClosurePort, OpticalError> {
        let id = self.reserve_id()?;
        self.nodes.push(OpticalNode::new(
            id,
            OpticalOp::Layer {
                top: top.node,
                bottom: bottom.node,
                interface: interface.node,
                medium: medium.node,
            },
        ));
        Ok(SurfaceClosurePort {
            node: id,
            schema: None,
        })
    }

    /// Adds typed geometric coverage around a surface closure.
    pub fn coverage(
        &mut self,
        surface: SurfaceClosurePort,
        mask: CoveragePort,
    ) -> Result<SurfaceClosurePort, OpticalError> {
        let id = self.reserve_id()?;
        self.nodes.push(OpticalNode::new(
            id,
            OpticalOp::Coverage {
                surface: surface.node,
                mask: mask.node,
            },
        ));
        Ok(SurfaceClosurePort {
            node: id,
            schema: surface.schema,
        })
    }

    /// Finishes the graph and runs the complete L0 admission gate.
    pub fn finish(
        self,
        root: SurfaceClosurePort,
        budget: OpticalBudget,
    ) -> Result<OpticalProgram, OpticalError> {
        OpticalGraph::new_with_metadata(
            self.nodes,
            root.node,
            self.interface_roughness,
            self.interface_normal_variance,
            self.interface_anisotropy,
            self.interface_glint,
            self.interface_sheen,
            self.interface_film,
            self.medium_scattering,
            self.exterior,
        )?
        .admit(budget)
    }

    fn reserve_id(&mut self) -> Result<OpticalNodeId, OpticalError> {
        let id = OpticalNodeId::new(self.next_id);
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or(OpticalError::NodeIdExhausted)?;
        Ok(id)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VisitState {
    Active,
    Done,
}

#[derive(Clone, Copy, Debug)]
struct NodeInfo {
    kind: OpticalPortType,
    schema: Option<ClosureSchemaId>,
    scalar_value: Option<f32>,
    depth: u64,
    edges: u64,
    parameter_words: u64,
    texture_bindings: u64,
    instruction_cost: u64,
}

/// Resource named by a budget failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BudgetResource {
    /// Reachable nodes.
    Nodes,
    /// Dependency edges.
    Edges,
    /// Dependency depth.
    Depth,
    /// Parameter words.
    ParameterWords,
    /// Texture bindings.
    TextureBindings,
    /// Optical instruction cost.
    InstructionCost,
}

/// Why a value failed semantic validation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InvalidValueReason {
    /// The value contains NaN or infinity.
    NonFinite,
    /// The value is negative where the contract requires non-negative data.
    Negative,
    /// The value is outside `[0, 1]`.
    OutsideUnitInterval,
    /// The value must be strictly positive.
    NonPositive,
    /// The normal vector has zero length.
    ZeroLength,
    /// The schema identity is reserved.
    ReservedSchema,
    /// GGX anisotropy was authored on an interface that is not rough-capable.
    AnisotropyRequiresRoughness,
    /// Interface glint was authored on an interface that is not rough-capable.
    GlintRequiresRoughness,
    /// Fibre sheen was authored on an interface that is not rough-capable.
    SheenRequiresRoughness,
    /// Anisotropic scattering (`g != 0`) was authored. This revision emits an
    /// isotropic single-scatter transport only and refuses to approximate a
    /// phase function it cannot represent.
    UnsupportedScatteringAnisotropy,
    /// Medium scattering metadata was attached to a node that is not a medium.
    ScatteringRequiresMedium,
}

/// A homogeneous, lossless dielectric film on the incident side of an
/// interface.
///
/// The film is program metadata rather than a node operation: a film-free
/// program keeps its original topology hash and parameter layout, and the film
/// only extends the hash of the interface node it is attached to. The film sits
/// between `eta_a` and the interface normal (`eta_a -> film -> eta_b`), so the
/// incident medium is always `eta_a` and the reference implementation is
/// [`crate::thin_film::film_reflectance`].
///
/// `thickness_nm == 0` is a degenerate but valid film: it stays a
/// film-capable topology (the hash records it) while its optical response
/// collapses to direct Fresnel transport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinFilm {
    ior: f32,
    thickness_nm: f32,
}

impl ThinFilm {
    /// Creates a film with refractive index `ior` and physical thickness
    /// `thickness_nm` in nanometres.
    ///
    /// `ior` must be finite and strictly positive. `thickness_nm` must be
    /// finite and non-negative.
    pub fn new(ior: f32, thickness_nm: f32) -> Result<Self, InvalidValueReason> {
        if !ior.is_finite() {
            return Err(InvalidValueReason::NonFinite);
        }
        if ior <= 0.0 {
            return Err(InvalidValueReason::NonPositive);
        }
        if !thickness_nm.is_finite() {
            return Err(InvalidValueReason::NonFinite);
        }
        if thickness_nm < 0.0 {
            return Err(InvalidValueReason::Negative);
        }
        Ok(Self { ior, thickness_nm })
    }

    /// Returns the film refractive index.
    pub const fn ior(self) -> f32 {
        self.ior
    }

    /// Returns the film thickness in nanometres.
    pub const fn thickness_nm(self) -> f32 {
        self.thickness_nm
    }
}

/// Explicit failure returned by graph construction or admission.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OpticalError {
    /// No node was supplied.
    EmptyGraph,
    /// Two nodes use the same diagnostic identity.
    DuplicateNodeId(OpticalNodeId),
    /// The requested root is absent.
    MissingRoot(OpticalNodeId),
    /// A reachable input reference is absent.
    MissingInput {
        /// Referencing node.
        node: OpticalNodeId,
        /// Named input port.
        input: &'static str,
        /// Missing target.
        target: OpticalNodeId,
    },
    /// A dependency cycle was found.
    Cycle { node: OpticalNodeId },
    /// An input has the wrong runtime type.
    TypeMismatch {
        /// Referencing node.
        node: OpticalNodeId,
        /// Named input port.
        input: &'static str,
        /// Required type.
        expected: OpticalPortType,
        /// Actual type.
        actual: OpticalPortType,
    },
    /// Parameter blending was requested for different schemas.
    SchemaMismatch {
        /// Referencing node.
        node: OpticalNodeId,
        /// Named input port.
        input: &'static str,
        /// Required schema.
        expected: ClosureSchemaId,
        /// Actual schema.
        actual: ClosureSchemaId,
    },
    /// A parameter blend consumed a composed response without a schema.
    ParameterBlendRequiresSchema { node: OpticalNodeId },
    /// A value failed finite/range validation.
    InvalidValue {
        /// Node containing the value.
        node: OpticalNodeId,
        /// Field name.
        field: &'static str,
        /// Validation reason.
        reason: InvalidValueReason,
    },
    /// The root is not a surface closure.
    RootType {
        /// Actual root type.
        actual: OpticalPortType,
    },
    /// A checked cost addition overflowed.
    CostOverflow { resource: BudgetResource },
    /// A builder exhausted the node id space.
    NodeIdExhausted,
    /// The declared exterior medium failed validation.
    InvalidExteriorMedium {
        /// Field name.
        field: &'static str,
        /// Validation reason.
        reason: InvalidValueReason,
    },
    /// A finite resource limit was exceeded.
    BudgetExceeded {
        /// Resource that exceeded its limit.
        resource: BudgetResource,
        /// Configured limit.
        limit: u64,
        /// Measured cost.
        actual: u64,
    },
}

fn validate_and_measure(
    node: &OpticalNode,
    infos: &BTreeMap<OpticalNodeId, NodeInfo>,
) -> Result<NodeInfo, OpticalError> {
    let id = node.id;
    let operation = &node.op;
    let base = |kind, schema, scalar_value, depth, parameter_words, instruction_cost| NodeInfo {
        kind,
        schema,
        scalar_value,
        depth,
        edges: operation.dependencies().len() as u64,
        parameter_words,
        texture_bindings: 0,
        instruction_cost,
    };
    match operation {
        OpticalOp::ScalarConstant { value } => {
            if !value.is_finite() {
                return Err(invalid(id, "value", InvalidValueReason::NonFinite));
            }
            Ok(base(OpticalPortType::Scalar, None, Some(*value), 1, 1, 0))
        }
        OpticalOp::ColorConstant { value } => {
            validate_color(id, *value)?;
            Ok(base(OpticalPortType::Color, None, None, 1, 3, 0))
        }
        OpticalOp::NormalConstant { value } => {
            validate_normal(id, *value)?;
            Ok(base(OpticalPortType::Normal, None, None, 1, 3, 0))
        }
        OpticalOp::CoverageConstant { value } => {
            validate_unit(id, "coverage", *value)?;
            Ok(base(OpticalPortType::Coverage, None, None, 1, 1, 0))
        }
        OpticalOp::SurfaceClosure {
            schema,
            content_hash: _,
        } => {
            validate_schema(id, *schema)?;
            Ok(base(
                OpticalPortType::SurfaceClosure,
                Some(*schema),
                None,
                1,
                16,
                0,
            ))
        }
        OpticalOp::Interface { eta_a, eta_b } => {
            validate_positive(id, "eta_a", *eta_a)?;
            validate_positive(id, "eta_b", *eta_b)?;
            Ok(base(OpticalPortType::Interface, None, None, 1, 2, 1))
        }
        OpticalOp::Medium {
            absorption,
            thickness,
        } => {
            for (index, value) in absorption.iter().copied().enumerate() {
                validate_non_negative(id, COMPONENT_FIELDS[index], value)?;
            }
            validate_non_negative(id, "thickness", *thickness)?;
            Ok(base(OpticalPortType::Medium, None, None, 1, 4, 2))
        }
        OpticalOp::ParameterBlend { a, b, weight } => {
            let a_info = require_info(infos, id, "a", *a, OpticalPortType::SurfaceClosure)?;
            let b_info = require_info(infos, id, "b", *b, OpticalPortType::SurfaceClosure)?;
            require_weight(infos, id, "weight", *weight)?;
            let a_schema = a_info
                .schema
                .ok_or(OpticalError::ParameterBlendRequiresSchema { node: id })?;
            let b_schema = b_info
                .schema
                .ok_or(OpticalError::ParameterBlendRequiresSchema { node: id })?;
            if a_schema != b_schema {
                return Err(OpticalError::SchemaMismatch {
                    node: id,
                    input: "b",
                    expected: a_schema,
                    actual: b_schema,
                });
            }
            let depth = 1 + a_info.depth.max(b_info.depth);
            Ok(base(
                OpticalPortType::SurfaceClosure,
                Some(a_schema),
                None,
                depth,
                1,
                2,
            ))
        }
        OpticalOp::Mix { a, b, weight } => {
            let a_info = require_info(infos, id, "a", *a, OpticalPortType::SurfaceClosure)?;
            let b_info = require_info(infos, id, "b", *b, OpticalPortType::SurfaceClosure)?;
            require_weight(infos, id, "weight", *weight)?;
            let depth = 1 + a_info.depth.max(b_info.depth);
            Ok(base(
                OpticalPortType::SurfaceClosure,
                None,
                None,
                depth,
                1,
                5,
            ))
        }
        OpticalOp::Layer {
            top,
            bottom,
            interface,
            medium,
        } => {
            let top_info = require_info(infos, id, "top", *top, OpticalPortType::SurfaceClosure)?;
            let bottom_info = require_info(
                infos,
                id,
                "bottom",
                *bottom,
                OpticalPortType::SurfaceClosure,
            )?;
            let interface_info = require_info(
                infos,
                id,
                "interface",
                *interface,
                OpticalPortType::Interface,
            )?;
            let medium_info = require_info(infos, id, "medium", *medium, OpticalPortType::Medium)?;
            let depth = 1 + top_info
                .depth
                .max(bottom_info.depth)
                .max(interface_info.depth)
                .max(medium_info.depth);
            Ok(base(
                OpticalPortType::SurfaceClosure,
                None,
                None,
                depth,
                4,
                12,
            ))
        }
        OpticalOp::Coverage { surface, mask } => {
            let surface_info = require_info(
                infos,
                id,
                "surface",
                *surface,
                OpticalPortType::SurfaceClosure,
            )?;
            let mask_info = require_info(infos, id, "mask", *mask, OpticalPortType::Coverage)?;
            let depth = 1 + surface_info.depth.max(mask_info.depth);
            Ok(base(
                OpticalPortType::SurfaceClosure,
                surface_info.schema,
                None,
                depth,
                1,
                1,
            ))
        }
    }
}

fn require_info<'a>(
    infos: &'a BTreeMap<OpticalNodeId, NodeInfo>,
    node: OpticalNodeId,
    input: &'static str,
    target: OpticalNodeId,
    expected: OpticalPortType,
) -> Result<&'a NodeInfo, OpticalError> {
    let info = infos.get(&target).ok_or(OpticalError::MissingInput {
        node,
        input,
        target,
    })?;
    if info.kind != expected {
        return Err(OpticalError::TypeMismatch {
            node,
            input,
            expected,
            actual: info.kind,
        });
    }
    Ok(info)
}

fn require_weight(
    infos: &BTreeMap<OpticalNodeId, NodeInfo>,
    node: OpticalNodeId,
    input: &'static str,
    target: OpticalNodeId,
) -> Result<(), OpticalError> {
    let info = require_info(infos, node, input, target, OpticalPortType::Scalar)?;
    debug_assert_eq!(info.kind, OpticalPortType::Scalar);
    if let Some(value) = info.scalar_value {
        if !(0.0..=1.0).contains(&value) {
            return Err(OpticalError::InvalidValue {
                node: target,
                field: "weight",
                reason: InvalidValueReason::OutsideUnitInterval,
            });
        }
    }
    Ok(())
}

fn enforce_budget(cost: &OpticalCost, budget: OpticalBudget) -> Result<(), OpticalError> {
    let checks = [
        (BudgetResource::Nodes, cost.nodes, budget.max_nodes),
        (BudgetResource::Edges, cost.edges, budget.max_edges),
        (BudgetResource::Depth, cost.depth, budget.max_depth),
        (
            BudgetResource::ParameterWords,
            cost.parameter_words,
            budget.max_parameter_words,
        ),
        (
            BudgetResource::TextureBindings,
            cost.texture_bindings,
            budget.max_texture_bindings,
        ),
        (
            BudgetResource::InstructionCost,
            cost.instruction_cost,
            budget.max_instruction_cost,
        ),
    ];
    for (resource, actual, limit) in checks {
        if actual > limit {
            return Err(OpticalError::BudgetExceeded {
                resource,
                limit,
                actual,
            });
        }
    }
    Ok(())
}

fn checked_add(lhs: u64, rhs: u64, resource: BudgetResource) -> Result<u64, OpticalError> {
    lhs.checked_add(rhs)
        .ok_or(OpticalError::CostOverflow { resource })
}

fn hash_program(
    topo: &[OpticalNodeId],
    index: &BTreeMap<OpticalNodeId, usize>,
    canonical_index: &BTreeMap<OpticalNodeId, u32>,
    nodes: &[OpticalNode],
    interface_roughness: &BTreeMap<OpticalNodeId, f32>,
    interface_normal_variance: &BTreeMap<OpticalNodeId, f32>,
    interface_anisotropy: &BTreeMap<OpticalNodeId, InterfaceAnisotropy>,
    interface_glint: &BTreeMap<OpticalNodeId, InterfaceGlint>,
    interface_sheen: &BTreeMap<OpticalNodeId, InterfaceSheen>,
    interface_film: &BTreeMap<OpticalNodeId, ThinFilm>,
    medium_scattering: &BTreeMap<OpticalNodeId, MediumScattering>,
    exterior: Option<ExteriorMedium>,
) -> Result<OpticalGraphHash, OpticalError> {
    let mut hash = Fnv64::new();
    hash.write_u16(OPTICAL_IR_VERSION);
    hash.write_u32(topo.len() as u32);
    for id in topo.iter().copied() {
        let node = &nodes[*index.get(&id).ok_or(OpticalError::MissingRoot(id))?];
        hash.write_u8(node.op.output_type() as u8);
        match &node.op {
            OpticalOp::ScalarConstant { value } => {
                hash.write_u8(0);
                hash.write_f32(*value);
            }
            OpticalOp::ColorConstant { value } => {
                hash.write_u8(1);
                for component in value {
                    hash.write_f32(*component);
                }
            }
            OpticalOp::NormalConstant { value } => {
                hash.write_u8(2);
                for component in value {
                    hash.write_f32(*component);
                }
            }
            OpticalOp::CoverageConstant { value } => {
                hash.write_u8(3);
                hash.write_f32(*value);
            }
            OpticalOp::SurfaceClosure {
                schema,
                content_hash,
            } => {
                hash.write_u8(4);
                hash.write_u64(schema.get());
                hash.write_u64(*content_hash);
            }
            OpticalOp::Interface { eta_a, eta_b } => {
                hash.write_u8(5);
                hash.write_f32(*eta_a);
                hash.write_f32(*eta_b);
                if let Some(roughness) = interface_roughness.get(&id) {
                    hash.write_u8(1);
                    hash.write_f32(*roughness);
                    // Normal variance is written only when it is non-zero,
                    // and only on a rough-capable interface, so every program
                    // authored without specular anti-aliasing keeps the exact
                    // byte stream (and hash) it had before variance existed.
                    if let Some(variance) = interface_normal_variance.get(&id) {
                        debug_assert_ne!(*variance, 0.0);
                        hash.write_u8(0xF3);
                        hash.write_f32(*variance);
                    }
                    // Anisotropy is written only when non-zero and only on a
                    // rough-capable interface, behind its own marker, so every
                    // isotropic program keeps the exact byte stream it had
                    // before anisotropy existed. The rotation is part of the
                    // metadata because it rotates the lobe itself.
                    if let Some(anisotropy) = interface_anisotropy.get(&id) {
                        debug_assert_ne!(anisotropy.anisotropy, 0.0);
                        hash.write_u8(0xF4);
                        hash.write_f32(anisotropy.anisotropy);
                        hash.write_f32(anisotropy.rotation);
                    }
                    // Glint is written only when it is not the identity, and
                    // only on a rough-capable interface, behind its own marker,
                    // so every glint-free program keeps the exact byte stream
                    // (and hash) it had before glint existed. Both fields are
                    // part of the metadata: the density weighs the two
                    // sub-lobes and the scale narrows the glitter alpha.
                    if let Some(glint) = interface_glint.get(&id) {
                        debug_assert!(!glint.is_identity());
                        hash.write_u8(0xF5);
                        hash.write_f32(glint.scale);
                        hash.write_f32(glint.density);
                    }
                    // Sheen is written only when it is not the identity, and
                    // only on a rough-capable interface, behind its own marker,
                    // so every sheen-free program keeps the exact byte stream
                    // (and hash) it had before sheen existed. Both fields are
                    // part of the metadata: the roughness widens the fibre lobe
                    // and the weight scales the energy it adds.
                    if let Some(sheen) = interface_sheen.get(&id) {
                        debug_assert!(!sheen.is_identity());
                        hash.write_u8(0xF7);
                        hash.write_f32(sheen.roughness);
                        hash.write_f32(sheen.weight);
                    }
                }
                // A film is written only when present, behind its own marker,
                // so every program authored without a film keeps the exact
                // byte stream (and hash) it had before thin films existed.
                if let Some(film) = interface_film.get(&id) {
                    hash.write_u8(0xF2);
                    hash.write_f32(film.ior());
                    hash.write_f32(film.thickness_nm());
                }
            }
            OpticalOp::Medium {
                absorption,
                thickness,
            } => {
                hash.write_u8(6);
                for component in absorption {
                    hash.write_f32(*component);
                }
                hash.write_f32(*thickness);
                // Scattering is written only when non-zero, behind its own
                // marker, so every purely absorbing program keeps the exact
                // byte stream (and hash) it had before scattering existed.
                // `g` is validated to zero in this revision; it is hashed
                // anyway so a future anisotropic model cannot collide with an
                // isotropic program.
                if let Some(scattering) = medium_scattering.get(&id) {
                    debug_assert!(!scattering.is_none());
                    hash.write_u8(0xF6);
                    hash.write_f32(scattering.sigma_s);
                    hash.write_f32(scattering.g);
                }
            }
            OpticalOp::ParameterBlend { a, b, weight } => {
                hash.write_u8(7);
                write_refs(&mut hash, canonical_index, [*a, *b, *weight])?;
            }
            OpticalOp::Mix { a, b, weight } => {
                hash.write_u8(8);
                write_refs(&mut hash, canonical_index, [*a, *b, *weight])?;
            }
            OpticalOp::Layer {
                top,
                bottom,
                interface,
                medium,
            } => {
                hash.write_u8(9);
                write_refs(
                    &mut hash,
                    canonical_index,
                    [*top, *bottom, *interface, *medium],
                )?;
            }
            OpticalOp::Coverage { surface, mask } => {
                hash.write_u8(10);
                write_refs(&mut hash, canonical_index, [*surface, *mask])?;
            }
        }
    }
    // Trailing program metadata. It is written only when declared so that every
    // program authored before exterior media existed keeps its original hash.
    if let Some(exterior) = exterior {
        hash.write_u8(0xE1);
        hash.write_f32(exterior.ior);
        for component in exterior.absorption {
            hash.write_f32(component);
        }
        hash.write_f32(exterior.thickness);
    }
    Ok(OpticalGraphHash(hash.finish()))
}

fn write_refs<const N: usize>(
    hash: &mut Fnv64,
    canonical_index: &BTreeMap<OpticalNodeId, u32>,
    refs: [OpticalNodeId; N],
) -> Result<(), OpticalError> {
    for id in refs {
        hash.write_u32(
            *canonical_index
                .get(&id)
                .ok_or(OpticalError::MissingRoot(id))?,
        );
    }
    Ok(())
}

struct Fnv64(u64);

impl Fnv64 {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write_u8(&mut self, value: u8) {
        self.0 ^= u64::from(value);
        self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
    }

    fn write_u16(&mut self, value: u16) {
        for byte in value.to_le_bytes() {
            self.write_u8(byte);
        }
    }

    fn write_u32(&mut self, value: u32) {
        for byte in value.to_le_bytes() {
            self.write_u8(byte);
        }
    }

    fn write_u64(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.write_u8(byte);
        }
    }

    fn write_f32(&mut self, value: f32) {
        self.write_u32(value.to_bits());
    }

    fn finish(self) -> u64 {
        self.0
    }
}

const COMPONENT_FIELDS: [&str; 3] = ["component_r", "component_g", "component_b"];

fn invalid(node: OpticalNodeId, field: &'static str, reason: InvalidValueReason) -> OpticalError {
    OpticalError::InvalidValue {
        node,
        field,
        reason,
    }
}

fn exterior_invalid(field: &'static str, reason: InvalidValueReason) -> OpticalError {
    OpticalError::InvalidExteriorMedium { field, reason }
}

fn validate_schema(node: OpticalNodeId, schema: ClosureSchemaId) -> Result<(), OpticalError> {
    if schema.get() == 0 {
        return Err(invalid(node, "schema", InvalidValueReason::ReservedSchema));
    }
    Ok(())
}

fn validate_color(node: OpticalNodeId, value: [f32; 3]) -> Result<(), OpticalError> {
    for (index, component) in value.into_iter().enumerate() {
        validate_non_negative(node, COMPONENT_FIELDS[index], component)?;
    }
    Ok(())
}

fn validate_normal(node: OpticalNodeId, value: [f32; 3]) -> Result<(), OpticalError> {
    let mut length_squared = 0.0;
    for (index, component) in value.into_iter().enumerate() {
        if !component.is_finite() {
            return Err(invalid(
                node,
                COMPONENT_FIELDS[index],
                InvalidValueReason::NonFinite,
            ));
        }
        length_squared += component * component;
    }
    if !length_squared.is_finite() {
        return Err(invalid(node, "normal", InvalidValueReason::NonFinite));
    }
    if length_squared == 0.0 {
        return Err(invalid(node, "normal", InvalidValueReason::ZeroLength));
    }
    Ok(())
}

fn validate_unit(node: OpticalNodeId, field: &'static str, value: f32) -> Result<(), OpticalError> {
    if !value.is_finite() {
        return Err(invalid(node, field, InvalidValueReason::NonFinite));
    }
    if !(0.0..=1.0).contains(&value) {
        return Err(invalid(
            node,
            field,
            InvalidValueReason::OutsideUnitInterval,
        ));
    }
    Ok(())
}

fn validate_positive(
    node: OpticalNodeId,
    field: &'static str,
    value: f32,
) -> Result<(), OpticalError> {
    if !value.is_finite() {
        return Err(invalid(node, field, InvalidValueReason::NonFinite));
    }
    if value <= 0.0 {
        return Err(invalid(node, field, InvalidValueReason::NonPositive));
    }
    Ok(())
}

fn validate_non_negative(
    node: OpticalNodeId,
    field: &'static str,
    value: f32,
) -> Result<(), OpticalError> {
    if !value.is_finite() {
        return Err(invalid(node, field, InvalidValueReason::NonFinite));
    }
    if value < 0.0 {
        return Err(invalid(node, field, InvalidValueReason::Negative));
    }
    Ok(())
}

impl fmt::Display for OpticalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => formatter.write_str("optical graph is empty"),
            Self::DuplicateNodeId(id) => write!(formatter, "duplicate optical node {}", id.get()),
            Self::MissingRoot(id) => write!(formatter, "missing optical root {}", id.get()),
            Self::MissingInput {
                node,
                input,
                target,
            } => write!(
                formatter,
                "node {} input {} references missing node {}",
                node.get(),
                input,
                target.get()
            ),
            Self::Cycle { node } => {
                write!(formatter, "optical dependency cycle at node {}", node.get())
            }
            Self::TypeMismatch {
                node,
                input,
                expected,
                actual,
            } => write!(
                formatter,
                "node {} input {} has type {:?}, expected {:?}",
                node.get(),
                input,
                actual,
                expected
            ),
            Self::SchemaMismatch {
                node,
                input,
                expected,
                actual,
            } => write!(
                formatter,
                "node {} input {} has schema {}, expected {}",
                node.get(),
                input,
                actual.get(),
                expected.get()
            ),
            Self::ParameterBlendRequiresSchema { node } => {
                write!(
                    formatter,
                    "node {} parameter blend requires parameter schemas",
                    node.get()
                )
            }
            Self::InvalidValue {
                node,
                field,
                reason,
            } => write!(
                formatter,
                "node {} field {} is invalid ({:?})",
                node.get(),
                field,
                reason
            ),
            Self::RootType { actual } => {
                write!(
                    formatter,
                    "optical root has type {:?}, expected SurfaceClosure",
                    actual
                )
            }
            Self::CostOverflow { resource } => {
                write!(formatter, "optical {:?} cost overflow", resource)
            }
            Self::NodeIdExhausted => formatter.write_str("optical node id space exhausted"),
            Self::InvalidExteriorMedium { field, reason } => {
                write!(formatter, "invalid exterior medium {} ({:?})", field, reason)
            }
            Self::BudgetExceeded {
                resource,
                limit,
                actual,
            } => write!(
                formatter,
                "optical {:?} budget exceeded: {} > {}",
                resource, actual, limit
            ),
        }
    }
}

fn root_type(info: NodeInfo) -> Result<(), OpticalError> {
    if info.kind != OpticalPortType::SurfaceClosure {
        return Err(OpticalError::RootType { actual: info.kind });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema(value: u64) -> ClosureSchemaId {
        ClosureSchemaId::new(value)
    }

    #[test]
    fn typed_builder_admits_all_l0_operations() {
        let mut builder = OpticalGraphBuilder::new();
        let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
        let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
        let parameter_weight = builder.scalar(0.25).unwrap();
        let blended = builder
            .parameter_blend(top, bottom, parameter_weight)
            .unwrap();
        let mix_weight = builder.scalar(0.5).unwrap();
        let mixed = builder.mix(blended, bottom, mix_weight).unwrap();
        let interface = builder.interface(1.0, 1.5).unwrap();
        let medium = builder.medium([0.1, 0.2, 0.3], 0.01).unwrap();
        let layered = builder.layer(mixed, top, interface, medium).unwrap();
        let mask = builder.coverage_mask(0.8).unwrap();
        let root = builder.coverage(layered, mask).unwrap();
        let program = builder.finish(root, OpticalBudget::default()).unwrap();

        assert_eq!(program.nodes().last().unwrap().id, root.node_id());
        assert_eq!(program.cost().nodes, 11);
        assert!(program.cost().edges >= 10);
        assert_ne!(program.hash().get(), 0);
    }

    #[test]
    fn hash_ignores_source_ids_and_node_vector_order() {
        fn make(ids: [u32; 5], reverse: bool) -> OpticalProgram {
            let nodes = vec![
                OpticalNode::new(
                    OpticalNodeId::new(ids[0]),
                    OpticalOp::SurfaceClosure {
                        schema: schema(7),
                        content_hash: 101,
                    },
                ),
                OpticalNode::new(
                    OpticalNodeId::new(ids[1]),
                    OpticalOp::SurfaceClosure {
                        schema: schema(7),
                        content_hash: 202,
                    },
                ),
                OpticalNode::new(
                    OpticalNodeId::new(ids[2]),
                    OpticalOp::ScalarConstant { value: 0.4 },
                ),
                OpticalNode::new(
                    OpticalNodeId::new(ids[3]),
                    OpticalOp::Mix {
                        a: OpticalNodeId::new(ids[0]),
                        b: OpticalNodeId::new(ids[1]),
                        weight: OpticalNodeId::new(ids[2]),
                    },
                ),
                OpticalNode::new(
                    OpticalNodeId::new(ids[4]),
                    OpticalOp::Coverage {
                        surface: OpticalNodeId::new(ids[3]),
                        mask: OpticalNodeId::new(ids[2]),
                    },
                ),
            ];
            let mut nodes = nodes;
            if reverse {
                nodes.reverse();
            }
            // A scalar is not a coverage mask, so use the same graph with a
            // valid coverage source in the root fixture.
            nodes.push(OpticalNode::new(
                OpticalNodeId::new(ids[2] + 1000),
                OpticalOp::CoverageConstant { value: 0.4 },
            ));
            if reverse {
                nodes.reverse();
            }
            if let OpticalOp::Coverage { mask, .. } = &mut nodes
                .iter_mut()
                .find(|node| node.id == OpticalNodeId::new(ids[4]))
                .unwrap()
                .op
            {
                *mask = OpticalNodeId::new(ids[2] + 1000);
            }
            OpticalGraph::new(nodes, OpticalNodeId::new(ids[4]))
                .unwrap()
                .admit(OpticalBudget::default())
                .unwrap()
        }

        let first = make([10, 20, 30, 40, 50], false);
        let second = make([110, 120, 130, 140, 150], true);
        assert_eq!(first.hash(), second.hash());
    }

    #[test]
    fn layer_operand_order_changes_hash() {
        fn layer(swapped: bool) -> OpticalProgram {
            let nodes = vec![
                OpticalNode::new(
                    OpticalNodeId::new(1),
                    OpticalOp::SurfaceClosure {
                        schema: schema(1),
                        content_hash: 10,
                    },
                ),
                OpticalNode::new(
                    OpticalNodeId::new(2),
                    OpticalOp::SurfaceClosure {
                        schema: schema(1),
                        content_hash: 20,
                    },
                ),
                OpticalNode::new(
                    OpticalNodeId::new(3),
                    OpticalOp::Interface {
                        eta_a: 1.0,
                        eta_b: 1.5,
                    },
                ),
                OpticalNode::new(
                    OpticalNodeId::new(4),
                    OpticalOp::Medium {
                        absorption: [0.1, 0.1, 0.1],
                        thickness: 1.0,
                    },
                ),
                OpticalNode::new(
                    OpticalNodeId::new(5),
                    OpticalOp::Layer {
                        top: if swapped {
                            OpticalNodeId::new(2)
                        } else {
                            OpticalNodeId::new(1)
                        },
                        bottom: if swapped {
                            OpticalNodeId::new(1)
                        } else {
                            OpticalNodeId::new(2)
                        },
                        interface: OpticalNodeId::new(3),
                        medium: OpticalNodeId::new(4),
                    },
                ),
            ];
            OpticalGraph::new(nodes, OpticalNodeId::new(5))
                .unwrap()
                .admit(OpticalBudget::default())
                .unwrap()
        }

        assert_ne!(layer(false).hash(), layer(true).hash());
    }

    #[test]
    fn cycles_are_rejected() {
        let nodes = vec![
            OpticalNode::new(
                OpticalNodeId::new(1),
                OpticalOp::Coverage {
                    surface: OpticalNodeId::new(2),
                    mask: OpticalNodeId::new(3),
                },
            ),
            OpticalNode::new(
                OpticalNodeId::new(2),
                OpticalOp::Coverage {
                    surface: OpticalNodeId::new(1),
                    mask: OpticalNodeId::new(3),
                },
            ),
            OpticalNode::new(
                OpticalNodeId::new(3),
                OpticalOp::CoverageConstant { value: 1.0 },
            ),
        ];
        let error = OpticalGraph::new(nodes, OpticalNodeId::new(1))
            .unwrap()
            .admit(OpticalBudget::default())
            .unwrap_err();
        assert!(matches!(error, OpticalError::Cycle { .. }));
    }

    #[test]
    fn invalid_types_and_missing_inputs_are_rejected() {
        let invalid_type = vec![
            OpticalNode::new(
                OpticalNodeId::new(1),
                OpticalOp::Mix {
                    a: OpticalNodeId::new(2),
                    b: OpticalNodeId::new(2),
                    weight: OpticalNodeId::new(3),
                },
            ),
            OpticalNode::new(
                OpticalNodeId::new(2),
                OpticalOp::ScalarConstant { value: 0.5 },
            ),
            OpticalNode::new(
                OpticalNodeId::new(3),
                OpticalOp::ScalarConstant { value: 0.5 },
            ),
        ];
        assert!(matches!(
            OpticalGraph::new(invalid_type, OpticalNodeId::new(1))
                .unwrap()
                .admit(OpticalBudget::default()),
            Err(OpticalError::TypeMismatch { .. })
        ));

        let missing = vec![OpticalNode::new(
            OpticalNodeId::new(1),
            OpticalOp::Coverage {
                surface: OpticalNodeId::new(2),
                mask: OpticalNodeId::new(3),
            },
        )];
        assert!(matches!(
            OpticalGraph::new(missing, OpticalNodeId::new(1))
                .unwrap()
                .admit(OpticalBudget::default()),
            Err(OpticalError::MissingInput { .. })
        ));
    }

    #[test]
    fn invalid_values_and_budget_are_rejected() {
        let mut builder = OpticalGraphBuilder::new();
        assert!(matches!(
            builder.coverage_mask(f32::NAN),
            Err(OpticalError::InvalidValue { .. })
        ));

        let surface = builder.surface(schema(1)).unwrap();
        let mask = builder.coverage_mask(1.0).unwrap();
        let root = builder.coverage(surface, mask).unwrap();
        let error = builder
            .finish(root, OpticalBudget::new(1, 0, 1, 1, 0, 0))
            .unwrap_err();
        assert!(matches!(error, OpticalError::BudgetExceeded { .. }));
    }

    #[test]
    fn parameter_blend_requires_matching_schema() {
        let mut builder = OpticalGraphBuilder::new();
        let a = builder.surface(schema(1)).unwrap();
        let b = builder.surface(schema(2)).unwrap();
        let weight = builder.scalar(0.5).unwrap();
        let error = builder.parameter_blend(a, b, weight).unwrap_err();
        assert!(matches!(error, OpticalError::SchemaMismatch { .. }));
    }

    #[test]
    fn dead_nodes_do_not_change_admitted_hash() {
        let mut builder = OpticalGraphBuilder::new();
        let root = builder.surface(schema(1)).unwrap();
        let baseline = builder
            .clone()
            .finish(root, OpticalBudget::default())
            .unwrap();
        let _dead_color = builder.color([1.0, 0.0, 0.0]).unwrap();
        let with_dead = builder.finish(root, OpticalBudget::default()).unwrap();
        assert_eq!(baseline.hash(), with_dead.hash());
    }

    #[test]
    fn film_metadata_stays_side_information_on_the_interface_node() {
        fn program(rough: bool, film: Option<ThinFilm>) -> OpticalProgram {
            let mut builder = OpticalGraphBuilder::new();
            let top = builder.surface_with_content_hash(schema(1), 1).unwrap();
            let bottom = builder.surface_with_content_hash(schema(1), 2).unwrap();
            let interface = match (rough, film) {
                (false, None) => builder.interface(1.0, 1.5).unwrap(),
                (true, None) => builder.rough_interface(1.0, 1.5, 0.4).unwrap(),
                (false, Some(film)) => builder.film_interface(1.0, 1.5, film).unwrap(),
                (true, Some(film)) => builder
                    .rough_film_interface(1.0, 1.5, 0.4, film)
                    .unwrap(),
            };
            let medium = builder.medium([0.1, 0.2, 0.3], 0.5).unwrap();
            let root = builder.layer(top, bottom, interface, medium).unwrap();
            builder.finish(root, OpticalBudget::default()).unwrap()
        }
        let film = ThinFilm::new(1.35, 120.0).unwrap();
        let plain = program(false, None);
        let rough = program(true, None);
        let filmed = program(false, Some(film));
        let rough_filmed = program(true, Some(film));
        // A film adds no nodes and does not touch the interface operation.
        assert_eq!(plain.nodes().len(), filmed.nodes().len());
        let plain_interface = plain
            .nodes()
            .iter()
            .find(|node| matches!(node.op, OpticalOp::Interface { .. }))
            .unwrap();
        let filmed_interface = filmed
            .nodes()
            .iter()
            .find(|node| matches!(node.op, OpticalOp::Interface { .. }))
            .unwrap();
        assert_eq!(plain_interface.op, filmed_interface.op);
        fn interface_id(program: &OpticalProgram) -> OpticalNodeId {
            program
                .nodes()
                .iter()
                .find(|node| matches!(node.op, OpticalOp::Interface { .. }))
                .map(|node| node.id)
                .unwrap()
        }
        let plain_id = interface_id(&plain);
        assert_eq!(plain.interface_film(plain_id), None);
        assert_eq!(filmed.interface_film(interface_id(&filmed)), Some(film));
        // Film-only interfaces must not gain a roughness override.
        assert!(!filmed.is_rough_capable(interface_id(&filmed)));
        assert_eq!(filmed.interface_roughness(interface_id(&filmed)), 0.0);
        assert!(rough.is_rough_capable(interface_id(&rough)));
        assert_eq!(rough.interface_roughness(interface_id(&rough)), 0.4);
        assert_eq!(
            rough_filmed.interface_film(interface_id(&rough_filmed)),
            Some(film)
        );
        assert!(rough_filmed.is_rough_capable(interface_id(&rough_filmed)));
        assert_eq!(
            rough_filmed.interface_roughness(interface_id(&rough_filmed)),
            0.4
        );
        // Every distinct authored combination hashes differently, so a cache
        // can never serve a bare program for a filmed one.
        let hashes = [
            plain.hash().get(),
            rough.hash().get(),
            filmed.hash().get(),
            rough_filmed.hash().get(),
        ];
        for (index, left) in hashes.iter().enumerate() {
            for right in hashes.iter().skip(index + 1) {
                assert_ne!(left, right);
            }
        }
    }

    #[test]
    fn film_free_program_hash_matches_the_pre_film_byte_stream() {
        // Independent replay of the hashing routine as it existed before thin
        // films: the identical byte stream, minus the 0xF2 film marker. A
        // program authored without a film has to land on exactly this value, so
        // any accidental extra byte in the current hasher shows up here.
        struct LegacyFnv64(u64);
        impl LegacyFnv64 {
            fn new() -> Self {
                Self(0xcbf2_9ce4_8422_2325)
            }
            fn write_u8(&mut self, value: u8) {
                self.0 ^= u64::from(value);
                self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
            }
            fn write_u16(&mut self, value: u16) {
                for byte in value.to_le_bytes() {
                    self.write_u8(byte);
                }
            }
            fn write_u32(&mut self, value: u32) {
                for byte in value.to_le_bytes() {
                    self.write_u8(byte);
                }
            }
            fn write_u64(&mut self, value: u64) {
                for byte in value.to_le_bytes() {
                    self.write_u8(byte);
                }
            }
            fn write_f32(&mut self, value: f32) {
                self.write_u32(value.to_bits());
            }
        }
        fn write_refs<const N: usize>(
            hash: &mut LegacyFnv64,
            canonical: &BTreeMap<OpticalNodeId, u32>,
            ids: [OpticalNodeId; N],
        ) {
            for id in ids {
                hash.write_u32(canonical[&id]);
            }
        }
        fn legacy_hash(program: &OpticalProgram) -> u64 {
            let nodes = program.nodes();
            let canonical: BTreeMap<OpticalNodeId, u32> = nodes
                .iter()
                .enumerate()
                .map(|(index, node)| (node.id, index as u32))
                .collect();
            let mut hash = LegacyFnv64::new();
            hash.write_u16(OPTICAL_IR_VERSION);
            hash.write_u32(nodes.len() as u32);
            for node in nodes {
                hash.write_u8(node.op.output_type() as u8);
                match &node.op {
                    OpticalOp::ScalarConstant { value } => {
                        hash.write_u8(0);
                        hash.write_f32(*value);
                    }
                    OpticalOp::ColorConstant { value } => {
                        hash.write_u8(1);
                        for component in value {
                            hash.write_f32(*component);
                        }
                    }
                    OpticalOp::NormalConstant { value } => {
                        hash.write_u8(2);
                        for component in value {
                            hash.write_f32(*component);
                        }
                    }
                    OpticalOp::CoverageConstant { value } => {
                        hash.write_u8(3);
                        hash.write_f32(*value);
                    }
                    OpticalOp::SurfaceClosure {
                        schema,
                        content_hash,
                    } => {
                        hash.write_u8(4);
                        hash.write_u64(schema.get());
                        hash.write_u64(*content_hash);
                    }
                    OpticalOp::Interface { eta_a, eta_b } => {
                        hash.write_u8(5);
                        hash.write_f32(*eta_a);
                        hash.write_f32(*eta_b);
                        if program.is_rough_capable(node.id) {
                            hash.write_u8(1);
                            hash.write_f32(program.interface_roughness(node.id));
                        }
                    }
                    OpticalOp::Medium {
                        absorption,
                        thickness,
                    } => {
                        hash.write_u8(6);
                        for component in absorption {
                            hash.write_f32(*component);
                        }
                        hash.write_f32(*thickness);
                    }
                    OpticalOp::ParameterBlend { a, b, weight } => {
                        hash.write_u8(7);
                        write_refs(&mut hash, &canonical, [*a, *b, *weight]);
                    }
                    OpticalOp::Mix { a, b, weight } => {
                        hash.write_u8(8);
                        write_refs(&mut hash, &canonical, [*a, *b, *weight]);
                    }
                    OpticalOp::Layer {
                        top,
                        bottom,
                        interface,
                        medium,
                    } => {
                        hash.write_u8(9);
                        write_refs(
                            &mut hash,
                            &canonical,
                            [*top, *bottom, *interface, *medium],
                        );
                    }
                    OpticalOp::Coverage { surface, mask } => {
                        hash.write_u8(10);
                        write_refs(&mut hash, &canonical, [*surface, *mask]);
                    }
                }
            }
            if let Some(exterior) = program.exterior_medium() {
                hash.write_u8(0xE1);
                hash.write_f32(exterior.ior());
                for component in exterior.absorption() {
                    hash.write_f32(component);
                }
                hash.write_f32(exterior.thickness());
            }
            hash.0
        }
        fn film_free_program(rough: Option<f32>, exterior: Option<ExteriorMedium>) -> OpticalProgram {
            let mut builder = OpticalGraphBuilder::new();
            let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
            let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
            let weight = builder.scalar(0.25).unwrap();
            let blended = builder.parameter_blend(top, bottom, weight).unwrap();
            let mix_weight = builder.scalar(0.5).unwrap();
            let mixed = builder.mix(blended, bottom, mix_weight).unwrap();
            let interface = match rough {
                None => builder.interface(1.0, 1.5).unwrap(),
                Some(roughness) => builder.rough_interface(1.0, 1.5, roughness).unwrap(),
            };
            let medium = builder.medium([0.1, 0.2, 0.3], 0.01).unwrap();
            let layered = builder.layer(mixed, top, interface, medium).unwrap();
            let mask = builder.coverage_mask(0.8).unwrap();
            let root = builder.coverage(layered, mask).unwrap();
            if let Some(exterior) = exterior {
                builder.set_exterior_medium(exterior).unwrap();
            }
            builder.finish(root, OpticalBudget::default()).unwrap()
        }
        let exterior = ExteriorMedium::new(1.33, [0.01, 0.0, 0.02], 1.5).unwrap();
        let programs = [
            film_free_program(None, None),
            film_free_program(Some(0.35), None),
            film_free_program(None, Some(exterior)),
        ];
        for program in &programs {
            assert_eq!(
                legacy_hash(program),
                program.hash().get(),
                "a film-free program changed its hash bytes"
            );
        }
        // A filmed program intentionally diverges: the marker is what makes the
        // film part of the cache key.
        let mut builder = OpticalGraphBuilder::new();
        let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
        let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
        let film = ThinFilm::new(1.35, 120.0).unwrap();
        let interface = builder.film_interface(1.0, 1.5, film).unwrap();
        let medium = builder.medium([0.0; 3], 0.0).unwrap();
        let layered = builder.layer(top, bottom, interface, medium).unwrap();
        let filmed = builder.finish(layered, OpticalBudget::default()).unwrap();
        assert_ne!(legacy_hash(&filmed), filmed.hash().get());
    }

    #[test]
    fn interface_normal_variance_round_trips_and_zero_keeps_the_legacy_hash() {
        fn program(variance: Option<f32>) -> OpticalProgram {
            let mut builder = OpticalGraphBuilder::new();
            let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
            let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
            let interface = match variance {
                Some(variance) => builder
                    .rough_interface_with_variance(1.0, 1.5, 0.35, variance)
                    .unwrap(),
                None => builder.rough_interface(1.0, 1.5, 0.35).unwrap(),
            };
            let medium = builder.medium([0.0; 3], 0.0).unwrap();
            let root = builder.layer(top, bottom, interface, medium).unwrap();
            builder.finish(root, OpticalBudget::default()).unwrap()
        }
        fn interface_of(program: &OpticalProgram) -> OpticalNodeId {
            program
                .nodes()
                .iter()
                .find_map(|node| matches!(node.op, OpticalOp::Interface { .. }).then_some(node.id))
                .unwrap()
        }

        // An explicit zero variance is the unfiltered lobe: it must not add a
        // single byte to the hash, so every legacy program keeps its identity.
        let implicit = program(None);
        let explicit_zero = program(Some(0.0));
        assert_eq!(implicit.hash().get(), explicit_zero.hash().get());
        assert_eq!(
            implicit.interface_normal_variance(interface_of(&implicit)),
            0.0
        );

        // A non-zero variance is part of the cache key and survives the graph
        // round trip that authoring lowers through.
        let authored = program(Some(0.25));
        assert_ne!(authored.hash().get(), implicit.hash().get());
        let interface = interface_of(&authored);
        assert_eq!(authored.interface_normal_variance(interface), 0.25);
        let graph = OpticalGraph::from_program(&authored).unwrap();
        assert_eq!(graph.interface_normal_variance(interface), 0.25);
        let admitted = graph.admit(OpticalBudget::default()).unwrap();
        assert_eq!(admitted.interface_normal_variance(interface), 0.25);
        assert_eq!(admitted.hash().get(), authored.hash().get());
    }

    #[test]
    fn interface_anisotropy_round_trips_and_zero_keeps_the_legacy_hash() {
        fn program(anisotropy: Option<InterfaceAnisotropy>) -> OpticalProgram {
            let mut builder = OpticalGraphBuilder::new();
            let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
            let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
            let interface = match anisotropy {
                Some(anisotropy) => builder
                    .anisotropic_rough_interface(1.0, 1.5, 0.35, anisotropy)
                    .unwrap(),
                None => builder.rough_interface(1.0, 1.5, 0.35).unwrap(),
            };
            let medium = builder.medium([0.0; 3], 0.0).unwrap();
            let root = builder.layer(top, bottom, interface, medium).unwrap();
            builder.finish(root, OpticalBudget::default()).unwrap()
        }
        fn interface_of(program: &OpticalProgram) -> OpticalNodeId {
            program
                .nodes()
                .iter()
                .find_map(|node| matches!(node.op, OpticalOp::Interface { .. }).then_some(node.id))
                .unwrap()
        }

        // An explicit zero anisotropy is the isotropic lobe: it must not add a
        // single byte to the hash, so every legacy program keeps its identity.
        let implicit = program(None);
        let explicit_zero = program(Some(InterfaceAnisotropy::ISOTROPIC));
        assert_eq!(implicit.hash().get(), explicit_zero.hash().get());
        assert_eq!(
            implicit.interface_anisotropy(interface_of(&implicit)),
            None
        );
        assert_eq!(
            implicit.interface_anisotropy_or_isotropic(interface_of(&implicit)),
            InterfaceAnisotropy::ISOTROPIC
        );

        // Non-zero anisotropy participates in the cache key, including the
        // rotation of the tangent frame.
        let authored = program(Some(InterfaceAnisotropy::new(0.6, 0.0).unwrap()));
        assert_ne!(authored.hash().get(), implicit.hash().get());
        let interface = interface_of(&authored);
        assert_eq!(
            authored.interface_anisotropy(interface),
            Some(InterfaceAnisotropy::new(0.6, 0.0).unwrap())
        );
        let rotated = program(Some(InterfaceAnisotropy::new(0.6, 0.9).unwrap()));
        assert_ne!(rotated.hash().get(), authored.hash().get());
        assert_ne!(
            rotated.interface_anisotropy_or_isotropic(interface).rotation,
            0.0
        );

        // Metadata survives the graph round trip that authoring lowers through.
        let graph = OpticalGraph::from_program(&rotated).unwrap();
        assert_eq!(
            graph.interface_anisotropy(interface),
            Some(InterfaceAnisotropy::new(0.6, 0.9).unwrap())
        );
        let admitted = graph.admit(OpticalBudget::default()).unwrap();
        assert_eq!(admitted.hash().get(), rotated.hash().get());
        assert_eq!(
            admitted.interface_anisotropy_or_isotropic(interface),
            InterfaceAnisotropy::new(0.6, 0.9).unwrap()
        );
    }

    #[test]
    fn interface_anisotropy_normalises_rotation_and_rejects_invalid_values() {
        // A full turn names the same frame: normalising keeps one hash for one
        // physical interface instead of bisecting the cache on 2*PI multiples.
        let mut builder = OpticalGraphBuilder::new();
        let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
        let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
        let interface = builder
            .anisotropic_rough_interface_with_rotation(1.0, 1.5, 0.35, 0.5, 2.0 * core::f32::consts::PI)
            .unwrap();
        let medium = builder.medium([0.0; 3], 0.0).unwrap();
        let root = builder.layer(top, bottom, interface, medium).unwrap();
        let program = builder.finish(root, OpticalBudget::default()).unwrap();
        let interface = interface_of_program(&program);
        let authored = program.interface_anisotropy_or_isotropic(interface);
        assert_eq!(authored.anisotropy, 0.5);
        assert_eq!(authored.rotation, 0.0);

        // Four radians wraps into (-PI, PI].
        let mut builder = OpticalGraphBuilder::new();
        let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
        let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
        let interface = builder
            .anisotropic_rough_interface_with_rotation(1.0, 1.5, 0.35, 0.5, 4.0)
            .unwrap();
        let medium = builder.medium([0.0; 3], 0.0).unwrap();
        let root = builder.layer(top, bottom, interface, medium).unwrap();
        let program = builder.finish(root, OpticalBudget::default()).unwrap();
        let authored = program.interface_anisotropy_or_isotropic(interface_of_program(&program));
        assert!((authored.rotation - (4.0 - 2.0 * core::f32::consts::PI)).abs() < 1.0e-6);

        assert!(matches!(
            InterfaceAnisotropy::new(1.5, 0.0),
            Err(InvalidValueReason::OutsideUnitInterval)
        ));
        assert!(matches!(
            InterfaceAnisotropy::new(f32::NAN, 0.0),
            Err(InvalidValueReason::NonFinite)
        ));
        assert!(matches!(
            InterfaceAnisotropy::new(0.5, f32::INFINITY),
            Err(InvalidValueReason::NonFinite)
        ));

        let mut builder = OpticalGraphBuilder::new();
        assert!(matches!(
            builder.anisotropic_rough_interface_with_rotation(1.0, 1.5, 0.35, 1.5, 0.0),
            Err(OpticalError::InvalidValue { .. })
        ));
        assert!(matches!(
            builder.anisotropic_rough_interface_with_rotation(1.0, 1.5, 0.35, 0.5, f32::NAN),
            Err(OpticalError::InvalidValue { .. })
        ));

        // Anisotropy without the rough lobe it stretches is a contract
        // violation, not silently ignored metadata.
        let mut builder = OpticalGraphBuilder::new();
        let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
        let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
        let interface = builder.interface(1.0, 1.5).unwrap();
        let medium = builder.medium([0.0; 3], 0.0).unwrap();
        let root = builder.layer(top, bottom, interface, medium).unwrap();
        let program = builder.finish(root, OpticalBudget::default()).unwrap();
        let mut anisotropy = BTreeMap::new();
        anisotropy.insert(
            interface_of_program(&program),
            InterfaceAnisotropy::new(0.5, 0.0).unwrap(),
        );
        let error = OpticalGraph::new_with_metadata(
            program.nodes().to_vec(),
            program.root(),
            program.interface_roughness.clone(),
            program.interface_normal_variance.clone(),
            anisotropy,
            BTreeMap::new(),
            BTreeMap::new(),
            program.interface_film.clone(),
            program.medium_scattering.clone(),
            program.exterior_medium(),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            OpticalError::InvalidValue {
                reason: InvalidValueReason::AnisotropyRequiresRoughness,
                ..
            }
        ));
    }

    #[test]
    fn interface_glint_round_trips_and_identity_keeps_the_legacy_hash() {
        fn program(glint: Option<InterfaceGlint>) -> OpticalProgram {
            let mut builder = OpticalGraphBuilder::new();
            let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
            let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
            let interface = match glint {
                Some(glint) => builder.glint_rough_interface(1.0, 1.5, 0.35, glint).unwrap(),
                None => builder.rough_interface(1.0, 1.5, 0.35).unwrap(),
            };
            let medium = builder.medium([0.0; 3], 0.0).unwrap();
            let root = builder.layer(top, bottom, interface, medium).unwrap();
            builder.finish(root, OpticalBudget::default()).unwrap()
        }

        // The identity mixture is the single-lobe interface: it must not add a
        // single byte to the hash, so every legacy program keeps its identity.
        // `scale == 1.0` keeps both sub-lobes identical and is an identity too.
        let implicit = program(None);
        let interface = interface_of_program(&implicit);
        for identity in [
            InterfaceGlint::IDENTITY,
            InterfaceGlint::new(1.0, 0.5).unwrap(),
            InterfaceGlint::new(0.4, 0.0).unwrap(),
        ] {
            let explicit = program(Some(identity));
            assert_eq!(
                explicit.hash().get(),
                implicit.hash().get(),
                "identity glint {identity:?} changed the program hash"
            );
            assert_eq!(explicit.interface_glint(interface), None);
        }
        assert_eq!(implicit.interface_glint(interface), None);

        // A narrowed mixture is part of the cache key and survives the graph
        // round trip that the authoring crate lowers through.
        let authored = program(Some(InterfaceGlint::new(0.5, 0.25).unwrap()));
        assert_ne!(authored.hash().get(), implicit.hash().get());
        assert_eq!(
            authored.interface_glint(interface),
            Some(InterfaceGlint::new(0.5, 0.25).unwrap())
        );
        let graph = OpticalGraph::from_program(&authored).unwrap();
        assert_eq!(
            graph.interface_glint(interface),
            Some(InterfaceGlint::new(0.5, 0.25).unwrap())
        );
        let admitted = graph.admit(OpticalBudget::default()).unwrap();
        assert_eq!(admitted.hash().get(), authored.hash().get());
        assert_eq!(
            admitted.interface_glint(interface),
            Some(InterfaceGlint::new(0.5, 0.25).unwrap())
        );

        // Both fields are hashed: narrowing the scale and raising the density
        // each move the cache key away from the authored one.
        let narrower = program(Some(InterfaceGlint::new(0.1, 0.25).unwrap()));
        let denser = program(Some(InterfaceGlint::new(0.5, 0.75).unwrap()));
        assert_ne!(narrower.hash().get(), authored.hash().get());
        assert_ne!(denser.hash().get(), authored.hash().get());
        assert_ne!(narrower.hash().get(), denser.hash().get());
        // Glint is independent of the other interface metadata: it composes
        // with anisotropy and a film instead of overriding them.
        let mut builder = OpticalGraphBuilder::new();
        let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
        let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
        let interface = builder
            .layered_rough_interface(
                1.0,
                1.5,
                0.35,
                0.0,
                Some(InterfaceAnisotropy::new(0.6, 0.4).unwrap()),
                Some(ThinFilm::new(1.4, 320.0).unwrap()),
                Some(InterfaceGlint::new(0.5, 0.25).unwrap()),
            )
            .unwrap();
        let medium = builder.medium([0.0; 3], 0.0).unwrap();
        let root = builder.layer(top, bottom, interface, medium).unwrap();
        let composed = builder.finish(root, OpticalBudget::default()).unwrap();
        let interface = interface_of_program(&composed);
        assert_eq!(
            composed.interface_glint(interface),
            Some(InterfaceGlint::new(0.5, 0.25).unwrap())
        );
        assert_eq!(
            composed.interface_anisotropy(interface),
            Some(InterfaceAnisotropy::new(0.6, 0.4).unwrap())
        );
        assert!(composed.interface_film(interface).is_some());
        let registered = composed
            .nodes()
            .iter()
            .find_map(|node| matches!(node.op, OpticalOp::Interface { .. }).then_some(node.id))
            .unwrap();
        assert_eq!(registered, interface);
        assert!(composed.cost().nodes > 0);
    }

    #[test]
    fn interface_glint_rejects_invalid_values_and_smooth_interfaces() {
        // Value type bounds: scale in [0.01, 1.0], density in [0, 1], both
        // finite. NaN never reaches a clamp and is reported separately.
        assert_eq!(
            InterfaceGlint::new(f32::NAN, 0.5),
            Err(InvalidValueReason::NonFinite)
        );
        assert_eq!(
            InterfaceGlint::new(0.5, f32::INFINITY),
            Err(InvalidValueReason::NonFinite)
        );
        for scale in [0.0f32, 0.009, 1.01] {
            assert_eq!(
                InterfaceGlint::new(scale, 0.5),
                Err(InvalidValueReason::OutsideUnitInterval),
                "scale {scale}"
            );
        }
        for density in [-0.01f32, 1.01] {
            assert_eq!(
                InterfaceGlint::new(0.5, density),
                Err(InvalidValueReason::OutsideUnitInterval),
                "density {density}"
            );
        }
        assert_eq!(
            InterfaceGlint::new(0.01, 0.0).unwrap(),
            InterfaceGlint {
                scale: 0.01,
                density: 0.0
            }
        );
        assert_eq!(
            InterfaceGlint::new(1.0, 1.0).unwrap(),
            InterfaceGlint {
                scale: 1.0,
                density: 1.0
            }
        );
        assert!(InterfaceGlint::new(0.5, 0.0).unwrap().is_identity());
        assert!(InterfaceGlint::new(1.0, 0.5).unwrap().is_identity());
        assert!(!InterfaceGlint::new(0.5, 0.5).unwrap().is_identity());
        assert_eq!(InterfaceGlint::default(), InterfaceGlint::IDENTITY);

        // A glint band needs rough-capable micro-facets, exactly like
        // anisotropy: the builder at roughness zero is the rough-capable entry,
        // and metadata placed on a smooth interface is rejected by validation.
        let mut builder = OpticalGraphBuilder::new();
        let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
        let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
        let interface = builder.interface(1.0, 1.5).unwrap();
        let medium = builder.medium([0.0; 3], 0.0).unwrap();
        let root = builder.layer(top, bottom, interface, medium).unwrap();
        let program = builder.finish(root, OpticalBudget::default()).unwrap();
        let mut glint = BTreeMap::new();
        glint.insert(
            interface_of_program(&program),
            InterfaceGlint::new(0.5, 0.5).unwrap(),
        );
        let error = OpticalGraph::new_with_metadata(
            program.nodes().to_vec(),
            program.root(),
            program.interface_roughness.clone(),
            program.interface_normal_variance.clone(),
            BTreeMap::new(),
            glint,
            BTreeMap::new(),
            program.interface_film.clone(),
            program.medium_scattering.clone(),
            program.exterior_medium(),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            OpticalError::InvalidValue {
                reason: InvalidValueReason::GlintRequiresRoughness,
                ..
            }
        ));
    }

    #[test]
    fn identity_metadata_passed_to_the_graph_is_normalised_away() {
        // Both attributes name their identity default by *absence*: the builder
        // never stores a zero anisotropy or an identity mixture, and the
        // topology hash writes each of them behind its own marker only when the
        // map holds an entry. A caller that hands the identity to
        // `new_with_metadata` explicitly must therefore land on the same hash
        // as one that omits it instead of splitting the cache.
        fn program() -> OpticalProgram {
            let mut builder = OpticalGraphBuilder::new();
            let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
            let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
            let interface = builder.layered_rough_interface(
                1.0,
                1.5,
                0.35,
                0.0,
                None,
                None,
                None,
            )
            .unwrap();
            let medium = builder.medium([0.0; 3], 0.0).unwrap();
            let root = builder.layer(top, bottom, interface, medium).unwrap();
            builder.finish(root, OpticalBudget::default()).unwrap()
        }
        let plain = program();
        let interface = interface_of_program(&plain);
        // A zero anisotropy is isotropic whatever its rotation: dropping it is
        // what keeps `debug_assert_ne!(anisotropy.anisotropy, 0.0)` in the hash
        // writer honest, and an identity mixture is the single-lobe interface.
        let mut anisotropy = BTreeMap::new();
        anisotropy.insert(interface, InterfaceAnisotropy::new(0.0, 0.4).unwrap());
        let mut glint = BTreeMap::new();
        glint.insert(interface, InterfaceGlint::IDENTITY);
        let explicit = OpticalGraph::new_with_metadata(
            plain.nodes().to_vec(),
            plain.root(),
            plain.interface_roughness.clone(),
            plain.interface_normal_variance.clone(),
            anisotropy,
            glint,
            BTreeMap::new(),
            plain.interface_film.clone(),
            plain.medium_scattering.clone(),
            plain.exterior_medium(),
        )
        .unwrap();
        assert_eq!(explicit.interface_anisotropy(interface), None);
        assert_eq!(explicit.interface_glint(interface), None);
        let admitted = explicit.admit(OpticalBudget::default()).unwrap();
        assert_eq!(
            admitted.hash().get(),
            plain.hash().get(),
            "identity metadata changed the program hash"
        );

        // The same entry point keeps a mixture that is *not* the identity, so
        // the normalisation cannot silently drop authored metadata.
        let narrowed = InterfaceGlint::new(0.5, 0.5).unwrap();
        let mut glint = BTreeMap::new();
        glint.insert(interface, narrowed);
        let mut anisotropy = BTreeMap::new();
        anisotropy.insert(interface, InterfaceAnisotropy::new(0.6, 0.0).unwrap());
        let authored = OpticalGraph::new_with_metadata(
            plain.nodes().to_vec(),
            plain.root(),
            plain.interface_roughness.clone(),
            plain.interface_normal_variance.clone(),
            anisotropy,
            glint,
            BTreeMap::new(),
            plain.interface_film.clone(),
            plain.medium_scattering.clone(),
            plain.exterior_medium(),
        )
        .unwrap();
        assert_eq!(authored.interface_glint(interface), Some(narrowed));
        assert_eq!(
            authored.interface_anisotropy(interface),
            Some(InterfaceAnisotropy::new(0.6, 0.0).unwrap())
        );
        let admitted = authored.admit(OpticalBudget::default()).unwrap();
        assert_ne!(admitted.hash().get(), plain.hash().get());
    }

    #[test]
    fn glint_interface_builders_register_a_rough_capable_interface() {
        // `glint_interface` is the roughness-free entry point: it registers the
        // interface as rough-capable at authored roughness zero so the runtime
        // roughness override drives both sub-lobes.
        fn program() -> OpticalProgram {
            let mut builder = OpticalGraphBuilder::new();
            let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
            let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
            let interface = builder
                .glint_interface(1.0, 1.5, InterfaceGlint::new(0.5, 0.5).unwrap())
                .unwrap();
            let medium = builder.medium([0.0; 3], 0.0).unwrap();
            let root = builder.layer(top, bottom, interface, medium).unwrap();
            builder.finish(root, OpticalBudget::default()).unwrap()
        }
        let program = program();
        let interface = interface_of_program(&program);
        assert_eq!(program.interface_roughness(interface), 0.0);
        assert_eq!(
            program.interface_glint(interface),
            Some(InterfaceGlint::new(0.5, 0.5).unwrap())
        );
        // The glint build is not the legacy build: the mixture is a distinct
        // cache entry from the plain rough interface.
        let mut builder = OpticalGraphBuilder::new();
        let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
        let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
        let interface = builder.rough_interface(1.0, 1.5, 0.0).unwrap();
        let medium = builder.medium([0.0; 3], 0.0).unwrap();
        let root = builder.layer(top, bottom, interface, medium).unwrap();
        let plain = builder.finish(root, OpticalBudget::default()).unwrap();
        assert_ne!(program.hash().get(), plain.hash().get());
    }

    #[test]
    fn interface_sheen_round_trips_and_identity_keeps_the_legacy_hash() {
        fn program(sheen: Option<InterfaceSheen>) -> OpticalProgram {
            let mut builder = OpticalGraphBuilder::new();
            let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
            let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
            let interface = builder
                .layered_sheen_interface(1.0, 1.5, 0.35, 0.0, None, None, None, sheen)
                .unwrap();
            let medium = builder.medium([0.0; 3], 0.0).unwrap();
            let root = builder.layer(top, bottom, interface, medium).unwrap();
            builder.finish(root, OpticalBudget::default()).unwrap()
        }

        // A zero weight names the identity by absence, so every interface
        // authored without a fibre lobe keeps its exact hash (and therefore its
        // exact generated source).
        let implicit = program(None);
        let interface = interface_of_program(&implicit);
        for identity in [
            InterfaceSheen::IDENTITY,
            InterfaceSheen::new(1.0, 0.0).unwrap(),
        ] {
            let explicit = program(Some(identity));
            assert_eq!(
                explicit.hash().get(),
                implicit.hash().get(),
                "identity sheen {identity:?} changed the program hash"
            );
            assert_eq!(explicit.interface_sheen(interface), None);
        }
        assert_eq!(implicit.interface_sheen(interface), None);

        // A non-zero weight is part of the cache key and survives the graph
        // round trip the authoring crate lowers through.
        let authored = program(Some(InterfaceSheen::new(0.4, 0.6).unwrap()));
        assert_ne!(authored.hash().get(), implicit.hash().get());
        assert_eq!(
            authored.interface_sheen(interface),
            Some(InterfaceSheen::new(0.4, 0.6).unwrap())
        );
        let graph = OpticalGraph::from_program(&authored).unwrap();
        assert_eq!(
            graph.interface_sheen(interface),
            Some(InterfaceSheen::new(0.4, 0.6).unwrap())
        );
        let admitted = graph.admit(OpticalBudget::default()).unwrap();
        assert_eq!(admitted.hash().get(), authored.hash().get());
        assert_eq!(
            admitted.interface_sheen(interface),
            Some(InterfaceSheen::new(0.4, 0.6).unwrap())
        );

        // Both fields are hashed: widening the fibre lobe and raising its
        // strength each move the cache key away from the authored one.
        let rougher = program(Some(InterfaceSheen::new(0.9, 0.6).unwrap()));
        let stronger = program(Some(InterfaceSheen::new(0.4, 0.9).unwrap()));
        assert_ne!(rougher.hash().get(), authored.hash().get());
        assert_ne!(stronger.hash().get(), authored.hash().get());
        assert_ne!(rougher.hash().get(), stronger.hash().get());

        // Sheen is independent of the other interface metadata: it composes
        // with anisotropy, a film and glint instead of overriding them.
        let mut builder = OpticalGraphBuilder::new();
        let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
        let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
        let interface = builder
            .layered_sheen_interface(
                1.0,
                1.5,
                0.35,
                0.0,
                Some(InterfaceAnisotropy::new(0.6, 0.4).unwrap()),
                Some(ThinFilm::new(1.4, 320.0).unwrap()),
                Some(InterfaceGlint::new(0.5, 0.25).unwrap()),
                Some(InterfaceSheen::new(0.4, 0.6).unwrap()),
            )
            .unwrap();
        let medium = builder.medium([0.0; 3], 0.0).unwrap();
        let root = builder.layer(top, bottom, interface, medium).unwrap();
        let composed = builder.finish(root, OpticalBudget::default()).unwrap();
        let interface = interface_of_program(&composed);
        assert_eq!(
            composed.interface_sheen(interface),
            Some(InterfaceSheen::new(0.4, 0.6).unwrap())
        );
        assert_eq!(
            composed.interface_glint(interface),
            Some(InterfaceGlint::new(0.5, 0.25).unwrap())
        );
        assert_eq!(
            composed.interface_anisotropy(interface),
            Some(InterfaceAnisotropy::new(0.6, 0.4).unwrap())
        );
        assert!(composed.interface_film(interface).is_some());
    }

    #[test]
    fn interface_sheen_rejects_invalid_values_and_smooth_interfaces() {
        // Value type bounds: roughness in (0, 1], weight in [0, 1], both
        // finite. NaN never reaches a comparison and is reported separately.
        assert_eq!(
            InterfaceSheen::new(f32::NAN, 0.5),
            Err(InvalidValueReason::NonFinite)
        );
        assert_eq!(
            InterfaceSheen::new(0.5, f32::INFINITY),
            Err(InvalidValueReason::NonFinite)
        );
        for roughness in [0.0f32, -0.1, 1.01] {
            assert_eq!(
                InterfaceSheen::new(roughness, 0.5),
                Err(InvalidValueReason::OutsideUnitInterval),
                "roughness {roughness}"
            );
        }
        for weight in [-0.01f32, 1.01] {
            assert_eq!(
                InterfaceSheen::new(0.5, weight),
                Err(InvalidValueReason::OutsideUnitInterval),
                "weight {weight}"
            );
        }
        assert_eq!(
            InterfaceSheen::new(1.0, 1.0).unwrap(),
            InterfaceSheen {
                roughness: 1.0,
                weight: 1.0
            }
        );
        assert!(InterfaceSheen::new(0.5, 0.0).unwrap().is_identity());
        assert!(!InterfaceSheen::new(0.5, 0.5).unwrap().is_identity());
        assert_eq!(InterfaceSheen::default(), InterfaceSheen::IDENTITY);
        assert!(InterfaceSheen::IDENTITY.is_identity());

        // A fibre lobe scatters from the same micro-surface the roughness map
        // declares, exactly like anisotropy and glint: it is meaningless on a
        // smooth interface and rejected by the one admission door.
        let mut builder = OpticalGraphBuilder::new();
        let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
        let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
        let interface = builder.interface(1.0, 1.5).unwrap();
        let medium = builder.medium([0.0; 3], 0.0).unwrap();
        let root = builder.layer(top, bottom, interface, medium).unwrap();
        let program = builder.finish(root, OpticalBudget::default()).unwrap();
        let mut sheen = BTreeMap::new();
        sheen.insert(
            interface_of_program(&program),
            InterfaceSheen::new(0.5, 0.5).unwrap(),
        );
        let error = OpticalGraph::new_with_metadata(
            program.nodes().to_vec(),
            program.root(),
            program.interface_roughness.clone(),
            program.interface_normal_variance.clone(),
            BTreeMap::new(),
            BTreeMap::new(),
            sheen,
            program.interface_film.clone(),
            program.medium_scattering.clone(),
            program.exterior_medium(),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            OpticalError::InvalidValue {
                reason: InvalidValueReason::SheenRequiresRoughness,
                ..
            }
        ));
    }

    /// Builds the canonical single-layer program, optionally with an explicit
    /// scattering payload on its medium.
    fn scattering_program(scattering: Option<MediumScattering>) -> OpticalProgram {
        let mut builder = OpticalGraphBuilder::new();
        let top = builder.surface_with_content_hash(schema(1), 11).unwrap();
        let bottom = builder.surface_with_content_hash(schema(1), 22).unwrap();
        let interface = builder.rough_interface(1.0, 1.5, 0.2).unwrap();
        let medium = builder
            .medium_with_scattering([0.1, 0.2, 0.3], 0.05, scattering)
            .unwrap();
        let root = builder.layer(top, bottom, interface, medium).unwrap();
        builder.finish(root, OpticalBudget::default()).unwrap()
    }

    #[test]
    fn zero_scattering_is_the_legacy_program_bit_for_bit() {
        // The historical builder and the scattering-aware one carrying an
        // explicit zero must produce one program: same hash, no new metadata,
        // no new capability tier. This is the pin that keeps every existing
        // cache entry and every existing emitted shader byte-identical.
        let legacy = scattering_program(None);
        let explicit_none = scattering_program(Some(MediumScattering::NONE));
        let explicit_zero = scattering_program(Some(MediumScattering::isotropic(0.0).unwrap()));
        assert_eq!(legacy.hash().get(), explicit_none.hash().get());
        assert_eq!(legacy.hash().get(), explicit_zero.hash().get());
        assert!(!legacy.has_scattering());
        assert!(!explicit_none.has_scattering());
        let medium = medium_of_program(&legacy);
        assert_eq!(legacy.medium_scattering(medium), None);
        assert_eq!(legacy.medium_model(medium), MediumModel::AbsorptionOnly);
    }

    #[test]
    fn nonzero_scattering_enters_the_hash_and_the_model_tier() {
        let legacy = scattering_program(None);
        let scattering = scattering_program(Some(MediumScattering::isotropic(0.4).unwrap()));
        assert!(scattering.has_scattering());
        let medium = medium_of_program(&scattering);
        let carried = scattering.medium_scattering(medium).expect("carried");
        assert_eq!(carried.sigma_s(), 0.4);
        assert_eq!(carried.g(), 0.0);
        assert_eq!(
            scattering.medium_model(medium),
            MediumModel::SingleScatter
        );
        // `0xF6` is the only new hash command, so any change to sigma_s changes
        // the hash even when the medium's absorption is untouched.
        assert_ne!(legacy.hash().get(), scattering.hash().get());
        // Two programs that differ only in `g` must not share a hash: the
        // emitted `layer_sct` register is a different number.
        let isotropic = scattering_program(Some(MediumScattering::isotropic(0.4).unwrap()));
        let forward = scattering_program(Some(MediumScattering::new(0.4, 0.6).unwrap()));
        assert_ne!(isotropic.hash().get(), forward.hash().get());
        assert!(!MediumModel::AbsorptionOnly.is_single_scatter());
        assert!(MediumModel::SingleScatter.is_single_scatter());
        assert_eq!(
            MediumModel::of(Some(MediumScattering::NONE)),
            MediumModel::AbsorptionOnly
        );
    }

    #[test]
    fn scattering_rejects_non_finite_negative_and_anisotropic_values() {
        assert!(matches!(
            MediumScattering::new(f32::NAN, 0.0),
            Err(InvalidValueReason::NonFinite)
        ));
        assert!(matches!(
            MediumScattering::new(f32::INFINITY, 0.0),
            Err(InvalidValueReason::NonFinite)
        ));
        assert!(matches!(
            MediumScattering::new(1.0, f32::NAN),
            Err(InvalidValueReason::NonFinite)
        ));
        assert!(matches!(
            MediumScattering::new(-1.0e-6, 0.0),
            Err(InvalidValueReason::Negative)
        ));
        // Phase anisotropy is carried up to the two-flux delta limit; anything
        // sharper is refused instead of being silently collapsed.
        for g in [0.5, -0.5, MAX_MEDIUM_ANISOTROPY, -MAX_MEDIUM_ANISOTROPY] {
            let scattering = MediumScattering::new(1.0, g).expect("accepted anisotropy");
            assert_eq!(scattering.g(), g);
            let expected = 1.0 - g.max(0.0);
            assert!((scattering.forward_scattering() - expected).abs() < 1.0e-6);
        }
        for g in [0.995, -0.995, 1.0, -1.0] {
            assert!(matches!(
                MediumScattering::new(1.0, g),
                Err(InvalidValueReason::UnsupportedScatteringAnisotropy)
            ));
        }
        assert_eq!(MediumScattering::isotropic(2.0).unwrap().forward_scattering(), 2.0);
        assert!(matches!(
            MediumScattering::isotropic(f32::NAN),
            Err(InvalidValueReason::NonFinite)
        ));
        assert_eq!(MediumScattering::NONE.is_none(), true);
        assert!(!MediumScattering::isotropic(1.0e-30).unwrap().is_none());

        // Attaching scattering to a node that is not a medium is a contract
        // violation, not silently ignored metadata.
        let program = scattering_program(None);
        let mut scattering = BTreeMap::new();
        scattering.insert(
            interface_of_program(&program),
            MediumScattering::isotropic(0.5).unwrap(),
        );
        let error = OpticalGraph::new_with_metadata(
            program.nodes().to_vec(),
            program.root(),
            program.interface_roughness.clone(),
            program.interface_normal_variance.clone(),
            program.interface_anisotropy.clone(),
            program.interface_glint.clone(),
            program.interface_sheen.clone(),
            program.interface_film.clone(),
            scattering,
            program.exterior_medium(),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            OpticalError::InvalidValue {
                reason: InvalidValueReason::ScatteringRequiresMedium,
                ..
            }
        ));
    }

    fn medium_of_program(program: &OpticalProgram) -> OpticalNodeId {
        program
            .nodes()
            .iter()
            .find_map(|node| matches!(node.op, OpticalOp::Medium { .. }).then_some(node.id))
            .unwrap()
    }

    fn interface_of_program(program: &OpticalProgram) -> OpticalNodeId {
        program
            .nodes()
            .iter()
            .find_map(|node| matches!(node.op, OpticalOp::Interface { .. }).then_some(node.id))
            .unwrap()
    }
}
