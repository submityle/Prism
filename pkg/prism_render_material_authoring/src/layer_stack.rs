//! Authoring, round-trip and target preview for ordered optical layer stacks.
//!
//! This module fills the L3 layer-stack authoring gap in §17.7.7 without
//! introducing a second optical schema. A [`LayerStack`] is a small, validated
//! authoring record that lowers into the existing
//! [`prism_render_material`] optical IR (`OpticalOp::SurfaceClosure`,
//! `Interface`, `Medium`, `Layer`) and is diagnosed with the existing
//! version 4 compile report.
//!
//! Layers are ordered top-to-bottom: index `0` is the layer closest to the
//! incident medium and is applied last (on top) during lowering. The substrate
//! identifies the surface below the bottom layer. Every layer lowers to
//!
//! - a terminal surface closure (`SurfaceClosure { schema, content_hash }`),
//! - a two-sided interface (`Interface { eta_a, eta_b }`),
//! - a homogeneous absorbing medium (`Medium { absorption, thickness }`), and
//! - one `Layer { top, bottom, interface, medium }` operation whose `bottom`
//!   is the accumulated stack below it.
//!
//! # Static vs dynamic parameters
//!
//! Interface and medium parameters belong to the dynamic runtime override
//! catalogue (`PARAMETERS | SHADING_CACHE | TEMPORAL_HISTORY`): they may be
//! changed without rebuilding the topology. Surface schema and content hash
//! are static: they select a terminal response, affect permutation and require
//! `PARAMETERS | RESOURCES | SHADING_CACHE | TEMPORAL_HISTORY`. Layer node ids
//! depend only on layer order, never on parameter values, so dynamic edits
//! keep [`LayerNodeMap`] identities stable.
//!
//! # MaterialX round-trip
//!
//! Prism extends MaterialX with a versioned element written inside a normal
//! `<materialx>` document:
//!
//! ```xml
//! <prism_layer_stack name="stack" version="1" graph="material">
//!   <input name="substrate_schema" type="string" value="4" />
//!   <input name="substrate_content_hash" type="string" value="10" />
//!   <prism_layer name="coat">
//!     <input name="surface_schema" type="string" value="4" />
//!     <input name="surface_content_hash" type="string" value="11" />
//!     <input name="interface_eta_a" type="float" value="1" />
//!     <input name="interface_eta_b" type="float" value="1.5" />
//!     <input name="interface_roughness" type="float" value="0.4" />
//!     <input name="medium_absorption" type="color3" value="0.1, 0.2, 0.3" />
//!     <input name="medium_thickness" type="float" value="0.25" />
//!   </prism_layer>
//! </prism_layer_stack>
//! ```
//!
//! Child order is layer order (top first), so import/export preserves both
//! layer order and every parameter. Schema and content hashes are encoded as
//! decimal strings because MaterialX `integer` is 32-bit and cannot carry a
//! full `u64` identity losslessly. Other MaterialX elements in the document are
//! left untouched when the stack is applied back to a parsed [`Document`].
//! `interface_roughness` is optional for backward compatibility with stacks
//! written before rough interfaces existed; a missing input defaults to `0`
//! (a rough-capable interface with default roughness `0`).
//!
//! # Exterior medium
//!
//! A stack may declare the medium it sits in: the exterior IOR and, optionally,
//! an absorption/thickness pair for a camera immersed in an absorbing medium.
//! The declaration is optional (`None` by default), so stacks written before it
//! existed keep byte-identical XML and an unchanged lowered program hash.
//!
//! ```xml
//! <prism_layer_stack name="stack" version="1" graph="material">
//!   <input name="exterior_ior" type="float" value="1.33" />
//!   <input name="exterior_absorption" type="color3" value="0.1, 0.1, 0.1" />
//!   <input name="exterior_thickness" type="float" value="0.5" />
//!   ...
//! </prism_layer_stack>
//! ```
//!
//! `exterior_ior` declares the medium; `exterior_absorption` defaults to zero
//! and `exterior_thickness` to zero (exactly lossless), and both are rejected
//! when `exterior_ior` is absent. Lowering forwards the declaration through
//! [`OpticalGraphBuilder::set_exterior_medium`], so the real-time evaluators
//! derive the outermost interface ratio from the exterior IOR instead of
//! assuming `eta_a`, and apply the exterior Beer transmittance to radiance
//! leaving the stack. A layer whose `interface_eta_a` disagrees with the
//! exterior IOR is an explicit error, not a silent ratio.
//!
//! # Rough interfaces
//!
//! Every layer interface lowered by a [`LayerStack`] is rough-capable:
//! [`LayerSpec`] lowers through `OpticalGraphBuilder::rough_interface` even
//! when the authored roughness is `0`. The roughness value is the interface
//! input's third word, so [`LayerParameter::InterfaceRoughness`] is a dynamic
//! parameter (`dynamic = true`, `affects_permutation = false`,
//! `DYNAMIC_INVALIDATION`) with runtime override name
//! `optical:{interface}:roughness`. Because the optical program hash records
//! the default roughness value, editing `interface_roughness` in the authored
//! stack changes `OpticalProgram::hash()` (and therefore the compiled program
//! identity), while node ids, layer order, and the parameter layout topology
//! stay stable and the bound layout keeps matching the program. A lowered
//! rough-capable interface always compiles eight runtime GGX branches, so
//! runtime roughness edits never recompile shader source. Smooth programs
//! built directly with `OpticalGraphBuilder::interface` remain unchanged and
//! do not expose a roughness override.
//!
//! # Untrusted input limits
//!
//! [`LayerStack::from_xml`] treats its argument as untrusted. The document's
//! UTF-8 byte length is bounded by [`MAX_LAYER_STACK_XML_BYTES`] before
//! parsing, its layer count by [`MAX_LAYER_STACK_LAYERS`], and element nesting
//! by [`MAX_LAYER_STACK_XML_DEPTH`] (measured on the raw source, so an
//! over-deep payload never reaches the recursive tree parser). Every limit
//! reports a stable name — `max_xml_bytes`, `max_layers` or `max_xml_depth` —
//! through [`LayerStackError::LimitExceeded`] together with the observed value
//! and the maximum, so a rejection is decidable without inspecting the payload.
//! Exceeding a limit is an ordinary `Err`: parse and edit paths never panic,
//! never allocate proportional to the rejected input, and never leave a
//! partially built stack behind.
//!
//! # Target preview and fallback
//!
//! [`LayerStack::preview`] lowers the stack and evaluates the existing
//! [`CompileReport`] against a caller-supplied target profile. The stack is
//! lowered with a diagnostic budget so that an over-budget stack still yields
//! exact costs and per-resource `BudgetExceeded` diagnostics. It then runs the
//! same bound directional compilation as artifact publication:
//! `DirectionalParameterLayout::compile`,
//! `compile_bound_directional_response_body_with` (honouring the stack's
//! [`FilmSpectrum`]), and `compile_bound_directional_coverage_body`. The
//! generated sources and
//! layout are exposed on [`LayerStackPreview`] and charged to the version 4
//! report, so an admitted stack reports `Admitted` with exact source and
//! runtime-parameter costs. Code generation is never unbounded: the fixed
//! 64 KiB body budget and the runtime parameter word budget still reject
//! oversized stacks, producing a `CodegenRejected` (`Rejected`) report and a
//! versioned [`LayerStackSourceDiagnostic`]. Authoring admission treats any
//! non-admitted diagnostic as a target blocker:
//!
//! - supported target and generated bound sources:
//!   [`LayerStackStrategy::KeepAuthored`];
//! - unsupported capability/schema, over budget or failed bound source
//!   generation:
//!   [`LayerStackStrategy::RetainAndReject`] with an explicit reason, or
//!   [`LayerStackStrategy::OfferReplacement`] when the caller supplies an
//!   approved fallback. The report keeps the original rejection decision and
//!   records the offered replacement in `report.fallback`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

use prism_render_material::instance::{
    InstanceColorSpace, InstanceInvalidation, InstanceUnit, InstanceValueRange,
};
use prism_render_material::directional_codegen::{
    compile_bound_directional_coverage_body, compile_bound_directional_response_body_with,
    DirectionalCodegenOptions,
};
use prism_render_material::directional_parameters::DirectionalParameterLayout;
use prism_render_material::response_source::MAX_RESPONSE_BODY_BYTES;
use prism_render_material::spectral::FilmSpectrum;
use prism_render_material::{
    ClosureSchemaId, ExteriorMedium, OpticalBudget, OpticalCodegenError, OpticalError,
    OpticalGraphBuilder, OpticalNodeId, OpticalProgram, InterfaceAnisotropy, InterfaceGlint,
    ThinFilm,
};
use prism_render_material::optical::{MediumModel, MediumScattering};
use prism_render_shading::layered::LayeredTransportCost;

use crate::compile_report::{
    compile_report, layered_transport_cost, CompileDecision, CompileFallback, CompileReport,
    CompileReportDiagnostic, CompileReportDiagnosticCode, CompileReportInput, CompileReportProfile,
    CompileReportRequest, CompileReportSource,
};
use crate::{
    export_materialx, parse_materialx, AuthoringError, Document, DocumentElement, Input, TypedValue,
};

/// MaterialX category of the Prism layer stack extension element.
pub const LAYER_STACK_CATEGORY: &str = "prism_layer_stack";
/// MaterialX category of one layer child inside [`LAYER_STACK_CATEGORY`].
pub const LAYER_CATEGORY: &str = "prism_layer";
/// Version of the MaterialX layer stack extension schema.
pub const LAYER_STACK_VERSION: u32 = 1;
/// Stable node name used for the substrate source in compile reports.
pub const SUBSTRATE_SOURCE_NODE: &str = "substrate";
/// Maximum UTF-8 byte length of stack, graph and layer identities.
pub const MAX_IDENTITY_BYTES: usize = 96;
/// Maximum UTF-8 byte length of a MaterialX document accepted by
/// [`LayerStack::from_xml`].
///
/// The bound is applied to the borrowed input string before the XML parser
/// allocates anything, so an untrusted multi-gigabyte payload is rejected in
/// constant time instead of being duplicated into a document tree. Authored
/// stacks are kilobytes; one mebibyte leaves ample room for hand-written
/// formatting and comments. Stable limit name reported by
/// [`LayerStackError::LimitExceeded`]: `max_xml_bytes`.
pub const MAX_LAYER_STACK_XML_BYTES: usize = 1_048_576;
/// Maximum number of layers in one [`LayerStack`].
///
/// The bound is enforced by [`LayerStack::from_document_element`] before any
/// layer is decoded and by [`LayerStack::insert_layer`] for every edit, so a
/// stack cannot grow past it through the parse or the authoring API. Optical
/// lowering cost is linear in the layer count (about five IR nodes per layer),
/// so `128` bounds parse memory, lowering work and preview diagnostics while
/// staying far above any physically plausible authored stack. Stable limit
/// name reported by [`LayerStackError::LimitExceeded`]: `max_layers`.
pub const MAX_LAYER_STACK_LAYERS: usize = 128;
/// Maximum element nesting depth of a MaterialX document accepted by
/// [`LayerStack::from_xml`].
///
/// The bound is enforced on the raw source before the tree parser runs, by a
/// single non-recursive pass over the bytes, so an over-deep payload is
/// rejected without recursing and without materialising one tree level per
/// element. Depth counts every element, including the `<materialx>` root
/// (`1`) and the `<prism_layer_stack>` element (`2`); an authored stack needs
/// four levels, so `32` leaves ample room for wrapper documents while
/// bounding parser stack growth and memory. Stable limit name reported by
/// [`LayerStackError::LimitExceeded`]: `max_xml_depth`.
pub const MAX_LAYER_STACK_XML_DEPTH: usize = 32;

const STATIC_INVALIDATION: InstanceInvalidation = InstanceInvalidation::PARAMETERS
    .union(InstanceInvalidation::RESOURCES)
    .union(InstanceInvalidation::SHADING_CACHE)
    .union(InstanceInvalidation::TEMPORAL_HISTORY);
const DYNAMIC_INVALIDATION: InstanceInvalidation = InstanceInvalidation::PARAMETERS
    .union(InstanceInvalidation::SHADING_CACHE)
    .union(InstanceInvalidation::TEMPORAL_HISTORY);

/// One author-editable parameter of a layer or of the substrate surface.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum LayerParameter {
    /// Static terminal closure schema identity of the layer surface.
    SurfaceSchema,
    /// Static content key of the layer surface closure; `0` is allowed.
    SurfaceContentHash,
    /// Dynamic refractive index on the incident side of the interface.
    InterfaceEtaA,
    /// Dynamic refractive index on the transmitted side of the interface.
    InterfaceEtaB,
    /// Dynamic GGX roughness of the rough-capable interface in `[0, 1]`;
    /// `0` evaluates the macro normal (same result as a smooth interface).
    InterfaceRoughness,
    /// Dynamic geometric normal variance of the rough-capable interface in
    /// `[0, 1]`; widens the GGX width exactly like specular anti-aliasing, so
    /// `0` is the unfiltered lobe (the exact identity).
    NormalVariance,
    /// Dynamic linear-sRGB absorption coefficient per scene unit.
    MediumAbsorption,
    /// Dynamic homogeneous medium thickness in scene units.
    MediumThickness,
    /// Static GGX anisotropy of the rough-capable interface in `[0, 1]`; `0`
    /// keeps the isotropic lobe (and therefore the exact previous program hash
    /// and generated WGSL).
    InterfaceAnisotropy,
    /// Static GGX anisotropy frame rotation of the interface in radians within
    /// `[-pi, pi]`; only meaningful together with a non-zero anisotropy.
    InterfaceRotation,
    /// Static refractive index of the thin dielectric film on the incident
    /// side of the interface; a physical dielectric index (typically
    /// `1.0..=4.0`).
    FilmIor,
    /// Static physical thickness of the thin dielectric film in nanometres;
    /// `0` removes the film entirely, so the interface keeps the exact
    /// film-free program hash and optics.
    FilmThickness,
    /// Static two-scale glint mixture density of the interface in `[0, 1]`:
    /// the fraction of the micro-surface that reflects through the narrowed
    /// ("glitter") facets. `0` removes the mixture entirely, so the interface
    /// keeps the exact glint-free program hash and generated WGSL.
    GlintDensity,
    /// Static narrowing factor of the glint sub-lobe in `[0.01, 1]`; the
    /// glitter facets use `alpha * scale`. `1` is the identity and likewise
    /// keeps the interface glint-free.
    GlintScale,
    /// Static strength of the interface fibre ("cloth sheen") lobe in `[0, 1]`.
    /// `0` removes the lobe entirely, so the interface keeps the exact
    /// sheen-free program hash and generated WGSL; this is the default.
    SheenWeight,
    /// Static Charlie roughness of the interface fibre lobe in `(0, 1]`; the
    /// lobe is only emitted when the weight is non-zero, so this value is
    /// inert on a sheen-free interface.
    SheenRoughness,
    /// Static Henyey-Greenstein anisotropy `g` of the layer medium in
    /// `[-0.99, 0.99]`: positive scatters forward, negative backward. `0` is
    /// the isotropic medium and keeps the exact previous program hash and
    /// generated bytes.
    MediumAnisotropy,
}

impl LayerParameter {
    /// All parameters, in declaration order.
    pub const ALL: [Self; 17] = [
        Self::SurfaceSchema,
        Self::SurfaceContentHash,
        Self::InterfaceEtaA,
        Self::InterfaceEtaB,
        Self::InterfaceRoughness,
        Self::NormalVariance,
        Self::MediumAbsorption,
        Self::MediumThickness,
        Self::InterfaceAnisotropy,
        Self::InterfaceRotation,
        Self::FilmIor,
        Self::FilmThickness,
        Self::GlintDensity,
        Self::GlintScale,
        Self::SheenWeight,
        Self::SheenRoughness,
        Self::MediumAnisotropy,
    ];

    /// Stable parameter name matching the MaterialX extension input name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SurfaceSchema => "surface_schema",
            Self::SurfaceContentHash => "surface_content_hash",
            Self::InterfaceEtaA => "interface_eta_a",
            Self::InterfaceEtaB => "interface_eta_b",
            Self::InterfaceRoughness => "interface_roughness",
            Self::NormalVariance => "normal_variance",
            Self::MediumAbsorption => "medium_absorption",
            Self::MediumThickness => "medium_thickness",
            Self::InterfaceAnisotropy => "interface_anisotropy",
            Self::InterfaceRotation => "interface_rotation",
            Self::FilmIor => "film_ior",
            Self::FilmThickness => "film_thickness",
            Self::GlintDensity => "glint_density",
            Self::GlintScale => "glint_scale",
            Self::SheenWeight => "sheen_weight",
            Self::SheenRoughness => "sheen_roughness",
            Self::MediumAnisotropy => "medium_anisotropy",
        }
    }

    /// Returns `true` when the parameter belongs to the dynamic runtime override
    /// catalogue instead of the static topology.
    #[must_use]
    pub const fn is_dynamic(self) -> bool {
        matches!(
            self,
            Self::InterfaceEtaA
                | Self::InterfaceEtaB
                | Self::InterfaceRoughness
                | Self::NormalVariance
                | Self::MediumAbsorption
                | Self::MediumThickness
        )
    }

    /// Returns `true` when changing the parameter can change the pipeline
    /// permutation or cached resources.
    #[must_use]
    pub const fn affects_permutation(self) -> bool {
        !self.is_dynamic()
    }

    /// Unit, color space, range, dynamic flag and invalidation policy.
    ///
    /// The values reuse the runtime instance metadata vocabulary so authoring
    /// and runtime overrides agree on units and color semantics.
    #[must_use]
    pub const fn descriptor(self) -> LayerParameterDescriptor {
        match self {
            Self::SurfaceSchema | Self::SurfaceContentHash => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "string",
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: None,
                dynamic: false,
                affects_permutation: true,
                invalidation: STATIC_INVALIDATION,
            },
            Self::InterfaceEtaA | Self::InterfaceEtaB => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "float",
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: Some(InstanceValueRange {
                    min: f32::MIN_POSITIVE,
                    max: f32::MAX,
                }),
                dynamic: true,
                affects_permutation: false,
                invalidation: DYNAMIC_INVALIDATION,
            },
            Self::InterfaceRoughness | Self::NormalVariance => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "float",
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: Some(InstanceValueRange {
                    min: 0.0,
                    max: 1.0,
                }),
                dynamic: true,
                affects_permutation: false,
                invalidation: DYNAMIC_INVALIDATION,
            },
            Self::MediumAbsorption => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "color3",
                unit: InstanceUnit::InverseSceneLength,
                color_space: InstanceColorSpace::LinearSrgb,
                range: Some(InstanceValueRange {
                    min: 0.0,
                    max: f32::MAX,
                }),
                dynamic: true,
                affects_permutation: false,
                invalidation: DYNAMIC_INVALIDATION,
            },
            Self::MediumThickness => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "float",
                unit: InstanceUnit::SceneLength,
                color_space: InstanceColorSpace::NonColor,
                range: Some(InstanceValueRange {
                    min: 0.0,
                    max: f32::MAX,
                }),
                dynamic: true,
                affects_permutation: false,
                invalidation: DYNAMIC_INVALIDATION,
            },
            // Anisotropy is static: it changes the emitted lobe (and therefore
            // the pipeline permutation), unlike the dynamic roughness which
            // feeds a uniform. Changing either rebuilds the static resources.
            Self::InterfaceAnisotropy => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "float",
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: Some(InstanceValueRange {
                    min: 0.0,
                    max: 1.0,
                }),
                dynamic: false,
                affects_permutation: true,
                invalidation: STATIC_INVALIDATION,
            },
            Self::InterfaceRotation => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "float",
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: Some(InstanceValueRange {
                    min: -3.141_592_7,
                    max: 3.141_592_7,
                }),
                dynamic: false,
                affects_permutation: true,
                invalidation: STATIC_INVALIDATION,
            },
            // The film is baked into the emitted Airy response, so it is static
            // metadata: changing either parameter rebuilds the program.
            Self::FilmIor => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "float",
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: Some(InstanceValueRange { min: 1.0, max: 4.0 }),
                dynamic: false,
                affects_permutation: true,
                invalidation: STATIC_INVALIDATION,
            },
            Self::FilmThickness => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "float",
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: Some(InstanceValueRange {
                    min: 0.0,
                    max: 2_000.0,
                }),
                dynamic: false,
                affects_permutation: true,
                invalidation: STATIC_INVALIDATION,
            },
            // The glint mixture is baked into the emitted sub-lobes (a second
            // narrowed GGX term), so like anisotropy and the film it is static
            // metadata: changing either parameter rebuilds the program.
            Self::GlintDensity => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "float",
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: Some(InstanceValueRange { min: 0.0, max: 1.0 }),
                dynamic: false,
                affects_permutation: true,
                invalidation: STATIC_INVALIDATION,
            },
            Self::GlintScale => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "float",
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: Some(InstanceValueRange {
                    min: 0.01,
                    max: 1.0,
                }),
                dynamic: false,
                affects_permutation: true,
                invalidation: STATIC_INVALIDATION,
            },
            // The fibre lobe is baked into the emitted reflection response, so
            // both of its parameters are static metadata like the glint pair.
            Self::SheenWeight => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "float",
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: Some(InstanceValueRange { min: 0.0, max: 1.0 }),
                dynamic: false,
                affects_permutation: true,
                invalidation: STATIC_INVALIDATION,
            },
            // `(0, 1]`, matching `InterfaceSheen`: a zero Charlie width has no
            // finite `1 / alpha` exponent, so it is rejected here instead of
            // being silently dropped when the lobe is reconstructed.
            Self::SheenRoughness => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "float",
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: Some(InstanceValueRange {
                    min: f32::MIN_POSITIVE,
                    max: 1.0,
                }),
                dynamic: false,
                affects_permutation: true,
                invalidation: STATIC_INVALIDATION,
            },
            // `g` is baked into the emitted `layer_sct` register through forward
            // delta scaling, so it is static metadata like the glint pair.
            Self::MediumAnisotropy => LayerParameterDescriptor {
                parameter: self,
                materialx_type: "float",
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: Some(InstanceValueRange {
                    min: -0.99,
                    max: 0.99,
                }),
                dynamic: false,
                affects_permutation: true,
                invalidation: STATIC_INVALIDATION,
            },
        }
    }

    const fn expected_kind(self) -> &'static str {
        match self {
            Self::SurfaceSchema => "schema",
            Self::SurfaceContentHash => "content hash",
            Self::InterfaceEtaA
            | Self::InterfaceEtaB
            | Self::InterfaceRoughness
            | Self::NormalVariance
            | Self::MediumThickness
            | Self::InterfaceAnisotropy
            | Self::InterfaceRotation
            | Self::FilmIor
            | Self::FilmThickness
            | Self::GlintDensity
            | Self::GlintScale
            | Self::SheenWeight
            | Self::SheenRoughness
            | Self::MediumAnisotropy => "scalar",
            Self::MediumAbsorption => "color",
        }
    }
}

/// Unit, color space, range and permission metadata for one parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerParameterDescriptor {
    /// Parameter described by this record.
    pub parameter: LayerParameter,
    /// MaterialX value type used by the round-trip extension.
    pub materialx_type: &'static str,
    /// Author-facing unit.
    pub unit: InstanceUnit,
    /// Explicit encoding; non-color values never masquerade as color.
    pub color_space: InstanceColorSpace,
    /// Accepted closed interval, if the value is numeric.
    pub range: Option<InstanceValueRange>,
    /// Whether the parameter can be overridden after publication.
    pub dynamic: bool,
    /// Whether the parameter affects pipeline permutation/resources.
    pub affects_permutation: bool,
    /// Work invalidated when the parameter changes.
    pub invalidation: InstanceInvalidation,
}

/// A validated parameter value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LayerParameterValue {
    /// Terminal closure schema identity.
    Schema(ClosureSchemaId),
    /// Terminal closure content key.
    ContentHash(u64),
    /// Finite scalar in the parameter's declared unit.
    Scalar(f32),
    /// Three finite linear-sRGB components in the parameter's declared unit.
    Color([f32; 3]),
}

impl LayerParameterValue {
    /// Stable value-kind name used in mismatch diagnostics.
    #[must_use]
    pub const fn kind(self) -> &'static str {
        match self {
            Self::Schema(_) => "schema",
            Self::ContentHash(_) => "content hash",
            Self::Scalar(_) => "scalar",
            Self::Color(_) => "color",
        }
    }
}

/// Validated static surface identity of a layer or the substrate.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SurfaceIdentity {
    schema: ClosureSchemaId,
    content_hash: u64,
}

impl SurfaceIdentity {
    /// Creates a surface identity; schema identity `0` is reserved and rejected.
    pub fn new(schema: ClosureSchemaId, content_hash: u64) -> Result<Self, LayerStackError> {
        validate_parameter_value(
            LayerParameter::SurfaceSchema,
            LayerParameterValue::Schema(schema),
        )?;
        Ok(Self {
            schema,
            content_hash,
        })
    }

    /// Terminal closure schema identity.
    #[must_use]
    pub const fn schema(self) -> ClosureSchemaId {
        self.schema
    }

    /// Stable content key; `0` is the zero content key admitted by the IR.
    #[must_use]
    pub const fn content_hash(self) -> u64 {
        self.content_hash
    }
}

/// Stable identity of one layer inside a [`LayerStack`].
///
/// Layers used to be located by their position, so reordering or deleting one
/// silently re-pointed every position-based reference at a different layer.
/// An identity is allocated once, is carried by the layer through
/// [`LayerStack::swap_layers`] and [`LayerStack::move_layer`], and is never
/// reused after [`LayerStack::remove_layer`]: a reference that still holds it
/// resolves to "removed" instead of drifting onto a neighbour.
///
/// `0` is reserved for [`Self::UNASSIGNED`] and is rejected by
/// [`Self::new`], by the `id` XML attribute and by the state-binding `layer`
/// attribute, so "no identity" can never masquerade as a real layer.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct LayerIdentity(u64);

impl LayerIdentity {
    /// The identity of a [`LayerSpec`] no stack has inserted yet.
    pub const UNASSIGNED: Self = Self(0);

    /// Wraps a raw identity, rejecting the reserved `0`.
    #[must_use]
    pub const fn new(raw: u64) -> Option<Self> {
        if raw == 0 { None } else { Some(Self(raw)) }
    }

    /// Raw identity, as spelled in the `id` and `layer` XML attributes.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Whether a stack has assigned this identity.
    #[must_use]
    pub const fn is_assigned(self) -> bool {
        self.0 != 0
    }

    /// Wraps an identity the caller already validated.
    ///
    /// Every in-crate producer allocates from a counter that starts at `1` or
    /// adopts a parsed `id`, so this never sees `0`.
    pub(crate) const fn assigned(raw: u64) -> Self {
        Self(raw)
    }
}

impl fmt::Display for LayerIdentity {
    /// Renders as `L<number>`, the spelling an author sees in the editor.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "L{}", self.0)
    }
}

impl FromStr for LayerIdentity {
    type Err = LayerStackError;

    /// Parses a nonzero decimal identity.
    ///
    /// Non-decimal text, a negative value and the reserved `0` are all
    /// [`LayerStackError::MalformedDocument`]: silently accepting them would
    /// let a document name a layer that cannot exist.
    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let value = raw
            .parse::<u64>()
            .map_err(|_| LayerStackError::MalformedDocument {
                reason: format!("layer identity '{raw}' must be a decimal unsigned integer"),
            })?;
        Self::new(value).ok_or_else(|| LayerStackError::MalformedDocument {
            reason: "layer identity 0 is reserved and cannot name a layer".to_owned(),
        })
    }
}

/// One validated layer of a [`LayerStack`].
///
/// A layer's [`LayerIdentity`] is assigned by the stack it is inserted into and
/// is not part of the authored parameters: [`LayerSpec::new`] leaves it
/// [`LayerIdentity::UNASSIGNED`] and [`LayerStack::insert_layer`] stamps the
/// stack's next free identity. Two specs with identical parameters but different
/// identities are therefore different layers, which is what makes a reorder
/// byte-visible in [`LayerStack::to_xml`] while leaving every parameter intact.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSpec {
    identity: LayerIdentity,
    id: String,
    surface: SurfaceIdentity,
    interface_eta_a: f32,
    interface_eta_b: f32,
    interface_roughness: f32,
    interface_normal_variance: f32,
    interface_anisotropy: f32,
    interface_rotation: f32,
    film_ior: f32,
    film_thickness_nm: f32,
    glint_density: f32,
    glint_scale: f32,
    sheen_weight: f32,
    sheen_roughness: f32,
    medium_absorption: [f32; 3],
    medium_thickness: f32,
    medium_scattering: Option<MediumScattering>,
}

impl LayerSpec {
    /// Creates one layer and validates its identity and every parameter.
    ///
    /// `interface_roughness` is not a constructor argument for backward
    /// compatibility and defaults to `0` (rough-capable, macro-normal
    /// default); set it through
    /// [`LayerStack::set_parameter`] with
    /// [`LayerParameter::InterfaceRoughness`].
    pub fn new(
        id: impl Into<String>,
        surface: SurfaceIdentity,
        interface_eta_a: f32,
        interface_eta_b: f32,
        medium_absorption: [f32; 3],
        medium_thickness: f32,
    ) -> Result<Self, LayerStackError> {
        let spec = Self {
            identity: LayerIdentity::UNASSIGNED,
            id: id.into(),
            surface,
            interface_eta_a,
            interface_eta_b,
            interface_roughness: 0.0,
            interface_normal_variance: 0.0,
            interface_anisotropy: 0.0,
            interface_rotation: 0.0,
            film_ior: 1.5,
            film_thickness_nm: 0.0,
            glint_density: 0.0,
            glint_scale: 1.0,
            sheen_weight: 0.0,
            sheen_roughness: 0.5,
            medium_absorption,
            medium_thickness,
            medium_scattering: None,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Stable layer identity, unique within the stack.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Stack-assigned layer identity.
    ///
    /// [`LayerIdentity::UNASSIGNED`] on a spec no [`LayerStack`] has inserted
    /// yet; every layer stored in a stack carries an assigned identity.
    #[must_use]
    pub const fn identity(&self) -> LayerIdentity {
        self.identity
    }

    /// Re-stamps the layer identity.
    ///
    /// Identity is owned by the stack, so this is crate-internal: the insert
    /// path uses it to allocate, and the parser uses it to adopt the `id`
    /// attribute (or its synthetic fallback). A caller outside the crate always
    /// goes through [`LayerStack::insert_layer`], which assigns a fresh
    /// identity and therefore never reuses a removed one.
    pub(crate) fn with_identity(mut self, identity: LayerIdentity) -> Self {
        self.identity = identity;
        self
    }

    /// Static terminal surface identity.
    #[must_use]
    pub const fn surface(&self) -> SurfaceIdentity {
        self.surface
    }

    /// Two-sided interface refractive indices `(eta_a, eta_b)`.
    #[must_use]
    pub const fn interface(&self) -> (f32, f32) {
        (self.interface_eta_a, self.interface_eta_b)
    }

    /// GGX interface roughness in `[0, 1]`; `0` uses the macro normal.
    #[must_use]
    pub const fn interface_roughness(&self) -> f32 {
        self.interface_roughness
    }

    /// Geometric normal variance in `[0, 1]`; `0` leaves the lobe unfiltered.
    #[must_use]
    pub const fn interface_normal_variance(&self) -> f32 {
        self.interface_normal_variance
    }

    /// GGX anisotropy in `[0, 1]`; `0` keeps the isotropic lobe.
    #[must_use]
    pub const fn interface_anisotropy(&self) -> f32 {
        self.interface_anisotropy
    }

    /// GGX anisotropy frame rotation in radians within `[-pi, pi]`.
    #[must_use]
    pub const fn interface_rotation(&self) -> f32 {
        self.interface_rotation
    }

    /// Thin-film refractive index; `1.5` is the default while no film is
    /// authored (`film_thickness_nm == 0`).
    #[must_use]
    pub const fn film_ior(&self) -> f32 {
        self.film_ior
    }

    /// Thin-film physical thickness in nanometres; `0` means no film.
    #[must_use]
    pub const fn film_thickness_nm(&self) -> f32 {
        self.film_thickness_nm
    }

    /// Glint mixture density in `[0, 1]`; `0` keeps the single lobe.
    #[must_use]
    pub const fn glint_density(&self) -> f32 {
        self.glint_density
    }

    /// Glint sub-lobe narrowing factor in `[0.01, 1]`; `1` is the identity.
    #[must_use]
    pub const fn glint_scale(&self) -> f32 {
        self.glint_scale
    }

    /// Returns the authored glint mixture, or `None` when it is the identity.
    ///
    /// `None` lowers to the exact glint-free interface, so a stack authored at
    /// the defaults keeps its previous program hash and generated WGSL bytes.
    #[must_use]
    pub fn glint(&self) -> Option<InterfaceGlint> {
        if self.glint_density == 0.0 {
            return None;
        }
        // `validate` range-checks both glint parameters on every mutation, so
        // a stored mixture always reconstructs; the `ok()`/`is_identity()`
        // filter only keeps this path total, exactly like `film`.
        InterfaceGlint::new(self.glint_scale, self.glint_density)
            .ok()
            .filter(|glint| !glint.is_identity())
    }

    /// Fibre ("cloth sheen") lobe strength in `[0, 1]`; `0` keeps the
    /// interface sheen-free.
    #[must_use]
    pub const fn sheen_weight(&self) -> f32 {
        self.sheen_weight
    }

    /// Charlie roughness of the fibre lobe in `(0, 1]`.
    #[must_use]
    pub const fn sheen_roughness(&self) -> f32 {
        self.sheen_roughness
    }

    /// Returns the authored fibre lobe, or `None` when the weight is zero.
    ///
    /// `None` lowers to the exact sheen-free interface, so a stack authored at
    /// the defaults keeps its previous program hash and generated WGSL bytes.
    #[must_use]
    pub fn sheen(&self) -> Option<prism_render_material::optical::InterfaceSheen> {
        if self.sheen_weight == 0.0 {
            return None;
        }
        // `validate` range-checks both fibre parameters on every mutation, so
        // a stored lobe always reconstructs; the `ok()`/`is_identity()` filter
        // only keeps this path total, exactly like `glint`.
        prism_render_material::optical::InterfaceSheen::new(
            self.sheen_roughness,
            self.sheen_weight,
        )
        .ok()
        .filter(|sheen| !sheen.is_identity())
    }

    /// Returns the authored film, or `None` when the thickness is zero.
    pub fn film(&self) -> Result<Option<ThinFilm>, LayerStackError> {
        if self.film_thickness_nm == 0.0 {
            return Ok(None);
        }
        ThinFilm::new(self.film_ior, self.film_thickness_nm).map_err(|reason| {
            LayerStackError::InvalidValue {
                parameter: LayerParameter::FilmIor,
                reason: format!("thin film ({reason:?})"),
            }
        }).map(Some)
    }

    /// Homogeneous medium `(absorption, thickness)` in linear-sRGB per scene
    /// unit and scene units.
    #[must_use]
    pub const fn medium(&self) -> ([f32; 3], f32) {
        (self.medium_absorption, self.medium_thickness)
    }

    /// Isotropic single-scattering coefficient of this layer's medium.
    ///
    /// `None` is the historic purely absorbing medium and lowers to exactly the
    /// same optical program; `Some` carries a validated
    /// [`MediumScattering`] into the medium IR.
    #[must_use]
    pub const fn medium_scattering(&self) -> Option<MediumScattering> {
        self.medium_scattering
    }

    /// Attaches or clears this layer's isotropic scattering coefficient.
    ///
    /// The value is validated by [`MediumScattering`] itself, so a stored
    /// scattering coefficient is always finite, non-negative and isotropic; an
    /// anisotropic request never reaches this setter.
    pub fn set_medium_scattering(&mut self, scattering: Option<MediumScattering>) {
        self.medium_scattering = scattering.filter(|scattering| !scattering.is_none());
    }

    /// Host-side capability tier this layer's medium needs.
    #[must_use]
    pub fn medium_model(&self) -> MediumModel {
        MediumModel::of(self.medium_scattering)
    }

    /// Reads one parameter as a typed value.
    pub fn parameter(
        &self,
        parameter: LayerParameter,
    ) -> Result<LayerParameterValue, LayerStackError> {
        Ok(match parameter {
            LayerParameter::SurfaceSchema => LayerParameterValue::Schema(self.surface.schema),
            LayerParameter::SurfaceContentHash => {
                LayerParameterValue::ContentHash(self.surface.content_hash)
            }
            LayerParameter::InterfaceEtaA => LayerParameterValue::Scalar(self.interface_eta_a),
            LayerParameter::InterfaceEtaB => LayerParameterValue::Scalar(self.interface_eta_b),
            LayerParameter::InterfaceRoughness => {
                LayerParameterValue::Scalar(self.interface_roughness)
            }
            LayerParameter::NormalVariance => {
                LayerParameterValue::Scalar(self.interface_normal_variance)
            }
            LayerParameter::MediumAbsorption => LayerParameterValue::Color(self.medium_absorption),
            LayerParameter::MediumThickness => LayerParameterValue::Scalar(self.medium_thickness),
            LayerParameter::InterfaceAnisotropy => {
                LayerParameterValue::Scalar(self.interface_anisotropy)
            }
            LayerParameter::InterfaceRotation => LayerParameterValue::Scalar(self.interface_rotation),
            LayerParameter::FilmIor => LayerParameterValue::Scalar(self.film_ior),
            LayerParameter::FilmThickness => LayerParameterValue::Scalar(self.film_thickness_nm),
            LayerParameter::GlintDensity => LayerParameterValue::Scalar(self.glint_density),
            LayerParameter::GlintScale => LayerParameterValue::Scalar(self.glint_scale),
            LayerParameter::SheenWeight => LayerParameterValue::Scalar(self.sheen_weight),
            LayerParameter::SheenRoughness => LayerParameterValue::Scalar(self.sheen_roughness),
            LayerParameter::MediumAnisotropy => LayerParameterValue::Scalar(
                self.medium_scattering.map_or(0.0, |scattering| scattering.g()),
            ),
        })
    }

    fn set_parameter(
        &mut self,
        parameter: LayerParameter,
        value: LayerParameterValue,
    ) -> Result<(), LayerStackError> {
        validate_parameter_value(parameter, value)?;
        // `g` lives inside the optional scattering record, so a non-zero
        // anisotropy on a scatter-free layer would be a silent no-op. Zero is
        // the identity and stays accepted, which keeps "copy every parameter"
        // and "bind a state that resolves to zero" working on such a layer.
        if parameter == LayerParameter::MediumAnisotropy
            && self.medium_scattering.is_none()
            && !matches!(value, LayerParameterValue::Scalar(value) if value == 0.0)
        {
            return Err(LayerStackError::InvalidValue {
                parameter,
                reason: "medium anisotropy needs a scattering medium on the layer".to_owned(),
            });
        }
        self.assign_validated(parameter, value);
        Ok(())
    }

    fn assign_validated(&mut self, parameter: LayerParameter, value: LayerParameterValue) {
        match (parameter, value) {
            (LayerParameter::SurfaceSchema, LayerParameterValue::Schema(schema)) => {
                self.surface.schema = schema;
            }
            (LayerParameter::SurfaceContentHash, LayerParameterValue::ContentHash(hash)) => {
                self.surface.content_hash = hash;
            }
            (LayerParameter::InterfaceEtaA, LayerParameterValue::Scalar(value)) => {
                self.interface_eta_a = value;
            }
            (LayerParameter::InterfaceEtaB, LayerParameterValue::Scalar(value)) => {
                self.interface_eta_b = value;
            }
            (LayerParameter::InterfaceRoughness, LayerParameterValue::Scalar(value)) => {
                self.interface_roughness = value;
            }
            (LayerParameter::NormalVariance, LayerParameterValue::Scalar(value)) => {
                self.interface_normal_variance = value;
            }
            (LayerParameter::MediumAbsorption, LayerParameterValue::Color(value)) => {
                self.medium_absorption = value;
            }
            (LayerParameter::MediumThickness, LayerParameterValue::Scalar(value)) => {
                self.medium_thickness = value;
            }
            (LayerParameter::InterfaceAnisotropy, LayerParameterValue::Scalar(value)) => {
                self.interface_anisotropy = value;
            }
            (LayerParameter::InterfaceRotation, LayerParameterValue::Scalar(value)) => {
                self.interface_rotation = value;
            }
            (LayerParameter::FilmIor, LayerParameterValue::Scalar(value)) => {
                self.film_ior = value;
            }
            (LayerParameter::FilmThickness, LayerParameterValue::Scalar(value)) => {
                self.film_thickness_nm = value;
            }
            (LayerParameter::GlintDensity, LayerParameterValue::Scalar(value)) => {
                self.glint_density = value;
            }
            (LayerParameter::GlintScale, LayerParameterValue::Scalar(value)) => {
                self.glint_scale = value;
            }
            (LayerParameter::MediumAnisotropy, LayerParameterValue::Scalar(value)) => {
                // `g` lives inside the scattering record, so setting it rebuilds
                // that record; the caller has already refused it on a
                // scatter-free layer rather than letting it be a silent no-op.
                if let Some(scattering) = self.medium_scattering {
                    self.medium_scattering =
                        MediumScattering::new(scattering.sigma_s(), value).ok();
                }
            }
            (LayerParameter::SheenWeight, LayerParameterValue::Scalar(value)) => {
                self.sheen_weight = value;
            }
            (LayerParameter::SheenRoughness, LayerParameterValue::Scalar(value)) => {
                self.sheen_roughness = value;
            }
            _ => {}
        }
    }

    fn validate(&self) -> Result<(), LayerStackError> {
        validate_identity("layer id", &self.id)?;
        if self.id == SUBSTRATE_SOURCE_NODE {
            return Err(LayerStackError::InvalidIdentity {
                field: "layer id",
                value: self.id.clone(),
                reason: "is reserved for the substrate and cannot name a layer",
            });
        }
        for parameter in LayerParameter::ALL {
            let value = self.parameter(parameter)?;
            validate_parameter_value(parameter, value)?;
        }
        Ok(())
    }
}

/// Ordered optical layer stack with a substrate surface.
///
/// Layers at index `0` are topmost. All fields stay valid because every
/// constructor, edit operation and parser validates before mutating, so a
/// failed edit leaves the stack unchanged.
#[derive(Clone, Debug)]
pub struct LayerStack {
    name: String,
    graph: String,
    substrate: SurfaceIdentity,
    layers: Vec<LayerSpec>,
    /// Next identity [`Self::insert_layer`] will hand out; monotonic, so a
    /// removed identity is retired instead of reused.
    next_identity: u64,
    /// Declared exterior medium; `None` means the legacy implicit vacuum.
    exterior: Option<ExteriorMedium>,
    /// Film evaluation mode for filmed interfaces, authored here and applied by
    /// code generation; it never changes the lowered optical program.
    film_spectrum: FilmSpectrum,
}

impl PartialEq for LayerStack {
    /// Compares the authored value: name, graph, substrate, layers, exterior and
    /// film mode.
    ///
    /// The identity allocator is deliberately excluded. It is bookkeeping, not
    /// authored state, so a stack whose layers were removed still equals the
    /// document it round-trips through even though its next free identity is
    /// ahead of the highest stored one.
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.graph == other.graph
            && self.substrate == other.substrate
            && self.layers == other.layers
            && self.exterior == other.exterior
            && self.film_spectrum == other.film_spectrum
    }
}

impl LayerStack {
    /// Creates an empty stack over `substrate`.
    pub fn new(
        name: impl Into<String>,
        graph: impl Into<String>,
        substrate: SurfaceIdentity,
    ) -> Result<Self, LayerStackError> {
        let name = name.into();
        let graph = graph.into();
        validate_identity("stack name", &name)?;
        validate_identity("graph name", &graph)?;
        let stack = Self {
            name,
            graph,
            substrate,
            layers: Vec::new(),
            next_identity: 1,
            exterior: None,
            film_spectrum: FilmSpectrum::default(),
        };
        stack.validate()?;
        Ok(stack)
    }

    /// Stable stack identity.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Containing graph identity used in compile report sources.
    #[must_use]
    pub fn graph(&self) -> &str {
        &self.graph
    }

    /// Static substrate surface below the bottom layer.
    #[must_use]
    pub const fn substrate(&self) -> SurfaceIdentity {
        self.substrate
    }

    /// Replaces the substrate surface identity.
    pub fn set_substrate(&mut self, substrate: SurfaceIdentity) -> Result<(), LayerStackError> {
        validate_parameter_value(
            LayerParameter::SurfaceSchema,
            LayerParameterValue::Schema(substrate.schema()),
        )?;
        self.substrate = substrate;
        Ok(())
    }

    /// Declared exterior medium, if the stack sits in an explicit medium.
    ///
    /// `None` is the legacy implicit vacuum: no exterior constant is emitted,
    /// no interface ratio changes and the lowered program hash is unchanged.
    #[must_use]
    pub const fn exterior_medium(&self) -> Option<ExteriorMedium> {
        self.exterior
    }

    /// Exterior IOR, or `1.0` when the stack declares no exterior medium.
    #[must_use]
    pub fn exterior_ior(&self) -> f32 {
        self.exterior.map_or(1.0, ExteriorMedium::ior)
    }

    /// Film evaluation mode used for this stack's filmed interfaces.
    ///
    /// The mode is an authoring and code-generation choice, not part of the
    /// optical IR: it never changes the lowered program, its hash or
    /// [`Self::preview`]'s structural transport cost, only the generated
    /// response body.
    #[must_use]
    pub const fn film_spectrum(&self) -> FilmSpectrum {
        self.film_spectrum
    }

    /// Selects the film evaluation mode, replacing any previous one.
    pub fn set_film_spectrum(&mut self, spectrum: FilmSpectrum) {
        self.film_spectrum = spectrum;
    }

    /// Declares a validated exterior medium, replacing any previous one.
    pub fn set_exterior_medium(
        &mut self,
        exterior: ExteriorMedium,
    ) -> Result<(), LayerStackError> {
        exterior
            .validate()
            .map_err(|error| LayerStackError::InvalidExteriorMedium {
                reason: error.to_string(),
            })?;
        self.exterior = Some(exterior);
        Ok(())
    }

    /// Declares the exterior medium from raw authored values.
    ///
    /// `absorption` is in linear-sRGB per scene unit and `thickness` is the
    /// scene-length path the outgoing radiance travels inside the exterior
    /// medium; `0` is exactly lossless. Every value is validated (finite,
    /// IOR positive, absorption and thickness non-negative).
    pub fn set_exterior(
        &mut self,
        ior: f32,
        absorption: [f32; 3],
        thickness: f32,
    ) -> Result<(), LayerStackError> {
        let exterior = ExteriorMedium::new(ior, absorption, thickness).map_err(|error| {
            LayerStackError::InvalidExteriorMedium {
                reason: error.to_string(),
            }
        })?;
        self.exterior = Some(exterior);
        Ok(())
    }

    /// Removes the exterior declaration, restoring the legacy implicit vacuum.
    pub fn clear_exterior_medium(&mut self) {
        self.exterior = None;
    }

    /// Layers in application order, topmost first.
    #[must_use]
    pub fn layers(&self) -> &[LayerSpec] {
        &self.layers
    }

    /// Number of layers.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Finds a layer's top-to-bottom index.
    #[must_use]
    pub fn layer_index(&self, id: &str) -> Option<usize> {
        self.layers.iter().position(|layer| layer.id == id)
    }

    /// Finds the current top-to-bottom index of an identity.
    ///
    /// `None` means the identity belongs to a layer this stack no longer holds:
    /// it was either removed or never belonged here. Callers must treat that as
    /// "gone" rather than fall back to a position.
    #[must_use]
    pub fn layer_index_of_identity(&self, identity: LayerIdentity) -> Option<usize> {
        self.layers
            .iter()
            .position(|layer| layer.identity == identity)
    }

    /// Borrows one layer by identity.
    pub fn layer_by_identity(
        &self,
        identity: LayerIdentity,
    ) -> Result<&LayerSpec, LayerStackError> {
        self.layer_index_of_identity(identity)
            .map(|index| &self.layers[index])
            .ok_or(LayerStackError::UnknownLayerIdentity { identity })
    }

    /// Borrows one layer by stable identity.
    pub fn layer(&self, id: &str) -> Result<&LayerSpec, LayerStackError> {
        self.layer_index(id)
            .map(|index| &self.layers[index])
            .ok_or_else(|| LayerStackError::UnknownLayer(id.to_owned()))
    }

    /// Inserts `layer` at `index`; `index == len` appends at the bottom.
    ///
    /// The inserted layer receives the stack's next free [`LayerIdentity`],
    /// whatever identity the argument carried: a removed layer's identity is
    /// retired and never handed out again, so an old reference can only resolve
    /// to "removed". Allocation happens after every validation passes, so a
    /// rejected insert does not burn an identity.
    pub fn insert_layer(&mut self, index: usize, layer: LayerSpec) -> Result<(), LayerStackError> {
        if index > self.layers.len() {
            return Err(LayerStackError::InvalidIndex {
                index,
                len: self.layers.len(),
            });
        }
        // The parse path cannot exceed the bound, so the edit path enforces the
        // same limit: a stack never grows past it through any public API.
        if self.layers.len() >= MAX_LAYER_STACK_LAYERS {
            return Err(limit_exceeded(
                "max_layers",
                self.layers.len() + 1,
                MAX_LAYER_STACK_LAYERS,
            ));
        }
        layer.validate()?;
        if self.layer_index(&layer.id).is_some() {
            return Err(LayerStackError::DuplicateLayer(layer.id));
        }
        // `next_identity` starts at `1` and only grows, so it names an identity
        // no live or removed layer ever had. A stack that has reached
        // `u64::MAX` cannot allocate without reusing one, so it refuses rather
        // than mint a duplicate.
        if self.next_identity == u64::MAX {
            return Err(LayerStackError::LimitExceeded {
                limit: "layer_identities",
                observed: u64::MAX,
                maximum: u64::MAX - 1,
            });
        }
        let identity = LayerIdentity::assigned(self.next_identity);
        self.next_identity += 1;
        self.layers.insert(index, layer.with_identity(identity));
        Ok(())
    }

    /// Inserts a new topmost layer at index `0`.
    pub fn add_top_layer(&mut self, layer: LayerSpec) -> Result<(), LayerStackError> {
        self.insert_layer(0, layer)
    }

    /// Appends a new bottommost layer.
    pub fn add_bottom_layer(&mut self, layer: LayerSpec) -> Result<(), LayerStackError> {
        let index = self.layers.len();
        self.insert_layer(index, layer)
    }

    /// Removes and returns the layer with `id`.
    pub fn remove_layer(&mut self, id: &str) -> Result<LayerSpec, LayerStackError> {
        let index = self
            .layer_index(id)
            .ok_or_else(|| LayerStackError::UnknownLayer(id.to_owned()))?;
        Ok(self.layers.remove(index))
    }

    /// Swaps the two layer positions; ordering affects the compiled result.
    pub fn swap_layers(&mut self, first: usize, second: usize) -> Result<(), LayerStackError> {
        let len = self.layers.len();
        if first >= len {
            return Err(LayerStackError::InvalidIndex { index: first, len });
        }
        if second >= len {
            return Err(LayerStackError::InvalidIndex { index: second, len });
        }
        self.layers.swap(first, second);
        Ok(())
    }

    /// Moves the layer at `from` so it ends up at index `to`.
    pub fn move_layer(&mut self, from: usize, to: usize) -> Result<(), LayerStackError> {
        let len = self.layers.len();
        if from >= len {
            return Err(LayerStackError::InvalidIndex { index: from, len });
        }
        if to >= len {
            return Err(LayerStackError::InvalidIndex { index: to, len });
        }
        let layer = self.layers.remove(from);
        self.layers.insert(to, layer);
        Ok(())
    }

    /// Reads one parameter of a layer.
    pub fn parameter(
        &self,
        layer_id: &str,
        parameter: LayerParameter,
    ) -> Result<LayerParameterValue, LayerStackError> {
        self.layer(layer_id)?.parameter(parameter)
    }

    /// Sets one parameter of a layer after validating its unit, color space
    /// and range. A rejected value leaves the layer unchanged.
    pub fn set_parameter(
        &mut self,
        layer_id: &str,
        parameter: LayerParameter,
        value: LayerParameterValue,
    ) -> Result<(), LayerStackError> {
        let index = self
            .layer_index(layer_id)
            .ok_or_else(|| LayerStackError::UnknownLayer(layer_id.to_owned()))?;
        self.layers[index].set_parameter(parameter, value)
    }

    /// Sets one parameter of the layer carrying `identity`.
    ///
    /// The identity is resolved at call time, so an edit aimed at a layer that
    /// has since been removed fails with
    /// [`LayerStackError::UnknownLayerIdentity`] instead of landing on whichever
    /// layer now occupies the old position.
    pub fn set_parameter_by_identity(
        &mut self,
        identity: LayerIdentity,
        parameter: LayerParameter,
        value: LayerParameterValue,
    ) -> Result<(), LayerStackError> {
        let index = self
            .layer_index_of_identity(identity)
            .ok_or(LayerStackError::UnknownLayerIdentity { identity })?;
        self.layers[index].set_parameter(parameter, value)
    }

    /// Attaches or clears the isotropic scattering coefficient of one layer's
    /// medium.
    ///
    /// Scattering is not a [`LayerParameter`]: the authored parameter set is
    /// frozen for document compatibility, so this is a typed edit rather than a
    /// value that round-trips through XML.
    pub fn set_medium_scattering(
        &mut self,
        layer_id: &str,
        scattering: Option<MediumScattering>,
    ) -> Result<(), LayerStackError> {
        let index = self
            .layer_index(layer_id)
            .ok_or_else(|| LayerStackError::UnknownLayer(layer_id.to_owned()))?;
        self.layers[index].set_medium_scattering(scattering);
        Ok(())
    }

    /// Host-side medium capability tier this stack requires.
    #[must_use]
    pub fn medium_model(&self) -> MediumModel {
        if self
            .layers
            .iter()
            .any(|layer| layer.medium_scattering().is_some())
        {
            MediumModel::SingleScatter
        } else {
            MediumModel::AbsorptionOnly
        }
    }

    /// Validates identities, uniqueness and every parameter value.
    pub fn validate(&self) -> Result<(), LayerStackError> {
        validate_identity("stack name", &self.name)?;
        validate_identity("graph name", &self.graph)?;
        validate_parameter_value(
            LayerParameter::SurfaceSchema,
            LayerParameterValue::Schema(self.substrate.schema()),
        )?;
        validate_parameter_value(
            LayerParameter::SurfaceContentHash,
            LayerParameterValue::ContentHash(self.substrate.content_hash()),
        )?;
        let mut seen = BTreeSet::new();
        let mut seen_identities = BTreeSet::new();
        for layer in &self.layers {
            layer.validate()?;
            if !seen.insert(layer.id.as_str()) {
                return Err(LayerStackError::DuplicateLayer(layer.id.clone()));
            }
            // Identity is what references resolve through, so two layers
            // sharing one would make a binding ambiguous. An unassigned
            // identity is equally invalid: it means the layer never passed
            // through the insert path.
            if !layer.identity.is_assigned() {
                return Err(LayerStackError::MalformedDocument {
                    reason: format!("layer '{}' has no assigned identity", layer.id),
                });
            }
            if !seen_identities.insert(layer.identity) {
                return Err(LayerStackError::MalformedDocument {
                    reason: format!("duplicate layer identity '{}'", layer.identity),
                });
            }
        }
        Ok(())
    }

    /// Lowers the stack into a `prism_layer_stack` extension element. Layer
    /// children are written top-to-bottom.
    pub fn to_document_element(&self) -> Result<DocumentElement, LayerStackError> {
        self.validate()?;
        let mut attributes = BTreeMap::new();
        attributes.insert("version".to_owned(), LAYER_STACK_VERSION.to_string());
        attributes.insert("graph".to_owned(), self.graph.clone());
        // The default is the historic three channel path, so it is never
        // written: documents created before this attribute existed round-trip
        // byte for byte.
        if self.film_spectrum.is_spectral() {
            attributes.insert(
                "film_spectrum".to_owned(),
                self.film_spectrum.as_str().to_owned(),
            );
        }
        let mut inputs = vec![
            typed_input(
                "substrate_schema",
                "string",
                self.substrate.schema().get().to_string(),
            )?,
            typed_input(
                "substrate_content_hash",
                "string",
                self.substrate.content_hash().to_string(),
            )?,
        ];
        if let Some(exterior) = self.exterior {
            let absorption = exterior.absorption();
            inputs.push(typed_input(
                "exterior_ior",
                "float",
                exterior.ior().to_string(),
            )?);
            inputs.push(typed_input(
                "exterior_absorption",
                "color3",
                format!(
                    "{}, {}, {}",
                    absorption[0], absorption[1], absorption[2]
                ),
            )?);
            inputs.push(typed_input(
                "exterior_thickness",
                "float",
                exterior.thickness().to_string(),
            )?);
        }
        let mut children = Vec::with_capacity(self.layers.len());
        for (index, layer) in self.layers.iter().enumerate() {
            let (eta_a, eta_b) = layer.interface();
            let (absorption, thickness) = layer.medium();
            // The identity is written only when it differs from the synthetic
            // `index + 1` a document without `id` attributes would be read back
            // with. A stack that was parsed and never reordered therefore
            // rewrites the exact bytes it came from, while any reorder, removal
            // or re-insertion makes the difference explicit and permanent.
            let mut attributes = BTreeMap::new();
            if layer.identity.get() != u64::try_from(index + 1).unwrap_or(u64::MAX) {
                attributes.insert("id".to_owned(), layer.identity.get().to_string());
            }
            let mut inputs = vec![
                typed_input(
                    "surface_schema",
                    "string",
                    layer.surface().schema().get().to_string(),
                )?,
                typed_input(
                    "surface_content_hash",
                    "string",
                    layer.surface().content_hash().to_string(),
                )?,
                typed_input("interface_eta_a", "float", eta_a.to_string())?,
                typed_input("interface_eta_b", "float", eta_b.to_string())?,
                typed_input(
                    "interface_roughness",
                    "float",
                    layer.interface_roughness().to_string(),
                )?,
                typed_input(
                    "normal_variance",
                    "float",
                    layer.interface_normal_variance().to_string(),
                )?,
                // Static interface anisotropy. Always written so a
                // round-trip is lossless even at the isotropic default.
                typed_input(
                    "interface_anisotropy",
                    "float",
                    layer.interface_anisotropy().to_string(),
                )?,
                typed_input(
                    "interface_rotation",
                    "float",
                    layer.interface_rotation().to_string(),
                )?,
                // Static thin film. Both inputs are always written so a
                // round-trip is lossless even while no film is authored; a
                // thickness of `0` removes the film.
                typed_input("film_ior", "float", layer.film_ior().to_string())?,
                typed_input(
                    "film_thickness",
                    "float",
                    layer.film_thickness_nm().to_string(),
                )?,
                // Static glint mixture. Both inputs are always written so a
                // round-trip is lossless even at the glint-free defaults.
                typed_input(
                    "glint_density",
                    "float",
                    layer.glint_density().to_string(),
                )?,
                typed_input("glint_scale", "float", layer.glint_scale().to_string())?,
                // Static fibre lobe. Both inputs are always written so a
                // round-trip is lossless even at the sheen-free defaults; a
                // weight of `0` removes the lobe.
                typed_input(
                    "sheen_weight",
                    "float",
                    layer.sheen_weight().to_string(),
                )?,
                typed_input(
                    "sheen_roughness",
                    "float",
                    layer.sheen_roughness().to_string(),
                )?,
                typed_input(
                    "medium_absorption",
                    "color3",
                    format!("{}, {}, {}", absorption[0], absorption[1], absorption[2]),
                )?,
                typed_input("medium_thickness", "float", thickness.to_string())?,
            ];
            // Scattering is the one medium field outside the frozen authored
            // parameter set. It is written only when a layer actually
            // scatters, so a scatter-free layer keeps the exact bytes it had
            // before scattering existed; `sigma_s == 0` normalizes to "absent"
            // in the model and is therefore never written.
            if let Some(scattering) = layer.medium_scattering() {
                inputs.push(typed_input(
                    "medium_scattering",
                    "float",
                    scattering.sigma_s().to_string(),
                )?);
                // Anisotropy is written only when it is not the isotropic
                // identity, so every document authored for isotropic
                // scattering keeps its exact bytes.
                if scattering.g() != 0.0 {
                    inputs.push(typed_input(
                        "medium_anisotropy",
                        "float",
                        scattering.g().to_string(),
                    )?);
                }
            }
            children.push(DocumentElement {
                category: LAYER_CATEGORY.to_owned(),
                name: Some(layer.id.clone()),
                value: None,
                attributes,
                inputs,
                outputs: Vec::new(),
                children: Vec::new(),
                text: None,
            });
        }
        Ok(DocumentElement {
            category: LAYER_STACK_CATEGORY.to_owned(),
            name: Some(self.name.clone()),
            value: None,
            attributes,
            inputs,
            outputs: Vec::new(),
            children,
            text: None,
        })
    }

    /// Parses and strictly validates one `prism_layer_stack` element.
    pub fn from_document_element(element: &DocumentElement) -> Result<Self, LayerStackError> {
        if element.category != LAYER_STACK_CATEGORY {
            return Err(LayerStackError::MalformedDocument {
                reason: format!(
                    "expected <{LAYER_STACK_CATEGORY}>, found <{}>",
                    element.category
                ),
            });
        }
        // Bound the child count before allocating a per-child slot or decoding
        // any layer, so an untrusted document cannot make parsing allocate
        // proportional to its layer count.
        if element.children.len() > MAX_LAYER_STACK_LAYERS {
            return Err(limit_exceeded(
                "max_layers",
                element.children.len(),
                MAX_LAYER_STACK_LAYERS,
            ));
        }
        if element.value.is_some() || element.text.is_some() || !element.outputs.is_empty() {
            return Err(LayerStackError::MalformedDocument {
                reason: "layer stack element must not carry a value, text or outputs".to_owned(),
            });
        }
        let name = element
            .name
            .clone()
            .ok_or_else(|| LayerStackError::MalformedDocument {
                reason: "layer stack element requires a name attribute".to_owned(),
            })?;
        for key in element.attributes.keys() {
            if key != "version" && key != "graph" && key != "film_spectrum" {
                return Err(LayerStackError::MalformedDocument {
                    reason: format!("unknown layer stack attribute '{key}'"),
                });
            }
        }
        let version = element.attributes.get("version").ok_or_else(|| {
            LayerStackError::MalformedDocument {
                reason: "layer stack requires a version attribute".to_owned(),
            }
        })?;
        let version = version
            .parse::<u32>()
            .map_err(|_| LayerStackError::MalformedDocument {
                reason: format!("invalid layer stack version '{version}'"),
            })?;
        if version != LAYER_STACK_VERSION {
            return Err(LayerStackError::MalformedDocument {
                reason: format!(
                    "unsupported layer stack version {version}; expected {LAYER_STACK_VERSION}"
                ),
            });
        }
        let graph = element.attributes.get("graph").cloned().ok_or_else(|| {
            LayerStackError::MalformedDocument {
                reason: "layer stack requires a graph attribute".to_owned(),
            }
        })?;
        // Optional and defaulted to the historic path, so a document without
        // the attribute keeps the exact bytes it was written with. An unknown
        // spelling is rejected instead of silently downgraded.
        let film_spectrum = match element.attributes.get("film_spectrum") {
            Some(tag) => FilmSpectrum::from_tag(tag).ok_or_else(|| {
                LayerStackError::MalformedDocument {
                    reason: format!(
                        "unknown film_spectrum '{tag}'; expected \"{}\" or \"{}\"",
                        FilmSpectrum::ThreeChannel.as_str(),
                        FilmSpectrum::Spectral.as_str()
                    ),
                }
            })?,
            None => FilmSpectrum::default(),
        };
        let mut inputs = InputReader::new(&element.inputs, "layer stack")?;
        let substrate_schema = read_identity(
            inputs.take("substrate_schema", "string")?,
            "substrate_schema",
        )?;
        let substrate_hash = read_identity(
            inputs.take("substrate_content_hash", "string")?,
            "substrate_content_hash",
        )?;
        // The exterior medium is optional: stacks written before it existed
        // have none, which is the legacy implicit vacuum. Declaring absorption
        // or thickness without an IOR is ambiguous, so it is rejected instead
        // of silently describing vacuum.
        let exterior = match inputs.take_optional("exterior_ior", "float")? {
            Some(raw) => {
                let ior = read_scalar(raw, "exterior_ior")?;
                let absorption = match inputs.take_optional("exterior_absorption", "color3")? {
                    Some(raw) => read_color(raw, "exterior_absorption")?,
                    None => [0.0; 3],
                };
                let thickness = match inputs.take_optional("exterior_thickness", "float")? {
                    Some(raw) => read_scalar(raw, "exterior_thickness")?,
                    None => 0.0,
                };
                Some(ExteriorMedium::new(ior, absorption, thickness).map_err(
                    |error| LayerStackError::InvalidExteriorMedium {
                        reason: error.to_string(),
                    },
                )?)
            }
            None => {
                if inputs
                    .take_optional("exterior_absorption", "color3")?
                    .is_some()
                    || inputs
                        .take_optional("exterior_thickness", "float")?
                        .is_some()
                {
                    return Err(LayerStackError::MalformedDocument {
                        reason: "inputs 'exterior_absorption' and 'exterior_thickness' require \
                                 'exterior_ior'"
                            .to_owned(),
                    });
                }
                None
            }
        };
        inputs.finish()?;
        let substrate =
            SurfaceIdentity::new(ClosureSchemaId::new(substrate_schema), substrate_hash).map_err(
                |error| LayerStackError::MalformedDocument {
                    reason: format!("substrate: {error}"),
                },
            )?;
        let mut layers = Vec::with_capacity(element.children.len());
        for (index, child) in element.children.iter().enumerate() {
            if child.category != LAYER_CATEGORY {
                return Err(LayerStackError::MalformedDocument {
                    reason: format!(
                        "unexpected child element <{}> in layer stack",
                        child.category
                    ),
                });
            }
            if child.value.is_some()
                || child.text.is_some()
                || !child.outputs.is_empty()
                || !child.children.is_empty()
            {
                return Err(LayerStackError::MalformedDocument {
                    reason: "layer element must not carry a value, text, outputs or children"
                        .to_owned(),
                });
            }
            // `id` is the only attribute a layer element carries, and it is
            // optional so that a document written before identities existed
            // keeps its exact bytes. Anything else is a typo, not an extension.
            let mut identity = None;
            for (key, value) in &child.attributes {
                match key.as_str() {
                    "id" => identity = Some(value.parse::<LayerIdentity>()?),
                    other => {
                        return Err(LayerStackError::MalformedDocument {
                            reason: format!("unknown layer attribute '{other}'"),
                        });
                    }
                }
            }
            let id = child
                .name
                .clone()
                .ok_or_else(|| LayerStackError::MalformedDocument {
                    reason: "layer element requires a name attribute".to_owned(),
                })?;
            let mut child_inputs = InputReader::new(&child.inputs, "layer")?;
            let schema = ClosureSchemaId::new(read_identity(
                child_inputs.take("surface_schema", "string")?,
                "surface_schema",
            )?);
            let hash = read_identity(
                child_inputs.take("surface_content_hash", "string")?,
                "surface_content_hash",
            )?;
            let eta_a = read_scalar(
                child_inputs.take("interface_eta_a", "float")?,
                "interface_eta_a",
            )?;
            let eta_b = read_scalar(
                child_inputs.take("interface_eta_b", "float")?,
                "interface_eta_b",
            )?;
            // Older stacks predate rough interfaces; a missing input is a
            // smooth interface. Present values are validated by the layer so
            // out-of-range and non-finite literals surface as InvalidValue.
            let interface_roughness =
                match child_inputs.take_optional("interface_roughness", "float")? {
                    Some(raw) => raw.parse::<f32>().map_err(|_| LayerStackError::MalformedDocument {
                        reason: "input 'interface_roughness' must be a float".to_owned(),
                    })?,
                    None => 0.0,
                };
            // Authored geometric normal variance; missing inputs in older
            // stacks mean "no filtering" (`0`), and present literals are
            // range-checked together with the layer's other parameters.
            let normal_variance = match child_inputs.take_optional("normal_variance", "float")? {
                Some(raw) => raw.parse::<f32>().map_err(|_| LayerStackError::MalformedDocument {
                    reason: "input 'normal_variance' must be a float".to_owned(),
                })?,
                None => 0.0,
            };
            // Static GGX anisotropy; older stacks have neither input, which is
            // the isotropic default and keeps their lowered program hash.
            let interface_anisotropy =
                match child_inputs.take_optional("interface_anisotropy", "float")? {
                    Some(raw) => {
                        raw.parse::<f32>()
                            .map_err(|_| LayerStackError::MalformedDocument {
                                reason: "input 'interface_anisotropy' must be a float".to_owned(),
                            })?
                    }
                    None => 0.0,
                };
            let interface_rotation =
                match child_inputs.take_optional("interface_rotation", "float")? {
                    Some(raw) => {
                        raw.parse::<f32>()
                            .map_err(|_| LayerStackError::MalformedDocument {
                                reason: "input 'interface_rotation' must be a float".to_owned(),
                            })?
                    }
                    None => 0.0,
                };
            // Static thin film; older stacks carry neither input, which is the
            // film-free default and keeps their lowered program hash.
            let film_ior = match child_inputs.take_optional("film_ior", "float")? {
                Some(raw) => raw.parse::<f32>().map_err(|_| LayerStackError::MalformedDocument {
                    reason: "input 'film_ior' must be a float".to_owned(),
                })?,
                None => 1.5,
            };
            let film_thickness =
                match child_inputs.take_optional("film_thickness", "float")? {
                    Some(raw) => {
                        raw.parse::<f32>()
                            .map_err(|_| LayerStackError::MalformedDocument {
                                reason: "input 'film_thickness' must be a float".to_owned(),
                            })?
                    }
                    None => 0.0,
                };
            // Static glint mixture; older stacks carry neither input, which is
            // the identity and keeps their lowered program hash.
            let glint_density = match child_inputs.take_optional("glint_density", "float")? {
                Some(raw) => raw.parse::<f32>().map_err(|_| LayerStackError::MalformedDocument {
                    reason: "input 'glint_density' must be a float".to_owned(),
                })?,
                None => 0.0,
            };
            let glint_scale = match child_inputs.take_optional("glint_scale", "float")? {
                Some(raw) => raw.parse::<f32>().map_err(|_| LayerStackError::MalformedDocument {
                    reason: "input 'glint_scale' must be a float".to_owned(),
                })?,
                None => 1.0,
            };
            // Static fibre lobe; older stacks carry neither input, which is the
            // sheen-free identity and keeps their lowered program hash.
            let sheen_weight = match child_inputs.take_optional("sheen_weight", "float")? {
                Some(raw) => raw.parse::<f32>().map_err(|_| LayerStackError::MalformedDocument {
                    reason: "input 'sheen_weight' must be a float".to_owned(),
                })?,
                None => 0.0,
            };
            let sheen_roughness = match child_inputs.take_optional("sheen_roughness", "float")? {
                Some(raw) => raw.parse::<f32>().map_err(|_| LayerStackError::MalformedDocument {
                    reason: "input 'sheen_roughness' must be a float".to_owned(),
                })?,
                None => 0.5,
            };
            let absorption = read_color(
                child_inputs.take("medium_absorption", "color3")?,
                "medium_absorption",
            )?;
            let thickness = read_scalar(
                child_inputs.take("medium_thickness", "float")?,
                "medium_thickness",
            )?;
            // Optional isotropic medium scattering. A document written before
            // scattering existed carries no such input and reads back as the
            // absorption-only medium, which keeps its exact program hash.
            let medium_scattering =
                match child_inputs.take_optional("medium_scattering", "float")? {
                    Some(raw) => {
                        let sigma_s = raw.parse::<f32>().map_err(|_| {
                            LayerStackError::MalformedDocument {
                                reason: "input 'medium_scattering' must be a float".to_owned(),
                            }
                        })?;
                        Some(MediumScattering::isotropic(sigma_s).map_err(|reason| {
                            LayerStackError::MalformedDocument {
                                reason: format!("input 'medium_scattering' is invalid: {reason:?}"),
                            }
                        })?)
                    }
                    None => None,
                };
            let medium_scattering =
                match child_inputs.take_optional("medium_anisotropy", "float")? {
                    Some(raw) => {
                        let Some(scattering) = medium_scattering else {
                            return Err(LayerStackError::MalformedDocument {
                                reason: format!(
                                    "layer '{id}': input 'medium_anisotropy' needs 'medium_scattering'"
                                ),
                            });
                        };
                        let g = raw.parse::<f32>().map_err(|_| {
                            LayerStackError::MalformedDocument {
                                reason: "input 'medium_anisotropy' must be a float".to_owned(),
                            }
                        })?;
                        Some(
                            MediumScattering::new(scattering.sigma_s(), g).map_err(|reason| {
                                LayerStackError::MalformedDocument {
                                    reason: format!(
                                        "input 'medium_anisotropy' is invalid: {reason:?}"
                                    ),
                                }
                            })?,
                        )
                    }
                    None => medium_scattering,
                };
            child_inputs.finish()?;
            let surface = SurfaceIdentity::new(schema, hash).map_err(|error| {
                LayerStackError::MalformedDocument {
                    reason: format!("layer '{id}': {error}"),
                }
            })?;
            let mut layer = LayerSpec::new(id, surface, eta_a, eta_b, absorption, thickness)?;
            layer.set_parameter(
                LayerParameter::InterfaceRoughness,
                LayerParameterValue::Scalar(interface_roughness),
            )?;
            layer.set_parameter(
                LayerParameter::NormalVariance,
                LayerParameterValue::Scalar(normal_variance),
            )?;
            layer.set_parameter(
                LayerParameter::InterfaceAnisotropy,
                LayerParameterValue::Scalar(interface_anisotropy),
            )?;
            layer.set_parameter(
                LayerParameter::InterfaceRotation,
                LayerParameterValue::Scalar(interface_rotation),
            )?;
            layer.set_parameter(
                LayerParameter::FilmIor,
                LayerParameterValue::Scalar(film_ior),
            )?;
            layer.set_parameter(
                LayerParameter::FilmThickness,
                LayerParameterValue::Scalar(film_thickness),
            )?;
            layer.set_parameter(
                LayerParameter::GlintDensity,
                LayerParameterValue::Scalar(glint_density),
            )?;
            layer.set_parameter(
                LayerParameter::GlintScale,
                LayerParameterValue::Scalar(glint_scale),
            )?;
            layer.set_parameter(
                LayerParameter::SheenWeight,
                LayerParameterValue::Scalar(sheen_weight),
            )?;
            layer.set_parameter(
                LayerParameter::SheenRoughness,
                LayerParameterValue::Scalar(sheen_roughness),
            )?;
            // Scattering is not a parameter; the setter normalizes `sigma_s ==
            // 0` to `None` so a zeroed input reads back as no scattering.
            layer.set_medium_scattering(medium_scattering);
            // A document without `id` attributes is numbered by parse order,
            // so the first child is `L1`. An explicit `id` overrides that
            // synthetic value, which is what lets a reordered or edited
            // document keep naming the same layer.
            let identity = identity.unwrap_or_else(|| {
                LayerIdentity::assigned(u64::try_from(index + 1).unwrap_or(u64::MAX))
            });
            let layer = layer.with_identity(identity);
            // Identities and names are both unique; either collision makes a
            // layer ambiguous for every reference that resolves through it.
            if layers
                .iter()
                .any(|existing: &LayerSpec| existing.identity == layer.identity)
            {
                return Err(LayerStackError::MalformedDocument {
                    reason: format!("duplicate layer identity '{}'", layer.identity),
                });
            }
            if layers
                .iter()
                .any(|existing: &LayerSpec| existing.id == layer.id)
            {
                return Err(LayerStackError::DuplicateLayer(layer.id));
            }
            layers.push(layer);
        }
        // The allocator resumes above the highest identity the document
        // mentions, so an edit after a parse never mints an identity the
        // document already uses. It is not persisted: a document only needs to
        // record identities it actually deviates from, and re-reading it
        // reconstructs the same allocator floor.
        let next_identity = layers
            .iter()
            .map(|layer| layer.identity.get())
            .max()
            .map_or(1, |highest| highest.saturating_add(1));
        let stack = Self {
            name,
            graph,
            substrate,
            layers,
            next_identity,
            exterior,
            film_spectrum,
        };
        stack.validate()?;
        Ok(stack)
    }

    /// Extracts the single stack from a parsed MaterialX document.
    pub fn from_document(document: &Document) -> Result<Self, LayerStackError> {
        let mut found: Option<&DocumentElement> = None;
        let mut count = 0usize;
        for element in &document.elements {
            if element.category == LAYER_STACK_CATEGORY {
                count += 1;
                if found.is_none() {
                    found = Some(element);
                }
            }
        }
        match found {
            Some(element) if count == 1 => Self::from_document_element(element),
            _ if count == 0 => Err(LayerStackError::MissingStack),
            _ => Err(LayerStackError::MultipleStacks { count }),
        }
    }

    /// Replaces the existing stack element in `document`, or appends one when
    /// absent. Other document elements remain in place.
    pub fn apply_to_document(&self, document: &mut Document) -> Result<(), LayerStackError> {
        let element = self.to_document_element()?;
        let indices: Vec<usize> = document
            .elements
            .iter()
            .enumerate()
            .filter(|(_, existing)| existing.category == LAYER_STACK_CATEGORY)
            .map(|(index, _)| index)
            .collect();
        match indices.as_slice() {
            [] => document.elements.push(element),
            [index] => document.elements[*index] = element,
            many => {
                return Err(LayerStackError::MultipleStacks { count: many.len() });
            }
        }
        Ok(())
    }

    /// Returns a complete MaterialX XML document containing this stack. The
    /// output is deterministic and round-trips through [`Self::from_xml`].
    pub fn to_xml(&self) -> Result<String, LayerStackError> {
        let mut document = Document::default();
        self.apply_to_document(&mut document)?;
        Ok(export_materialx(&document))
    }

    /// Parses a MaterialX XML document and extracts its single layer stack.
    ///
    /// The argument is untrusted. Its UTF-8 byte length, element nesting depth
    /// and layer count are bounded by [`MAX_LAYER_STACK_XML_BYTES`],
    /// [`MAX_LAYER_STACK_XML_DEPTH`] and [`MAX_LAYER_STACK_LAYERS`]; a
    /// violation is reported as [`LayerStackError::LimitExceeded`] before the
    /// input is parsed or copied into a document tree.
    pub fn from_xml(xml: &str) -> Result<Self, LayerStackError> {
        check_xml_bytes(xml)?;
        scan_xml_depth(xml)?;
        reject_non_finite_roughness_literal(xml)?;
        let document = parse_materialx(xml).map_err(LayerStackError::InvalidXml)?;
        Self::from_document(&document)
    }

    /// Lowers the stack into the existing optical IR builder.
    fn lower(&self, budget: OpticalBudget) -> Result<LoweredStack, OpticalError> {
        let mut builder = OpticalGraphBuilder::new();
        if let Some(exterior) = self.exterior {
            builder.set_exterior_medium(exterior)?;
        }
        let mut sources = BTreeMap::new();
        let source = |node: String| CompileReportSource {
            document: self.name.clone(),
            graph: self.graph.clone(),
            node,
            location: None,
        };
        let substrate = builder
            .surface_with_content_hash(self.substrate.schema(), self.substrate.content_hash())?;
        let mut bottom = substrate;
        sources.insert(
            substrate.node_id(),
            source(SUBSTRATE_SOURCE_NODE.to_owned()),
        );
        let mut maps = Vec::with_capacity(self.layers.len());
        for layer in self.layers.iter().rev() {
            let surface = builder.surface_with_content_hash(
                layer.surface().schema(),
                layer.surface().content_hash(),
            )?;
            let (eta_a, eta_b) = layer.interface();
            let roughness = layer.interface_roughness();
            let normal_variance = layer.interface_normal_variance();
            // Layer stacks always publish rough-capable interfaces so
            // roughness stays a runtime parameter even at its default 0. The
            // authored normal variance rides along in the interface payload so
            // it stays a runtime parameter too.
            // Anisotropy is static: at its isotropic default the legacy
            // constructor is used verbatim, so existing stacks keep their exact
            // program hash and generated WGSL bytes.
            //
            // The thin film is likewise static: at `thickness_nm == 0` no film
            // is stored, which keeps the film-free program hash byte-identical.
            let anisotropy = if layer.interface_anisotropy() == 0.0 {
                None
            } else {
                InterfaceAnisotropy::new(
                    layer.interface_anisotropy(),
                    layer.interface_rotation(),
                )
                .ok()
            };
            // `LayerSpec::validate` range-checks both film parameters on every
            // mutation, so a stored film always reconstructs; the fallback to
            // `None` only keeps this path total.
            let film = layer.film().ok().flatten();
            let glint = layer.glint();
            // The fibre lobe is the last static attribute. A sheen-free layer
            // keeps `layered_sheen_interface` with `None`, which delegates to
            // the legacy seven-argument constructor, so existing stacks keep
            // their exact program hash and generated WGSL bytes.
            let sheen = layer.sheen();
            let interface = builder.layered_sheen_interface(
                eta_a,
                eta_b,
                roughness,
                normal_variance,
                anisotropy,
                film,
                glint,
                sheen,
            )?;
            let (absorption, thickness) = layer.medium();
            // A scatter-free layer keeps the legacy constructor so its medium
            // node, program hash and generated bytes stay bit-identical.
            let medium = match layer.medium_scattering() {
                Some(scattering) => {
                    builder.medium_with_scattering(absorption, thickness, Some(scattering))?
                }
                None => builder.medium(absorption, thickness)?,
            };
            let layered = builder.layer(surface, bottom, interface, medium)?;
            sources.insert(surface.node_id(), source(format!("{}/surface", layer.id)));
            sources.insert(
                interface.node_id(),
                source(format!("{}/interface", layer.id)),
            );
            sources.insert(medium.node_id(), source(format!("{}/medium", layer.id)));
            sources.insert(layered.node_id(), source(layer.id.clone()));
            maps.push(LayerNodeMap {
                layer: layer.id.clone(),
                surface: surface.node_id(),
                interface: interface.node_id(),
                medium: medium.node_id(),
                layer_node: layered.node_id(),
            });
            bottom = layered;
        }
        maps.reverse();
        let program = builder.finish(bottom, budget)?;
        Ok(LoweredStack {
            program,
            substrate_node: substrate.node_id(),
            layer_nodes: maps,
            sources,
        })
    }

    /// Previews lowering, bound directional source generation and target
    /// admission without offering a replacement.
    ///
    /// See the module documentation for the diagnostic budget used to report
    /// exact costs of over-budget stacks and for the fixed source budgets that
    /// produce [`LayerStackSourceDiagnostic`] blockers.
    #[must_use]
    pub fn preview(&self, profile: &CompileReportProfile) -> LayerStackPreview {
        self.preview_with_replacement(profile, None)
    }

    /// Previews lowering, bound directional source generation and target
    /// admission, offering `replacement` only when the target profile or bound
    /// code generation blocks the authored stack. A replacement never turns a
    /// rejected report into an admitted one.
    #[must_use]
    pub fn preview_with_replacement(
        &self,
        profile: &CompileReportProfile,
        replacement: Option<CompileFallback>,
    ) -> LayerStackPreview {
        let diagnostic_budget =
            OpticalBudget::new(u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX);
        let lowered = match self.lower(diagnostic_budget) {
            Ok(lowered) => lowered,
            Err(error) => {
                let mut request =
                    CompileReportRequest::new(CompileReportInput::Rejected(&error), profile);
                request.fallback = replacement.clone();
                let report = compile_report(request);
                let strategy = match replacement {
                    Some(fallback) => LayerStackStrategy::OfferReplacement(fallback),
                    None => LayerStackStrategy::RetainAndReject {
                        reason: rejection_reason(&report),
                    },
                };
                return LayerStackPreview {
                    program: None,
                    substrate_node: None,
                    layer_nodes: Vec::new(),
                    report,
                    strategy,
                    parameter_layout: None,
                    response_source: None,
                    coverage_source: None,
                    transport_cost: None,
                    source_diagnostic: None,
                    film_spectrum: self.film_spectrum,
                    medium_model: self.medium_model(),
                };
            }
        };
        // The layered structural cost is a property of the lowered program, so
        // it is available even when a later source stage blocks publication.
        let transport_cost = layered_transport_cost(&lowered.program);
        // Layer stacks never lower to `ParameterBlend`, so the resolver-free
        // layout is identical to the production
        // `compile_with_blend_schemas` result for this program.
        let layout = match DirectionalParameterLayout::compile(&lowered.program) {
            Ok(layout) => layout,
            Err(error) => {
                return blocked_source_preview(
                    lowered,
                    profile,
                    replacement,
                    transport_cost,
                    self.film_spectrum,
                    None,
                    None,
                    LayerStackSourceStage::ParameterLayout,
                    &error,
                );
            }
        };
        let options = DirectionalCodegenOptions {
            film_spectrum: self.film_spectrum,
        };
        let response =
            match compile_bound_directional_response_body_with(&lowered.program, &layout, options) {
            Ok(source) => source,
            Err(error) => {
                return blocked_source_preview(
                    lowered,
                    profile,
                    replacement,
                    transport_cost,
                    self.film_spectrum,
                    Some(layout),
                    None,
                    LayerStackSourceStage::ResponseBody,
                    &error,
                );
            }
        };
        let coverage = match compile_bound_directional_coverage_body(&lowered.program, &layout) {
            Ok(source) => source,
            Err(error) => {
                return blocked_source_preview(
                    lowered,
                    profile,
                    replacement,
                    transport_cost,
                    self.film_spectrum,
                    Some(layout),
                    Some(&response),
                    LayerStackSourceStage::CoverageBody,
                    &error,
                );
            }
        };
        let report = build_report(&lowered, profile, None, &layout, &response, &coverage);
        let (report, strategy) = if !has_blocking_diagnostics(&report) {
            (report, LayerStackStrategy::KeepAuthored)
        } else {
            let reason = rejection_reason(&report);
            match replacement {
                Some(fallback) => {
                    let report = build_report(
                        &lowered,
                        profile,
                        Some(fallback.clone()),
                        &layout,
                        &response,
                        &coverage,
                    );
                    (report, LayerStackStrategy::OfferReplacement(fallback))
                }
                None => (report, LayerStackStrategy::RetainAndReject { reason }),
            }
        };
        LayerStackPreview {
            program: Some(lowered.program),
            substrate_node: Some(lowered.substrate_node),
            layer_nodes: lowered.layer_nodes,
            report,
            strategy,
            parameter_layout: Some(layout),
            response_source: Some(response),
            coverage_source: Some(coverage),
            transport_cost,
            source_diagnostic: None,
            film_spectrum: self.film_spectrum,
            medium_model: self.medium_model(),
        }
    }
}

/// Optical node identities produced by lowering one layer.
///
/// Top-to-bottom order matches [`LayerStack::layers`]. Node ids depend only on
/// layer order and count, not on parameter values, so dynamic parameter edits
/// preserve them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LayerNodeMap {
    /// Stable layer identity.
    pub layer: String,
    /// Terminal surface closure node of the layer.
    pub surface: OpticalNodeId,
    /// Interface node `(eta_a, eta_b)`.
    pub interface: OpticalNodeId,
    /// Medium node `(absorption, thickness)`.
    pub medium: OpticalNodeId,
    /// Ordered `Layer` operation node.
    pub layer_node: OpticalNodeId,
}

impl LayerNodeMap {
    /// Runtime override names for the layer's dynamic parameters.
    ///
    /// The names follow the runtime optical override grammar
    /// `optical:{node}:{suffix}` and never address the static surface schema or
    /// content hash.
    #[must_use]
    pub fn dynamic_override_names(&self) -> LayerOverrideNames {
        LayerOverrideNames {
            eta_a: format!("optical:{}:eta_a", self.interface.get()),
            eta_b: format!("optical:{}:eta_b", self.interface.get()),
            roughness: format!("optical:{}:roughness", self.interface.get()),
            normal_variance: format!("optical:{}:normal_variance", self.interface.get()),
            absorption: format!("optical:{}:absorption", self.medium.get()),
            thickness: format!("optical:{}:thickness", self.medium.get()),
        }
    }
}

/// Runtime override names of one lowered layer's dynamic parameters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LayerOverrideNames {
    /// Dynamic override of `interface.eta_a`.
    pub eta_a: String,
    /// Dynamic override of `interface.eta_b`.
    pub eta_b: String,
    /// Dynamic override of `interface.roughness`.
    pub roughness: String,
    /// Dynamic override of the interface geometric normal variance.
    pub normal_variance: String,
    /// Dynamic override of `medium.absorption`.
    pub absorption: String,
    /// Dynamic override of `medium.thickness`.
    pub thickness: String,
}

/// Explicit authoring fallback policy for a previewed stack.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerStackStrategy {
    /// The target profile admits the authored stack and its bound directional
    /// response and coverage sources were generated within the fixed budgets.
    KeepAuthored,
    /// The target profile blocks the authored stack; keep the authoring data
    /// and do not substitute anything.
    RetainAndReject {
        /// Deterministic summary of the blocking diagnostics.
        reason: String,
    },
    /// The target profile blocks the authored stack; offer the caller-supplied
    /// approved replacement asset.
    OfferReplacement(CompileFallback),
}

/// Version of the structured bound-source diagnostic contract used by
/// [`LayerStackSourceDiagnostic`].
pub const LAYER_STACK_SOURCE_DIAGNOSTIC_VERSION: u16 = 1;

/// Bound directional source generation stage that rejected a previewed stack.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerStackSourceStage {
    /// Runtime parameter layout compilation.
    ParameterLayout,
    /// Bound directional response body generation.
    ResponseBody,
    /// Bound directional coverage body generation.
    CoverageBody,
}

/// Stable machine-readable category of a bound-source blocker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerStackSourceDiagnosticCode {
    /// The generated output would exceed its fixed budget.
    SourceTooLarge,
    /// An operation cannot be expressed by the static response ABI.
    UnsupportedOperation,
    /// A terminal payload or bound layout was invalid for the program.
    InvalidPayload,
    /// A dependency was missing or another code-generation failure occurred.
    CodegenFailed,
    /// The outermost layer's `interface_eta_a` disagrees with the declared
    /// exterior medium, so the real-time ratio cannot be derived from it.
    ExteriorMediumMismatch,
}

/// Versioned, structured diagnostic for a preview blocked while compiling the
/// production bound directional sources.
///
/// The same failure is also recorded in the version 4 compile report as a
/// `CodegenRejected` (`Rejected`) diagnostic carrying the exact code generator
/// error text. `observed_bytes` stays `None` for a `SourceTooLarge` rejection
/// because the code generator does not return the oversized source; the fixed
/// `limit_bytes` budget is still authoritative.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LayerStackSourceDiagnostic {
    /// Diagnostic contract version.
    pub version: u16,
    /// Compilation stage that failed.
    pub stage: LayerStackSourceStage,
    /// Stable category.
    pub code: LayerStackSourceDiagnosticCode,
    /// Exact code generator error text.
    pub reason: String,
    /// Fixed limit in bytes when the failing stage has a byte budget.
    pub limit_bytes: Option<usize>,
    /// Output byte length when the generator exposed one.
    pub observed_bytes: Option<usize>,
}

impl LayerStackSourceDiagnostic {
    fn new(stage: LayerStackSourceStage, error: &OpticalCodegenError) -> Self {
        let (code, limit_bytes) = match error {
            OpticalCodegenError::SourceTooLarge => (
                LayerStackSourceDiagnosticCode::SourceTooLarge,
                match stage {
                    LayerStackSourceStage::ParameterLayout => None,
                    LayerStackSourceStage::ResponseBody | LayerStackSourceStage::CoverageBody => {
                        Some(MAX_RESPONSE_BODY_BYTES)
                    }
                },
            ),
            OpticalCodegenError::UnsupportedOperation { .. } => {
                (LayerStackSourceDiagnosticCode::UnsupportedOperation, None)
            }
            OpticalCodegenError::InvalidTerminalPayload
            | OpticalCodegenError::MissingTerminal { .. } => (
                LayerStackSourceDiagnosticCode::InvalidPayload,
                None,
            ),
            OpticalCodegenError::MissingDependency { .. }
            | OpticalCodegenError::ParameterBlendUnavailable { .. } => {
                (LayerStackSourceDiagnosticCode::CodegenFailed, None)
            }
            OpticalCodegenError::ExteriorMediumMismatch { .. } => {
                (LayerStackSourceDiagnosticCode::ExteriorMediumMismatch, None)
            }
        };
        Self {
            version: LAYER_STACK_SOURCE_DIAGNOSTIC_VERSION,
            stage,
            code,
            reason: error.to_string(),
            limit_bytes,
            observed_bytes: None,
        }
    }
}

/// Result of lowering a stack and evaluating target admission.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackPreview {
    /// Admitted optical program lowered under the diagnostic budget, absent
    /// only when lowering itself failed.
    pub program: Option<OpticalProgram>,
    /// Node id of the substrate surface closure.
    pub substrate_node: Option<OpticalNodeId>,
    /// Per-layer node mapping, topmost first.
    pub layer_nodes: Vec<LayerNodeMap>,
    /// Existing version 4 compile report for the target profile.
    pub report: CompileReport,
    /// Explicit authoring fallback policy derived from the report.
    pub strategy: LayerStackStrategy,
    /// Compiled runtime parameter layout, present when layout compilation
    /// succeeded (including when response or coverage generation later
    /// failed).
    pub parameter_layout: Option<DirectionalParameterLayout>,
    /// Bound directional response body, present only when it compiled within
    /// the fixed response body budget.
    pub response_source: Option<String>,
    /// Bound directional coverage body, present only when it compiled within
    /// the fixed response body budget.
    pub coverage_source: Option<String>,
    /// Structural cost of the compiled layered response for [`Self::program`].
    ///
    /// This is the same accounting the runtime executes
    /// ([`LayeredTransportCost`]), and it is charged field-for-field to the
    /// `Layered*` resources of [`Self::report`]. It is a property of the
    /// lowered program, so it is present whenever the program composes a
    /// response, including when bound source generation later blocks
    /// publication; it is `None` only when lowering failed or the layered
    /// compiler rejects the program.
    pub transport_cost: Option<LayeredTransportCost>,
    /// Structured blocker when bound directional source generation failed.
    pub source_diagnostic: Option<LayerStackSourceDiagnostic>,
    /// Film evaluation mode the bound response body was generated with.
    ///
    /// Carried explicitly so a compiled artifact can prove the record, the
    /// response and the report all describe the same mode.
    pub film_spectrum: FilmSpectrum,
    /// Host-side medium capability tier this stack requires.
    ///
    /// [`MediumModel::AbsorptionOnly`] for every historical stack; a stack with
    /// any scattering medium reports [`MediumModel::SingleScatter`] so budgets
    /// and capability negotiation never compare an approximate scattering
    /// response against an absorption-only cost model.
    pub medium_model: MediumModel,
}

impl LayerStackPreview {
    /// Returns `true` when the target profile has no blocker and the bound
    /// directional sources were generated within their fixed budgets.
    #[must_use]
    pub fn target_admitted(&self) -> bool {
        matches!(self.strategy, LayerStackStrategy::KeepAuthored)
    }

    /// Diagnostics that block the target. `MissingOpticalSource` is excluded
    /// for callers inspecting a legacy source-less report, but a preview that
    /// generated sources never emits it.
    #[must_use]
    pub fn blocking_diagnostics(&self) -> Vec<&CompileReportDiagnostic> {
        self.report
            .diagnostics
            .iter()
            .filter(|diagnostic| blocking_diagnostic(diagnostic))
            .collect()
    }
}

/// Why a layer-stack authoring operation was rejected.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerStackError {
    /// A stack, graph or layer identity violates naming rules.
    InvalidIdentity {
        /// Which identity field was rejected.
        field: &'static str,
        /// Rejected value.
        value: String,
        /// Reason the value is invalid.
        reason: &'static str,
    },
    /// A numeric, schema or content-hash value is outside its declared contract.
    InvalidValue {
        /// Rejected parameter.
        parameter: LayerParameter,
        /// Specific reason with unit/color-space context where relevant.
        reason: String,
    },
    /// The value kind does not match the parameter's declared type.
    MismatchedValue {
        /// Parameter receiving the value.
        parameter: LayerParameter,
        /// Expected value kind.
        expected: &'static str,
        /// Supplied value kind.
        actual: &'static str,
    },
    /// A layer with this identity already exists.
    DuplicateLayer(String),
    /// No layer has this identity.
    UnknownLayer(String),
    /// No layer in the stack carries this [`LayerIdentity`].
    ///
    /// Reported instead of falling back to a position when the layer a
    /// reference named has been removed: the identity is retired, so the
    /// reference is dead rather than silently re-pointed.
    UnknownLayerIdentity {
        /// Retired or foreign identity.
        identity: LayerIdentity,
    },
    /// A layer index is outside the current layer order.
    InvalidIndex {
        /// Requested index.
        index: usize,
        /// Current layer count.
        len: usize,
    },
    /// A MaterialX extension element is structurally or semantically malformed.
    MalformedDocument {
        /// Specific reason.
        reason: String,
    },
    /// The document contains no `prism_layer_stack` element.
    MissingStack,
    /// The document contains more than one `prism_layer_stack` element.
    MultipleStacks {
        /// Number of stack elements found.
        count: usize,
    },
    /// The declared exterior medium is outside its physical contract.
    InvalidExteriorMedium {
        /// Specific reason, including the rejected quantity.
        reason: String,
    },
    /// An untrusted document or edit exceeded a documented resource limit.
    ///
    /// `limit` is a stable name — `max_xml_bytes` for the UTF-8 byte length,
    /// `max_layers` for the layer count, or `max_xml_depth` for the element
    /// nesting depth — and `observed`/`maximum` are expressed in that limit's
    /// unit, so a rejection is decidable without inspecting the payload.
    LimitExceeded {
        /// Stable limit name that was exceeded.
        limit: &'static str,
        /// Observed value in the limit's unit.
        observed: u64,
        /// Maximum accepted value in the limit's unit.
        maximum: u64,
    },
    /// MaterialX parsing or validation failed.
    InvalidXml(AuthoringError),
}

impl fmt::Display for LayerStackError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIdentity {
                field,
                value,
                reason,
            } => write!(formatter, "invalid {field} '{value}': {reason}"),
            Self::InvalidValue { parameter, reason } => {
                write!(formatter, "invalid {} value: {reason}", parameter.name())
            }
            Self::MismatchedValue {
                parameter,
                expected,
                actual,
            } => write!(
                formatter,
                "parameter {} expects a {expected} value, got {actual}",
                parameter.name()
            ),
            Self::DuplicateLayer(id) => write!(formatter, "duplicate layer '{id}'"),
            Self::UnknownLayer(id) => write!(formatter, "unknown layer '{id}'"),
            Self::UnknownLayerIdentity { identity } => {
                write!(formatter, "unknown layer identity {identity}")
            }
            Self::InvalidIndex { index, len } => {
                write!(
                    formatter,
                    "layer index {index} is out of range for {len} layers"
                )
            }
            Self::MalformedDocument { reason } => {
                write!(formatter, "malformed layer stack: {reason}")
            }
            Self::MissingStack => write!(formatter, "document contains no layer stack"),
            Self::MultipleStacks { count } => {
                write!(
                    formatter,
                    "document contains {count} layer stacks; expected one"
                )
            }
            Self::InvalidExteriorMedium { reason } => {
                write!(formatter, "invalid exterior medium: {reason}")
            }
            Self::LimitExceeded {
                limit,
                observed,
                maximum,
            } => write!(
                formatter,
                "layer stack limit '{limit}' exceeded: observed {observed}, maximum {maximum}"
            ),
            Self::InvalidXml(error) => write!(formatter, "invalid MaterialX document: {error}"),
        }
    }
}

impl std::error::Error for LayerStackError {}

impl From<AuthoringError> for LayerStackError {
    fn from(error: AuthoringError) -> Self {
        Self::InvalidXml(error)
    }
}

struct LoweredStack {
    program: OpticalProgram,
    substrate_node: OpticalNodeId,
    layer_nodes: Vec<LayerNodeMap>,
    sources: BTreeMap<OpticalNodeId, CompileReportSource>,
}

fn build_report(
    lowered: &LoweredStack,
    profile: &CompileReportProfile,
    fallback: Option<CompileFallback>,
    layout: &DirectionalParameterLayout,
    response: &str,
    coverage: &str,
) -> CompileReport {
    let mut request = CompileReportRequest::new(
        CompileReportInput::OpticalSources {
            program: &lowered.program,
            response: Some(Ok(Some(response))),
            coverage: Some(Ok(Some(coverage))),
            layout: Ok(Some(layout)),
        },
        profile,
    );
    request.sources = lowered.sources.clone();
    request.fallback = fallback;
    compile_report(request)
}

/// Builds a rejected preview when bound directional source generation failed.
///
/// The report carries the exact `OpticalCodegenError` as a `CodegenRejected`
/// rejection; the structured diagnostic records which production stage
/// produced it.
fn blocked_source_preview(
    lowered: LoweredStack,
    profile: &CompileReportProfile,
    replacement: Option<CompileFallback>,
    transport_cost: Option<LayeredTransportCost>,
    film_spectrum: FilmSpectrum,
    layout: Option<DirectionalParameterLayout>,
    response_source: Option<&str>,
    stage: LayerStackSourceStage,
    error: &OpticalCodegenError,
) -> LayerStackPreview {
    let build = |fallback: Option<CompileFallback>| {
        let layout_result = match &layout {
            Some(layout) => Ok(Some(layout)),
            None => Err(error),
        };
        let (response, coverage) = match stage {
            LayerStackSourceStage::ParameterLayout => (None, None),
            LayerStackSourceStage::ResponseBody => (Some(Err(error)), None),
            LayerStackSourceStage::CoverageBody => (
                response_source.map(|source| Ok(Some(source))),
                Some(Err(error)),
            ),
        };
        let mut request = CompileReportRequest::new(
            CompileReportInput::OpticalSources {
                program: &lowered.program,
                response,
                coverage,
                layout: layout_result,
            },
            profile,
        );
        request.sources = lowered.sources.clone();
        request.fallback = fallback;
        compile_report(request)
    };
    let (report, strategy) = match replacement {
        Some(fallback) => (
            build(Some(fallback.clone())),
            LayerStackStrategy::OfferReplacement(fallback),
        ),
        None => {
            let report = build(None);
            let reason = rejection_reason(&report);
            (report, LayerStackStrategy::RetainAndReject { reason })
        }
    };
    let medium_model = if lowered.program.has_scattering() {
        MediumModel::SingleScatter
    } else {
        MediumModel::AbsorptionOnly
    };
    LayerStackPreview {
        program: Some(lowered.program),
        substrate_node: Some(lowered.substrate_node),
        layer_nodes: lowered.layer_nodes,
        report,
        strategy,
        parameter_layout: layout,
        response_source: None,
        coverage_source: None,
        transport_cost,
        source_diagnostic: Some(LayerStackSourceDiagnostic::new(stage, error)),
        film_spectrum,
        medium_model,
    }
}

fn blocking_diagnostic(diagnostic: &CompileReportDiagnostic) -> bool {
    diagnostic.decision != CompileDecision::Admitted
        && diagnostic.code != CompileReportDiagnosticCode::MissingOpticalSource
}

fn has_blocking_diagnostics(report: &CompileReport) -> bool {
    report
        .diagnostics
        .iter()
        .any(|diagnostic| blocking_diagnostic(diagnostic))
}

fn rejection_reason(report: &CompileReport) -> String {
    let parts: Vec<String> = report
        .diagnostics
        .iter()
        .filter(|diagnostic| blocking_diagnostic(diagnostic))
        .map(|diagnostic| format!("{:?}: {}", diagnostic.code, diagnostic.reason))
        .collect();
    if parts.is_empty() {
        "target profile did not admit the layer stack".to_owned()
    } else {
        parts.join("; ")
    }
}

fn validate_identity(field: &'static str, value: &str) -> Result<(), LayerStackError> {
    if value.is_empty() {
        return Err(LayerStackError::InvalidIdentity {
            field,
            value: value.to_owned(),
            reason: "must not be empty",
        });
    }
    if value.len() > MAX_IDENTITY_BYTES {
        return Err(LayerStackError::InvalidIdentity {
            field,
            value: value.to_owned(),
            reason: "must be at most 96 UTF-8 bytes",
        });
    }
    let mut characters = value.chars();
    let starts_valid = characters
        .next()
        .is_some_and(|first| first.is_ascii_alphanumeric() || first == '_');
    if !starts_valid {
        return Err(LayerStackError::InvalidIdentity {
            field,
            value: value.to_owned(),
            reason: "must start with an ASCII letter, digit or '_'",
        });
    }
    if !value
        .chars()
        .all(|character| character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.'))
    {
        return Err(LayerStackError::InvalidIdentity {
            field,
            value: value.to_owned(),
            reason: "may only contain ASCII letters, digits, '_', '-' and '.'",
        });
    }
    Ok(())
}

fn validate_parameter_value(
    parameter: LayerParameter,
    value: LayerParameterValue,
) -> Result<(), LayerStackError> {
    match (parameter, value) {
        (LayerParameter::SurfaceSchema, LayerParameterValue::Schema(schema)) => {
            if schema.get() == 0 {
                return Err(LayerStackError::InvalidValue {
                    parameter,
                    reason: "schema identity 0 is reserved and rejected at optical admission"
                        .to_owned(),
                });
            }
            Ok(())
        }
        (LayerParameter::SurfaceContentHash, LayerParameterValue::ContentHash(_)) => Ok(()),
        (
            LayerParameter::InterfaceEtaA
            | LayerParameter::InterfaceEtaB
            | LayerParameter::InterfaceRoughness
            | LayerParameter::NormalVariance
            | LayerParameter::MediumThickness
            | LayerParameter::InterfaceAnisotropy
            | LayerParameter::InterfaceRotation
            | LayerParameter::FilmIor
            | LayerParameter::FilmThickness
            | LayerParameter::GlintDensity
            | LayerParameter::GlintScale
            | LayerParameter::SheenWeight
            | LayerParameter::SheenRoughness
            | LayerParameter::MediumAnisotropy,
            LayerParameterValue::Scalar(scalar),
        ) => validate_numeric(parameter, scalar),
        (LayerParameter::MediumAbsorption, LayerParameterValue::Color(color)) => {
            for (component, value) in color.into_iter().enumerate() {
                validate_numeric(parameter, value).map_err(|error| match error {
                    LayerStackError::InvalidValue { parameter, reason } => {
                        LayerStackError::InvalidValue {
                            parameter,
                            reason: format!("component {component}: {reason}"),
                        }
                    }
                    other => other,
                })?;
            }
            Ok(())
        }
        (parameter, value) => Err(LayerStackError::MismatchedValue {
            parameter,
            expected: parameter.expected_kind(),
            actual: value.kind(),
        }),
    }
}

fn validate_numeric(parameter: LayerParameter, value: f32) -> Result<(), LayerStackError> {
    let descriptor = parameter.descriptor();
    let Some(range) = descriptor.range else {
        return Ok(());
    };
    if !value.is_finite() {
        return Err(LayerStackError::InvalidValue {
            parameter,
            reason: format!(
                "must be finite, got {value} (unit {:?}, color space {:?})",
                descriptor.unit, descriptor.color_space
            ),
        });
    }
    if value < range.min || value > range.max {
        let reason = match parameter {
            LayerParameter::InterfaceEtaA | LayerParameter::InterfaceEtaB => format!(
                "must be greater than 0 and finite, got {value} (relative refractive index, unit {:?}, color space {:?})",
                descriptor.unit, descriptor.color_space
            ),
            LayerParameter::InterfaceRoughness => format!(
                "must be within [{}, {}], got {value} (GGX roughness, unit {:?}, color space {:?})",
                range.min, range.max, descriptor.unit, descriptor.color_space
            ),
            LayerParameter::NormalVariance => format!(
                "must be within [{}, {}], got {value} (geometric normal variance, unit {:?}, color space {:?})",
                range.min, range.max, descriptor.unit, descriptor.color_space
            ),
            LayerParameter::MediumAbsorption => format!(
                "must be within [{}, {}], got {value} (linear-sRGB emission/absorption color, unit {:?}, color space {:?})",
                range.min, range.max, descriptor.unit, descriptor.color_space
            ),
            LayerParameter::MediumThickness => format!(
                "must be within [{}, {}], got {value} (scene length, unit {:?}, color space {:?})",
                range.min, range.max, descriptor.unit, descriptor.color_space
            ),
            LayerParameter::InterfaceAnisotropy => format!(
                "must be within [{}, {}], got {value} (GGX anisotropy, unit {:?}, color space {:?})",
                range.min, range.max, descriptor.unit, descriptor.color_space
            ),
            LayerParameter::InterfaceRotation => format!(
                "must be within [{}, {}], got {value} (GGX anisotropy frame rotation in radians, unit {:?}, color space {:?})",
                range.min, range.max, descriptor.unit, descriptor.color_space
            ),
            LayerParameter::GlintDensity => format!(
                "must be within [{}, {}], got {value} (glint mixture density, unit {:?}, color space {:?})",
                range.min, range.max, descriptor.unit, descriptor.color_space
            ),
            LayerParameter::GlintScale => format!(
                "must be within [{}, {}], got {value} (glint sub-lobe alpha scale, unit {:?}, color space {:?})",
                range.min, range.max, descriptor.unit, descriptor.color_space
            ),
            LayerParameter::SheenWeight => format!(
                "must be within [{}, {}], got {value} (fibre lobe weight, unit {:?}, color space {:?})",
                range.min, range.max, descriptor.unit, descriptor.color_space
            ),
            LayerParameter::SheenRoughness => format!(
                "must be within [{}, {}], got {value} (Charlie fibre roughness, unit {:?}, color space {:?})",
                range.min, range.max, descriptor.unit, descriptor.color_space
            ),
            _ => format!(
                "must be within [{}, {}], got {value}",
                range.min, range.max
            ),
        };
        return Err(LayerStackError::InvalidValue { parameter, reason });
    }
    Ok(())
}

fn typed_input(name: &str, type_name: &str, raw: String) -> Result<Input, LayerStackError> {
    let value = TypedValue::from_lexical(type_name, &raw).map_err(|reason| {
        LayerStackError::MalformedDocument {
            reason: format!("input '{name}': {reason}"),
        }
    })?;
    Ok(Input {
        name: name.to_owned(),
        type_name: Some(type_name.to_owned()),
        value: Some(value),
        connection: None,
        attributes: BTreeMap::new(),
    })
}

fn read_identity(raw: &str, field: &str) -> Result<u64, LayerStackError> {
    raw.parse::<u64>()
        .map_err(|_| LayerStackError::MalformedDocument {
            reason: format!("input '{field}' must be a decimal unsigned 64-bit integer"),
        })
}

fn read_scalar(raw: &str, field: &str) -> Result<f32, LayerStackError> {
    let value = raw
        .parse::<f32>()
        .map_err(|_| LayerStackError::MalformedDocument {
            reason: format!("input '{field}' must be a finite float"),
        })?;
    if !value.is_finite() {
        return Err(LayerStackError::MalformedDocument {
            reason: format!("input '{field}' must be a finite float"),
        });
    }
    Ok(value)
}

/// Builds a [`LayerStackError::LimitExceeded`] from `usize` observations.
fn limit_exceeded(limit: &'static str, observed: usize, maximum: usize) -> LayerStackError {
    LayerStackError::LimitExceeded {
        limit,
        observed: u64::try_from(observed).unwrap_or(u64::MAX),
        maximum: u64::try_from(maximum).unwrap_or(u64::MAX),
    }
}

/// Rejects a document whose UTF-8 byte length exceeds
/// [`MAX_LAYER_STACK_XML_BYTES`].
///
/// The check reads only the borrowed length, so an untrusted payload of any
/// size is rejected in constant time before the parser copies it.
fn check_xml_bytes(xml: &str) -> Result<(), LayerStackError> {
    if xml.len() > MAX_LAYER_STACK_XML_BYTES {
        return Err(limit_exceeded(
            "max_xml_bytes",
            xml.len(),
            MAX_LAYER_STACK_XML_BYTES,
        ));
    }
    Ok(())
}

/// Measures the maximum element nesting depth of `xml` in one non-recursive
/// pass and rejects it once [`MAX_LAYER_STACK_XML_DEPTH`] is exceeded.
///
/// Comments, CDATA sections, processing instructions and markup declarations
/// are skipped as opaque spans, and a `>` inside a quoted attribute value
/// cannot end a tag, so the measured depth matches the tree the parser would
/// build for well-formed input. Malformed input may be mis-measured, which is
/// harmless: the parser rejects it immediately afterwards. The scan is
/// deliberately iterative and allocation-free — recursing here would let an
/// untrusted payload exhaust the stack before the limit could be reported.
fn scan_xml_depth(xml: &str) -> Result<usize, LayerStackError> {
    let mut index = 0usize;
    let mut depth = 0usize;
    let mut deepest = 0usize;
    while let Some(offset) = xml.get(index..).and_then(|rest| rest.find('<')) {
        let start = index + offset;
        let body = start + 1;
        let rest = &xml[body..];
        if rest.starts_with("!--") {
            index = skip_past(xml, body + 3, "-->");
            continue;
        }
        if rest.starts_with("![CDATA[") {
            index = skip_past(xml, body + 8, "]]>");
            continue;
        }
        if rest.starts_with('?') {
            index = skip_past(xml, body + 1, "?>");
            continue;
        }
        if rest.starts_with('!') {
            index = tag_end(xml, body + 1).map_or(xml.len(), |end| end + 1);
            continue;
        }
        if rest.starts_with('/') {
            depth = depth.saturating_sub(1);
            index = tag_end(xml, body + 1).map_or(xml.len(), |end| end + 1);
            continue;
        }
        let Some(end) = tag_end(xml, body) else {
            break;
        };
        index = end + 1;
        if tag_is_empty(xml, body, end) {
            continue;
        }
        depth = depth.saturating_add(1);
        if depth > deepest {
            deepest = depth;
            if deepest > MAX_LAYER_STACK_XML_DEPTH {
                return Err(limit_exceeded(
                    "max_xml_depth",
                    deepest,
                    MAX_LAYER_STACK_XML_DEPTH,
                ));
            }
        }
    }
    Ok(deepest)
}

/// Returns the byte index just past `needle`, or the input length when the
/// span is unterminated.
fn skip_past(xml: &str, from: usize, needle: &str) -> usize {
    xml.get(from..)
        .and_then(|rest| rest.find(needle))
        .map_or(xml.len(), |offset| from + offset + needle.len())
}

/// Returns the byte index of the `>` closing the tag whose body starts at
/// `from`, ignoring `>` inside quoted attribute values.
fn tag_end(xml: &str, from: usize) -> Option<usize> {
    let bytes = xml.as_bytes();
    let mut index = from;
    let mut quote = None;
    while index < bytes.len() {
        let byte = bytes[index];
        match quote {
            Some(open) if byte == open => quote = None,
            Some(_) => {}
            None if byte == b'"' || byte == b'\'' => quote = Some(byte),
            None if byte == b'>' => return Some(index),
            None => {}
        }
        index += 1;
    }
    None
}

/// Returns `true` when the tag body `from..end` ends in a self-closing `/`.
fn tag_is_empty(xml: &str, from: usize, end: usize) -> bool {
    xml.as_bytes()
        .get(from..end)
        .and_then(|body| body.iter().rev().find(|byte| !byte.is_ascii_whitespace()))
        .is_some_and(|byte| *byte == b'/')
}

/// Rejects a non-finite `interface_roughness`, `normal_variance`,
/// `interface_anisotropy` or `interface_rotation` literal with the same
/// `InvalidValue` error as the parameter API.
///
/// The MaterialX document parser rejects non-finite numeric literals while
/// parsing, before the layer stack is extracted. Pre-scanning only these two
/// optional scalar inputs keeps their validation error consistent with every
/// other layer parameter while leaving malformed input errors to the parser.
fn reject_non_finite_roughness_literal(xml: &str) -> Result<(), LayerStackError> {
    let mut rest = xml;
    while let Some(start) = rest.find('<') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('>') else {
            break;
        };
        let tag = &after[..end];
        rest = &after[end + 1..];
        if tag.starts_with("!--") || tag.starts_with('?') || tag.starts_with('/') {
            continue;
        }
        let parameter = match find_attribute(tag, "name").as_deref() {
            Some("interface_roughness") => LayerParameter::InterfaceRoughness,
            Some("normal_variance") => LayerParameter::NormalVariance,
            Some("interface_anisotropy") => LayerParameter::InterfaceAnisotropy,
            Some("interface_rotation") => LayerParameter::InterfaceRotation,
            Some("film_ior") => LayerParameter::FilmIor,
            Some("film_thickness") => LayerParameter::FilmThickness,
            Some("glint_density") => LayerParameter::GlintDensity,
            Some("glint_scale") => LayerParameter::GlintScale,
            Some("sheen_weight") => LayerParameter::SheenWeight,
            Some("sheen_roughness") => LayerParameter::SheenRoughness,
            _ => continue,
        };
        let Some(raw) = find_attribute(tag, "value") else {
            continue;
        };
        if let Ok(value) = raw.parse::<f32>() {
            if !value.is_finite() {
                return Err(LayerStackError::InvalidValue {
                    parameter,
                    reason: format!(
                        "must be finite, got {raw} (unit {:?}, color space {:?})",
                        InstanceUnit::Unitless,
                        InstanceColorSpace::NonColor
                    ),
                });
            }
        }
    }
    Ok(())
}

fn find_attribute(tag: &str, attribute: &str) -> Option<String> {
    let mut rest = tag;
    while let Some(index) = rest.find(attribute) {
        let before = &rest[..index];
        if before.is_empty()
            || before
                .chars()
                .last()
                .is_some_and(char::is_whitespace)
        {
            let after = rest[index + attribute.len()..].trim_start();
            if let Some(after) = after.strip_prefix('=') {
                let after = after.trim_start();
                if let Some(quote) = after.chars().next().filter(|c| *c == '"' || *c == '\'') {
                    let inner = &after[1..];
                    if let Some(end) = inner.find(quote) {
                        return Some(inner[..end].to_owned());
                    }
                }
            }
        }
        rest = &rest[index + attribute.len()..];
    }
    None
}

fn read_color(raw: &str, field: &str) -> Result<[f32; 3], LayerStackError> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        return Err(LayerStackError::MalformedDocument {
            reason: format!("input '{field}' must be a three-component color"),
        });
    }
    Ok([
        read_scalar(parts[0], field)?,
        read_scalar(parts[1], field)?,
        read_scalar(parts[2], field)?,
    ])
}

struct InputReader<'a> {
    inputs: BTreeMap<&'a str, &'a Input>,
    owner: &'static str,
}

impl<'a> InputReader<'a> {
    fn new(inputs: &'a [Input], owner: &'static str) -> Result<Self, LayerStackError> {
        let mut map = BTreeMap::new();
        for input in inputs {
            if map.insert(input.name.as_str(), input).is_some() {
                return Err(LayerStackError::MalformedDocument {
                    reason: format!("duplicate input '{}' on {owner}", input.name),
                });
            }
            if input.connection.is_some() {
                return Err(LayerStackError::MalformedDocument {
                    reason: format!(
                        "input '{}' on {owner} must be a literal value, not a connection",
                        input.name
                    ),
                });
            }
            if !input.attributes.is_empty() {
                return Err(LayerStackError::MalformedDocument {
                    reason: format!(
                        "input '{}' on {owner} has unsupported attributes",
                        input.name
                    ),
                });
            }
        }
        Ok(Self { inputs: map, owner })
    }

    fn take(&mut self, name: &str, expected_type: &str) -> Result<&'a str, LayerStackError> {
        let input = self
            .inputs
            .remove(name)
            .ok_or_else(|| LayerStackError::MalformedDocument {
                reason: format!("missing input '{name}' on {}", self.owner),
            })?;
        if input.type_name.as_deref() != Some(expected_type) {
            return Err(LayerStackError::MalformedDocument {
                reason: format!(
                    "input '{name}' on {} must declare type '{expected_type}'",
                    self.owner
                ),
            });
        }
        let value = input
            .value
            .as_ref()
            .ok_or_else(|| LayerStackError::MalformedDocument {
                reason: format!("input '{name}' on {} has no value", self.owner),
            })?;
        if value.type_name != expected_type {
            return Err(LayerStackError::MalformedDocument {
                reason: format!(
                    "input '{name}' on {} has value type '{}' instead of '{expected_type}'",
                    self.owner, value.type_name
                ),
            });
        }
        Ok(value.value.as_str())
    }

    fn take_optional(
        &mut self,
        name: &str,
        expected_type: &str,
    ) -> Result<Option<&'a str>, LayerStackError> {
        if !self.inputs.contains_key(name) {
            return Ok(None);
        }
        self.take(name, expected_type).map(Some)
    }

    fn finish(&self) -> Result<(), LayerStackError> {
        if let Some((name, _)) = self.inputs.iter().next() {
            return Err(LayerStackError::MalformedDocument {
                reason: format!("unknown input '{name}' on {}", self.owner),
            });
        }
        Ok(())
    }
}
