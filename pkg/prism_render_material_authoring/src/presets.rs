//! AAA film-production material presets built from the layered authoring model.
//!
//! A preset is not a second material representation: [`MaterialPreset::build`]
//! returns an ordinary [`LayerStack`] assembled only through the public
//! authoring API, so every preset is editable, serialisable, previewable and
//! undoable exactly like a hand-authored stack. The preset layer adds three
//! things on top of [`LayerStack`]:
//!
//! * A stable, human-readable catalogue: [`MaterialPreset::ALL`],
//!   [`MaterialPreset::name`] (the tag used by editor action keys and by
//!   documents) and [`MaterialPreset::description`].
//! * A physical gate, [`MaterialPreset::check`], that re-derives the absolute
//!   interface chain, re-runs the energy bounds of every film, and reconstructs
//!   the absolute [`MediumStack`] so a preset cannot ship with an index chain
//!   that only looks plausible.
//! * A machine-checkable [`PresetReport`] describing which advanced features
//!   the lowered program actually carries: film, glint, anisotropy and normal
//!   variance interfaces, plus the layered transport cost.
//!
//! The report is deliberately derived from the *lowered* [`OpticalProgram`]
//! metadata rather than from the authored parameters, so a preset that sets a
//! parameter the lowering path silently drops is a test failure instead of a
//! documentation bug.
//!
//! [`MediumStack`]: prism_render_material::medium_stack::MediumStack
//! [`OpticalProgram`]: prism_render_material::OpticalProgram

use prism_render_material::medium_stack::MediumStack;
use prism_render_material::spectral::FilmSpectrum;
use prism_render_material::{
    film_reflectance, film_transmittance, ClosureSchemaId, ExteriorMedium, OpticalBudget,
};
use prism_render_shading::layered::LayeredTransportCost;

use crate::compile_report::{CompileCapability, CompileReportProfile};
use crate::layer_stack::{
    LayerParameter, LayerParameterValue, LayerStack, LayerStackError, LayerSpec, SurfaceIdentity,
    MAX_LAYER_STACK_LAYERS,
};

/// Terminal closure schema every preset layer surface uses.
///
/// The presets are about layered structure, not about terminal closure variety,
/// so they share one schema that the reference test profile admits.
const PRESET_SCHEMA: u64 = 4;

/// Graph name every preset stack is authored in.
const PRESET_GRAPH: &str = "material";

/// Stable tag of the compile target used by [`preset_profile`].
const PRESET_TARGET: &str = "preset/aaa-layered";

/// Relative tolerance used to decide whether two authored indices denote the
/// same absolute index.
///
/// This mirrors the `LayerStack`/`MediumStack` bridge: a relative tolerance
/// scaled by the reference magnitude, so an agreed tolerance holds at every
/// index magnitude instead of only near vacuum.
const IOR_TOLERANCE: f32 = 1.0e-4;

/// Largest absolute index a preset may author.
///
/// Real dielectric and metal indices stay far below this; the bound exists so a
/// typo in a preset table is a rejection instead of a silently absurd stack.
const MAX_PRESET_IOR: f32 = 8.0;

/// Incident direction cosines the energy invariant samples.
///
/// The film model is evaluated at normal incidence and three increasing grazing
/// angles, which is exactly where a badly scaled film turns degenerate.
const ENERGY_COSINES: [f32; 4] = [1.0, 0.6, 0.35, 0.15];

/// One AAA material preset.
///
/// The tags returned by [`Self::name`] are stable: they appear in editor action
/// keys (`material:preset:{tag}`) and in preset manifests, so renaming one is a
/// breaking change to the authoring surface.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum MaterialPreset {
    /// Automotive clearcoat over a pigmented base coat with metallic flakes.
    AutomotivePaint,
    /// Lacquered brushed metal with two anisotropic brush passes.
    BrushedMetal,
    /// Etched glass body with an absorbing exterior boundary layer.
    FrostedGlass,
    /// High-flake-strength variant of [`Self::AutomotivePaint`].
    CarPaintFlakes,
    /// Layered skin approximation with a sebum film and buried absorption.
    SkinLike,
    /// Fresh and wind-packed snow with glint and strong normal variance.
    Snow,
}

impl MaterialPreset {
    /// Every preset, in catalogue order.
    pub const ALL: [Self; 6] = [
        Self::AutomotivePaint,
        Self::BrushedMetal,
        Self::FrostedGlass,
        Self::CarPaintFlakes,
        Self::SkinLike,
        Self::Snow,
    ];

    /// Stable lowercase snake-case tag.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::AutomotivePaint => "automotive_paint",
            Self::BrushedMetal => "brushed_metal",
            Self::FrostedGlass => "frosted_glass",
            Self::CarPaintFlakes => "car_paint_flakes",
            Self::SkinLike => "skin_like",
            Self::Snow => "snow",
        }
    }

    /// One sentence describing the physical construction of the preset.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::AutomotivePaint => {
                "清漆(含硬质纳米薄膜) + 色漆(金属片 glint) + 干涉效应色浆层，底面为铝基材"
            }
            Self::BrushedMetal => {
                "保护清漆 + 两道各向异性拉丝层(旋转 0.55 rad，粗糙度 0.62→0.34 阶梯)，底面为钢基材"
            }
            Self::FrostedGlass => {
                "雾化表面层 + 高吸收玻璃体(5 mm)，外部为带吸收与厚度的雾状边界介质"
            }
            Self::CarPaintFlakes => {
                "AutomotivePaint 的高闪强度变体：金属片密度 0.72、尺度 0.22，干涉薄膜 520 nm"
            }
            Self::SkinLike => {
                "皮脂薄膜 + 角质层 + 表皮 + 真皮四层，靠高吸收与法线方差近似次表面输运"
            }
            Self::Snow => {
                "新雪(粗糙度 0.92、法线方差 0.55、雪晶 glint) 覆盖风压密实层，底面为埋藏冰"
            }
        }
    }

    /// Builds the preset's validated layer stack.
    ///
    /// # Errors
    ///
    /// Returns [`LayerStackError`] when any authored parameter leaves its
    /// descriptor range (for example a non-finite index or a negative
    /// thickness). Presets are constants, so a failure here means the preset
    /// table itself is invalid.
    pub fn build(self) -> Result<LayerStack, LayerStackError> {
        self.build_with(&PresetOverrides::default())
    }

    /// Builds the preset with per-call overrides applied to the topmost layer.
    ///
    /// The overrides exist so callers (and the rejection tests) can push a
    /// single interface out of range without duplicating a preset table. The
    /// override never bypasses validation: an overridden value is still
    /// rejected by [`LayerSpec::new`] or by the parameter setters, which is
    /// what makes "an illegal preset parameter is refused" testable.
    ///
    /// # Errors
    ///
    /// Returns [`LayerStackError`] when the overridden (or base) parameters are
    /// invalid.
    pub fn build_with(self, overrides: &PresetOverrides) -> Result<LayerStack, LayerStackError> {
        self.definition().instantiate(overrides)
    }

    /// Runs the physical invariant battery over the preset's own stack.
    ///
    /// # Errors
    ///
    /// Returns [`PresetError::Stack`] when the preset cannot be built at all and
    /// [`PresetError::Invariant`] naming the first violated invariant, together
    /// with a human-readable measurement of what was found.
    pub fn check(self) -> Result<PresetReport, PresetError> {
        let stack = self.build().map_err(PresetError::Stack)?;
        check_layer_stack(self, &stack)
    }

    /// Resolved definition of the preset: its layer table plus the stack-level
    /// declarations that belong to it.
    const fn definition(self) -> PresetDefinition {
        match self {
            Self::AutomotivePaint => PresetDefinition {
                name: "automotive_paint",
                layers: &AUTOMOTIVE_PAINT,
                substrate_hash: AUTOMOTIVE_SUBSTRATE,
                exterior: None,
                film_spectrum: FilmSpectrum::Spectral,
            },
            Self::BrushedMetal => PresetDefinition {
                name: "brushed_metal",
                layers: &BRUSHED_METAL,
                substrate_hash: BRUSHED_METAL_SUBSTRATE,
                exterior: None,
                film_spectrum: FilmSpectrum::ThreeChannel,
            },
            Self::FrostedGlass => PresetDefinition {
                name: "frosted_glass",
                layers: &FROSTED_GLASS,
                substrate_hash: GLASS_SUBSTRATE,
                exterior: Some(FROSTED_GLASS_EXTERIOR),
                film_spectrum: FilmSpectrum::ThreeChannel,
            },
            Self::CarPaintFlakes => PresetDefinition {
                name: "car_paint_flakes",
                layers: &CAR_PAINT_FLAKES,
                substrate_hash: AUTOMOTIVE_SUBSTRATE,
                exterior: None,
                film_spectrum: FilmSpectrum::Spectral,
            },
            Self::SkinLike => PresetDefinition {
                name: "skin_like",
                layers: &SKIN_LIKE,
                substrate_hash: SKIN_SUBSTRATE,
                exterior: None,
                film_spectrum: FilmSpectrum::ThreeChannel,
            },
            Self::Snow => PresetDefinition {
                name: "snow",
                layers: &SNOW,
                substrate_hash: SNOW_SUBSTRATE,
                exterior: None,
                film_spectrum: FilmSpectrum::ThreeChannel,
            },
        }
    }
}

impl core::fmt::Display for MaterialPreset {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Per-call overrides for [`MaterialPreset::build_with`].
///
/// Only the topmost interface is overridable: that is the one interface every
/// preset authors explicitly, so it is enough to drive the rejection tests
/// without inventing a second preset representation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PresetOverrides {
    /// Replacement incident index of the topmost interface.
    pub top_eta_a: Option<f32>,
    /// Replacement roughness of the topmost interface.
    pub top_roughness: Option<f32>,
    /// Replacement medium absorption of the topmost layer.
    pub top_absorption: Option<[f32; 3]>,
    /// Replacement medium thickness (metres) of the topmost layer.
    pub top_thickness: Option<f32>,
}

/// One authored layer of a preset.
///
/// The blueprint is the whole preset table: [`PresetDefinition::instantiate`]
/// turns it into a layer stack through the public authoring API, so the table
/// stays declarative and the construction path stays single.
#[derive(Clone, Copy, Debug)]
struct LayerBlueprint {
    /// Stable layer identity within the preset stack.
    id: &'static str,
    /// Dimensionless index of the medium above the interface.
    eta_a: f32,
    /// Dimensionless index of the medium below the interface.
    eta_b: f32,
    /// GGX interface roughness in `[0, 1]`.
    roughness: f32,
    /// Geometric normal variance in `[0, 1]`.
    normal_variance: f32,
    /// GGX anisotropy in `[0, 1]`; `0` keeps the isotropic lobe.
    anisotropy: f32,
    /// Anisotropy frame rotation in radians.
    rotation: f32,
    /// Thin-film index; only meaningful together with a positive thickness.
    film_ior: f32,
    /// Thin-film thickness in nanometres; `0` authors no film.
    film_thickness_nm: f32,
    /// Glint density in `[0, 1]`; `0` disables the two-scale lobe.
    glint_density: f32,
    /// Glint scale in `[0.01, 1]`.
    glint_scale: f32,
    /// Volumetric absorption of this layer, per channel.
    absorption: [f32; 3],
    /// Volumetric thickness of this layer, in metres.
    thickness: f32,
    /// Distinct surface content hash so every layer owns its own closure.
    content_hash: u64,
}

/// A resolved preset: the layer table plus the stack-level declarations.
#[derive(Clone, Copy, Debug)]
struct PresetDefinition {
    /// Stack name written into the document.
    name: &'static str,
    /// Layers in top-to-bottom order; the last one owns the far interface.
    layers: &'static [LayerBlueprint],
    /// Substrate surface below the bottom interface.
    substrate_hash: u64,
    /// Declared exterior medium as `(ior, absorption, thickness)`; `None` is the
    /// implicit vacuum.
    exterior: Option<(f32, [f32; 3], f32)>,
    /// Film evaluation mode of the whole stack.
    film_spectrum: FilmSpectrum,
}

impl PresetDefinition {
    /// Instantiates the stack through the public authoring API.
    fn instantiate(self, overrides: &PresetOverrides) -> Result<LayerStack, LayerStackError> {
        let substrate = SurfaceIdentity::new(ClosureSchemaId::new(PRESET_SCHEMA), self.substrate_hash)?;
        let mut stack = LayerStack::new(self.name, PRESET_GRAPH, substrate)?;
        if let Some((ior, absorption, thickness)) = self.exterior {
            stack.set_exterior(ior, absorption, thickness)?;
        }
        stack.set_film_spectrum(self.film_spectrum);
        for (index, authored) in self.layers.iter().enumerate() {
            let mut layer = *authored;
            if index == 0 {
                overrides.apply(&mut layer);
            }
            let surface = SurfaceIdentity::new(
                ClosureSchemaId::new(PRESET_SCHEMA),
                layer.content_hash,
            )?;
            let spec = LayerSpec::new(
                layer.id,
                surface,
                layer.eta_a,
                layer.eta_b,
                layer.absorption,
                layer.thickness,
            )?;
            stack.add_bottom_layer(spec)?;
            write_parameter(&mut stack, &layer, LayerParameter::InterfaceRoughness, layer.roughness)?;
            write_parameter(
                &mut stack,
                &layer,
                LayerParameter::NormalVariance,
                layer.normal_variance,
            )?;
            write_parameter(
                &mut stack,
                &layer,
                LayerParameter::InterfaceAnisotropy,
                layer.anisotropy,
            )?;
            write_parameter(
                &mut stack,
                &layer,
                LayerParameter::InterfaceRotation,
                layer.rotation,
            )?;
            write_parameter(&mut stack, &layer, LayerParameter::FilmIor, layer.film_ior)?;
            write_parameter(
                &mut stack,
                &layer,
                LayerParameter::FilmThickness,
                layer.film_thickness_nm,
            )?;
            write_parameter(
                &mut stack,
                &layer,
                LayerParameter::GlintDensity,
                layer.glint_density,
            )?;
            write_parameter(&mut stack, &layer, LayerParameter::GlintScale, layer.glint_scale)?;
        }
        Ok(stack)
    }
}

impl PresetOverrides {
    /// Applies every configured override to one blueprint.
    fn apply(self, layer: &mut LayerBlueprint) {
        if let Some(value) = self.top_eta_a {
            layer.eta_a = value;
        }
        if let Some(value) = self.top_roughness {
            layer.roughness = value;
        }
        if let Some(value) = self.top_absorption {
            layer.absorption = value;
        }
        if let Some(value) = self.top_thickness {
            layer.thickness = value;
        }
    }
}

/// Writes one scalar parameter through the stack's validating setter.
fn write_parameter(
    stack: &mut LayerStack,
    blueprint: &LayerBlueprint,
    parameter: LayerParameter,
    value: f32,
) -> Result<(), LayerStackError> {
    stack.set_parameter(
        blueprint.id,
        parameter,
        LayerParameterValue::Scalar(value),
    )
}

/// One physical invariant a preset must satisfy.
///
/// The names are stable and surfaced in [`PresetError::Invariant`], so a failing
/// preset reports *which* production rule broke, not just that something did.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum PresetInvariant {
    /// The stack owns at least two layers and stays inside the layer bound.
    LayerCount,
    /// Every interface continues the absolute index chain of its neighbours.
    InterfaceChain,
    /// Every authored index is finite, positive and physically plausible.
    IndexMagnitude,
    /// Absorption and thickness are finite and non-negative.
    MediumNonNegative,
    /// Roughness, variance, anisotropy, rotation and glint stay in range.
    ParameterRange,
    /// A film is only authored on an interface, with an in-range index.
    FilmPlacement,
    /// Reflectance and transmittance stay inside `[0, 1]` at every sample.
    InterfaceEnergy,
    /// The absolute `MediumStack` reconstruction agrees with the layer stack.
    MediumRoundTrip,
}

impl PresetInvariant {
    /// Every invariant [`MaterialPreset::check`] evaluates, in evaluation order.
    pub const ALL: [Self; 8] = [
        Self::LayerCount,
        Self::InterfaceChain,
        Self::IndexMagnitude,
        Self::MediumNonNegative,
        Self::ParameterRange,
        Self::FilmPlacement,
        Self::InterfaceEnergy,
        Self::MediumRoundTrip,
    ];

    /// Stable tag of the invariant.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::LayerCount => "layer_count",
            Self::InterfaceChain => "interface_chain",
            Self::IndexMagnitude => "index_magnitude",
            Self::MediumNonNegative => "medium_non_negative",
            Self::ParameterRange => "parameter_range",
            Self::FilmPlacement => "film_placement",
            Self::InterfaceEnergy => "interface_energy",
            Self::MediumRoundTrip => "medium_round_trip",
        }
    }
}

/// Machine-checkable report of one preset's physical construction.
///
/// The interface counts are read from the lowered optical program, so they prove
/// the preset really exercises film, glint, anisotropy and normal variance
/// rather than merely storing the parameters.
#[derive(Clone, Debug)]
pub struct PresetReport {
    /// Preset the report was produced for.
    pub preset: MaterialPreset,
    /// Stable preset tag.
    pub tag: &'static str,
    /// Number of authored layers, including the far-interface marker.
    pub layer_count: usize,
    /// Number of interfaces the stack owns, one per layer.
    pub interface_count: usize,
    /// Interfaces that lowered a thin film.
    pub film_interfaces: usize,
    /// Interfaces that lowered a two-scale glint lobe.
    pub glint_interfaces: usize,
    /// Interfaces that lowered an anisotropic GGX frame.
    pub anisotropic_interfaces: usize,
    /// Interfaces that lowered a non-zero geometric normal variance.
    pub normal_variance_interfaces: usize,
    /// Declared exterior medium as `(ior, absorption, thickness)`.
    pub exterior: Option<(f32, [f32; 3], f32)>,
    /// Film evaluation mode of the stack.
    pub film_spectrum: FilmSpectrum,
    /// Layered transport cost of the lowered program, when it lowered.
    pub transport_cost: Option<LayeredTransportCost>,
    /// Whether the reference target profile admits the stack.
    pub target_admitted: bool,
    /// Invariants that actually ran and passed, in evaluation order.
    pub invariants: Vec<PresetInvariant>,
}

impl PresetReport {
    /// Whether any interface carries a thin film.
    #[must_use]
    pub const fn has_film(&self) -> bool {
        self.film_interfaces > 0
    }

    /// Whether any interface carries a glint lobe.
    #[must_use]
    pub const fn has_glint(&self) -> bool {
        self.glint_interfaces > 0
    }

    /// Whether any interface carries a non-isotropic frame.
    #[must_use]
    pub const fn has_anisotropy(&self) -> bool {
        self.anisotropic_interfaces > 0
    }

    /// Whether any interface carries a non-zero normal variance.
    #[must_use]
    pub const fn has_normal_variance(&self) -> bool {
        self.normal_variance_interfaces > 0
    }
}

/// Why a preset failed to build or to satisfy its physical invariants.
#[derive(Clone, Debug)]
pub enum PresetError {
    /// The preset's own parameters are not a valid layer stack.
    Stack(LayerStackError),
    /// A named physical invariant rejected the built stack.
    Invariant {
        /// Invariant that rejected the preset.
        invariant: PresetInvariant,
        /// Measured detail of the violation.
        detail: String,
    },
    /// The preset lowered to no program, so no report can be derived.
    Lowering(String),
}

impl core::fmt::Display for PresetError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Stack(error) => write!(formatter, "preset parameters are invalid: {error}"),
            Self::Invariant { invariant, detail } => {
                write!(formatter, "preset invariant '{}' failed: {detail}", invariant.name())
            }
            Self::Lowering(reason) => write!(formatter, "preset did not lower: {reason}"),
        }
    }
}

impl std::error::Error for PresetError {}

impl From<LayerStackError> for PresetError {
    fn from(error: LayerStackError) -> Self {
        Self::Stack(error)
    }
}

impl From<PresetError> for String {
    fn from(error: PresetError) -> Self {
        error.to_string()
    }
}

impl LayerStack {
    /// Builds a validated stack from a built-in AAA preset.
    ///
    /// This is the ergonomic spelling of [`MaterialPreset::build`]; the preset
    /// owns the table and the construction path, so there is exactly one.
    ///
    /// # Errors
    ///
    /// Returns [`LayerStackError`] when the preset's parameters are invalid.
    pub fn from_preset(preset: MaterialPreset) -> Result<Self, LayerStackError> {
        preset.build()
    }
}

/// Compile target profile that admits every preset stack.
///
/// The profile is deliberately explicit (capabilities and terminal schemas are
/// fail-closed in [`CompileReportProfile`]), so [`MaterialPreset::check`]
/// exercises the same admission path production uses instead of a permissive
/// shortcut.
#[must_use]
pub fn preset_profile() -> CompileReportProfile {
    let mut profile = CompileReportProfile::new(PRESET_TARGET, OpticalBudget::default());
    profile.capabilities = [
        CompileCapability::StaticOpticalProgram,
        CompileCapability::OrderedLayer,
        CompileCapability::RuntimeOpticalParameters,
    ]
    .into_iter()
    .collect();
    profile.schemas = [ClosureSchemaId::new(PRESET_SCHEMA)].into_iter().collect();
    profile
}

/// Result of the invariant battery: the count and the invariants that passed.
struct InvariantOutcome {
    /// Interfaces the stack owns.
    interface_count: usize,
    /// Invariants that ran and passed.
    checked: Vec<PresetInvariant>,
}

/// Runs every preset invariant over an arbitrary layer stack and reports what
/// the lowered program actually carries.
///
/// This is the entry point for stacks that did not come straight from
/// [`MaterialPreset::build`]: a stack loaded from XML, a round-tripped preset, or
/// a preset the user has since edited in the workbench. `preset` only supplies
/// the catalogue identity and the human-readable name in errors; every
/// measurement is taken from `stack`.
///
/// # Errors
///
/// Returns [`PresetError::Invariant`] naming the first violated invariant, or
/// [`PresetError::Lowering`] when the stack lowers to no program at all.
pub fn check_layer_stack(
    preset: MaterialPreset,
    stack: &LayerStack,
) -> Result<PresetReport, PresetError> {
    let preview = stack.preview(&preset_profile());
    let checks = run_invariants(stack)?;
    let program = preview.program.as_ref().ok_or_else(|| {
        PresetError::Lowering(format!(
            "preset '{}' did not lower to a program",
            preset.name()
        ))
    })?;
    let film_interfaces = program
        .nodes()
        .iter()
        .filter(|node| program.interface_film(node.id).is_some())
        .count();
    let glint_interfaces = program
        .nodes()
        .iter()
        .filter(|node| program.interface_glint(node.id).is_some())
        .count();
    let anisotropic_interfaces = program
        .nodes()
        .iter()
        .filter(|node| program.interface_anisotropy(node.id).is_some())
        .count();
    let normal_variance_interfaces = program
        .nodes()
        .iter()
        .filter(|node| program.interface_normal_variance(node.id) != 0.0)
        .count();
    Ok(PresetReport {
        preset,
        tag: preset.name(),
        layer_count: stack.layer_count(),
        interface_count: checks.interface_count,
        film_interfaces,
        glint_interfaces,
        anisotropic_interfaces,
        normal_variance_interfaces,
        exterior: stack
            .exterior_medium()
            .map(|medium| (medium.ior(), medium.absorption(), medium.thickness())),
        film_spectrum: stack.film_spectrum(),
        transport_cost: preview.transport_cost.clone(),
        target_admitted: preview.target_admitted(),
        invariants: checks.checked,
    })
}

/// Version of [`preset_manifest`]'s textual catalogue.
///
/// The manifest is an *external* contract: tools and asset pipelines read it to
/// enumerate the catalogue and to migrate documents that reference preset tags.
/// Any change to the line grammar, the header keys or the meaning of `layers`
/// must bump this number, because [`parse_preset_manifest`] refuses a version it
/// was not written for rather than guessing at a migration.
pub const PRESET_MANIFEST_VERSION: u32 = 1;

/// First token of the manifest header line.
pub const PRESET_MANIFEST_MAGIC: &str = "prism_presets";

/// One catalogue entry as written by [`preset_manifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PresetManifestEntry {
    /// Stable preset tag, comparable with [`MaterialPreset::name`].
    pub tag: String,
    /// Number of authored layers in the built stack.
    pub layers: usize,
}

/// Why a manifest text could not be read or did not match the live catalogue.
#[derive(Clone, Debug)]
pub enum PresetManifestError {
    /// The first line is missing or is not `prism_presets version=N count=M`.
    MalformedHeader,
    /// The header carries a version this binary does not implement.
    UnsupportedVersion {
        /// Version found in the header.
        found: u32,
        /// Version this binary implements.
        supported: u32,
    },
    /// The header's `count` disagrees with the number of entry lines.
    CountMismatch {
        /// Count declared by the header.
        declared: usize,
        /// Entries actually present.
        actual: usize,
    },
    /// A line is not `preset <tag> layers=<n>` with a non-negative count.
    MalformedLine {
        /// One-based line number.
        line: usize,
    },
    /// The same tag appears twice.
    DuplicatePreset {
        /// Duplicated tag.
        tag: String,
    },
    /// The tag is not in this binary's catalogue.
    UnknownPreset {
        /// Unknown tag.
        tag: String,
    },
    /// The declared layer count disagrees with the built stack.
    LayerCountMismatch {
        /// Preset tag.
        tag: String,
        /// Count declared by the manifest.
        declared: usize,
        /// Count produced by [`MaterialPreset::build`].
        actual: usize,
    },
    /// The manifest lists the catalogue in a different order.
    OrderMismatch {
        /// One-based position that first disagreed.
        position: usize,
        /// Tag found at that position.
        found: String,
        /// Tag the catalogue has at that position.
        expected: String,
    },
    /// Building a preset failed while checking the manifest against the catalogue.
    Preset(PresetError),
}

impl core::fmt::Display for PresetManifestError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::MalformedHeader => write!(
                formatter,
                "preset manifest header must be '{PRESET_MANIFEST_MAGIC} version=N count=M'"
            ),
            Self::UnsupportedVersion { found, supported } => write!(
                formatter,
                "preset manifest version {found} is not supported (this build implements                  {supported})"
            ),
            Self::CountMismatch { declared, actual } => write!(
                formatter,
                "preset manifest declares {declared} presets but lists {actual}"
            ),
            Self::MalformedLine { line } => {
                write!(formatter, "preset manifest line {line} is malformed")
            }
            Self::DuplicatePreset { tag } => {
                write!(formatter, "preset '{tag}' appears more than once")
            }
            Self::UnknownPreset { tag } => {
                write!(formatter, "preset '{tag}' is not in this build's catalogue")
            }
            Self::LayerCountMismatch {
                tag,
                declared,
                actual,
            } => write!(
                formatter,
                "preset '{tag}' declares {declared} layers but builds {actual}"
            ),
            Self::OrderMismatch {
                position,
                found,
                expected,
            } => write!(
                formatter,
                "preset manifest entry {position} is '{found}' but the catalogue has '{expected}'"
            ),
            Self::Preset(error) => write!(formatter, "preset manifest check failed: {error}"),
        }
    }
}

impl std::error::Error for PresetManifestError {}

impl From<PresetError> for PresetManifestError {
    fn from(error: PresetError) -> Self {
        Self::Preset(error)
    }
}

/// Resolves a preset from its stable tag.
///
/// Tags are the external identity (editor action keys, manifest lines, saved
/// documents), so a lookup by tag must be total and exact: an unknown tag is
/// `None`, never a nearest match.
#[must_use]
pub fn preset_from_tag(tag: &str) -> Option<MaterialPreset> {
    MaterialPreset::ALL
        .iter()
        .copied()
        .find(|preset| preset.name() == tag)
}

/// Writes the catalogue as a deterministic, external-tool readable manifest.
///
/// # Errors
///
/// Returns [`PresetError`] when a built-in preset fails to build, which means the
/// preset table itself is broken.
pub fn preset_manifest() -> Result<String, PresetError> {
    let mut text = format!(
        "{PRESET_MANIFEST_MAGIC} version={PRESET_MANIFEST_VERSION} count={}\n",
        MaterialPreset::ALL.len()
    );
    for preset in MaterialPreset::ALL {
        let stack = preset.build()?;
        text.push_str(&format!(
            "preset {} layers={}\n",
            preset.name(),
            stack.layer_count()
        ));
    }
    Ok(text)
}

/// Reads a manifest without consulting the catalogue.
///
/// This is the pure syntax step: it rejects a wrong version, a wrong count, a
/// malformed line or a duplicate tag, and returns the entries in file order. Use
/// [`check_preset_manifest`] to prove the text still describes *this* build.
///
/// # Errors
///
/// Returns [`PresetManifestError`] for any syntax or version problem.
pub fn parse_preset_manifest(text: &str) -> Result<Vec<PresetManifestEntry>, PresetManifestError> {
    let mut lines = text.lines();
    let header = lines.next().ok_or(PresetManifestError::MalformedHeader)?;
    let mut fields = header.split_whitespace();
    if fields.next() != Some(PRESET_MANIFEST_MAGIC) {
        return Err(PresetManifestError::MalformedHeader);
    }
    let version = parse_manifest_field(fields.next(), "version")
        .ok_or(PresetManifestError::MalformedHeader)?;
    let declared = parse_manifest_field(fields.next(), "count")
        .ok_or(PresetManifestError::MalformedHeader)?;
    if fields.next().is_some() {
        return Err(PresetManifestError::MalformedHeader);
    }
    if version != PRESET_MANIFEST_VERSION {
        return Err(PresetManifestError::UnsupportedVersion {
            found: version,
            supported: PRESET_MANIFEST_VERSION,
        });
    }
    let mut entries: Vec<PresetManifestEntry> = Vec::new();
    for (index, line) in lines.enumerate() {
        let number = index + 2;
        if line.trim().is_empty() {
            continue;
        }
        let mut fields = line.split_whitespace();
        if fields.next() != Some("preset") {
            return Err(PresetManifestError::MalformedLine { line: number });
        }
        let tag = fields
            .next()
            .ok_or(PresetManifestError::MalformedLine { line: number })?;
        let layers = parse_manifest_field(fields.next(), "layers")
            .ok_or(PresetManifestError::MalformedLine { line: number })?;
        if fields.next().is_some() {
            return Err(PresetManifestError::MalformedLine { line: number });
        }
        if entries.iter().any(|entry| entry.tag == tag) {
            return Err(PresetManifestError::DuplicatePreset {
                tag: tag.to_owned(),
            });
        }
        entries.push(PresetManifestEntry {
            tag: tag.to_owned(),
            layers,
        });
    }
    if declared != entries.len() {
        return Err(PresetManifestError::CountMismatch {
            declared,
            actual: entries.len(),
        });
    }
    Ok(entries)
}

/// Proves a manifest still describes this build: same tags, same order, same
/// layer counts as freshly built presets.
///
/// A manifest is a snapshot of a catalogue that keeps growing, so the check is
/// deliberately strict. Adding a preset requires regenerating the manifest
/// (the layer counts and the `count` field both change), and that is the point:
/// silent divergence between shipped presets and the external list is exactly the
/// failure this gate exists to prevent.
///
/// # Errors
///
/// Returns [`PresetManifestError`] for a syntax problem, an unknown tag, a
/// different order, or a layer count that no longer matches.
pub fn check_preset_manifest(text: &str) -> Result<Vec<PresetManifestEntry>, PresetManifestError> {
    let entries = parse_preset_manifest(text)?;
    for (position, (entry, preset)) in entries
        .iter()
        .zip(MaterialPreset::ALL.iter().copied())
        .enumerate()
    {
        if entry.tag != preset.name() {
            return Err(PresetManifestError::OrderMismatch {
                position: position + 1,
                found: entry.tag.clone(),
                expected: preset.name().to_owned(),
            });
        }
        let actual = preset.build().map_err(PresetError::Stack)?.layer_count();
        if entry.layers != actual {
            return Err(PresetManifestError::LayerCountMismatch {
                tag: entry.tag.clone(),
                declared: entry.layers,
                actual,
            });
        }
    }
    if entries.len() != MaterialPreset::ALL.len() {
        return Err(PresetManifestError::CountMismatch {
            declared: entries.len(),
            actual: MaterialPreset::ALL.len(),
        });
    }
    Ok(entries)
}

/// Reads `<key>=<value>` as a `u32`/`usize`, rejecting every other shape.
///
/// The caller supplies the error because the same grammar appears in the header
/// and in the entry lines, which report different line-shaped failures.
fn parse_manifest_field<T: std::str::FromStr>(field: Option<&str>, key: &str) -> Option<T> {
    let prefix = format!("{key}=");
    field.and_then(|field| field.strip_prefix(&prefix))?.parse().ok()
}

/// Runs every invariant, returning the first violation instead of a partial pass.
fn run_invariants(stack: &LayerStack) -> Result<InvariantOutcome, PresetError> {
    let mut checked = Vec::with_capacity(PresetInvariant::ALL.len());
    check_layer_count(stack)?;
    checked.push(PresetInvariant::LayerCount);
    let exterior_ior = stack.exterior_medium().unwrap_or(ExteriorMedium::VACUUM).ior();
    check_interface_chain(stack, exterior_ior)?;
    checked.push(PresetInvariant::InterfaceChain);
    check_index_magnitude(stack)?;
    checked.push(PresetInvariant::IndexMagnitude);
    check_medium_non_negative(stack)?;
    checked.push(PresetInvariant::MediumNonNegative);
    check_parameter_range(stack)?;
    checked.push(PresetInvariant::ParameterRange);
    check_film_placement(stack)?;
    checked.push(PresetInvariant::FilmPlacement);
    check_interface_energy(stack)?;
    checked.push(PresetInvariant::InterfaceEnergy);
    let interface_count = check_medium_round_trip(stack, exterior_ior)?;
    checked.push(PresetInvariant::MediumRoundTrip);
    Ok(InvariantOutcome {
        interface_count,
        checked,
    })
}

/// Rejects stacks with fewer than two layers or beyond the layer bound.
fn check_layer_count(stack: &LayerStack) -> Result<(), PresetError> {
    let count = stack.layer_count();
    if count < 2 {
        return Err(violation(
            PresetInvariant::LayerCount,
            format!("a preset must author at least two layers, found {count}"),
        ));
    }
    if count > MAX_LAYER_STACK_LAYERS {
        return Err(violation(
            PresetInvariant::LayerCount,
            format!("{count} layers exceeds the bound {MAX_LAYER_STACK_LAYERS}"),
        ));
    }
    Ok(())
}

/// Rejects a broken absolute index chain.
fn check_interface_chain(stack: &LayerStack, exterior_ior: f32) -> Result<(), PresetError> {
    for (index, layer) in stack.layers().iter().enumerate() {
        let (eta_a, _) = layer.interface();
        let expected = match index.checked_sub(1) {
            None => exterior_ior,
            Some(above) => stack.layers()[above].interface().1,
        };
        if !energy_matches(eta_a, expected) {
            return Err(violation(
                PresetInvariant::InterfaceChain,
                format!(
                    "layer '{}' (index {index}) is incident on {eta_a} but the medium above is {expected}",
                    layer.id()
                ),
            ));
        }
    }
    Ok(())
}

/// Rejects indices that are not finite, positive and physically plausible.
fn check_index_magnitude(stack: &LayerStack) -> Result<(), PresetError> {
    for layer in stack.layers() {
        for (side, eta) in [
            ("eta_a", layer.interface().0),
            ("eta_b", layer.interface().1),
        ] {
            if !eta.is_finite() || eta <= 0.0 || eta > MAX_PRESET_IOR {
                return Err(violation(
                    PresetInvariant::IndexMagnitude,
                    format!(
                        "layer '{}' has {side} = {eta}, outside (0, {MAX_PRESET_IOR}]",
                        layer.id()
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Rejects non-finite or negative absorption and thickness.
fn check_medium_non_negative(stack: &LayerStack) -> Result<(), PresetError> {
    for layer in stack.layers() {
        let (absorption, thickness) = layer.medium();
        if absorption
            .iter()
            .any(|channel| !channel.is_finite() || *channel < 0.0)
        {
            return Err(violation(
                PresetInvariant::MediumNonNegative,
                format!(
                    "layer '{}' has absorption {absorption:?}, which is not finite and non-negative",
                    layer.id()
                ),
            ));
        }
        if !thickness.is_finite() || thickness < 0.0 {
            return Err(violation(
                PresetInvariant::MediumNonNegative,
                format!(
                    "layer '{}' has thickness {thickness}, which is not finite and non-negative",
                    layer.id()
                ),
            ));
        }
    }
    Ok(())
}

/// Rejects interface parameters that left their authored range.
fn check_parameter_range(stack: &LayerStack) -> Result<(), PresetError> {
    for layer in stack.layers() {
        let id = layer.id();
        for (name, value) in [
            ("interface_roughness", layer.interface_roughness()),
            ("interface_normal_variance", layer.interface_normal_variance()),
            ("interface_anisotropy", layer.interface_anisotropy()),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(violation(
                    PresetInvariant::ParameterRange,
                    format!("layer '{id}' has {name} = {value}, outside [0, 1]"),
                ));
            }
        }
        let rotation = layer.interface_rotation();
        if !rotation.is_finite() || !(-core::f32::consts::PI..=core::f32::consts::PI).contains(&rotation)
        {
            return Err(violation(
                PresetInvariant::ParameterRange,
                format!("layer '{id}' has interface_rotation = {rotation}, outside [-pi, pi]"),
            ));
        }
        let density = layer.glint_density();
        let scale = layer.glint_scale();
        if !density.is_finite() || !(0.0..=1.0).contains(&density) {
            return Err(violation(
                PresetInvariant::ParameterRange,
                format!("layer '{id}' has glint_density = {density}, outside [0, 1]"),
            ));
        }
        if !scale.is_finite() || !(0.01..=1.0).contains(&scale) {
            return Err(violation(
                PresetInvariant::ParameterRange,
                format!("layer '{id}' has glint_scale = {scale}, outside [0.01, 1]"),
            ));
        }
    }
    Ok(())
}

/// Rejects films that are not representable on their interface.
fn check_film_placement(stack: &LayerStack) -> Result<(), PresetError> {
    for layer in stack.layers() {
        let film = layer.film().map_err(PresetError::Stack)?;
        let Some(film) = film else {
            continue;
        };
        let ior = film.ior();
        let thickness = film.thickness_nm();
        if !ior.is_finite() || !(1.0..=4.0).contains(&ior) {
            return Err(violation(
                PresetInvariant::FilmPlacement,
                format!("layer '{}' authors a film with ior {ior}, outside [1, 4]", layer.id()),
            ));
        }
        if !thickness.is_finite() || thickness <= 0.0 {
            return Err(violation(
                PresetInvariant::FilmPlacement,
                format!(
                    "layer '{}' carries a film with thickness {thickness} nm; a stored film must be positive",
                    layer.id()
                ),
            ));
        }
    }
    Ok(())
}

/// Rejects films or exterior media that leave `[0, 1]` at any sampled angle.
fn check_interface_energy(stack: &LayerStack) -> Result<(), PresetError> {
    for layer in stack.layers() {
        let (eta_a, eta_b) = layer.interface();
        let normal = fresnel_normal(eta_a, eta_b);
        if !normal.is_finite() || !(0.0..=1.0).contains(&normal) {
            return Err(violation(
                PresetInvariant::InterfaceEnergy,
                format!(
                    "layer '{}' Fresnel reflectance {normal} at normal incidence is outside [0, 1]",
                    layer.id()
                ),
            ));
        }
        let Some(film) = layer.film().map_err(PresetError::Stack)? else {
            continue;
        };
        for cosine in ENERGY_COSINES {
            let reflectance = film_reflectance(eta_a, eta_b, film, cosine);
            let transmittance = film_transmittance(eta_a, eta_b, film, cosine);
            for channel in 0..3 {
                let reflected = reflectance[channel];
                let transmitted = transmittance[channel];
                if !reflected.is_finite() || !(0.0..=1.0).contains(&reflected) {
                    return Err(violation(
                        PresetInvariant::InterfaceEnergy,
                        format!(
                            "layer '{}' film reflectance {reflected} at cosine {cosine} channel {channel} is outside [0, 1]",
                            layer.id()
                        ),
                    ));
                }
                if !transmitted.is_finite() || !(0.0..=1.0).contains(&transmitted) {
                    return Err(violation(
                        PresetInvariant::InterfaceEnergy,
                        format!(
                            "layer '{}' film transmittance {transmitted} at cosine {cosine} channel {channel} is outside [0, 1]",
                            layer.id()
                        ),
                    ));
                }
            }
        }
    }
    if let Some(exterior) = stack.exterior_medium() {
        let transmittance = exterior.beer_transmittance();
        if transmittance
            .iter()
            .any(|channel| !channel.is_finite() || !(0.0..=1.0).contains(channel))
        {
            return Err(violation(
                PresetInvariant::InterfaceEnergy,
                format!(
                    "exterior medium transmittance {transmittance:?} is outside [0, 1]"
                ),
            ));
        }
    }
    Ok(())
}

/// Reconstructs the absolute medium stack and compares it with the layer stack.
///
/// Returns the number of interfaces the layer stack owns, which is what the
/// report publishes as `interface_count`.
fn check_medium_round_trip(
    stack: &LayerStack,
    exterior_ior: f32,
) -> Result<usize, PresetError> {
    let layers = stack.layers();
    let interface_count = layers.len();
    let marker = layers.last().ok_or_else(|| {
        violation(
            PresetInvariant::MediumRoundTrip,
            "a preset must author a far-interface marker layer",
        )
    })?;
    let (marker_absorption, marker_thickness) = marker.medium();
    if marker_absorption.iter().any(|channel| *channel != 0.0) || marker_thickness != 0.0 {
        return Err(violation(
            PresetInvariant::MediumRoundTrip,
            format!(
                "the far-interface marker '{}' must carry an empty medium, found {marker_absorption:?} over {marker_thickness} m",
                marker.id()
            ),
        ));
    }
    let medium: MediumStack = stack.to_medium_stack().map_err(|error| {
        violation(
            PresetInvariant::MediumRoundTrip,
            format!("stack '{}' does not reconstruct: {error}", stack.name()),
        )
    })?;
    let expected_layers = interface_count - 1;
    if medium.len() != expected_layers {
        return Err(violation(
            PresetInvariant::MediumRoundTrip,
            format!(
                "reconstruction owns {} media but the stack authors {expected_layers} participating layers",
                medium.len()
            ),
        ));
    }
    if let Err(error) = medium.validate_incident_ior(exterior_ior) {
        return Err(violation(
            PresetInvariant::MediumRoundTrip,
            format!("reconstruction rejects the declared exterior {exterior_ior}: {error}"),
        ));
    }
    for (index, layer) in layers[..expected_layers].iter().enumerate() {
        let (eta_a, eta_b) = layer.interface();
        let Some((incident, transmitted)) = medium.interface_ior(index) else {
            return Err(violation(
                PresetInvariant::MediumRoundTrip,
                format!("reconstruction is missing interface {index}"),
            ));
        };
        if !energy_matches(incident, eta_a) || !energy_matches(transmitted, eta_b) {
            return Err(violation(
                PresetInvariant::MediumRoundTrip,
                format!(
                    "interface {index} reconstructs as ({incident}, {transmitted}) instead of ({eta_a}, {eta_b})"
                ),
            ));
        }
    }
    let (marker_eta_a, marker_eta_b) = marker.interface();
    let expected_exit = if energy_matches(marker_eta_b, exterior_ior) {
        exterior_ior
    } else {
        marker_eta_b
    };
    match medium.exit_ior() {
        Some(exit) if energy_matches(exit, expected_exit) => {}
        Some(exit) => {
            return Err(violation(
                PresetInvariant::MediumRoundTrip,
                format!("reconstruction exits at {exit} instead of {expected_exit}"),
            ));
        }
        None => {
            return Err(violation(
                PresetInvariant::MediumRoundTrip,
                "reconstruction reports no far interface",
            ));
        }
    }
    if !energy_matches(
        medium.layers().last().map_or(marker_eta_a, |layer| layer.ior()),
        marker_eta_a,
    ) {
        return Err(violation(
            PresetInvariant::MediumRoundTrip,
            "reconstruction does not end on the marker's incident index",
        ));
    }
    let expected_thickness: f32 = layers[..expected_layers]
        .iter()
        .map(|layer| layer.medium().1)
        .sum();
    let actual = medium.total_thickness();
    if !energy_matches(actual, expected_thickness) && (actual - expected_thickness).abs() > 1.0e-6 {
        return Err(violation(
            PresetInvariant::MediumRoundTrip,
            format!(
                "reconstruction total thickness {actual} m disagrees with the authored {expected_thickness} m"
            ),
        ));
    }
    Ok(interface_count)
}

/// Builds an invariant violation with measured detail.
fn violation(invariant: PresetInvariant, detail: impl Into<String>) -> PresetError {
    PresetError::Invariant {
        invariant,
        detail: detail.into(),
    }
}

/// Whether two authored quantities agree within the relative index tolerance.
fn energy_matches(left: f32, right: f32) -> bool {
    if !left.is_finite() || !right.is_finite() {
        return false;
    }
    let scale = right.abs().max(1.0e-6);
    (left - right).abs() <= IOR_TOLERANCE * scale
}

/// Unpolarized normal-incidence Fresnel reflectance of a dielectric interface.
fn fresnel_normal(eta_a: f32, eta_b: f32) -> f32 {
    let sum = eta_a + eta_b;
    if sum <= 0.0 {
        return 0.0;
    }
    let ratio = (eta_a - eta_b) / sum;
    ratio * ratio
}

/// Far-interface marker substrate used by the two car-paint presets.
const AUTOMOTIVE_SUBSTRATE: u64 = 0x2A01;
/// Substrate used by the brushed-metal preset.
const BRUSHED_METAL_SUBSTRATE: u64 = 0x2B01;
/// Substrate used by the frosted-glass preset.
const GLASS_SUBSTRATE: u64 = 0x2C01;
/// Substrate used by the skin preset.
const SKIN_SUBSTRATE: u64 = 0x2D01;
/// Substrate used by the snow preset.
const SNOW_SUBSTRATE: u64 = 0x2E01;

/// Hazy boundary layer in front of the frosted glass, as
/// `(ior, absorption, thickness)`.
///
/// Its index is that of air, so the first interface keeps the physical
/// air-to-glass ratio, while its absorption and thickness make the exterior a
/// participating medium rather than the implicit vacuum.
const FROSTED_GLASS_EXTERIOR: (f32, [f32; 3], f32) = (1.0, [0.008, 0.004, 0.002], 0.02);

/// Automotive clearcoat over pigment, flakes and an aluminium substrate.
///
/// * `clearcoat` carries a 180 nm hard-coat film, so the top interface has a
///   genuine interference term instead of a bare Fresnel response.
/// * `base_coat` carries the metallic-flake glint lobe (density 0.32).
/// * `flake_layer` carries a 420 nm interference film, the pearl effect.
static AUTOMOTIVE_PAINT: [LayerBlueprint; 4] = [
    LayerBlueprint {
        id: "clearcoat",
        eta_a: 1.0,
        eta_b: 1.52,
        roughness: 0.03,
        normal_variance: 0.0,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.38,
        film_thickness_nm: 180.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.0, 0.0, 0.0],
        thickness: 4.0e-5,
        content_hash: 0x2A11,
    },
    LayerBlueprint {
        id: "base_coat",
        eta_a: 1.52,
        eta_b: 1.62,
        roughness: 0.22,
        normal_variance: 0.05,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.32,
        glint_scale: 0.3,
        absorption: [0.35, 0.05, 0.04],
        thickness: 2.0e-5,
        content_hash: 0x2A12,
    },
    LayerBlueprint {
        id: "flake_layer",
        eta_a: 1.62,
        eta_b: 1.8,
        roughness: 0.38,
        normal_variance: 0.12,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.62,
        film_thickness_nm: 420.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.25, 0.25, 0.28],
        thickness: 1.2e-5,
        content_hash: 0x2A13,
    },
    LayerBlueprint {
        id: "substrate_interface",
        eta_a: 1.8,
        eta_b: 1.44,
        roughness: 0.25,
        normal_variance: 0.0,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.0, 0.0, 0.0],
        thickness: 0.0,
        content_hash: 0x2A14,
    },
];

/// High-flake-strength variant of [`AUTOMOTIVE_PAINT`].
///
/// Same construction, denser and coarser flakes (density 0.72, scale 0.22) and a
/// thicker 520 nm interference film, which is what makes it read as a coarse
/// metallic sparkle rather than a fine pearlescent sheen.
static CAR_PAINT_FLAKES: [LayerBlueprint; 4] = [
    LayerBlueprint {
        id: "clearcoat",
        eta_a: 1.0,
        eta_b: 1.52,
        roughness: 0.02,
        normal_variance: 0.0,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.38,
        film_thickness_nm: 180.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.0, 0.0, 0.0],
        thickness: 4.0e-5,
        content_hash: 0x2A21,
    },
    LayerBlueprint {
        id: "base_coat",
        eta_a: 1.52,
        eta_b: 1.62,
        roughness: 0.3,
        normal_variance: 0.08,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.72,
        glint_scale: 0.22,
        absorption: [0.18, 0.03, 0.02],
        thickness: 3.0e-5,
        content_hash: 0x2A22,
    },
    LayerBlueprint {
        id: "flake_layer",
        eta_a: 1.62,
        eta_b: 1.85,
        roughness: 0.45,
        normal_variance: 0.18,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.62,
        film_thickness_nm: 520.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.3, 0.3, 0.32],
        thickness: 1.8e-5,
        content_hash: 0x2A23,
    },
    LayerBlueprint {
        id: "substrate_interface",
        eta_a: 1.85,
        eta_b: 1.44,
        roughness: 0.3,
        normal_variance: 0.0,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.0, 0.0, 0.0],
        thickness: 0.0,
        content_hash: 0x2A24,
    },
];

/// Lacquered brushed metal with a two-step anisotropic brush.
///
/// Both brush passes share the frame rotation (0.55 rad) while their roughness
/// steps from 0.62 to 0.34, which is the authored "brush roughness ladder": the
/// stretched highlight survives, its width changes between passes.
static BRUSHED_METAL: [LayerBlueprint; 4] = [
    LayerBlueprint {
        id: "clear_lacquer",
        eta_a: 1.0,
        eta_b: 1.52,
        roughness: 0.04,
        normal_variance: 0.0,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.0, 0.0, 0.0],
        thickness: 2.0e-5,
        content_hash: 0x2B11,
    },
    LayerBlueprint {
        id: "brush_coarse",
        eta_a: 1.52,
        eta_b: 1.58,
        roughness: 0.62,
        normal_variance: 0.1,
        anisotropy: 0.85,
        rotation: 0.55,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [1.2, 0.8, 0.5],
        thickness: 1.2e-5,
        content_hash: 0x2B12,
    },
    LayerBlueprint {
        id: "brush_fine",
        eta_a: 1.58,
        eta_b: 1.66,
        roughness: 0.34,
        normal_variance: 0.05,
        anisotropy: 0.65,
        rotation: 0.55,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [1.8, 1.2, 0.7],
        thickness: 6.0e-6,
        content_hash: 0x2B13,
    },
    LayerBlueprint {
        id: "substrate_interface",
        eta_a: 1.66,
        eta_b: 1.72,
        roughness: 0.2,
        normal_variance: 0.0,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.0, 0.0, 0.0],
        thickness: 0.0,
        content_hash: 0x2B14,
    },
];

/// Etched glass body under a hazy boundary layer.
///
/// The frosted skin carries the high roughness and normal variance that scatter
/// the transmitted lobe, the 5 mm body carries a green-tinted absorption
/// (`[0.42, 0.10, 1.10]` per metre), and the far interface exits into the
/// declared exterior.
static FROSTED_GLASS: [LayerBlueprint; 3] = [
    LayerBlueprint {
        id: "frost_surface",
        eta_a: 1.0,
        eta_b: 1.52,
        roughness: 0.85,
        normal_variance: 0.45,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.05, 0.02, 0.01],
        thickness: 2.0e-4,
        content_hash: 0x2C11,
    },
    LayerBlueprint {
        id: "glass_body",
        eta_a: 1.52,
        eta_b: 1.52,
        roughness: 0.06,
        normal_variance: 0.02,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.42, 0.1, 1.1],
        thickness: 5.0e-3,
        content_hash: 0x2C12,
    },
    LayerBlueprint {
        id: "substrate_interface",
        eta_a: 1.52,
        eta_b: 1.0,
        roughness: 0.05,
        normal_variance: 0.0,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.0, 0.0, 0.0],
        thickness: 0.0,
        content_hash: 0x2C13,
    },
];

/// Four-layer skin approximation with a sebum film.
///
/// Transport is approximated by absorption and normal variance rather than a
/// scattering model: the epidermis carries melanin-scale absorption
/// (`[8.0, 3.5, 2.2]` per metre) and the 1.5 mm dermis carries blood-scale
/// absorption (`[12.0, 9.0, 7.0]`), which is the cheapest layered stand-in for
/// subsurface reddening the layered model can express.
static SKIN_LIKE: [LayerBlueprint; 5] = [
    LayerBlueprint {
        id: "sebum_film",
        eta_a: 1.0,
        eta_b: 1.42,
        roughness: 0.12,
        normal_variance: 0.05,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.4,
        film_thickness_nm: 220.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.02, 0.01, 0.005],
        thickness: 1.5e-6,
        content_hash: 0x2D11,
    },
    LayerBlueprint {
        id: "stratum_corneum",
        eta_a: 1.42,
        eta_b: 1.4,
        roughness: 0.45,
        normal_variance: 0.2,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.6, 0.25, 0.15],
        thickness: 1.0e-5,
        content_hash: 0x2D12,
    },
    LayerBlueprint {
        id: "epidermis",
        eta_a: 1.4,
        eta_b: 1.36,
        roughness: 0.35,
        normal_variance: 0.15,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [8.0, 3.5, 2.2],
        thickness: 1.2e-4,
        content_hash: 0x2D13,
    },
    LayerBlueprint {
        id: "dermis",
        eta_a: 1.36,
        eta_b: 1.36,
        roughness: 0.55,
        normal_variance: 0.25,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [12.0, 9.0, 7.0],
        thickness: 1.5e-3,
        content_hash: 0x2D14,
    },
    LayerBlueprint {
        id: "substrate_interface",
        eta_a: 1.36,
        eta_b: 1.36,
        roughness: 0.4,
        normal_variance: 0.0,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.0, 0.0, 0.0],
        thickness: 0.0,
        content_hash: 0x2D15,
    },
];

/// Snow: fresh powder over a wind-packed layer, both sparkling.
///
/// Roughness 0.92 with normal variance 0.55 is the powder look; the glint lobes
/// (density 0.45 和 0.12) are the ice-crystal sparkle that survives even when
/// the macro lobe is nearly Lambertian.
static SNOW: [LayerBlueprint; 3] = [
    LayerBlueprint {
        id: "fresh_powder",
        eta_a: 1.0,
        eta_b: 1.31,
        roughness: 0.92,
        normal_variance: 0.55,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.45,
        glint_scale: 0.18,
        absorption: [0.02, 0.01, 0.008],
        thickness: 8.0e-3,
        content_hash: 0x2E11,
    },
    LayerBlueprint {
        id: "wind_packed",
        eta_a: 1.31,
        eta_b: 1.35,
        roughness: 0.72,
        normal_variance: 0.32,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.12,
        glint_scale: 0.3,
        absorption: [0.05, 0.03, 0.02],
        thickness: 3.0e-2,
        content_hash: 0x2E12,
    },
    LayerBlueprint {
        id: "substrate_interface",
        eta_a: 1.35,
        eta_b: 1.31,
        roughness: 0.6,
        normal_variance: 0.0,
        anisotropy: 0.0,
        rotation: 0.0,
        film_ior: 1.5,
        film_thickness_nm: 0.0,
        glint_density: 0.0,
        glint_scale: 1.0,
        absorption: [0.0, 0.0, 0.0],
        thickness: 0.0,
        content_hash: 0x2E13,
    },
];
