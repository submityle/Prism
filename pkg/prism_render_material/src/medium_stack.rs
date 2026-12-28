//! Absolute participating media stacks and their bounded volumetric reference.
//!
//! A medium stack owns the media *between* interfaces (IOR, absorption,
//! scattering and thickness) so thick glass, wax, skin and ice are modelled as
//! volumes instead of being approximated by surface layers or alpha blending.
//!
//! # What this is, and what it is not
//!
//! [`MediumStack`] is an **absolute** description: every [`MediumLayer`] carries
//! the refractive index of the medium itself (`1.0` air, `1.33` water, `1.5`
//! glass), never a passage ratio. The `Fresnel` term of a boundary is therefore
//! derived here, from the two absolute indices on either side, and never
//! accepted from the caller as an `eta` ratio. A stack whose declared
//! [`ExteriorMedium::ior`] disagrees with the incident side a consumer carries
//! is a stable error (see [`MediumStack::validate_incident_ior`]), not a silent
//! rescale: a ratio that happens to be numerically plausible is indistinguishable
//! from an authored absolute index, so the IR refuses to guess.
//!
//! The stack describes the medium, not a surface. It is deliberately *not*
//! compatible with [`crate::bake::LayerStack`] (the authoring surface stack,
//! which composes closures over a substrate): a surface `Layer` combination
//! can never stand in for a volume result. A stack of surface layers has a
//! bidirectional interface response but no interior; it cannot produce
//! volumetric transmission, path-length absorption, multiple internal
//! reflection series or phase-dependent in-scattering, so it must not be
//! reported as a volume.
//!
//! A medium stack also does not change [`crate::optical::OpticalProgram`]
//! topology. It contributes medium metadata (like
//! [`crate::optical::ExteriorMedium`]) and derived read-only quantities to
//! whatever already consumes the surface program; it adds no `OpticalOp`, no
//! node, no interface port and no program hash input. Admission is
//! [`MediumStack::validate`], work is bounded by the limits below, and the
//! physical ground truth for these numbers lives in the independent reference
//! (`prism_render_architecture::reference_pt::medium_stack`).
//!
//! # Serialization
//!
//! [`MediumStack::to_bytes`] emits one canonical little-endian record:
//!
//! ```text
//! offset  size  field
//! 0       1     format version (MEDIUM_STACK_VERSION)
//! 1       4     stack name UTF-8 length (u32 little-endian)
//! 5       n     stack name bytes
//! 5+n     4     exterior IOR (f32)
//! 9+n     12    exterior absorption (3 * f32)
//! 21+n    4     exterior path length (f32)
//! 25+n    1     substrate tag (0 = opaque, 1 = transmissive)
//! 26+n    4     opaque substrate IOR (f32, present only for tag 0)
//! ...     1     layer count (u8)
//! ...     32*L  one record per layer: IOR, sigma_a[3], sigma_s[3], thickness
//! ```
//!
//! [`MediumStack::from_bytes`] accepts arbitrary untrusted bytes and returns
//! `Ok`/`Err` for every input: it never panics, never allocates from an
//! untrusted length, rejects trailing bytes, and re-runs the same validation a
//! freshly authored stack goes through. The version byte is the first byte so a
//! future format can be rejected in constant time by
//! [`MediumStackError::UnsupportedVersion`]; this version is never reinterpreted
//! in place.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::optical::ExteriorMedium;
use crate::rough_transport::fresnel_dielectric;

/// Maximum number of [`MediumLayer`] entries in one [`MediumStack`].
///
/// Enforced by [`MediumStack::push`] and by [`MediumStack::from_bytes`] before
/// a single layer is decoded, so neither the authoring API nor untrusted bytes
/// can grow a stack past it. Authoring needs a handful of layers (coat glass,
/// ice, water, substrate); `64` bounds parse memory, hash work and per-step
/// derived quantities while staying far above any physically plausible stack.
/// Stable limit name reported by [`MediumStackError::limit_name`]: `max_layers`.
pub const MAX_MEDIUM_STACK_LAYERS: usize = 64;

/// Maximum byte length accepted by [`MediumStack::from_bytes`].
///
/// The bound is applied to the borrowed input before anything is parsed, so an
/// untrusted multi-gigabyte payload is rejected without allocating. The largest
/// representable stack (64 layers plus a 96-byte name) is 2155 bytes, so 64 KiB
/// leaves ample headroom for transports that envelope the record. Stable limit
/// name reported by [`MediumStackError::limit_name`]: `max_bytes`.
pub const MAX_MEDIUM_STACK_BYTES: usize = 64 * 1024;

/// Maximum UTF-8 byte length of a stack name.
///
/// Mirrors the authoring-side identity bound (`MAX_IDENTITY_BYTES` in
/// `prism_render_material_authoring::layer_stack`) so a single identity rule
/// spans both stacks. Stable limit name reported by
/// [`MediumStackError::limit_name`]: `max_name_bytes`.
pub const MAX_MEDIUM_STACK_NAME_BYTES: usize = 96;

/// Version of the canonical binary medium stack record.
pub const MEDIUM_STACK_VERSION: u8 = 1;

/// Encoded size of one layer record: 8 little-endian `f32` values.
pub const MEDIUM_LAYER_BYTES: usize = 32;

/// FNV-1a 64-bit offset basis, the stable fingerprint seed.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a 64-bit prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Which object in a [`MediumStack`] a validated field belongs to.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum MediumTarget {
    /// The declared exterior medium shared by the whole stack.
    Exterior,
    /// The opaque substrate terminating the stack.
    Substrate,
    /// The layer at this index (incident side first).
    Layer(usize),
}

/// Which physical quantity of a [`MediumLayer`] a diagnostic refers to.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum MediumField {
    /// Refractive index, absolute (not a ratio) and finite positive.
    Ior,
    /// Per-channel absorption coefficient `sigma_a`, in inverse metres.
    Absorption,
    /// Per-channel isotropic scattering coefficient `sigma_s`, in inverse metres.
    Scattering,
    /// Layer thickness in metres.
    Thickness,
}

impl MediumField {
    /// Stable field name used by diagnostics and error codes.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ior => "ior",
            Self::Absorption => "sigma_a",
            Self::Scattering => "sigma_s",
            Self::Thickness => "thickness",
        }
    }
}

/// A stable, structured reason a [`MediumStack`] was rejected.
///
/// The variants carry plain values instead of messages so consumers can match
/// on the reason without parsing text. Float-carrying variants make the enum
/// `PartialEq` but not `Eq`; every constructor rejects `NaN` before it can
/// reach a comparison, so equality is sound for the values that survive
/// validation.
#[derive(Clone, Debug, PartialEq)]
pub enum MediumStackError {
    /// A field was `NaN` or infinite. `NaN` is detected with `is_finite`, never
    /// with `==`, so a `NaN` payload cannot slip through a comparison.
    NonFinite {
        /// Offending object.
        target: MediumTarget,
        /// Offending field.
        field: MediumField,
    },
    /// A field was negative zero. Rejected so the binary record and the content
    /// hash stay canonical: `-0.0` and `0.0` compare equal but encode to
    /// different bytes.
    NegativeZero {
        /// Offending object.
        target: MediumTarget,
        /// Offending field.
        field: MediumField,
    },
    /// An absorption or scattering coefficient was negative.
    NegativeCoefficient {
        /// Offending object.
        target: MediumTarget,
        /// Offending field (`Absorption` or `Scattering`).
        field: MediumField,
        /// Offending channel value.
        value: f32,
    },
    /// A refractive index was zero or negative.
    NonPositiveIor {
        /// Offending object.
        target: MediumTarget,
        /// Offending absolute index.
        value: f32,
    },
    /// A thickness was negative.
    NegativeThickness {
        /// Offending object.
        target: MediumTarget,
        /// Offending thickness in metres.
        value: f32,
    },
    /// A consumer carried an incident-side index that disagrees with
    /// [`MediumStack::exterior`].
    ExteriorIorMismatch {
        /// The stack's declared exterior index.
        declared: f32,
        /// The index the consumer wanted to use instead.
        supplied: f32,
    },
    /// More layers than [`MAX_MEDIUM_STACK_LAYERS`].
    TooManyLayers {
        /// Attempted (or decoded) layer count.
        found: usize,
        /// Configured limit.
        max: usize,
    },
    /// The stack name was empty.
    EmptyStackName,
    /// The stack name exceeded [`MAX_MEDIUM_STACK_NAME_BYTES`].
    StackNameTooLong {
        /// Offending byte length.
        found: usize,
        /// Configured limit.
        max: usize,
    },
    /// The serialized record exceeded [`MAX_MEDIUM_STACK_BYTES`].
    ByteLimitExceeded {
        /// Offending byte length.
        found: usize,
        /// Configured limit.
        max: usize,
    },
    /// The record's version byte is not [`MEDIUM_STACK_VERSION`].
    UnsupportedVersion {
        /// Decoded version.
        found: u8,
    },
    /// The record ended before a field could be decoded.
    Truncated {
        /// Bytes the field needs.
        needed: usize,
        /// Bytes left in the record.
        available: usize,
    },
    /// Bytes remained after the last layer record.
    TrailingBytes {
        /// Bytes left unread.
        remaining: usize,
    },
    /// The stack name was not valid UTF-8.
    InvalidUtf8Name,
    /// The substrate tag is not a known [`MediumSubstrate`] discriminator.
    InvalidSubstrateTag {
        /// Decoded tag.
        found: u8,
    },
    /// The declared exterior medium failed its own validation (reachable only
    /// through [`MediumStack::from_bytes`], which decodes raw floats).
    InvalidExteriorMedium,
    /// A layer index or interface index was out of range.
    InterfaceOutOfRange {
        /// Requested index.
        found: usize,
        /// Number of interfaces the stack owns.
        count: usize,
    },
    /// A direction cosine outside `(0, 1]` was supplied.
    InvalidCosine {
        /// Offending cosine.
        value: f32,
    },
    /// `Snell's` law has no real solution for one layer at this incidence: a
    /// ray cannot reach the layers behind that interface.
    TotalInternalReflection {
        /// First layer the ray cannot enter.
        layer: usize,
    },
}

impl MediumStackError {
    /// Stable machine-readable code for diagnostics and cache invalidation.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::NonFinite { .. } => "non_finite",
            Self::NegativeZero { .. } => "negative_zero",
            Self::NegativeCoefficient { .. } => "negative_coefficient",
            Self::NonPositiveIor { .. } => "non_positive_ior",
            Self::NegativeThickness { .. } => "negative_thickness",
            Self::ExteriorIorMismatch { .. } => "exterior_ior_mismatch",
            Self::TooManyLayers { .. } => "too_many_layers",
            Self::EmptyStackName => "empty_stack_name",
            Self::StackNameTooLong { .. } => "stack_name_too_long",
            Self::ByteLimitExceeded { .. } => "byte_limit_exceeded",
            Self::UnsupportedVersion { .. } => "unsupported_version",
            Self::Truncated { .. } => "truncated",
            Self::TrailingBytes { .. } => "trailing_bytes",
            Self::InvalidUtf8Name => "invalid_utf8_name",
            Self::InvalidSubstrateTag { .. } => "invalid_substrate_tag",
            Self::InvalidExteriorMedium => "invalid_exterior_medium",
            Self::InterfaceOutOfRange { .. } => "interface_out_of_range",
            Self::InvalidCosine { .. } => "invalid_cosine",
            Self::TotalInternalReflection { .. } => "total_internal_reflection",
        }
    }

    /// Reports the same reason with the offending layer index substituted.
    ///
    /// [`MediumLayer`] validates without knowing where it is stored, so its
    /// errors name [`MediumTarget::Layer`]`(0)`. The stack rewrites them through
    /// this method, which is also the right call for a caller that validates a
    /// candidate layer before inserting it.
    #[must_use]
    pub fn at_layer(self, index: usize) -> Self {
        match self {
            Self::NonFinite { field, .. } => Self::NonFinite {
                target: MediumTarget::Layer(index),
                field,
            },
            Self::NegativeZero { field, .. } => Self::NegativeZero {
                target: MediumTarget::Layer(index),
                field,
            },
            Self::NegativeCoefficient { field, value, .. } => Self::NegativeCoefficient {
                target: MediumTarget::Layer(index),
                field,
                value,
            },
            Self::NonPositiveIor { value, .. } => Self::NonPositiveIor {
                target: MediumTarget::Layer(index),
                value,
            },
            Self::NegativeThickness { value, .. } => Self::NegativeThickness {
                target: MediumTarget::Layer(index),
                value,
            },
            other => other,
        }
    }

    /// Stable limit name for the limit variants, so callers can report the
    /// exceeded bound without matching on numbers.
    #[must_use]
    pub const fn limit_name(&self) -> Option<&'static str> {
        match self {
            Self::TooManyLayers { .. } => Some("max_layers"),
            Self::StackNameTooLong { .. } => Some("max_name_bytes"),
            Self::ByteLimitExceeded { .. } => Some("max_bytes"),
            _ => None,
        }
    }
}

impl fmt::Display for MediumStackError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "medium stack rejected: {} ({self:?})", self.code())
    }
}

impl std::error::Error for MediumStackError {}

/// One absolute, homogeneous medium slab.
///
/// The refractive index is the medium's own absolute index; coefficients are
/// per metre; `thickness == 0.0` is an infinitely thin declaration that adds no
/// path length and therefore contributes no volumetric integral (an interface
/// marker, not a volume).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediumLayer {
    ior: f32,
    sigma_a: [f32; 3],
    sigma_s: [f32; 3],
    thickness: f32,
}

impl MediumLayer {
    /// Validates and creates one absolute medium layer.
    ///
    /// `ior` is the absolute index (`1.0` air, `1.33` water, `1.5` glass) and
    /// must be finite and strictly positive. `sigma_a`/`sigma_s` are per-channel
    /// coefficients in inverse metres, finite and non-negative. `thickness` is
    /// in metres, finite and non-negative; `0.0` means the layer adds no path
    /// length.
    pub fn new(
        ior: f32,
        sigma_a: [f32; 3],
        sigma_s: [f32; 3],
        thickness: f32,
    ) -> Result<Self, MediumStackError> {
        let layer = Self {
            ior,
            sigma_a,
            sigma_s,
            thickness,
        };
        layer.validate()?;
        Ok(layer)
    }

    /// Absolute refractive index of this medium.
    #[must_use]
    pub const fn ior(self) -> f32 {
        self.ior
    }

    /// Per-channel absorption coefficient in inverse metres.
    #[must_use]
    pub const fn sigma_a(self) -> [f32; 3] {
        self.sigma_a
    }

    /// Per-channel isotropic scattering coefficient in inverse metres.
    #[must_use]
    pub const fn sigma_s(self) -> [f32; 3] {
        self.sigma_s
    }

    /// Layer thickness in metres.
    #[must_use]
    pub const fn thickness(self) -> f32 {
        self.thickness
    }

    /// Per-channel extinction coefficient `sigma_a + sigma_s` in inverse metres.
    #[must_use]
    pub fn sigma_t(self) -> [f32; 3] {
        let mut sigma_t = [0.0; 3];
        for (channel, extinction) in sigma_t.iter_mut().enumerate() {
            *extinction = self.sigma_a[channel] + self.sigma_s[channel];
        }
        sigma_t
    }

    /// Per-channel single-scattering albedo `sigma_s / (sigma_a + sigma_s)`.
    ///
    /// A channel with no extinction reports `0.0` rather than a `NaN` ratio: no
    /// extinction means no scattering event to weight, and callers gate on
    /// [`Self::mean_free_path`] being infinite instead.
    #[must_use]
    pub fn albedo(self) -> [f32; 3] {
        let sigma_t = self.sigma_t();
        let mut albedo = [0.0; 3];
        for (channel, value) in albedo.iter_mut().enumerate() {
            if sigma_t[channel] > 0.0 {
                *value = self.sigma_s[channel] / sigma_t[channel];
            }
        }
        albedo
    }

    /// Per-channel mean free path `1 / (sigma_a + sigma_s)` in metres.
    ///
    /// This is the extinction mean free path, not a diffusion length: in a
    /// strongly scattering medium the transport mean free path is longer by
    /// `1 / (1 - g)` and is not representable here because phase anisotropy is
    /// not a stack-layer field. A non-extinguishing channel reports
    /// [`f32::INFINITY`], never a division by zero and never `NaN`.
    #[must_use]
    pub fn mean_free_path(self) -> [f32; 3] {
        let sigma_t = self.sigma_t();
        let mut mean_free_path = [f32::INFINITY; 3];
        for (channel, value) in mean_free_path.iter_mut().enumerate() {
            if sigma_t[channel] > 0.0 {
                *value = 1.0 / sigma_t[channel];
            }
        }
        mean_free_path
    }

    /// `true` when the layer has no scattering at all (`sigma_s == 0`).
    #[must_use]
    pub fn is_non_scattering(self) -> bool {
        self.sigma_s.iter().all(|channel| *channel == 0.0)
    }

    /// `true` when the layer neither absorbs nor scatters.
    #[must_use]
    pub fn is_lossless(self) -> bool {
        self.sigma_a
            .iter()
            .chain(self.sigma_s.iter())
            .all(|channel| *channel == 0.0)
    }

    /// `true` when the layer adds no path length (`thickness == 0`).
    #[must_use]
    pub const fn is_infinitesimal(self) -> bool {
        self.thickness == 0.0
    }

    /// `Beer-Lambert` transmittance of this layer along `cosine`.
    ///
    /// `cosine` is the direction cosine of propagation *inside this medium*
    /// relative to the layer normal; `1.0` is normal incidence. The result is
    /// `exp(-sigma_t * thickness / cosine)` per channel, exactly `[1.0; 3]` when
    /// `thickness == 0` or the layer is lossless. A cosine `>= 1.0` is treated
    /// as `1.0` (normal incidence) and a cosine `<= 0.0` returns `[0.0; 3]`,
    /// the correct limit of an infinite path; no `NaN` is ever returned.
    #[must_use]
    pub fn attenuation(self, cosine: f32) -> [f32; 3] {
        layer_attenuation(self, cosine)
    }

    /// Applies the same finite/non-negative/canonical checks as [`Self::new`].
    pub fn validate(self) -> Result<(), MediumStackError> {
        let target = MediumTarget::Layer(0);
        validate_ior(self.ior, target)?;
        validate_coefficients(self.sigma_a, MediumField::Absorption, target)?;
        validate_coefficients(self.sigma_s, MediumField::Scattering, target)?;
        validate_thickness(self.thickness, target)
    }
}

/// `Beer-Lambert` factor of one layer, shared by the layer and stack queries.
fn layer_attenuation(layer: MediumLayer, cosine: f32) -> [f32; 3] {
    let mut attenuation = [1.0; 3];
    if layer.thickness == 0.0 {
        return attenuation;
    }
    if !cosine.is_finite() || cosine <= 0.0 {
        return [0.0; 3];
    }
    let cosine = cosine.min(1.0);
    let path = layer.thickness / cosine;
    let sigma_t = layer.sigma_t();
    for (channel, value) in attenuation.iter_mut().enumerate() {
        *value = (-sigma_t[channel] * path).exp();
    }
    attenuation
}

/// What terminates transport past the last layer.
///
/// The substrate is a marker, not a surface material: it tells the volume what
/// happens to radiance that reaches the far interface and it owns at most one
/// interface (whose two absolute indices are the last layer's and, for
/// [`Self::Opaque`], the substrate's own index).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MediumSubstrate {
    /// Radiance reaching the far interface is absorbed by an opaque body. The
    /// interface still mirrors physically from inside, so internal reflection
    /// uses the substrate's absolute index. Nothing is transmitted.
    Opaque {
        /// Absolute index of the opaque substrate.
        ior: f32,
    },
    /// Radiance refracts out of the far interface into
    /// [`MediumStack::exterior`]. This closes the volume (a slab, a lens body),
    /// so the far interface's transmitted side is the exterior absolute index.
    Transmissive,
}

impl MediumSubstrate {
    /// Canonical serialized tag: `0` for [`Self::Opaque`], `1` for
    /// [`Self::Transmissive`].
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Opaque { .. } => 0,
            Self::Transmissive => 1,
        }
    }

    /// Whether radiance can leave the stack through the far interface.
    #[must_use]
    pub const fn is_transmissive(self) -> bool {
        matches!(self, Self::Transmissive)
    }

    /// Absolute index of the far interface's transmitted side, when the
    /// substrate owns one.
    #[must_use]
    pub const fn ior(self) -> Option<f32> {
        match self {
            Self::Opaque { ior } => Some(ior),
            Self::Transmissive => None,
        }
    }

    /// Validates an opaque substrate's absolute index.
    pub fn validate(self) -> Result<(), MediumStackError> {
        if let Self::Opaque { ior } = self {
            validate_ior(ior, MediumTarget::Substrate)?;
        }
        Ok(())
    }
}

/// An absolute, layered participating volume plus the medium that surrounds it.
///
/// Layer order is incident side first: `layers[0]` touches the exterior,
/// `layers[len - 1]` touches the substrate. Each adjacent pair of absolute
/// indices defines one interface; interface `i` separates [`Self::exterior`]
/// (`i == 0`) or `layers[i - 1]` from `layers[i]`.
#[derive(Clone, Debug, PartialEq)]
pub struct MediumStack {
    stack_name: String,
    exterior: ExteriorMedium,
    substrate: MediumSubstrate,
    layers: Vec<MediumLayer>,
}

impl MediumStack {
    /// Creates an empty stack with an identity, an exterior medium and a
    /// substrate marker.
    ///
    /// The exterior is taken as declared (its constructor already validated it);
    /// [`Self::validate`] re-checks it and the identity bounds so a stack that
    /// was assembled through any path can be admitted or rejected uniformly.
    pub fn new(
        stack_name: impl Into<String>,
        exterior: ExteriorMedium,
        substrate: MediumSubstrate,
    ) -> Result<Self, MediumStackError> {
        let stack = Self {
            stack_name: stack_name.into(),
            exterior,
            substrate,
            layers: Vec::new(),
        };
        stack.validate()?;
        Ok(stack)
    }

    /// Appends one layer on the substrate side of the current last layer.
    ///
    /// Rejects the layer when it is invalid and the stack when it would exceed
    /// [`MAX_MEDIUM_STACK_LAYERS`]; a rejected layer leaves the stack untouched.
    pub fn push(&mut self, layer: MediumLayer) -> Result<(), MediumStackError> {
        if self.layers.len() >= MAX_MEDIUM_STACK_LAYERS {
            return Err(MediumStackError::TooManyLayers {
                found: self.layers.len() + 1,
                max: MAX_MEDIUM_STACK_LAYERS,
            });
        }
        layer.validate()?;
        self.layers.push(layer);
        Ok(())
    }

    /// Layers in incident-to-substrate order.
    #[must_use]
    pub fn layers(&self) -> &[MediumLayer] {
        &self.layers
    }

    /// One layer by incident-to-substrate index.
    #[must_use]
    pub fn layer(&self, index: usize) -> Option<MediumLayer> {
        self.layers.get(index).copied()
    }

    /// Number of layers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// `true` when the stack declares no volume at all.
    ///
    /// An empty stack is a valid "no participating volume" declaration: it owns
    /// no layer, hence no interface, and leaves radiance untouched. It does not
    /// promote its substrate marker into a surface.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// The declared exterior medium (the medium the whole stack sits in).
    #[must_use]
    pub const fn exterior(&self) -> ExteriorMedium {
        self.exterior
    }

    /// What terminates transport past the last layer.
    #[must_use]
    pub const fn substrate(&self) -> MediumSubstrate {
        self.substrate
    }

    /// Authoring identity of the stack. Excluded from [`Self::content_hash`].
    #[must_use]
    pub fn stack_name(&self) -> &str {
        &self.stack_name
    }

    /// Total authored path length through the layers, in metres.
    ///
    /// The exterior medium's own path length is *not* included; it is owned by
    /// [`ExteriorMedium::thickness`] and attenuated by
    /// [`ExteriorMedium::beer_transmittance`].
    #[must_use]
    pub fn total_thickness(&self) -> f32 {
        self.layers.iter().map(|layer| layer.thickness).sum()
    }

    /// Number of interfaces the layers own. Interface `i` is incident-on-
    /// `exterior`/`layers[i - 1]` and transmitted-on-`layers[i]`.
    #[must_use]
    pub fn interface_count(&self) -> usize {
        self.layers.len()
    }

    /// Absolute `(incident, transmitted)` index pair of interface `index`.
    ///
    /// For `index == 0` the incident side is [`Self::exterior`], otherwise it is
    /// the preceding layer. Returns `None` for an out-of-range index.
    #[must_use]
    pub fn interface_ior(&self, index: usize) -> Option<(f32, f32)> {
        let transmitted = self.layers.get(index)?.ior();
        let incident = if index == 0 {
            self.exterior.ior()
        } else {
            self.layers.get(index - 1)?.ior()
        };
        Some((incident, transmitted))
    }

    /// Unpolarized macro `Fresnel` reflectance of interface `index`.
    ///
    /// Both indices come from the stack's absolute chain; the caller supplies
    /// only the incident direction cosine (in the incident medium). This is what
    /// keeps the IR free of ambiguous ratio semantics: there is no `eta`
    /// argument to get wrong. Microsurface roughness is a surface-contract
    /// property and is intentionally absent here, so this is the smooth-macro
    /// boundary term.
    ///
    /// Returns [`MediumStackError::InterfaceOutOfRange`] for an index at or past
    /// [`Self::interface_count`] and [`MediumStackError::InvalidCosine`] for a
    /// cosine outside `(0, 1]`.
    pub fn interface_reflectance(
        &self,
        index: usize,
        cosine: f32,
    ) -> Result<f32, MediumStackError> {
        validate_cosine(cosine)?;
        let (incident, transmitted) = self
            .interface_ior(index)
            .ok_or(MediumStackError::InterfaceOutOfRange {
                found: index,
                count: self.interface_count(),
            })?;
        Ok(fresnel_dielectric(cosine, incident, transmitted))
    }

    /// Absolute index of the far interface's transmitted side, when the stack
    /// has one.
    ///
    /// [`MediumSubstrate::Transmissive`] closes the volume onto the exterior, so
    /// the answer is [`Self::exterior`]'s index; [`MediumSubstrate::Opaque`]
    /// answers with the substrate's own index. An empty stack owns no far
    /// interface and reports `None`.
    #[must_use]
    pub fn exit_ior(&self) -> Option<f32> {
        if self.layers.is_empty() {
            return None;
        }
        match self.substrate {
            MediumSubstrate::Opaque { ior } => Some(ior),
            MediumSubstrate::Transmissive => Some(self.exterior.ior()),
        }
    }

    /// Unpolarized `Fresnel` reflectance of the far interface, from inside.
    ///
    /// Returns `Ok(None)` for an empty stack (no far interface), and the opaque
    /// reflectance is `1.0` only when the substrate index exceeds the last
    /// layer's at a supercritical angle; an opaque substrate without internal
    /// reflection is a distinct concept (the energy is absorbed, not reflected).
    pub fn exit_reflectance(&self, cosine: f32) -> Result<Option<f32>, MediumStackError> {
        if self.layers.is_empty() {
            return Ok(None);
        }
        validate_cosine(cosine)?;
        let incident = self.layers[self.layers.len() - 1].ior();
        let transmitted = self
            .exit_ior()
            .ok_or(MediumStackError::InterfaceOutOfRange {
                found: self.interface_count(),
                count: self.interface_count(),
            })?;
        Ok(Some(fresnel_dielectric(cosine, incident, transmitted)))
    }

    /// Checks that a consumer's incident-side index matches the declared
    /// exterior, within the shared [`crate::optical::EXTERIOR_IOR_TOLERANCE`].
    ///
    /// This is the consistency contract that keeps the absolute chain honest: an
    /// optical program, a shader or a renderer that evaluates this volume with
    /// its own assumed incident index must call this once, and must not silently
    /// substitute its value for [`Self::exterior`]'s. A mismatch is
    /// [`MediumStackError::ExteriorIorMismatch`], never a rescale.
    pub fn validate_incident_ior(&self, supplied: f32) -> Result<(), MediumStackError> {
        if self.exterior.matches_ior(supplied) {
            return Ok(());
        }
        Err(MediumStackError::ExteriorIorMismatch {
            declared: self.exterior.ior(),
            supplied,
        })
    }

    /// Total `Beer-Lambert` transmittance of the layers along one propagation
    /// cosine.
    ///
    /// `cosine` is the direction cosine of propagation *as seen in the layers'
    /// media*; `1.0` is normal incidence. The result is
    /// `exp(-sum_i sigma_t_i * thickness_i / cosine)` per channel, exactly
    /// `[1.0; 3]` when the stack is empty, every layer is infinitesimal or the
    /// stack is lossless. This form assumes one propagation cosine, which is
    /// exact for a single layer and for a stack whose layers share one index,
    /// and is the no-refraction-collapse convention otherwise; use
    /// [`Self::attenuation_for_incident`] when the indices differ and the
    /// refraction chain matters.
    ///
    /// A cosine `>= 1.0` is treated as `1.0`; a cosine `<= 0.0` (or non-finite)
    /// returns `[0.0; 3]`, the limit of an infinite path. No `NaN` is returned.
    #[must_use]
    pub fn attenuation(&self, cosine: f32) -> [f32; 3] {
        let mut attenuation = [1.0; 3];
        for layer in &self.layers {
            let factor = layer_attenuation(*layer, cosine);
            for (channel, value) in attenuation.iter_mut().enumerate() {
                *value *= factor[channel];
            }
        }
        attenuation
    }

    /// Total `Beer-Lambert` transmittance for an incidence cosine measured in
    /// [`Self::exterior`], refracting through every interface.
    ///
    /// Refraction is handled with `Snell's` law per layer: with
    /// `sin^2(theta_i) = (n_exterior / n_i)^2 * sin^2(theta_exterior)` the
    /// in-layer path length of a layer of thickness `d` is `d / cos(theta_i)`.
    /// A ray that cannot enter a layer (no real transmitted angle) is
    /// [`MediumStackError::TotalInternalReflection`] carrying that layer index;
    /// the stack does not invent a transmittance for a path that does not exist.
    pub fn attenuation_for_incident(
        &self,
        cos_exterior: f32,
    ) -> Result<[f32; 3], MediumStackError> {
        validate_cosine(cos_exterior)?;
        let exterior_sin2 = 1.0 - cos_exterior.min(1.0) * cos_exterior.min(1.0);
        let exterior_ior = f64::from(self.exterior.ior());
        let mut attenuation = [1.0; 3];
        for (index, layer) in self.layers.iter().enumerate() {
            if layer.thickness == 0.0 {
                continue;
            }
            let ratio = exterior_ior / f64::from(layer.ior());
            let sin2 = ratio * ratio * f64::from(exterior_sin2);
            if sin2 >= 1.0 {
                return Err(MediumStackError::TotalInternalReflection { layer: index });
            }
            let cosine = (1.0 - sin2).max(0.0).sqrt() as f32;
            let factor = layer_attenuation(*layer, cosine);
            for (channel, value) in attenuation.iter_mut().enumerate() {
                *value *= factor[channel];
            }
        }
        Ok(attenuation)
    }

    /// Volume-weighted (thickness-weighted) extinction mean free path of the
    /// whole stack, in metres.
    ///
    /// The stack is homogenised as a single equivalent medium:
    /// `sigma_t_bar = sum_i sigma_t_i * thickness_i / sum_i thickness_i`, and the
    /// reported path is `1 / sigma_t_bar` per channel. This is exact for a
    /// single-layer stack and a documented homogenisation for a layered one; a
    /// channel with no extinction, or a stack of zero total thickness, reports
    /// [`f32::INFINITY`].
    #[must_use]
    pub fn mean_free_path(&self) -> [f32; 3] {
        let total = self.total_thickness();
        if total <= 0.0 {
            return [f32::INFINITY; 3];
        }
        let mut sigma_t = [0.0; 3];
        for layer in &self.layers {
            let extinction = layer.sigma_t();
            for (channel, value) in sigma_t.iter_mut().enumerate() {
                *value += extinction[channel] * layer.thickness;
            }
        }
        let mut mean_free_path = [f32::INFINITY; 3];
        for (channel, value) in mean_free_path.iter_mut().enumerate() {
            let average = sigma_t[channel] / total;
            if average > 0.0 {
                *value = 1.0 / average;
            }
        }
        mean_free_path
    }

    /// Volume-weighted single-scattering albedo of the whole stack.
    ///
    /// `sum_i sigma_s_i * thickness_i / sum_i sigma_t_i * thickness_i` per
    /// channel, exact for one layer and a documented homogenisation otherwise.
    /// A channel with no extinction reports `0.0` instead of `NaN`.
    #[must_use]
    pub fn albedo(&self) -> [f32; 3] {
        let mut scattered = [0.0; 3];
        let mut extinguished = [0.0; 3];
        for layer in &self.layers {
            let extinction = layer.sigma_t();
            for (channel, value) in scattered.iter_mut().enumerate() {
                *value += layer.sigma_s[channel] * layer.thickness;
                extinguished[channel] += extinction[channel] * layer.thickness;
            }
        }
        let mut albedo = [0.0; 3];
        for (channel, value) in albedo.iter_mut().enumerate() {
            if extinguished[channel] > 0.0 {
                *value = scattered[channel] / extinguished[channel];
            }
        }
        albedo
    }

    /// `true` when no layer absorbs or scatters.
    #[must_use]
    pub fn is_lossless(&self) -> bool {
        self.layers.iter().all(|layer| layer.is_lossless())
    }

    /// `true` when no layer scatters (`sigma_s == 0` everywhere).
    #[must_use]
    pub fn is_non_scattering(&self) -> bool {
        self.layers.iter().all(|layer| layer.is_non_scattering())
    }

    /// Stable `FNV-1a` 64-bit fingerprint of the physical content.
    ///
    /// Covers the format version, the exterior medium, the substrate marker and
    /// every layer's absolute index, coefficients and thickness in order. The
    /// authoring name is deliberately excluded: renaming a stack is an identity
    /// change, not a content change, and must not invalidate derived caches. The
    /// result is sensitive to layer order (`[A, B]` and `[B, A]` differ) and to
    /// `-0.0` versus `0.0`; the latter is why [`Self::validate`] rejects negative
    /// zero, so the encoding stays canonical.
    #[must_use]
    pub fn content_hash(&self) -> u64 {
        let mut hash = FNV_OFFSET_BASIS;
        hash_byte(&mut hash, MEDIUM_STACK_VERSION);
        hash_f32(&mut hash, self.exterior.ior());
        for channel in self.exterior.absorption() {
            hash_f32(&mut hash, channel);
        }
        hash_f32(&mut hash, self.exterior.thickness());
        hash_byte(&mut hash, self.substrate.tag());
        if let Some(ior) = self.substrate.ior() {
            hash_f32(&mut hash, ior);
        }
        for layer in &self.layers {
            hash_f32(&mut hash, layer.ior());
            for channel in layer.sigma_a() {
                hash_f32(&mut hash, channel);
            }
            for channel in layer.sigma_s() {
                hash_f32(&mut hash, channel);
            }
            hash_f32(&mut hash, layer.thickness());
        }
        hash
    }

    /// Full revalidation of the identity bounds, the exterior medium, the
    /// substrate marker and every layer.
    pub fn validate(&self) -> Result<(), MediumStackError> {
        if self.stack_name.is_empty() {
            return Err(MediumStackError::EmptyStackName);
        }
        if self.stack_name.len() > MAX_MEDIUM_STACK_NAME_BYTES {
            return Err(MediumStackError::StackNameTooLong {
                found: self.stack_name.len(),
                max: MAX_MEDIUM_STACK_NAME_BYTES,
            });
        }
        self.exterior
            .validate()
            .map_err(|_| MediumStackError::InvalidExteriorMedium)?;
        self.substrate.validate()?;
        if self.layers.len() > MAX_MEDIUM_STACK_LAYERS {
            return Err(MediumStackError::TooManyLayers {
                found: self.layers.len(),
                max: MAX_MEDIUM_STACK_LAYERS,
            });
        }
        for (index, layer) in self.layers.iter().enumerate() {
            layer.validate().map_err(|error| error.at_layer(index))?;
        }
        Ok(())
    }

    /// Encodes the canonical little-endian record described in the module docs.
    ///
    /// Fails only on the configured bounds (identity length, byte budget, layer
    /// count); a validated stack is otherwise always representable.
    pub fn to_bytes(&self) -> Result<Vec<u8>, MediumStackError> {
        self.validate()?;
        let name = self.stack_name.as_bytes();
        if name.len() > MAX_MEDIUM_STACK_NAME_BYTES {
            return Err(MediumStackError::StackNameTooLong {
                found: name.len(),
                max: MAX_MEDIUM_STACK_NAME_BYTES,
            });
        }
        let opaque_ior = usize::from(self.substrate.ior().is_some());
        let length = 1
            + 4
            + name.len()
            + 4
            + 12
            + 4
            + 1
            + opaque_ior * 4
            + 1
            + MEDIUM_LAYER_BYTES * self.layers.len();
        if length > MAX_MEDIUM_STACK_BYTES {
            return Err(MediumStackError::ByteLimitExceeded {
                found: length,
                max: MAX_MEDIUM_STACK_BYTES,
            });
        }
        let mut bytes = Vec::with_capacity(length);
        bytes.push(MEDIUM_STACK_VERSION);
        bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
        bytes.extend_from_slice(name);
        bytes.extend_from_slice(&self.exterior.ior().to_le_bytes());
        for channel in self.exterior.absorption() {
            bytes.extend_from_slice(&channel.to_le_bytes());
        }
        bytes.extend_from_slice(&self.exterior.thickness().to_le_bytes());
        bytes.push(self.substrate.tag());
        if let Some(ior) = self.substrate.ior() {
            bytes.extend_from_slice(&ior.to_le_bytes());
        }
        bytes.push(self.layers.len() as u8);
        for layer in &self.layers {
            bytes.extend_from_slice(&layer.ior().to_le_bytes());
            for channel in layer.sigma_a() {
                bytes.extend_from_slice(&channel.to_le_bytes());
            }
            for channel in layer.sigma_s() {
                bytes.extend_from_slice(&channel.to_le_bytes());
            }
            bytes.extend_from_slice(&layer.thickness().to_le_bytes());
        }
        Ok(bytes)
    }

    /// Decodes a record produced by [`Self::to_bytes`].
    ///
    /// Accepts arbitrary untrusted bytes. Every length is bounds-checked against
    /// the remaining input before it is used, the layer cap and name cap are
    /// applied before any allocation that depends on them, and the decoded
    /// stack is re-validated (so a `NaN` payload, a negative coefficient, `-0.0`
    /// or an out-of-range index is reported as the same stable error a freshly
    /// authored stack would produce). Trailing bytes are rejected so two
    /// distinct byte strings can never decode to the same stack.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, MediumStackError> {
        if bytes.len() > MAX_MEDIUM_STACK_BYTES {
            return Err(MediumStackError::ByteLimitExceeded {
                found: bytes.len(),
                max: MAX_MEDIUM_STACK_BYTES,
            });
        }
        let mut reader = Reader { bytes, offset: 0 };
        let version = reader.u8()?;
        if version != MEDIUM_STACK_VERSION {
            return Err(MediumStackError::UnsupportedVersion { found: version });
        }
        let name_length = reader.u32()? as usize;
        if name_length > MAX_MEDIUM_STACK_NAME_BYTES {
            return Err(MediumStackError::StackNameTooLong {
                found: name_length,
                max: MAX_MEDIUM_STACK_NAME_BYTES,
            });
        }
        let name = reader.take(name_length)?;
        let name = core::str::from_utf8(name).map_err(|_| MediumStackError::InvalidUtf8Name)?;
        let exterior_ior = reader.f32()?;
        let exterior_absorption = [reader.f32()?, reader.f32()?, reader.f32()?];
        let exterior_thickness = reader.f32()?;
        let exterior = ExteriorMedium::new(exterior_ior, exterior_absorption, exterior_thickness)
            .map_err(|_| MediumStackError::InvalidExteriorMedium)?;
        let substrate = match reader.u8()? {
            0 => MediumSubstrate::Opaque { ior: reader.f32()? },
            1 => MediumSubstrate::Transmissive,
            found => return Err(MediumStackError::InvalidSubstrateTag { found }),
        };
        let layer_count = reader.u8()? as usize;
        if layer_count > MAX_MEDIUM_STACK_LAYERS {
            return Err(MediumStackError::TooManyLayers {
                found: layer_count,
                max: MAX_MEDIUM_STACK_LAYERS,
            });
        }
        if reader.remaining() < layer_count * MEDIUM_LAYER_BYTES {
            return Err(MediumStackError::Truncated {
                needed: layer_count * MEDIUM_LAYER_BYTES,
                available: reader.remaining(),
            });
        }
        let mut layers = Vec::with_capacity(layer_count);
        for index in 0..layer_count {
            let ior = reader.f32()?;
            let sigma_a = [reader.f32()?, reader.f32()?, reader.f32()?];
            let sigma_s = [reader.f32()?, reader.f32()?, reader.f32()?];
            let thickness = reader.f32()?;
            layers.push(
                MediumLayer::new(ior, sigma_a, sigma_s, thickness)
                    .map_err(|error| error.at_layer(index))?,
            );
        }
        let remaining = reader.remaining();
        if remaining != 0 {
            return Err(MediumStackError::TrailingBytes { remaining });
        }
        let stack = Self {
            stack_name: String::from(name),
            exterior,
            substrate,
            layers,
        };
        stack.validate()?;
        Ok(stack)
    }
}

/// Bounds-checked little-endian cursor over an untrusted byte slice.
struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], MediumStackError> {
        if self.remaining() < length {
            return Err(MediumStackError::Truncated {
                needed: length,
                available: self.remaining(),
            });
        }
        let start = self.offset;
        self.offset += length;
        Ok(&self.bytes[start..self.offset])
    }

    fn u8(&mut self) -> Result<u8, MediumStackError> {
        let slice = self.take(1)?;
        Ok(slice[0])
    }

    fn u32(&mut self) -> Result<u32, MediumStackError> {
        let slice = self.take(4)?;
        let mut raw = [0u8; 4];
        raw.copy_from_slice(slice);
        Ok(u32::from_le_bytes(raw))
    }

    fn f32(&mut self) -> Result<f32, MediumStackError> {
        let slice = self.take(4)?;
        let mut raw = [0u8; 4];
        raw.copy_from_slice(slice);
        Ok(f32::from_le_bytes(raw))
    }
}

/// Absolute index contract: finite and strictly positive.
fn validate_ior(ior: f32, target: MediumTarget) -> Result<(), MediumStackError> {
    if !ior.is_finite() {
        return Err(MediumStackError::NonFinite {
            target,
            field: MediumField::Ior,
        });
    }
    if ior <= 0.0 {
        return Err(MediumStackError::NonPositiveIor { target, value: ior });
    }
    Ok(())
}

/// Coefficient contract: finite, non-negative and not `-0.0`.
fn validate_coefficients(
    values: [f32; 3],
    field: MediumField,
    target: MediumTarget,
) -> Result<(), MediumStackError> {
    for value in values {
        if !value.is_finite() {
            return Err(MediumStackError::NonFinite { target, field });
        }
        if value < 0.0 {
            return Err(MediumStackError::NegativeCoefficient {
                target,
                field,
                value,
            });
        }
        if value == 0.0 && value.is_sign_negative() {
            return Err(MediumStackError::NegativeZero { target, field });
        }
    }
    Ok(())
}

/// Thickness contract: finite, non-negative and not `-0.0`.
fn validate_thickness(thickness: f32, target: MediumTarget) -> Result<(), MediumStackError> {
    if !thickness.is_finite() {
        return Err(MediumStackError::NonFinite {
            target,
            field: MediumField::Thickness,
        });
    }
    if thickness < 0.0 {
        return Err(MediumStackError::NegativeThickness {
            target,
            value: thickness,
        });
    }
    if thickness == 0.0 && thickness.is_sign_negative() {
        return Err(MediumStackError::NegativeZero {
            target,
            field: MediumField::Thickness,
        });
    }
    Ok(())
}

/// Direction cosine contract: finite and in `(0, 1]`.
fn validate_cosine(cosine: f32) -> Result<(), MediumStackError> {
    if !cosine.is_finite() || cosine <= 0.0 || cosine > 1.0 {
        return Err(MediumStackError::InvalidCosine { value: cosine });
    }
    Ok(())
}

/// `FNV-1a` step over one byte.
fn hash_byte(hash: &mut u64, byte: u8) {
    *hash = (*hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
}

/// `FNV-1a` step over one `f32`, hashed by its canonical little-endian bits.
fn hash_f32(hash: &mut u64, value: f32) {
    for byte in value.to_bits().to_le_bytes() {
        hash_byte(hash, byte);
    }
}
