//! Cold-path override catalogue derived from the committed surface schema/PCM.
//!
//! The generated layout currently omits range/unit metadata. Ranges are read
//! from the same embedded, trusted TOML asset using a deliberately narrow
//! field-section reader; unsupported predicates fail admission. Unit and color
//! semantics are explicit here until the upstream code generator emits them.

use super::*;
use crate::{MaterialRecord, SurfaceFieldLayout, SURFACE_CHANNELS, SURFACE_FIELDS, SURFACE_LOBES};
use alloc::string::ToString;

const SOURCE: &str = include_str!("../../../prism_material_schema/schema/surface.toml");

/// Explicit encoding; non-color vectors cannot masquerade as color values.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum InstanceColorSpace {
    NonColor,
    LinearSrgb,
    Srgb,
}

/// Author-facing units. Scene length follows the renderer's scene-unit scale.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InstanceUnit {
    Unitless,
    SceneLength,
    /// Absorption coefficients expressed per scene unit.
    InverseSceneLength,
    Micrometers,
    Nits,
    Radians,
    FacetsPerUvArea,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InstanceValueType {
    Scalar,
    Vector,
    Color,
    Boolean,
    Texture,
    Seed,
}

/// Every lane must be finite, even when the upper bound is positive infinity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstanceValueRange {
    pub min: f32,
    pub max: f32,
}

/// Union of work required after a successful frame-boundary publication.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct InstanceInvalidation(pub u32);

impl InstanceInvalidation {
    pub const PARAMETERS: Self = Self(1);
    pub const RESOURCES: Self = Self(2);
    pub const DYNAMIC_CHANNELS: Self = Self(4);
    pub const SHADING_CACHE: Self = Self(8);
    pub const TEMPORAL_HISTORY: Self = Self(16);
    pub const ALL: Self = Self(31);
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

/// Complete field admission policy. Permutation-affecting declarations remain
/// inspectable but are rejected by the instance writer, including reset writes.
#[derive(Clone, Debug, PartialEq)]
pub struct InstanceOverrideMetadata {
    pub value_type: InstanceValueType,
    pub unit: InstanceUnit,
    pub color_space: InstanceColorSpace,
    pub range: Option<InstanceValueRange>,
    pub dynamic: bool,
    pub affects_permutation: bool,
    pub network_sync: bool,
    pub invalidation: InstanceInvalidation,
    pub required_capabilities: CapabilitySet,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum OverrideTarget {
    Surface(usize),
    LayerSurface(usize, usize),
    LayerFrame(usize, u8),
    OpticalInput(usize, u8),
    Dynamic(u32),
    Texture(usize),
    Parameter(u32),
    Seed,
}

/// Read-only field descriptor, including its definition default.
#[derive(Clone, Debug)]
pub struct InstanceOverrideField {
    pub name: String,
    pub metadata: InstanceOverrideMetadata,
    pub default: InstanceOverrideValue,
    pub(super) target: OverrideTarget,
}

/// Immutable after definition admission. Only generated surface fields,
/// declared graph parameter slots and explicitly declared deterministic state
/// can be addressed. No arbitrary packed-word offsets are accepted.
#[derive(Clone, Debug)]
pub struct InstanceOverrideSchema {
    version: u32,
    pub(super) fields: BTreeMap<String, InstanceOverrideField>,
}

impl InstanceOverrideSchema {
    /// Generate surface, texture and PCM channel declarations. All network
    /// permissions start disabled and must be explicitly granted by the owner.
    pub fn from_surface(
        record: &MaterialRecord,
        textures: &[InstanceTextureRef],
    ) -> Result<Self, InstanceValidationError> {
        if textures.len() != record.textures.len() || textures.len() > MAX_INSTANCE_OVERRIDES {
            return Err(InstanceValidationError::InvalidDefinition);
        }
        for (key, expected) in [
            ("schema_version", crate::SURFACE_SCHEMA_VERSION),
            ("abi_version", crate::MATERIAL_ABI_VERSION),
        ] {
            let actual = SOURCE.lines().find_map(|line| {
                let (name, value) = line.split_once('=')?;
                (name.trim() == key)
                    .then(|| value.trim().parse::<u32>().ok())
                    .flatten()
            });
            if actual != Some(expected) {
                return Err(InstanceValidationError::SchemaMismatch);
            }
        }
        let mut schema = Self {
            version: MATERIAL_DEFINITION_VERSION,
            fields: BTreeMap::new(),
        };
        // All known lobes are packed only to obtain defaults for inspectable,
        // unavailable fields. Writes still use the frozen definition mask.
        let full =
            crate::SurfaceParameterBlock::from_full(&record.surface, crate::LobeMask::all()).pack();
        for (index, field) in SURFACE_FIELDS.iter().enumerate() {
            if !matches!(field.storage_type, "f32" | "vec4f") {
                return Err(InstanceValidationError::SchemaMismatch);
            }
            let offset = surface_offset(field, crate::LobeMask::all())
                .ok_or(InstanceValidationError::SchemaMismatch)?;
            let color = field.surface_field.ends_with("_color");
            let boolean = field.surface_field == "thin_walled";
            let value_type = if boolean {
                InstanceValueType::Boolean
            } else if color {
                InstanceValueType::Color
            } else if field.words == 4 {
                InstanceValueType::Vector
            } else {
                InstanceValueType::Scalar
            };
            let range = source_range(field).ok_or(InstanceValidationError::SchemaMismatch)?;
            let mut metadata = numeric_metadata(value_type, range, unit(field.surface_field));
            metadata.affects_permutation =
                boolean || surface_offset(field, record.lobe_mask()).is_none();
            let default = match value_type {
                InstanceValueType::Boolean => {
                    InstanceOverrideValue::Boolean(f32::from_bits(full[offset]) != 0.0)
                }
                InstanceValueType::Scalar => {
                    InstanceOverrideValue::Scalar(f32::from_bits(full[offset]))
                }
                _ => {
                    let value = core::array::from_fn(|lane| f32::from_bits(full[offset + lane]));
                    if color {
                        InstanceOverrideValue::Color {
                            value,
                            space: InstanceColorSpace::LinearSrgb,
                        }
                    } else {
                        InstanceOverrideValue::Vector(value)
                    }
                }
            };
            let name = field.surface_field.to_string();
            if schema
                .fields
                .insert(
                    name.clone(),
                    InstanceOverrideField {
                        name,
                        metadata,
                        default,
                        target: OverrideTarget::Surface(index),
                    },
                )
                .is_some()
            {
                return Err(InstanceValidationError::SchemaMismatch);
            }
        }
        for channel in SURFACE_CHANNELS {
            let mut metadata = numeric_metadata(
                InstanceValueType::Scalar,
                source_channel_range(channel.id).ok_or(InstanceValidationError::SchemaMismatch)?,
                InstanceUnit::Unitless,
            );
            metadata.invalidation = InstanceInvalidation::DYNAMIC_CHANNELS
                .union(InstanceInvalidation::SHADING_CACHE)
                .union(InstanceInvalidation::TEMPORAL_HISTORY);
            for capability in channel.requires_caps {
                let capability = prism_material_pcm::Capability::parse(capability)
                    .ok_or(InstanceValidationError::SchemaMismatch)?;
                metadata.required_capabilities.insert(capability);
            }
            let name = alloc::format!("channel:{}", channel.id);
            schema.fields.insert(
                name.clone(),
                InstanceOverrideField {
                    name,
                    metadata,
                    default: InstanceOverrideValue::Scalar(channel.default),
                    target: OverrideTarget::Dynamic(channel.header_word),
                },
            );
        }
        for (index, reference) in textures.iter().enumerate() {
            let name = record
                .optical_parameters
                .as_ref()
                .and_then(|data| {
                    data.texture_ranges()
                        .iter()
                        .enumerate()
                        .find(|(_, range)| {
                            index >= range.start as usize
                                && index < (range.start + range.count) as usize
                        })
                        .map(|(layer, range)| {
                            alloc::format!("layer:{layer}:texture:{}", index - range.start as usize)
                        })
                })
                .unwrap_or_else(|| alloc::format!("texture:{index}"));
            schema.fields.insert(
                name.clone(),
                InstanceOverrideField {
                    name,
                    metadata: InstanceOverrideMetadata {
                        value_type: InstanceValueType::Texture,
                        unit: InstanceUnit::Unitless,
                        color_space: reference.color_space,
                        range: None,
                        dynamic: true,
                        affects_permutation: false,
                        network_sync: false,
                        invalidation: InstanceInvalidation::RESOURCES
                            .union(InstanceInvalidation::SHADING_CACHE)
                            .union(InstanceInvalidation::TEMPORAL_HISTORY),
                        required_capabilities: CapabilitySet::EMPTY,
                    },
                    default: InstanceOverrideValue::Texture(reference.clone()),
                    target: OverrideTarget::Texture(index),
                },
            );
        }
        if let Some(optical) = &record.optical_parameters {
            for (layer, terminal) in optical.terminals().iter().enumerate() {
                if schema.fields.len() + SURFACE_FIELDS.len() + 3 > MAX_INSTANCE_SCHEMA_FIELDS {
                    return Err(InstanceValidationError::InputLimit);
                }
                let mut template = crate::fallback_material_record(record.handle, 1);
                template.surface = terminal.parameters;
                let generated = Self::from_surface(&template, &[])?;
                for (_, mut field) in generated.fields {
                    let OverrideTarget::Surface(index) = field.target else {
                        continue;
                    };
                    if surface_offset(
                        &SURFACE_FIELDS[index],
                        crate::directional_parameters::DIRECTIONAL_PARAMETER_LOBES,
                    )
                    .is_none()
                    {
                        continue;
                    }
                    field.name = alloc::format!("layer:{layer}:{}", field.name);
                    field.metadata.affects_permutation = false;
                    field.target = OverrideTarget::LayerSurface(layer, index);
                    schema.fields.insert(field.name.clone(), field);
                }
                for (kind, name, value, min, max) in [
                    (0, "normal", terminal.normal, -1.0, 1.0),
                    (1, "tangent", terminal.tangent, -1.0, 1.0),
                    (2, "beam", terminal.beam_transmittance, 0.0, 1.0),
                ] {
                    let name = alloc::format!("layer:{layer}:{name}");
                    schema.fields.insert(
                        name.clone(),
                        InstanceOverrideField {
                            name,
                            metadata: numeric_metadata(
                                InstanceValueType::Vector,
                                InstanceValueRange { min, max },
                                InstanceUnit::Unitless,
                            ),
                            default: InstanceOverrideValue::Vector([
                                value[0], value[1], value[2], 0.0,
                            ]),
                            target: OverrideTarget::LayerFrame(layer, kind),
                        },
                    );
                }
            }
            use crate::directional_parameters::DirectionalInputValue as Input;
            for (index, (slot, value)) in optical
                .layout()
                .inputs()
                .iter()
                .zip(optical.inputs())
                .enumerate()
            {
                // One source has one set of names even when several layers use
                // it. IOR pairs and absorption/thickness validate together later.
                let mut declarations = Vec::new();
                match *value {
                    Input::Scalar(v) | Input::Coverage(v) => declarations.push((
                        "value",
                        InstanceOverrideValue::Scalar(v),
                        InstanceValueType::Scalar,
                        InstanceUnit::Unitless,
                        0.0,
                        1.0,
                    )),
                    Input::Interface { eta_a, eta_b, .. } => {
                        for (name, v) in [("eta_a", eta_a), ("eta_b", eta_b)] {
                            declarations.push((
                                name,
                                InstanceOverrideValue::Scalar(v),
                                InstanceValueType::Scalar,
                                InstanceUnit::Unitless,
                                f32::MIN_POSITIVE,
                                f32::MAX,
                            ));
                        }
                        // Only rough-capable interfaces expose a writable
                        // roughness lane; smooth interfaces keep word 2 zero.
                        if slot.rough_capable {
                            let Input::Interface {
                                roughness,
                                normal_variance,
                                ..
                            } = *value
                            else {
                                unreachable!()
                            };
                            declarations.push((
                                "roughness",
                                InstanceOverrideValue::Scalar(roughness),
                                InstanceValueType::Scalar,
                                InstanceUnit::Unitless,
                                0.0,
                                1.0,
                            ));
                            // Word 3 carries the authored geometric normal
                            // variance. It is a lobe-widening hint, not a
                            // topology change, so it never affects the
                            // permutation key; smooth interfaces keep it 0.
                            declarations.push((
                                "normal_variance",
                                InstanceOverrideValue::Scalar(normal_variance),
                                InstanceValueType::Scalar,
                                InstanceUnit::Unitless,
                                0.0,
                                1.0,
                            ));
                        }
                    }
                    Input::Medium {
                        absorption,
                        thickness,
                    } => {
                        declarations.push((
                            "absorption",
                            InstanceOverrideValue::Vector([
                                absorption[0],
                                absorption[1],
                                absorption[2],
                                0.0,
                            ]),
                            InstanceValueType::Vector,
                            InstanceUnit::InverseSceneLength,
                            0.0,
                            f32::MAX,
                        ));
                        declarations.push((
                            "thickness",
                            InstanceOverrideValue::Scalar(thickness),
                            InstanceValueType::Scalar,
                            InstanceUnit::SceneLength,
                            0.0,
                            f32::MAX,
                        ));
                    }
                }
                if schema.fields.len() + declarations.len() > MAX_INSTANCE_SCHEMA_FIELDS {
                    return Err(InstanceValidationError::InputLimit);
                }
                for (lane, (suffix, default, kind, unit, min, max)) in
                    declarations.into_iter().enumerate()
                {
                    let name = alloc::format!("optical:{}:{suffix}", slot.node.get());
                    schema.fields.insert(
                        name.clone(),
                        InstanceOverrideField {
                            name,
                            default,
                            target: OverrideTarget::OpticalInput(index, lane as u8),
                            metadata: numeric_metadata(kind, InstanceValueRange { min, max }, unit),
                        },
                    );
                }
            }
        }
        Ok(schema)
    }

    pub fn version(&self) -> u32 {
        self.version
    }
    pub fn fields(&self) -> impl Iterator<Item = &InstanceOverrideField> {
        self.fields.values()
    }
    pub fn field(&self, name: &str) -> Option<&InstanceOverrideField> {
        self.fields.get(name)
    }

    /// Permissions can only be narrowed for generated static fields. Network
    /// permission is explicit; it never changes type/range/layout admission.
    pub fn set_permissions(
        &mut self,
        name: &str,
        dynamic: bool,
        network_sync: bool,
    ) -> Result<(), InstanceValidationError> {
        let field = self
            .fields
            .get_mut(name)
            .ok_or_else(|| InstanceValidationError::UnknownField(name.to_string()))?;
        if field.metadata.affects_permutation && (dynamic || network_sync) {
            return Err(InstanceValidationError::DefinitionChangeRequired(
                name.to_string(),
            ));
        }
        field.metadata.dynamic = dynamic;
        field.metadata.network_sync = network_sync;
        Ok(())
    }

    /// Compiler-provided graph parameter declaration, including layer weights.
    /// Definition admission later proves the slot and default against the live
    /// graph. The snapshot exports values for the parameter-table consumer.
    pub fn declare_parameter(
        &mut self,
        slot: u32,
        default: crate::MaterialValue,
        metadata: InstanceOverrideMetadata,
    ) -> Result<(), InstanceValidationError> {
        let default = match default {
            crate::MaterialValue::Scalar(value) => InstanceOverrideValue::Scalar(value),
            crate::MaterialValue::Boolean(value) => InstanceOverrideValue::Boolean(value),
            crate::MaterialValue::Vector(value)
                if metadata.value_type == InstanceValueType::Color =>
            {
                InstanceOverrideValue::Color {
                    value,
                    space: metadata.color_space,
                }
            }
            crate::MaterialValue::Vector(value) => InstanceOverrideValue::Vector(value),
        };
        self.insert_extra(
            alloc::format!("parameter:{slot}"),
            default,
            metadata,
            OverrideTarget::Parameter(slot),
        )
    }

    /// Deterministic state has no GPU address representation. Its consumer is
    /// responsible for applying the declared invalidation at the frame boundary.
    pub fn declare_seed(
        &mut self,
        name: &str,
        default: u32,
        network_sync: bool,
    ) -> Result<(), InstanceValidationError> {
        if name.is_empty() || name.len() > 96 {
            return Err(InstanceValidationError::InputLimit);
        }
        self.insert_extra(
            alloc::format!("state:{name}"),
            InstanceOverrideValue::Seed(default),
            InstanceOverrideMetadata {
                value_type: InstanceValueType::Seed,
                unit: InstanceUnit::Unitless,
                color_space: InstanceColorSpace::NonColor,
                range: None,
                dynamic: true,
                affects_permutation: false,
                network_sync,
                invalidation: InstanceInvalidation::PARAMETERS
                    .union(InstanceInvalidation::TEMPORAL_HISTORY),
                required_capabilities: CapabilitySet::EMPTY,
            },
            OverrideTarget::Seed,
        )
    }

    fn insert_extra(
        &mut self,
        name: String,
        default: InstanceOverrideValue,
        metadata: InstanceOverrideMetadata,
        target: OverrideTarget,
    ) -> Result<(), InstanceValidationError> {
        if self.fields.len() >= MAX_INSTANCE_SCHEMA_FIELDS || self.fields.contains_key(&name) {
            return Err(InstanceValidationError::InputLimit);
        }
        validate_metadata(&metadata)?;
        validate_value(&name, &metadata, &default)?;
        self.fields.insert(
            name.clone(),
            InstanceOverrideField {
                name,
                metadata,
                default,
                target,
            },
        );
        Ok(())
    }
}

pub(super) fn numeric_metadata(
    value_type: InstanceValueType,
    range: InstanceValueRange,
    unit: InstanceUnit,
) -> InstanceOverrideMetadata {
    InstanceOverrideMetadata {
        value_type,
        unit,
        color_space: if value_type == InstanceValueType::Color {
            InstanceColorSpace::LinearSrgb
        } else {
            InstanceColorSpace::NonColor
        },
        range: Some(range),
        dynamic: true,
        affects_permutation: false,
        network_sync: false,
        invalidation: InstanceInvalidation::PARAMETERS
            .union(InstanceInvalidation::SHADING_CACHE)
            .union(InstanceInvalidation::TEMPORAL_HISTORY),
        required_capabilities: CapabilitySet::EMPTY,
    }
}

fn validate_metadata(metadata: &InstanceOverrideMetadata) -> Result<(), InstanceValidationError> {
    let numeric = matches!(
        metadata.value_type,
        InstanceValueType::Scalar
            | InstanceValueType::Vector
            | InstanceValueType::Color
            | InstanceValueType::Boolean
    );
    if numeric != metadata.range.is_some()
        || (metadata.value_type == InstanceValueType::Color)
            != (metadata.color_space != InstanceColorSpace::NonColor)
        || metadata.invalidation.0 & !InstanceInvalidation::ALL.0 != 0
    {
        return Err(InstanceValidationError::SchemaMismatch);
    }
    if let Some(range) = metadata.range
        && (!range.min.is_finite() || range.max.is_nan() || range.max < range.min)
    {
        return Err(InstanceValidationError::SchemaMismatch);
    }
    Ok(())
}

pub(super) fn validate_value(
    name: &str,
    metadata: &InstanceOverrideMetadata,
    value: &InstanceOverrideValue,
) -> Result<(), InstanceValidationError> {
    let (kind, lanes): (InstanceValueType, &[f32]) = match value {
        InstanceOverrideValue::Scalar(value) => {
            (InstanceValueType::Scalar, core::slice::from_ref(value))
        }
        InstanceOverrideValue::Vector(value) => (InstanceValueType::Vector, value),
        InstanceOverrideValue::Color { value, space } => {
            if *space != metadata.color_space {
                return Err(InstanceValidationError::ColorSpace(name.to_string()));
            }
            (InstanceValueType::Color, value)
        }
        InstanceOverrideValue::Boolean(_) => (InstanceValueType::Boolean, &[]),
        InstanceOverrideValue::Seed(_) => (InstanceValueType::Seed, &[]),
        InstanceOverrideValue::Texture(texture) => {
            if texture.color_space != metadata.color_space {
                return Err(InstanceValidationError::ColorSpace(name.to_string()));
            }
            if texture.generation == 0 || texture.asset == [0; 32] {
                return Err(InstanceValidationError::InvalidValue(name.to_string()));
            }
            (InstanceValueType::Texture, &[])
        }
    };
    if kind != metadata.value_type {
        return Err(InstanceValidationError::TypeMismatch(name.to_string()));
    }
    if let Some(range) = metadata.range {
        for lane in lanes {
            if !lane.is_finite() || *lane < range.min || *lane > range.max {
                return Err(InstanceValidationError::InvalidValue(name.to_string()));
            }
        }
        if let InstanceOverrideValue::Boolean(value) = value {
            let lane = if *value { 1.0 } else { 0.0 };
            if lane < range.min || lane > range.max {
                return Err(InstanceValidationError::InvalidValue(name.to_string()));
            }
        }
    }
    Ok(())
}

pub(super) fn surface_offset(field: &SurfaceFieldLayout, mask: crate::LobeMask) -> Option<usize> {
    let mut offset = crate::SURFACE_CORE_WORDS;
    if let Some(owner) = field.lobe {
        for lobe in SURFACE_LOBES {
            if lobe.id == owner {
                return (mask.0 & lobe.mask_bits != 0).then_some(offset + field.pack_slot as usize);
            }
            if mask.0 & lobe.mask_bits != 0 {
                offset += lobe.words;
            }
        }
        None
    } else {
        Some(field.pack_slot as usize)
    }
}

fn unit(name: &str) -> InstanceUnit {
    match name {
        "emission_luminance" => InstanceUnit::Nits,
        "thin_film_thickness" => InstanceUnit::Micrometers,
        "thickness" | "subsurface_radius" => InstanceUnit::SceneLength,
        "glint_bin_half_width" => InstanceUnit::Radians,
        "glint_density" => InstanceUnit::FacetsPerUvArea,
        _ => InstanceUnit::Unitless,
    }
}

/// This reader accepts only literal inclusive numeric predicates from the
/// committed field sections. It never interprets user-supplied TOML or code.
fn source_range(field: &SurfaceFieldLayout) -> Option<InstanceValueRange> {
    let mut lobe = None;
    let mut in_field = false;
    let mut name = None;
    for line in SOURCE.lines().map(str::trim) {
        if line.starts_with('[') {
            in_field = line == "[[core.field]]" || line == "[[lobe.field]]";
            name = None;
            if line == "[core]" || line == "[[lobe]]" {
                lobe = None;
            }
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let value = value.trim().trim_matches('"');
        match key.trim() {
            "id" if !in_field => lobe = Some(value),
            "name" if in_field => name = Some(value),
            "valid" if in_field && lobe == field.lobe && name == Some(field.name) => {
                return parse_range(value);
            }
            _ => {}
        }
    }
    None
}

fn source_channel_range(id: &str) -> Option<InstanceValueRange> {
    let mut in_channel = false;
    let mut name = None;
    for line in SOURCE.lines().map(str::trim) {
        if line.starts_with('[') {
            in_channel = line == "[[channel]]";
            name = None;
            continue;
        }
        if !in_channel {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let value = value.trim().trim_matches('"');
        match key.trim() {
            "id" => name = Some(value),
            "valid" if name == Some(id) => return parse_range(value),
            _ => {}
        }
    }
    None
}

fn parse_range(expression: &str) -> Option<InstanceValueRange> {
    let (min, max) = expression.split_once("..=")?;
    let range = InstanceValueRange {
        min: min.parse().ok()?,
        max: if max == "inf" {
            f32::INFINITY
        } else {
            max.parse().ok()?
        },
    };
    (range.min.is_finite() && !range.max.is_nan() && range.min <= range.max).then_some(range)
}
