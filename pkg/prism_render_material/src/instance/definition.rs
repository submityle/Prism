//! Immutable, versioned definitions and identity-free program topology keys.

use super::schema::{validate_value, OverrideTarget};
use super::*;
use crate::{MaterialGraph, MaterialNode, MaterialRecord, MaterialValue, NormalizedMaterial};
use alloc::collections::BTreeSet;

/// Compilation identity has no instance handle, definition id, resource heap
/// address or device generation. Artifact bytes are the compiler's stable
/// content digest, not a shader registry's dense runtime table index.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct MaterialProgramTopologyKey {
    pub material_abi_version: u32,
    pub compiled_artifact: [u8; 32],
    pub topology_hash: u64,
    pub resource_layout_hash: u64,
}

/// Inputs to definition admission. Template handle/revision are discarded;
/// runtime identity is supplied by each instance only after validation.
pub struct MaterialDefinitionDescriptor {
    pub version: u32,
    pub reference: MaterialDefinitionRef,
    pub graph: MaterialGraph,
    pub template: MaterialRecord,
    pub override_schema: InstanceOverrideSchema,
    pub default_textures: Vec<InstanceTextureRef>,
    pub compiled_artifact: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct MaterialDefinition {
    pub(super) reference: MaterialDefinitionRef,
    graph: MaterialGraph,
    normalized: NormalizedMaterial,
    pub(super) template: MaterialRecord,
    pub(super) schema: InstanceOverrideSchema,
    pub(super) default_textures: Vec<InstanceTextureRef>,
    pub(super) program_key: MaterialProgramTopologyKey,
}

impl MaterialDefinition {
    /// Validate a bounded author graph, frozen layout, defaults and every
    /// declared parameter slot before admitting the executable definition.
    pub fn new(
        mut descriptor: MaterialDefinitionDescriptor,
    ) -> Result<Self, InstanceValidationError> {
        if descriptor.version != MATERIAL_DEFINITION_VERSION {
            return Err(InstanceValidationError::UnsupportedVersion(
                descriptor.version,
            ));
        }
        if descriptor.reference.id.0 == 0
            || descriptor.reference.revision == 0
            || descriptor.compiled_artifact == [0; 32]
            || descriptor.graph.nodes.len() > 1024
            || descriptor.override_schema.fields.len() > MAX_INSTANCE_SCHEMA_FIELDS
        {
            return Err(InstanceValidationError::InvalidDefinition);
        }
        for node in descriptor.graph.nodes.values() {
            validate_node(node)?;
        }
        let normalized = descriptor
            .graph
            .normalize()
            .map_err(InstanceValidationError::Graph)?;
        let template = &descriptor.template;
        if template.features != normalized.features
            || template.render_class != normalized.render_class
            || template.closure_mask != normalized.closure_mask
            || template.response_plan != normalized.plan
            || template.optical_program != normalized.optical_program
            || !matches!(template.surface.thin_walled, 0.0 | 1.0)
            || template
                .textures
                .iter()
                .any(|row| !row.sampler_policy().is_valid())
            || template.optical_parameters.as_ref().is_some_and(|p| {
                p.validate_textures(&template.textures).is_err()
                    || !template
                        .optical_program
                        .as_ref()
                        .is_some_and(|program| p.layout().matches(program))
            })
        {
            return Err(InstanceValidationError::InvalidDefinition);
        }
        let canonical =
            InstanceOverrideSchema::from_surface(template, &descriptor.default_textures)?;
        for (name, generated) in &canonical.fields {
            let provided = descriptor
                .override_schema
                .fields
                .get(name)
                .ok_or(InstanceValidationError::SchemaMismatch)?;
            let mut metadata = provided.metadata.clone();
            metadata.dynamic = generated.metadata.dynamic;
            metadata.network_sync = generated.metadata.network_sync;
            if metadata != generated.metadata
                || provided.default != generated.default
                || provided.target != generated.target
            {
                return Err(InstanceValidationError::SchemaMismatch);
            }
        }
        let mut parameters = BTreeMap::new();
        for (_, node) in &normalized.nodes {
            if let MaterialNode::Parameter { slot, default } = node
                && let Some(previous) = parameters.insert(*slot, *default)
                && previous != *default
            {
                return Err(InstanceValidationError::SchemaMismatch);
            }
        }
        let mut declared = BTreeSet::new();
        for field in descriptor.override_schema.fields.values() {
            validate_value(&field.name, &field.metadata, &field.default)?;
            match field.target {
                OverrideTarget::Parameter(slot) => {
                    let actual = material_value(&field.default)
                        .ok_or(InstanceValidationError::SchemaMismatch)?;
                    if parameters.get(&slot) != Some(&actual) || !declared.insert(slot) {
                        return Err(InstanceValidationError::SchemaMismatch);
                    }
                }
                OverrideTarget::Seed => {}
                _ if !canonical.fields.contains_key(&field.name) => {
                    return Err(InstanceValidationError::SchemaMismatch)
                }
                _ => {}
            }
        }
        if parameters.len() != declared.len() {
            return Err(InstanceValidationError::SchemaMismatch);
        }
        // GPU locations are not part of a definition's persistent identity.
        descriptor.template.handle = GenerationalHandle {
            index: 0,
            generation: 0,
        };
        descriptor.template.revision = 0;
        let program_key = MaterialProgramTopologyKey {
            material_abi_version: crate::MATERIAL_ABI_VERSION,
            compiled_artifact: descriptor.compiled_artifact,
            topology_hash: schema_topology_hash(
                &normalized,
                &descriptor.override_schema,
                descriptor
                    .template
                    .optical_parameters
                    .as_ref()
                    .map(|data| data.layout().hash()),
            ),
            resource_layout_hash: layout_hash(&descriptor.template),
        };
        Ok(Self {
            reference: descriptor.reference,
            graph: descriptor.graph,
            normalized,
            template: descriptor.template,
            schema: descriptor.override_schema,
            default_textures: descriptor.default_textures,
            program_key,
        })
    }

    pub fn reference(&self) -> MaterialDefinitionRef {
        self.reference
    }
    pub fn graph(&self) -> &MaterialGraph {
        &self.graph
    }
    pub fn normalized(&self) -> &NormalizedMaterial {
        &self.normalized
    }
    pub fn template(&self) -> &MaterialRecord {
        &self.template
    }
    pub fn override_schema(&self) -> &InstanceOverrideSchema {
        &self.schema
    }
    pub fn program_key(&self) -> MaterialProgramTopologyKey {
        self.program_key
    }
}

pub(super) fn material_value(value: &InstanceOverrideValue) -> Option<MaterialValue> {
    match value {
        InstanceOverrideValue::Scalar(value) => Some(MaterialValue::Scalar(*value)),
        InstanceOverrideValue::Vector(value) | InstanceOverrideValue::Color { value, .. } => {
            Some(MaterialValue::Vector(*value))
        }
        InstanceOverrideValue::Boolean(value) => Some(MaterialValue::Boolean(*value)),
        _ => None,
    }
}

fn validate_node(node: &MaterialNode) -> Result<(), InstanceValidationError> {
    let valid = match node {
        MaterialNode::Constant(value) | MaterialNode::Parameter { default: value, .. } => {
            match value {
                MaterialValue::Scalar(value) => value.is_finite(),
                MaterialValue::Vector(value) => value.iter().all(|v| v.is_finite()),
                MaterialValue::Boolean(_) => true,
            }
        }
        MaterialNode::Noise { scale, .. } => scale.is_finite() && *scale >= 0.0,
        MaterialNode::Curve { points, .. } => {
            !points.is_empty()
                && points.len() <= 4096
                && points.iter().all(|p| p.iter().all(|v| v.is_finite()))
                && points.windows(2).all(|p| p[0][0] < p[1][0])
        }
        _ => true,
    };
    if valid {
        Ok(())
    } else {
        Err(InstanceValidationError::InvalidDefinition)
    }
}

pub(super) fn hash_material_value(hash: &mut ContentHasher, value: &MaterialValue) {
    match value {
        MaterialValue::Scalar(value) => {
            hash.u32(0);
            hash.u32(canonical_float(*value));
        }
        MaterialValue::Vector(value) => {
            hash.u32(1);
            for lane in value {
                hash.u32(canonical_float(*lane));
            }
        }
        MaterialValue::Boolean(value) => {
            hash.u32(2);
            hash.u32(u32::from(*value));
        }
    }
}

pub(super) fn canonical_float(value: f32) -> u32 {
    if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

fn topology_hash(material: &NormalizedMaterial, bound_optical_layout: Option<u64>) -> u64 {
    let mut hash = ContentHasher::new();
    hash.text("Prism.MaterialTopology.v2");
    hash.u32(material.output.0);
    hash.u64(material.nodes.len() as u64);
    for (id, node) in &material.nodes {
        hash.u32(id.0);
        match node {
            MaterialNode::Constant(value) => {
                hash.u32(0);
                hash_material_value(&mut hash, value);
            }
            MaterialNode::Uv => hash.u32(1),
            MaterialNode::Noise { scale, seed } => {
                hash.u32(2);
                hash.u32(canonical_float(*scale));
                hash.u32(*seed);
            }
            MaterialNode::Curve { input, points } => {
                hash.u32(3);
                hash.u32(input.0);
                hash.u64(points.len() as u64);
                for point in points {
                    for v in point {
                        hash.u32(canonical_float(*v));
                    }
                }
            }
            MaterialNode::Parameter { slot, default } => {
                hash.u32(4);
                hash.u32(*slot);
                // The value is instance data; only the declared port type is
                // executable topology, including when defaults change later.
                hash.u32(match default {
                    MaterialValue::Scalar(_) => 0,
                    MaterialValue::Vector(_) => 1,
                    MaterialValue::Boolean(_) => 2,
                });
            }
            MaterialNode::TextureSample { texture_slot, uv } => {
                hash.u32(5);
                hash.u32(*texture_slot);
                hash.u32(uv.0);
            }
            MaterialNode::Add(a, b) | MaterialNode::Multiply(a, b) => {
                hash.u32(if matches!(node, MaterialNode::Add(..)) {
                    6
                } else {
                    7
                });
                hash.u32(a.0);
                hash.u32(b.0);
            }
            MaterialNode::Blend { a, b, weight } => {
                hash.u32(8);
                hash.u32(a.0);
                hash.u32(b.0);
                hash.u32(weight.0);
            }
            MaterialNode::Closure { kind, inputs } => {
                hash.u32(9);
                hash.u32(*kind as u32);
                hash.u64(inputs.len() as u64);
                for input in inputs {
                    hash.u32(input.0);
                }
            }
        }
    }
    hash.u32(material.closure_mask);
    hash.u32(material.features.0);
    hash.u32(material.render_class as u32);
    match &material.plan {
        crate::ShadingPlan::Single { program } => {
            hash.u32(0);
            hash_program(&mut hash, *program);
        }
        crate::ShadingPlan::MaskBlend {
            left,
            right,
            mask,
            domain,
        } => {
            hash.u32(1);
            hash_program(&mut hash, *left);
            hash_program(&mut hash, *right);
            match mask {
                crate::ResponseMaskSource::Texture(name) => {
                    hash.u32(0);
                    hash.text(name);
                }
                crate::ResponseMaskSource::VertexAttr => hash.u32(1),
                crate::ResponseMaskSource::UvChannel => hash.u32(2),
                crate::ResponseMaskSource::RegionMask => hash.u32(3),
                crate::ResponseMaskSource::Channel(name) => {
                    hash.u32(4);
                    hash.text(name);
                }
            }
            match domain {
                crate::BlendDomain::FullRadiance => hash.u32(0),
                crate::BlendDomain::DirectOnly => hash.u32(1),
                crate::BlendDomain::CustomChannelMask(mask) => {
                    hash.u32(2);
                    hash.u32(mask.0);
                }
            }
        }
    }
    hash.u32(u32::from(bound_optical_layout.is_some()));
    hash.u64(bound_optical_layout.unwrap_or_else(|| {
        material
            .optical_program
            .as_ref()
            .map_or(0, |p| p.hash().get())
    }));
    hash.finish()
}

fn hash_program(hash: &mut ContentHasher, program: crate::ProgramRef) {
    match program {
        crate::ProgramRef::Builtin(program) => {
            hash.u32(0);
            hash.u32(program as u32);
        }
        crate::ProgramRef::Registered(id) => {
            hash.u32(1);
            hash.u32(id.0);
        }
    }
}

fn schema_topology_hash(
    material: &NormalizedMaterial,
    schema: &InstanceOverrideSchema,
    bound_optical_layout: Option<u64>,
) -> u64 {
    let mut hash = ContentHasher::new();
    hash.text("Prism.MaterialStaticParameters.v1");
    hash.u64(topology_hash(material, bound_optical_layout));
    for field in schema.fields.values() {
        if let OverrideTarget::Parameter(slot) = field.target {
            hash.u32(slot);
            hash.u32(u32::from(field.metadata.affects_permutation));
            if field.metadata.affects_permutation {
                // Static parameter defaults are executable switches. Ordinary
                // parameter defaults remain data and do not multiply programs.
                if let Some(value) = material_value(&field.default) {
                    hash_material_value(&mut hash, &value);
                }
            }
        }
    }
    hash.finish()
}

fn layout_hash(record: &MaterialRecord) -> u64 {
    let mut hash = ContentHasher::new();
    hash.text("Prism.MaterialLayout.v1");
    hash.u32(crate::MATERIAL_ABI_VERSION);
    hash.u64(
        record
            .optical_parameters
            .as_ref()
            .map_or(0, |p| p.layout().hash()),
    );
    hash.u32(record.domain as u32);
    if let Some(data) = &record.optical_parameters {
        hash.u32(data.base_texture_count());
        for range in data.texture_ranges() {
            hash.u32(range.start);
            hash.u32(range.count);
        }
    }
    hash.u32(record.render_domain as u32);
    hash.u32(record.lobe_mask().0);
    hash.u32(canonical_float(record.surface.thin_walled));
    hash.u64(record.textures.len() as u64);
    for texture in &record.textures {
        hash.u32(texture.semantic);
        // Sampler *identity* and current heap position are runtime data. A
        // sampler layout change must carry a new compiler artifact digest.
        hash.u32(u32::from(
            texture.virtual_texture_id != crate::NO_VIRTUAL_TEXTURE,
        ));
    }
    hash.finish()
}

/// Explicit validation/diagnostic reasons; unknown or unauthorized input is
/// never sanitized into a successful default publication.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InstanceValidationError {
    UnsupportedVersion(u32),
    InvalidDefinition,
    SchemaMismatch,
    Graph(crate::MaterialValidationError),
    InputLimit,
    InvalidHandle,
    StaleRevision,
    Registry(crate::MaterialRegistryError),
    Optical(crate::OpticalCodegenError),
    UnknownDefinition(MaterialDefinitionRef),
    UnknownField(String),
    DuplicateField(String),
    DuplicateInstance,
    InvalidValue(String),
    TypeMismatch(String),
    ColorSpace(String),
    DynamicUpdateDenied(String),
    NetworkUpdateDenied(String),
    DefinitionChangeRequired(String),
    MissingCapability(String),
    Texture {
        slot: usize,
        reason: InstanceTextureError,
    },
}

impl core::fmt::Display for InstanceValidationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "material instance admission failed: {self:?}")
    }
}
impl core::error::Error for InstanceValidationError {}
