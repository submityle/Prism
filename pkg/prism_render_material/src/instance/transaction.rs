//! Side-effect-free prepare and all-or-nothing CPU frame-boundary commit.

use super::definition::{canonical_float, hash_material_value, material_value};
use super::schema::{surface_offset, validate_value, OverrideTarget};
use super::*;
use alloc::{collections::BTreeSet, string::ToString};

#[derive(Clone, Debug)]
struct InstanceSlot {
    generation: u32,
    revision: u32,
    snapshot: Option<Arc<MaterialInstanceSnapshot>>,
}

/// One rejected instance, with its last valid snapshot when one exists.
/// A new rejected instance has no published row: the caller can select its
/// explicit diagnostic material without contaminating another instance.
#[derive(Clone, Debug)]
pub struct RejectedMaterialInstance {
    pub handle: GenerationalHandle,
    pub revision: u32,
    pub reason: InstanceValidationError,
    pub previous: Option<Arc<MaterialInstanceSnapshot>>,
}

/// Unforgeable preparation receipt tied to one store and publication epoch.
/// Resource/definition leases live inside the accepted snapshots themselves.
pub struct PreparedInstanceBatch {
    owner: Arc<()>,
    expected_epoch: u64,
    context: InstanceResourceContext,
    pub(super) accepted: Vec<Arc<MaterialInstanceSnapshot>>,
    pub(super) rejected: Vec<RejectedMaterialInstance>,
}

impl PreparedInstanceBatch {
    pub fn accepted(&self) -> &[Arc<MaterialInstanceSnapshot>] {
        &self.accepted
    }
    pub fn rejected(&self) -> &[RejectedMaterialInstance] {
        &self.rejected
    }
    pub fn expected_epoch(&self) -> u64 {
        self.expected_epoch
    }
}

/// CPU publication report. These rows have not been submitted to the GPU.
pub struct InstanceCommitReport {
    pub epoch: u64,
    pub published: Vec<Arc<MaterialInstanceSnapshot>>,
    pub rejected: Vec<RejectedMaterialInstance>,
}

impl InstanceCommitReport {
    /// Exact CPU groups for a later structured upload/indirection consumer.
    pub fn groups(&self) -> BTreeMap<InstanceBatchKey, Vec<GenerationalHandle>> {
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for snapshot in &self.published {
            groups
                .entry(snapshot.batch_key.clone())
                .or_default()
                .push(snapshot.record.handle);
        }
        groups
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InstanceCommitError {
    ForeignPreparation,
    StalePreparation,
    EpochExhausted,
    StaleDefinition,
    InvalidResourceContext,
    InvalidHandle,
}

impl core::fmt::Display for InstanceCommitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "material instance publication failed: {self:?}")
    }
}
impl core::error::Error for InstanceCommitError {}

/// Authoritative CPU state. Definitions, instances and resource context share
/// one epoch, so a prepared receipt cannot straddle an intervening hot reload,
/// device recovery, retirement or residency publication.
pub struct MaterialInstanceStore {
    owner: Arc<()>,
    epoch: u64,
    context: InstanceResourceContext,
    definitions: BTreeMap<MaterialDefinitionId, Arc<MaterialDefinition>>,
    slots: BTreeMap<u32, InstanceSlot>,
}

impl MaterialInstanceStore {
    pub fn new(context: InstanceResourceContext) -> Result<Self, InstanceCommitError> {
        if context.device_generation == 0 || context.resource_epoch == 0 {
            return Err(InstanceCommitError::InvalidResourceContext);
        }
        Ok(Self {
            owner: Arc::new(()),
            epoch: 1,
            context,
            definitions: BTreeMap::new(),
            slots: BTreeMap::new(),
        })
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    pub fn resource_context(&self) -> InstanceResourceContext {
        self.context
    }

    /// Hot reload replaces only the current definition pointer. Existing frame
    /// and instance snapshots continue owning their exact old revision.
    pub fn publish_definition(
        &mut self,
        definition: MaterialDefinition,
    ) -> Result<Arc<MaterialDefinition>, InstanceCommitError> {
        if self
            .definitions
            .get(&definition.reference.id)
            .is_some_and(|old| old.reference.revision >= definition.reference.revision)
        {
            return Err(InstanceCommitError::StaleDefinition);
        }
        let epoch = self.next_epoch()?;
        let definition = Arc::new(definition);
        self.definitions
            .insert(definition.reference.id, definition.clone());
        self.epoch = epoch;
        Ok(definition)
    }

    pub fn definition(&self, reference: MaterialDefinitionRef) -> Option<&Arc<MaterialDefinition>> {
        self.definitions
            .get(&reference.id)
            .filter(|definition| definition.reference == reference)
    }

    pub fn snapshot(&self, handle: GenerationalHandle) -> Option<&Arc<MaterialInstanceSnapshot>> {
        self.slots
            .get(&handle.index)
            .filter(|slot| slot.generation == handle.generation)?
            .snapshot
            .as_ref()
    }

    /// Called by the resource owner at the same CPU frame boundary. Epochs are
    /// strictly monotonic even across device recovery to prevent ABA receipts.
    pub fn set_resource_context(
        &mut self,
        context: InstanceResourceContext,
    ) -> Result<(), InstanceCommitError> {
        if context == self.context {
            return Ok(());
        }
        if context.device_generation < self.context.device_generation
            || context.resource_epoch <= self.context.resource_epoch
        {
            return Err(InstanceCommitError::InvalidResourceContext);
        }
        let epoch = self.next_epoch()?;
        self.context = context;
        self.epoch = epoch;
        Ok(())
    }

    /// Retirement leaves a generation tombstone. An old request cannot bring a
    /// retired handle back; reusing its index requires a higher generation.
    pub fn retire(
        &mut self,
        handle: GenerationalHandle,
        expected_revision: u32,
    ) -> Result<(), InstanceCommitError> {
        let slot = self
            .slots
            .get(&handle.index)
            .ok_or(InstanceCommitError::InvalidHandle)?;
        if slot.generation != handle.generation
            || slot.revision != expected_revision
            || slot.snapshot.is_none()
        {
            return Err(InstanceCommitError::InvalidHandle);
        }
        let epoch = self.next_epoch()?;
        if let Some(slot) = self.slots.get_mut(&handle.index) {
            slot.snapshot = None;
        }
        self.epoch = epoch;
        Ok(())
    }

    /// Prepares independently valid candidates. A malformed instance has a
    /// diagnostic and retains its last valid row; other candidates still commit.
    /// Duplicate indices reject every conflicting request, independent of order.
    pub fn prepare(
        &self,
        instances: &[MaterialInstance],
        resolver: &impl InstanceTextureResolver,
    ) -> Result<PreparedInstanceBatch, InstanceValidationError> {
        if instances.len() > MAX_INSTANCE_BATCH {
            return Err(InstanceValidationError::InputLimit);
        }
        let mut seen = BTreeSet::new();
        let mut duplicates = BTreeSet::new();
        for instance in instances {
            if !seen.insert(instance.handle.index) {
                duplicates.insert(instance.handle.index);
            }
        }
        let mut accepted = Vec::new();
        let mut rejected = Vec::new();
        for instance in instances {
            let result = if duplicates.contains(&instance.handle.index) {
                Err(InstanceValidationError::DuplicateInstance)
            } else {
                self.prepare_one(instance, resolver)
            };
            match result {
                Ok(snapshot) => accepted.push(Arc::new(snapshot)),
                Err(reason) => rejected.push(RejectedMaterialInstance {
                    handle: instance.handle,
                    revision: instance.revision,
                    reason,
                    // A previous device's snapshot is useful for inspection,
                    // but cannot be rendered as a recovery fallback.
                    previous: self
                        .snapshot(instance.handle)
                        .filter(|snapshot| {
                            snapshot.batch_key.device_generation == self.context.device_generation
                                && snapshot.batch_key.capabilities
                                    == self.context.capabilities.bits()
                        })
                        .cloned(),
                }),
            }
        }
        Ok(PreparedInstanceBatch {
            owner: self.owner.clone(),
            expected_epoch: self.epoch,
            context: self.context,
            accepted,
            rejected,
        })
    }

    /// Call once at a CPU frame boundary. Every fallible check precedes the
    /// first write; then all accepted rows become visible under one epoch.
    /// The caller must separately stage/commit its GPU registry/upload resources.
    pub fn commit(
        &mut self,
        prepared: PreparedInstanceBatch,
    ) -> Result<InstanceCommitReport, InstanceCommitError> {
        let epoch = self.preflight_commit(&prepared)?;
        Ok(self.commit_prevalidated(prepared, epoch))
    }

    pub(super) fn preflight_commit(
        &self,
        prepared: &PreparedInstanceBatch,
    ) -> Result<u64, InstanceCommitError> {
        if !Arc::ptr_eq(&self.owner, &prepared.owner) {
            return Err(InstanceCommitError::ForeignPreparation);
        }
        if prepared.expected_epoch != self.epoch || prepared.context != self.context {
            return Err(InstanceCommitError::StalePreparation);
        }
        if prepared.accepted.is_empty() {
            Ok(self.epoch)
        } else {
            self.next_epoch()
        }
    }

    /// Only called while holding the same exclusive borrow as preflight.
    pub(super) fn commit_prevalidated(
        &mut self,
        prepared: PreparedInstanceBatch,
        epoch: u64,
    ) -> InstanceCommitReport {
        for snapshot in &prepared.accepted {
            self.slots.insert(
                snapshot.record.handle.index,
                InstanceSlot {
                    generation: snapshot.record.handle.generation,
                    revision: snapshot.record.revision,
                    snapshot: Some(snapshot.clone()),
                },
            );
        }
        self.epoch = epoch;
        InstanceCommitReport {
            epoch,
            published: prepared.accepted,
            rejected: prepared.rejected,
        }
    }

    fn next_epoch(&self) -> Result<u64, InstanceCommitError> {
        self.epoch
            .checked_add(1)
            .ok_or(InstanceCommitError::EpochExhausted)
    }

    fn prepare_one(
        &self,
        instance: &MaterialInstance,
        resolver: &impl InstanceTextureResolver,
    ) -> Result<MaterialInstanceSnapshot, InstanceValidationError> {
        if instance.version != MATERIAL_INSTANCE_VERSION {
            return Err(InstanceValidationError::UnsupportedVersion(
                instance.version,
            ));
        }
        if instance.handle.index == 0
            || !instance.handle.is_valid()
            || instance.handle.generation == 0
            || instance.revision == 0
        {
            return Err(InstanceValidationError::InvalidHandle);
        }
        if instance.overrides.len() > MAX_INSTANCE_OVERRIDES
            || instance
                .overrides
                .iter()
                .any(|value| value.field.len() > 128)
        {
            return Err(InstanceValidationError::InputLimit);
        }
        if let Some(slot) = self.slots.get(&instance.handle.index) {
            if instance.handle.generation < slot.generation
                || (instance.handle.generation != slot.generation && slot.snapshot.is_some())
                || (instance.handle.generation == slot.generation && slot.snapshot.is_none())
            {
                return Err(InstanceValidationError::InvalidHandle);
            }
            if instance.handle.generation == slot.generation && instance.revision <= slot.revision {
                return Err(InstanceValidationError::StaleRevision);
            }
        }
        let previous = self.snapshot(instance.handle);
        // Hot reload does not force an existing instance off its pinned
        // revision. Admitting a new instance still requires a current definition.
        let definition = self
            .definition(instance.definition)
            .or_else(|| {
                previous
                    .filter(|snapshot| snapshot.definition.reference == instance.definition)
                    .map(|snapshot| &snapshot.definition)
            })
            .ok_or(InstanceValidationError::UnknownDefinition(
                instance.definition,
            ))?;
        let migrating =
            previous.is_some_and(|previous| previous.definition.reference != instance.definition);
        if migrating && instance.source != InstanceUpdateSource::Authoring {
            return Err(InstanceValidationError::DefinitionChangeRequired(
                "definition".to_string(),
            ));
        }
        let mut overrides = previous
            .filter(|_| !migrating)
            .map_or_else(BTreeMap::new, |snapshot| snapshot.overrides.clone());
        let mut invalidation = if previous.is_none() || migrating {
            InstanceInvalidation::ALL
        } else {
            InstanceInvalidation::default()
        };
        let mut changed = BTreeSet::new();
        for update in &instance.overrides {
            if !changed.insert(update.field.as_str()) {
                return Err(InstanceValidationError::DuplicateField(
                    update.field.clone(),
                ));
            }
            let field = definition
                .schema
                .field(&update.field)
                .ok_or_else(|| InstanceValidationError::UnknownField(update.field.clone()))?;
            let metadata = &field.metadata;
            if metadata.affects_permutation {
                return Err(InstanceValidationError::DefinitionChangeRequired(
                    update.field.clone(),
                ));
            }
            if instance.source != InstanceUpdateSource::Authoring && !metadata.dynamic {
                return Err(InstanceValidationError::DynamicUpdateDenied(
                    update.field.clone(),
                ));
            }
            if matches!(
                instance.source,
                InstanceUpdateSource::Network | InstanceUpdateSource::Replay
            ) && !metadata.network_sync
            {
                return Err(InstanceValidationError::NetworkUpdateDenied(
                    update.field.clone(),
                ));
            }
            if let Some(value) = &update.value {
                validate_value(&update.field, metadata, value)?;
                overrides.insert(
                    update.field.clone(),
                    CommittedInstanceOverride {
                        value: value.clone(),
                        source: instance.source,
                    },
                );
            } else {
                overrides.remove(&update.field);
            }
            invalidation = invalidation.union(metadata.invalidation);
        }
        if overrides.len() > MAX_INSTANCE_OVERRIDES {
            return Err(InstanceValidationError::InputLimit);
        }
        let mut record = definition.template.clone();
        record.handle = instance.handle;
        record.revision = instance.revision;
        let mask = record.lobe_mask();
        let mut words = record.packed_parameters().pack();
        let mut layer_terminals = record
            .optical_parameters
            .as_ref()
            .map(|p| p.terminals().to_vec());
        let mut layer_words = layer_terminals.as_ref().map(|terminals| {
            terminals
                .iter()
                .map(|t| {
                    crate::SurfaceParameterBlock::from_full(
                        &t.parameters,
                        crate::directional_parameters::DIRECTIONAL_PARAMETER_LOBES,
                    )
                    .pack()
                })
                .collect::<Vec<_>>()
        });
        let mut optical_inputs = record
            .optical_parameters
            .as_ref()
            .map(|p| p.inputs().to_vec());
        let mut dynamic = [0_u32; 4];
        let mut parameters = BTreeMap::new();
        let mut seeds = BTreeMap::new();
        let mut references = definition.default_textures.clone();
        for field in definition.schema.fields.values() {
            let value = overrides
                .get(&field.name)
                .map_or(&field.default, |entry| &entry.value);
            if value != &field.default
                && !field
                    .metadata
                    .required_capabilities
                    .is_subset_of(self.context.capabilities)
            {
                return Err(InstanceValidationError::MissingCapability(
                    field.name.clone(),
                ));
            }
            match field.target {
                OverrideTarget::Surface(index) => {
                    let layout = &crate::SURFACE_FIELDS[index];
                    let Some(offset) = surface_offset(layout, mask) else {
                        continue;
                    };
                    match value {
                        InstanceOverrideValue::Scalar(value) => words[offset] = value.to_bits(),
                        InstanceOverrideValue::Boolean(value) => {
                            words[offset] = if *value { 1.0_f32 } else { 0.0_f32 }.to_bits()
                        }
                        InstanceOverrideValue::Vector(value)
                        | InstanceOverrideValue::Color { value, .. } => {
                            for (lane, value) in value.iter().enumerate() {
                                words[offset + lane] = value.to_bits();
                            }
                        }
                        _ => return Err(InstanceValidationError::SchemaMismatch),
                    }
                }
                OverrideTarget::Dynamic(index) => {
                    let InstanceOverrideValue::Scalar(value) = value else {
                        return Err(InstanceValidationError::SchemaMismatch);
                    };
                    let word = dynamic
                        .get_mut(index as usize)
                        .ok_or(InstanceValidationError::SchemaMismatch)?;
                    *word = value.to_bits();
                }
                OverrideTarget::LayerSurface(layer, index) => {
                    let offset = surface_offset(
                        &crate::SURFACE_FIELDS[index],
                        crate::directional_parameters::DIRECTIONAL_PARAMETER_LOBES,
                    )
                    .ok_or(InstanceValidationError::SchemaMismatch)?;
                    let words = layer_words
                        .as_mut()
                        .and_then(|layers| layers.get_mut(layer))
                        .ok_or(InstanceValidationError::SchemaMismatch)?;
                    match value {
                        InstanceOverrideValue::Scalar(value) => words[offset] = value.to_bits(),
                        InstanceOverrideValue::Boolean(value) => {
                            words[offset] = if *value { 1.0_f32 } else { 0.0_f32 }.to_bits()
                        }
                        InstanceOverrideValue::Vector(value)
                        | InstanceOverrideValue::Color { value, .. } => {
                            for (lane, value) in value.iter().enumerate() {
                                words[offset + lane] = value.to_bits();
                            }
                        }
                        _ => return Err(InstanceValidationError::SchemaMismatch),
                    }
                }
                OverrideTarget::LayerFrame(layer, kind) => {
                    let InstanceOverrideValue::Vector(value) = value else {
                        return Err(InstanceValidationError::SchemaMismatch);
                    };
                    if value[3] != 0.0 {
                        return Err(InstanceValidationError::SchemaMismatch);
                    }
                    let terminal = layer_terminals
                        .as_mut()
                        .and_then(|layers| layers.get_mut(layer))
                        .ok_or(InstanceValidationError::SchemaMismatch)?;
                    let vector = [value[0], value[1], value[2]];
                    match kind {
                        0 => terminal.normal = vector,
                        1 => terminal.tangent = vector,
                        2 => terminal.beam_transmittance = vector,
                        _ => return Err(InstanceValidationError::SchemaMismatch),
                    }
                }
                OverrideTarget::OpticalInput(index, lane) => {
                    use crate::directional_parameters::DirectionalInputValue as Input;
                    let input = optical_inputs
                        .as_mut()
                        .and_then(|v| v.get_mut(index))
                        .ok_or(InstanceValidationError::SchemaMismatch)?;
                    match (input, lane, value) {
                        (
                            Input::Scalar(v) | Input::Coverage(v),
                            0,
                            InstanceOverrideValue::Scalar(x),
                        ) => *v = *x,
                        (Input::Interface { eta_a, .. }, 0, InstanceOverrideValue::Scalar(x)) => {
                            *eta_a = *x
                        }
                        (Input::Interface { eta_b, .. }, 1, InstanceOverrideValue::Scalar(x)) => {
                            *eta_b = *x
                        }
                        // Lane 2 is only accepted for a rough-capable interface
                        // slot; smooth interfaces reject it. set_inputs validates
                        // the value range [0, 1] below.
                        (Input::Interface { roughness, .. }, 2, InstanceOverrideValue::Scalar(x))
                            if record
                                .optical_parameters
                                .as_ref()
                                .and_then(|block| block.layout().inputs().get(index))
                                .is_some_and(|slot| slot.rough_capable) =>
                        {
                            *roughness = *x
                        }
                        // Lane 3 is the authored geometric normal variance. It
                        // is accepted under exactly the same rough-capable gate
                        // as lane 2, because a smooth interface must keep both
                        // words zero; the range check runs in `set_inputs`.
                        (
                            Input::Interface { normal_variance, .. },
                            3,
                            InstanceOverrideValue::Scalar(x),
                        ) if record
                            .optical_parameters
                            .as_ref()
                            .and_then(|block| block.layout().inputs().get(index))
                            .is_some_and(|slot| slot.rough_capable) =>
                        {
                            *normal_variance = *x
                        }
                        (Input::Medium { absorption, .. }, 0, InstanceOverrideValue::Vector(v))
                            if v[3] == 0.0 =>
                        {
                            *absorption = [v[0], v[1], v[2]];
                        }
                        (Input::Medium { thickness, .. }, 1, InstanceOverrideValue::Scalar(x)) => {
                            *thickness = *x
                        }
                        _ => return Err(InstanceValidationError::SchemaMismatch),
                    }
                }
                OverrideTarget::Texture(index) => {
                    let InstanceOverrideValue::Texture(value) = value else {
                        return Err(InstanceValidationError::SchemaMismatch);
                    };
                    references[index] = value.clone();
                }
                OverrideTarget::Parameter(slot) => {
                    parameters.insert(
                        slot,
                        material_value(value).ok_or(InstanceValidationError::SchemaMismatch)?,
                    );
                }
                OverrideTarget::Seed => {
                    let InstanceOverrideValue::Seed(value) = value else {
                        return Err(InstanceValidationError::SchemaMismatch);
                    };
                    seeds.insert(field.name.clone(), *value);
                }
            }
        }
        record.surface = crate::SurfaceParameterBlock::unpack(mask, &words)
            .map_err(|_| InstanceValidationError::SchemaMismatch)?
            .to_full();
        if let (Some(data), Some(mut terminals), Some(words)) =
            (&mut record.optical_parameters, layer_terminals, layer_words)
        {
            for (i, (terminal, words)) in terminals.iter_mut().zip(words).enumerate() {
                terminal.parameters = crate::SurfaceParameterBlock::unpack(
                    crate::directional_parameters::DIRECTIONAL_PARAMETER_LOBES,
                    &words,
                )
                .map_err(|_| InstanceValidationError::SchemaMismatch)?
                .to_full();
                data.set_terminal(i, *terminal)
                    .map_err(InstanceValidationError::Optical)?;
            }
        }
        if let (Some(data), Some(inputs)) = (&mut record.optical_parameters, optical_inputs) {
            data.set_inputs(&inputs)
                .map_err(InstanceValidationError::Optical)?;
        }
        if record.lobe_mask() != mask {
            return Err(InstanceValidationError::DefinitionChangeRequired(
                "surface.lobe_mask".to_string(),
            ));
        }
        let mut textures = Vec::with_capacity(references.len());
        let mut resources = Vec::with_capacity(references.len());
        for (index, reference) in references.iter().enumerate() {
            let texture = resolver
                .resolve(reference)
                .and_then(|texture| {
                    validate_texture(
                        reference,
                        &texture,
                        &definition.template.textures[index],
                        self.context,
                    )?;
                    Ok(texture)
                })
                .map_err(|reason| InstanceValidationError::Texture {
                    slot: index,
                    reason,
                })?;
            record.textures[index] = texture.row;
            resources.push(InstanceBatchResource {
                reference: texture.reference.clone(),
                row: texture_words(texture.row),
                vt_generation: texture.vt_generation,
                required_capabilities: texture.required_capabilities.bits(),
            });
            textures.push(texture);
        }
        let batch_key = InstanceBatchKey {
            program: definition.program_key,
            device_generation: self.context.device_generation,
            resource_epoch: self.context.resource_epoch,
            capabilities: self.context.capabilities.bits(),
            resources,
        };
        if previous.is_some_and(|old| old.batch_key != batch_key) {
            invalidation = invalidation
                .union(InstanceInvalidation::RESOURCES)
                .union(InstanceInvalidation::SHADING_CACHE)
                .union(InstanceInvalidation::TEMPORAL_HISTORY);
        }
        let dynamic = crate::DynamicChannels::from_words(dynamic);
        let content_hash = content_hash(
            definition,
            &words,
            dynamic,
            &parameters,
            &seeds,
            &textures,
            record.optical_parameters.as_ref(),
        );
        Ok(MaterialInstanceSnapshot {
            definition: definition.clone(),
            record,
            dynamic,
            parameters,
            seeds,
            overrides,
            textures,
            content_hash,
            batch_key,
            invalidation,
            execution: None,
        })
    }
}

fn texture_words(row: crate::GpuMaterialTexture) -> [u32; 12] {
    [
        row.index,
        row.generation,
        row.semantic,
        row.sampler_index,
        row.virtual_texture_id,
        row.virtual_texture_width,
        row.virtual_texture_height,
        row.virtual_texture_page_size,
        row.sampler_flags,
        row.sampler_lod_min,
        row.sampler_lod_max,
        row.sampler_anisotropy,
    ]
}

fn texture_kind(row: crate::GpuMaterialTexture) -> u32 {
    if row.virtual_texture_id == crate::NO_VIRTUAL_TEXTURE {
        0
    } else if row.virtual_texture_id == crate::PORTABLE_TEXTURE_ATLAS {
        1
    } else {
        2
    }
}

fn validate_texture(
    reference: &InstanceTextureRef,
    texture: &ResolvedInstanceTexture,
    template: &crate::GpuMaterialTexture,
    context: InstanceResourceContext,
) -> Result<(), InstanceTextureError> {
    if &texture.reference != reference || texture.row.generation != reference.generation {
        return Err(InstanceTextureError::GenerationMismatch);
    }
    if texture.context != context {
        return Err(InstanceTextureError::ContextMismatch);
    }
    if !texture.resident {
        return Err(InstanceTextureError::NotResident);
    }
    if !texture
        .required_capabilities
        .is_subset_of(context.capabilities)
    {
        return Err(InstanceTextureError::CapabilityMismatch);
    }
    if texture.row.semantic != template.semantic
        || texture_kind(texture.row) != texture_kind(*template)
    {
        return Err(InstanceTextureError::LayoutMismatch);
    }
    let row = texture.row;
    if !row.sampler_policy().is_valid() {
        return Err(InstanceTextureError::InvalidSamplerPolicy);
    }
    if texture_kind(row) == 0 {
        if row.virtual_texture_width != 0
            || row.virtual_texture_height != 0
            || row.virtual_texture_page_size != 0
            || texture.vt_generation != 0
        {
            return Err(InstanceTextureError::InvalidVirtualTexture);
        }
    } else {
        if row.virtual_texture_width == 0
            || row.virtual_texture_height == 0
            || row.virtual_texture_page_size == 0
            || !row.virtual_texture_page_size.is_power_of_two()
        {
            return Err(InstanceTextureError::InvalidVirtualTexture);
        }
        if texture_kind(row) == 2 {
            if texture.vt_generation == 0 {
                return Err(InstanceTextureError::InvalidVirtualTexture);
            }
            if !context
                .capabilities
                .contains(prism_material_pcm::Capability::VirtualTexture)
            {
                return Err(InstanceTextureError::CapabilityMismatch);
            }
        }
    }
    Ok(())
}

fn content_hash(
    definition: &MaterialDefinition,
    words: &[u32],
    dynamic: crate::DynamicChannels,
    parameters: &BTreeMap<u32, crate::MaterialValue>,
    seeds: &BTreeMap<String, u32>,
    textures: &[ResolvedInstanceTexture],
    optical: Option<&crate::directional_parameters::DirectionalParameterBlock>,
) -> InstanceContentHash {
    let mut hash = ContentHasher::new();
    hash.text("Prism.MaterialInstance.v1");
    hash.u64(definition.reference.id.0);
    hash.u64(definition.reference.revision);
    hash.u32(definition.program_key.material_abi_version);
    hash.bytes(&definition.program_key.compiled_artifact);
    hash.u64(definition.program_key.topology_hash);
    hash.u64(definition.program_key.resource_layout_hash);
    hash.u64(words.len() as u64);
    for word in words {
        hash.u32(canonical_float(f32::from_bits(*word)));
    }
    if let Some(data) = optical {
        for word in
            &data.pack()[crate::directional_parameters::DIRECTIONAL_PARAMETER_HEADER_WORDS..]
        {
            hash.u32(canonical_float(f32::from_bits(*word)));
        }
    }
    for word in dynamic.to_words() {
        hash.u32(canonical_float(f32::from_bits(word)));
    }
    hash.u64(parameters.len() as u64);
    for (slot, value) in parameters {
        hash.u32(*slot);
        hash_material_value(&mut hash, value);
    }
    hash.u64(seeds.len() as u64);
    for (name, seed) in seeds {
        hash.text(name);
        hash.u32(*seed);
    }
    hash.u64(textures.len() as u64);
    for texture in textures {
        hash.bytes(&texture.reference.asset);
        hash.u32(texture.reference.generation);
        hash.u32(texture.reference.color_space as u32);
        // Policy is content. Hash raw ABI words, not float-canonicalized flags
        // or anisotropy, and exclude the runtime heap/VT placement words.
        hash.u32(texture.row.sampler_flags);
        hash.u32(texture.row.sampler_lod_min);
        hash.u32(texture.row.sampler_lod_max);
        hash.u32(texture.row.sampler_anisotropy);
    }
    InstanceContentHash(hash.finish())
}
