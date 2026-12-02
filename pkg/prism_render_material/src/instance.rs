//! Versioned material instances and transactional CPU publication (§17.9).
//!
//! A definition owns executable topology; an instance can only write admitted
//! data fields. Preparation resolves and pins every resource into an immutable
//! snapshot. Commit is a CPU frame-boundary publication, not a GPU upload or a
//! submission fence. Render integration must retain snapshots through completion
//! and synchronize the resource context with its texture/VT owner.

mod definition;
mod registry;
mod schema;
mod transaction;

pub use definition::*;
pub use registry::*;
pub use schema::*;
pub use transaction::*;

use alloc::{collections::BTreeMap, string::String, sync::Arc, vec::Vec};
use prism_material_pcm::CapabilitySet;
use prism_render_architecture::abi::GenerationalHandle;

/// Wire format of instance requests. Unknown versions fail before any writes.
pub const MATERIAL_INSTANCE_VERSION: u32 = 1;
/// Wire format of a definition reference and its override schema.
pub const MATERIAL_DEFINITION_VERSION: u32 = 1;
/// Hard admission bound, applied before traversing an override request.
pub const MAX_INSTANCE_OVERRIDES: usize = 256;
/// Definitions may expose more fields than one bounded instance update writes.
pub const MAX_INSTANCE_SCHEMA_FIELDS: usize = 4096;
/// Hard admission bound for one CPU preparation batch.
pub const MAX_INSTANCE_BATCH: usize = 4096;

/// Stable asset identity, independent of a runtime material handle.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct MaterialDefinitionId(pub u64);

/// An exact definition revision. There is deliberately no implicit migration.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct MaterialDefinitionRef {
    pub id: MaterialDefinitionId,
    pub revision: u64,
}

/// Authority of an update. Network/replay callers must select their actual
/// ingress here, rather than treating an incoming packet as authoring input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InstanceUpdateSource {
    Authoring,
    Runtime,
    Network,
    Replay,
}

/// Deterministic, address-free texture identity carried over the wire.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct InstanceTextureRef {
    pub asset: [u8; 32],
    pub generation: u32,
    pub color_space: InstanceColorSpace,
}

/// Typed values; arbitrary nodes, code, pointers and binding layouts cannot be
/// represented by an instance request.
#[derive(Clone, Debug, PartialEq)]
pub enum InstanceOverrideValue {
    Scalar(f32),
    Vector([f32; 4]),
    Color {
        value: [f32; 4],
        space: InstanceColorSpace,
    },
    Boolean(bool),
    Texture(InstanceTextureRef),
    Seed(u32),
}

/// One patch operation. `None` explicitly restores the definition default;
/// omitted fields preserve their previously committed overrides.
#[derive(Clone, Debug, PartialEq)]
pub struct InstanceOverride {
    pub field: String,
    pub value: Option<InstanceOverrideValue>,
}

/// Versioned instance patch. Revision orders updates within one generation.
#[derive(Clone, Debug)]
pub struct MaterialInstance {
    pub version: u32,
    pub handle: GenerationalHandle,
    pub revision: u32,
    pub definition: MaterialDefinitionRef,
    pub source: InstanceUpdateSource,
    pub overrides: Vec<InstanceOverride>,
}

/// Resource owner publication stamp. A changed device, resource generation,
/// residency publication or capability set requires a new resource epoch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InstanceResourceContext {
    pub device_generation: u64,
    pub resource_epoch: u64,
    pub capabilities: CapabilitySet,
}

/// Immutable resolver result. `lease` must pin the actual texture, sampler and
/// VT publication (including its page table); a raw heap address is insufficient.
#[derive(Clone)]
pub struct ResolvedInstanceTexture {
    pub reference: InstanceTextureRef,
    pub row: crate::GpuMaterialTexture,
    pub context: InstanceResourceContext,
    pub vt_generation: u64,
    pub required_capabilities: CapabilitySet,
    pub resident: bool,
    pub lease: Arc<dyn Send + Sync>,
}

impl core::fmt::Debug for ResolvedInstanceTexture {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ResolvedInstanceTexture")
            .field("reference", &self.reference)
            .field("row", &self.row)
            .field("context", &self.context)
            .field("vt_generation", &self.vt_generation)
            .field("required_capabilities", &self.required_capabilities)
            .field("resident", &self.resident)
            .finish_non_exhaustive()
    }
}

/// Resolver failures are data diagnostics and isolate only the affected instance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InstanceTextureError {
    Missing,
    NotResident,
    GenerationMismatch,
    ContextMismatch,
    CapabilityMismatch,
    LayoutMismatch,
    InvalidVirtualTexture,
    InvalidSamplerPolicy,
}

/// CPU admission boundary implemented by the texture/VT owner. Resolution must
/// not publish material state; its returned lease survives with the snapshot.
pub trait InstanceTextureResolver {
    fn resolve(
        &self,
        texture: &InstanceTextureRef,
    ) -> Result<ResolvedInstanceTexture, InstanceTextureError>;
}

/// Override value and provenance exposed to editor inspection.
#[derive(Clone, Debug, PartialEq)]
pub struct CommittedInstanceOverride {
    pub value: InstanceOverrideValue,
    pub source: InstanceUpdateSource,
}

/// Immutable frame snapshot. Holding an `Arc` preserves the exact definition,
/// parameter image and resource leases across later CPU commits.
#[derive(Clone, Debug)]
pub struct MaterialInstanceSnapshot {
    pub(crate) definition: Arc<MaterialDefinition>,
    pub(crate) record: crate::MaterialRecord,
    pub(crate) dynamic: crate::DynamicChannels,
    pub(crate) parameters: BTreeMap<u32, crate::MaterialValue>,
    pub(crate) seeds: BTreeMap<String, u32>,
    pub(crate) overrides: BTreeMap<String, CommittedInstanceOverride>,
    pub(crate) textures: Vec<ResolvedInstanceTexture>,
    pub(crate) content_hash: InstanceContentHash,
    pub(crate) batch_key: InstanceBatchKey,
    pub(crate) invalidation: InstanceInvalidation,
    pub(crate) execution: Option<InstanceExecutionSnapshot>,
}

impl MaterialInstanceSnapshot {
    /// Exact execution catalog pinned by a registry publication. CPU-only
    /// preparations have no execution binding.
    pub fn execution(&self) -> Option<&InstanceExecutionSnapshot> {
        self.execution.as_ref()
    }
    pub fn definition(&self) -> &Arc<MaterialDefinition> {
        &self.definition
    }
    pub fn record(&self) -> &crate::MaterialRecord {
        &self.record
    }
    pub fn dynamic_channels(&self) -> crate::DynamicChannels {
        self.dynamic
    }
    pub fn parameters(&self) -> &BTreeMap<u32, crate::MaterialValue> {
        &self.parameters
    }
    pub fn seeds(&self) -> &BTreeMap<String, u32> {
        &self.seeds
    }
    pub fn overrides(&self) -> &BTreeMap<String, CommittedInstanceOverride> {
        &self.overrides
    }
    pub fn textures(&self) -> &[ResolvedInstanceTexture] {
        &self.textures
    }
    pub fn content_hash(&self) -> InstanceContentHash {
        self.content_hash
    }
    pub fn batch_key(&self) -> &InstanceBatchKey {
        &self.batch_key
    }
    pub fn invalidation(&self) -> InstanceInvalidation {
        self.invalidation
    }
}

/// Deterministic content fingerprint for upload/DDC lookup. It is a lookup
/// accelerator, not a cryptographic identity: caches must also compare content.
/// It includes definition revision, stable resource identities and sampler policy, never runtime
/// handles, heap indices, device pointers, provenance or instance revision.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct InstanceContentHash(pub u64);

/// Exact CPU grouping key. Different texture/VT generations and device contexts
/// split buckets explicitly. This does not itself enqueue or upload a GPU batch.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct InstanceBatchKey {
    pub program: MaterialProgramTopologyKey,
    pub device_generation: u64,
    pub resource_epoch: u64,
    pub capabilities: u32,
    pub resources: Vec<InstanceBatchResource>,
}

/// Complete runtime binding identity used only for grouping, never compilation.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct InstanceBatchResource {
    pub reference: InstanceTextureRef,
    pub row: [u32; 12],
    pub vt_generation: u64,
    pub required_capabilities: u32,
}

/// Stable little-endian FNV encoder. No randomized hash state or native endian
/// encoding is used by persistent fingerprints.
pub(super) struct ContentHasher(u64);

impl ContentHasher {
    pub(super) fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    pub(super) fn bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x100000001b3);
        }
    }
    pub(super) fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }
    pub(super) fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }
    pub(super) fn text(&mut self, value: &str) {
        self.u64(value.len() as u64);
        self.bytes(value.as_bytes());
    }
    pub(super) fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests;
