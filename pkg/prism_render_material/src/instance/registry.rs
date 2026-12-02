//! CPU publication into the material registry and its execution bindings.

use super::*;
use crate::{
    MaterialExecutionBinding, MaterialExecutionTables, MaterialRegistry, MaterialRegistryError,
};

/// Execution identity and immutable catalog belonging to one instance frame.
/// Table versions alone are not identities: the Arc pins the exact catalog.
#[derive(Clone, Debug)]
pub struct InstanceExecutionSnapshot {
    pub(crate) binding: MaterialExecutionBinding,
    pub(crate) tables: Arc<MaterialExecutionTables>,
    pub(crate) table_version: u32,
}

impl InstanceExecutionSnapshot {
    pub fn binding(&self) -> MaterialExecutionBinding {
        self.binding
    }

    pub fn tables(&self) -> &Arc<MaterialExecutionTables> {
        &self.tables
    }

    pub fn table_version(&self) -> u32 {
        self.table_version
    }
}

/// Unforgeable receipt tied to both the store epoch and the registry state.
/// Dropping it abandons preparation without touching either publication.
pub struct PreparedRegistryInstanceBatch {
    prepared: PreparedInstanceBatch,
    registry_stamp: Arc<()>,
}

impl PreparedRegistryInstanceBatch {
    pub fn accepted(&self) -> &[Arc<MaterialInstanceSnapshot>] {
        self.prepared.accepted()
    }

    pub fn rejected(&self) -> &[RejectedMaterialInstance] {
        self.prepared.rejected()
    }

    pub fn expected_epoch(&self) -> u64 {
        self.prepared.expected_epoch()
    }
}

/// Both epochs describe the same CPU transaction. No GPU work is implied.
pub struct RegistryInstanceCommitReport {
    pub registry: crate::MaterialSnapshot,
    pub instances: InstanceCommitReport,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RegistryInstanceCommitError {
    Instance(InstanceCommitError),
    Registry(MaterialRegistryError),
}

impl core::fmt::Display for RegistryInstanceCommitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "material registry instance publication failed: {self:?}")
    }
}

impl core::error::Error for RegistryInstanceCommitError {}

impl MaterialInstanceStore {
    /// Resolve every candidate against the installed execution catalog and
    /// allocator. Allocate/adopt handles and install tables before preparing.
    /// Malformed requests, unavailable plans and stale registry revisions
    /// reject only their own instance and keep its previous valid snapshot.
    /// Uses the canonical left endpoint at permutation zero; compiled variant
    /// selections can use `prepare_registry_with_bindings` instead.
    /// No registry or store state changes here, and no whole registry is copied.
    pub fn prepare_registry(
        &self,
        registry: &MaterialRegistry,
        instances: &[MaterialInstance],
        resolver: &impl InstanceTextureResolver,
    ) -> Result<PreparedRegistryInstanceBatch, InstanceValidationError> {
        self.prepare_registry_inner(registry, instances, resolver, None)
    }

    /// Uses the compiler/runtime owner's explicit selection for each exact
    /// definition revision. Missing selections reject only that instance.
    /// Bindings must select the catalog's canonical exact plan/optical tuple;
    /// its response endpoint, package and permutation are checked anew against
    /// the installed tables, including bindings originating in another table.
    pub fn prepare_registry_with_bindings(
        &self,
        registry: &MaterialRegistry,
        instances: &[MaterialInstance],
        resolver: &impl InstanceTextureResolver,
        bindings: &BTreeMap<MaterialDefinitionRef, MaterialExecutionBinding>,
    ) -> Result<PreparedRegistryInstanceBatch, InstanceValidationError> {
        self.prepare_registry_inner(registry, instances, resolver, Some(bindings))
    }

    fn prepare_registry_inner(
        &self,
        registry: &MaterialRegistry,
        instances: &[MaterialInstance],
        resolver: &impl InstanceTextureResolver,
        bindings: Option<&BTreeMap<MaterialDefinitionRef, MaterialExecutionBinding>>,
    ) -> Result<PreparedRegistryInstanceBatch, InstanceValidationError> {
        let registry_stamp = registry.instance_publication_stamp();
        let mut prepared = self.prepare(instances, resolver)?;
        for mut snapshot in core::mem::take(&mut prepared.accepted) {
            let selected = match bindings {
                None => Ok(None),
                Some(bindings) => bindings
                    .get(&snapshot.definition.reference())
                    .copied()
                    .map(Some)
                    .ok_or(MaterialRegistryError::InvalidExecutionBinding),
            };
            match selected
                .and_then(|binding| registry.preflight_instance_record(snapshot.record(), binding))
            {
                Ok(execution) => {
                    Arc::make_mut(&mut snapshot).execution = Some(execution);
                    prepared.accepted.push(snapshot);
                }
                Err(reason) => {
                    let record = snapshot.record();
                    let context = self.resource_context();
                    prepared.rejected.push(RejectedMaterialInstance {
                        handle: record.handle,
                        revision: record.revision,
                        reason: InstanceValidationError::Registry(reason),
                        previous: self
                            .snapshot(record.handle)
                            .filter(|old| {
                                old.batch_key.device_generation == context.device_generation
                                    && old.batch_key.capabilities == context.capabilities.bits()
                            })
                            .cloned(),
                    });
                }
            }
        }
        Ok(PreparedRegistryInstanceBatch {
            prepared,
            registry_stamp,
        })
    }

    /// Publish all admitted rows, dynamic channels, execution bindings and
    /// instance snapshots under one exclusive borrow of each CPU owner.
    /// Any intervening store or registry mutation rejects the entire receipt;
    /// the caller must prepare again to obtain fresh per-instance diagnostics.
    ///
    /// `current_context` must come from the texture/VT owner, synchronized
    /// through this call. It must match the store's authoritative context.
    /// Immutable snapshot leases pin resources; this call does not submit,
    /// upload, wait for a fence, or retain a frame through GPU completion.
    pub fn commit_registry(
        &mut self,
        registry: &mut MaterialRegistry,
        prepared: PreparedRegistryInstanceBatch,
        current_context: InstanceResourceContext,
    ) -> Result<RegistryInstanceCommitReport, RegistryInstanceCommitError> {
        let epoch = self
            .preflight_commit(&prepared.prepared)
            .map_err(RegistryInstanceCommitError::Instance)?;
        if current_context != self.resource_context() {
            return Err(RegistryInstanceCommitError::Instance(
                InstanceCommitError::InvalidResourceContext,
            ));
        }
        // Check the pinned texture context before either owner is written.
        // Resources are immutable; no second resolver invocation can swap the
        // admitted lease/row between validation and publication.
        for snapshot in prepared.accepted() {
            if snapshot.batch_key.device_generation != current_context.device_generation
                || snapshot.batch_key.resource_epoch != current_context.resource_epoch
                || snapshot.batch_key.capabilities != current_context.capabilities.bits()
                || snapshot.textures.iter().any(|texture| {
                    texture.context != current_context
                        || !texture.resident
                        || !texture
                            .required_capabilities
                            .is_subset_of(current_context.capabilities)
                })
            {
                return Err(RegistryInstanceCommitError::Instance(
                    InstanceCommitError::InvalidResourceContext,
                ));
            }
        }
        registry
            .publish_instance_snapshots(&prepared.registry_stamp, prepared.accepted())
            .map_err(RegistryInstanceCommitError::Registry)?;
        // Store preflight and registry preflight have both succeeded. This
        // application has no Result-returning operation or public setter.
        let instances = self.commit_prevalidated(prepared.prepared, epoch);
        Ok(RegistryInstanceCommitReport {
            registry: registry.snapshot(),
            instances,
        })
    }
}
