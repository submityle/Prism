//! Protocol primitives and a small, local, transactional asset-build store.
//!
//! Artifact keys describe build semantics; content hashes describe bytes. The
//! store deliberately provides no remote/distributed cache or build execution.
//!
//! [`BakeService`] is the narrow in-process `RuntimeDerived` scheduling
//! adapter. It runs a caller-provided or explicitly registered Bake Kernel
//! with bounded admission and an optional bounded process-local runtime cache;
//! it is not the offline `BuildExecutor`, DDC, CAS, Manifest publication, or a
//! remote build service.

extern crate alloc;

mod journal;

/// Bounded in-process RuntimeDerived bake scheduling with owned results.
pub mod bake;
/// Opt-in entity-owned runtime bake requests and nonblocking App consumption.
#[cfg(feature = "ecs")]
pub mod bake_ecs;
/// Immutable, content-addressed artifact byte storage.
pub mod cas;
/// Persistent local derived-data descriptor index.
pub mod ddc;
/// Deterministic changed-job propagation for incremental build planning.
pub mod dirty;
/// Canonical bounded `.prism` editable-asset package contract.
pub mod editable;
/// Saved editable payload cooking and runtime packaging.
pub mod editable_build;
/// Borrowed semantic differences between validated editable snapshots.
pub mod editable_diff;
/// Importer namespace and persistent-key based subasset identities.
pub mod editable_identity;
/// Stable-ID three-way merge planning and explicit conflict resolution.
pub mod editable_merge;
/// Saved authoring payload storage and workspace retention.
pub mod editable_payload;
/// Canonical typed settings, validation, and explicit schema migrations.
pub mod editable_settings;
/// Workspace payload leases, durable history roots, and explicit collection.
pub mod editable_storage;
/// Executes a build graph through DDC/CAS into transactional publication.
pub mod executor;
/// Capacity management and crash-safe garbage collection for build outputs.
pub mod gc;
/// Deterministic dependency graph and serial processor execution.
pub mod graph;
/// Versioned deterministic artifact-key derivation.
pub mod hash;
/// Mature-library-backed source importers and canonical runtime artifacts.
pub mod import;
/// Deterministic byte inventory of one local build-output directory.
pub mod inventory;
/// Processor contracts and build-node declarations.
pub mod job;
/// Binds committed mesh-derived products to source keys and build revisions.
pub mod mesh_derived_binding;
/// Deterministic bridge from build manifests/CAS blobs to runtime containers.
pub mod package;
/// Deterministic diff and byte-accounting plans between build revisions.
pub mod patch;
/// Recorded processor analysis and frozen streaming execution contracts.
pub mod processor;
/// Deterministic, schema-checked build profile composition and projections.
pub mod profile;
/// Canonical local release provenance and package audit facts.
pub mod provenance;
/// Immutable binding between a build revision and its runtime package outputs.
pub mod publication;
/// Explicit importer/cook recipe identity.
pub mod recipe;
/// Final release integrity and anti-rollback gate.
pub mod release;
/// Canonical remote-cache frames, content-addressed verification, and classified
/// local fallback.
pub mod remote_cache;
/// Declared CPU, memory, I/O and device admission budgets.
pub mod resources;
/// Deterministic incremental runtime package generation and patch binding.
pub mod runtime_patch;
/// Portable shader-package asset references and complete variant manifests.
pub mod shader_package;
/// Immutable source snapshots and source identity.
pub mod source;
/// Revision manifests and atomic local publication.
pub mod transaction;
/// Stable IDs, hashes, descriptors, and manifest protocol types.
pub mod types;
/// Independent release validation for manifests and CAS blobs.
pub mod validation;
/// Canonical virtual-geometry artifact validation and encoding.
pub mod virtual_geometry;
/// Deterministic static mesh clusterization and page packing.
pub mod virtual_geometry_builder;
/// QEM-backed static virtual-geometry LOD chain construction.
pub mod virtual_geometry_lod;
/// Versioned cluster-local position quantization payload codec.
pub mod virtual_geometry_payload;

pub use bake::{
    BakeDescriptor, BakeError, BakeHandle, BakeKernel, BakeKernelDispatch, BakeKernelRegistry,
    BakeRequest, BakeResult, BakeService, BakeServiceConfigError, BakeSubscriptionLimits,
    CancellationToken, DirtyBakeError, InvalidRequest, KernelDispatchError, KernelError,
    KernelRegistryError, RuntimeCacheConfig, RuntimeCacheStats, StableInputKey,
};
#[cfg(feature = "ecs")]
pub use bake_ecs::{
    BakeEcsConfig, BakeEcsConfigError, BakeEcsError, BakeEcsFrame, BakeEcsPlugin, BakeOutput,
    BakeRequestComponent, BakeRequestId, BakeRevision, BakeRuntime, BakeState, BakeStatus,
};
pub use cas::{CasError, CasSweepReport, CasWriteResult, CasWriter, ContentAddressedStore};
pub use ddc::{Ddc, DdcCapacity, DdcError, DdcEviction, DerivedDataCache, LocalDdc};
pub use dirty::{
    BuildInputSnapshot, DirtySet, DirtySetError, InvalidationPlan, InvalidationReason,
    ProfileFieldChange, RebuildExplanationError,
};
pub use editable::{
    EditableAsset, EditableAssetError, EditableDependency, EditableDependencyKind,
    EditablePayloadReferenceRewriter, EditableReimportOutput, EditableReimporter,
    EditableSourceProvider, EditableSubAsset, EditableSubAssetChange, EditableSubAssetRedirect,
    EditableSubAssetReference, EditableSubAssetReferenceRewrite, EditableSubAssetReimportPlan,
    EditableWorkspace, EditableWorkspaceChange, EditableWorkspaceEdit, EditableWorkspaceMutation,
    EditableWorkspaceMutationReceipt, EditableWorkspaceReimport, EditableWorkspaceSave,
    LocalFileSourceProvider, SourceRecord, EDITABLE_ASSET_SCHEMA, MAX_EDITABLE_ASSET_BYTES,
    MAX_EDITABLE_WORKSPACE_ENCODED_BYTES,
};
pub use editable_build::{
    CanonicalEditableImageCooker, EditableBuildError, EditableBuildOptions, EditableBuildPlan,
    EditableCookDependency, EditableCookInput, EditableCooker, EditableCookerDescriptor,
    EditableCookerRegistry,
};
pub use editable_diff::{
    diff_editable_assets, EditableAssetDiff, EditableDiffError, EditableDiffImpact,
    EditableSetDiff, EditableSubAssetDiff, EditableValueChange,
};
pub use editable_identity::{
    build_editable_subasset_directory, derive_editable_subasset_id, EditableSubAssetIdentityError,
    EditableSubAssetInput,
};
pub use editable_merge::{
    plan_editable_merge, EditableMergeConflict, EditableMergeError, EditableMergePath,
    EditableMergePlan, EditableMergeSide, EditableMergeValue,
};
pub use editable_payload::{
    EditablePayload, EditablePayloadRef, MAX_EDITABLE_EXTERNAL_PAYLOAD_BYTES,
};
pub use editable_settings::{
    canonical_settings_path, DecodedEditableSettings, EditableSettings, EditableSettingsCodec,
    EditableSettingsError,
};
pub use editable_storage::{
    EditablePayloadGcReport, EditablePayloadLease, EditableWorkspaceSnapshot,
};
pub use executor::{
    ArtifactSpec, BuildEvent, BuildEventKind, BuildExecution, BuildExecutionError, BuildExecutor,
    BuildObservationOptions, BuildObserver, BuildOutcome, BuildOutputMemoryStats, CacheBypass,
    CacheDisposition, CommitUncertainty, CommittedBuildInputs, DeterminismDifference,
    DeterminismStatus, ExecutionReport, JobOutcome, JobReport, NodeEvidence, NodeFailure,
    NodeFailureKind, NodeOutcome, NodePhase, NodeReport, ObservedBuild, ObserverError,
    ObserverFailure, ReportOutcome, ReportedBuild, WaveReport,
};
pub use gc::{
    apply, exclusive_usage, marker_path, plan, quarantine_path, recover, BuildInProgressGuard,
    GcBudget, GcBudgetField, GcDeferral, GcDeletion, GcError, GcPlan, GcPolicy, GcReport,
    GcRequirements,
};
pub use graph::{BuildError, BuildGraph, BuildOutputs};
pub use hash::{derive_artifact_key, ArtifactKeyInputs, HashError};
pub use import::{
    ImportSelector, ImporterDescriptor, ImporterHandle, ImporterPlugin, ImporterRegistry,
    ImporterRegistryError, ImporterSelectionError,
};
pub use inventory::{
    blob_digests, blob_path, record_access, AccessSource, AssetInventory, BlobRecord,
    InventoryError, InventoryPolicy, InventoryTotals, MarkerRecord, RevisionRecord,
};
pub use job::{BuildJob, JobId, Processor, ProcessorError};
pub use package::{
    package_runtime, package_runtime_selected_with_options, package_runtime_with_options,
    AssetPackageMapping, PackageError, PackageOptions, PackageRequest, RuntimePackage,
};
pub use patch::{plan_patch, PatchChange, PatchEntry, PatchPlan, PatchPlanError};
pub use profile::{
    BuildProfile, CapabilityCandidate, ProfileError, ProfileField, ProfileFieldType, ProfileHash,
    ProfileLayer, ProfileMergePolicy, ProfileOverridePolicy, ProfileValue,
};
pub use provenance::{ProvenanceArtifact, ProvenanceContainer, ReleaseProvenance};
pub use publication::{PublicationDescriptor, PublishedContainer};
pub use recipe::{ImportPlan, ImportProcessor, ImportRecipe, ImportRecipeError, ProcessorIdentity};
pub use release::{
    ReleaseDescriptor, ReleaseError, ReleaseGate, ReleaseKeyId, ReleaseKeyStatus, ReleasePublicKey,
    ReleaseSignatureError, ReleaseSigner, ReleaseTrustError, ReleaseTrustStore,
    ReleaseVerification, ReleaseVerifier, SignedReleaseDescriptor, TrustPolicy,
};
pub use resources::{BuildResources, ExecutionBounds, ResourceError};
pub use runtime_patch::{
    package_runtime_patch, package_runtime_patch_with_options, RuntimePatchError,
    RuntimePatchPackage, RuntimePatchRequest,
};
pub use shader_package::{ShaderPackageAsset, ShaderPackageAssetError};
pub use source::{SourceError, SourceIdentity, SourceSnapshot};
pub use transaction::{
    BuildOutputLease, PublishError, PublishTransaction, PublishedManifest, RevisionStore,
    TransactionState,
};
pub use types::{
    ArtifactDescriptor, ArtifactKey, ArtifactStorageClass, AssetId, BuildRevision, ContentHash,
    Manifest, ManifestEntry, TransactionId,
};
pub use validation::{ArtifactQualityGate, ValidationError, ValidationPolicy, ValidationReport};
pub use virtual_geometry::{
    CanonicalVirtualGeometryProcessor, VirtualGeometryArtifact, VIRTUAL_GEOMETRY_ARTIFACT_KIND,
    VIRTUAL_GEOMETRY_ARTIFACT_SCHEMA,
};
pub use virtual_geometry_builder::{
    build_static_virtual_geometry, StaticClusterBuildError, StaticClusterBuildSettings,
    STATIC_CLUSTER_PAYLOAD_MAGIC, STATIC_CLUSTER_PAYLOAD_VERSION,
};
pub use virtual_geometry_lod::{
    build_static_virtual_geometry_lod_chain, build_static_virtual_geometry_lod_chain_with_policy,
    LodAttributeMetric, LodAttributePolicy, StaticLodPolicy, StaticVirtualGeometryLod,
    StaticVirtualGeometryLodError, StaticVirtualGeometryLodSet, STATIC_LOD_ALGORITHM_VERSION,
};
pub use virtual_geometry_payload::{
    cluster_position_error, cluster_position_error_squared, decode_cluster_payload,
    encode_cluster_payload_with_attributes, ClusterPayloadError, ClusterVertexAttribute,
    QuantizedClusterPayload, MAX_CLUSTER_ATTRIBUTES, MAX_CLUSTER_ATTRIBUTE_NAME_BYTES,
    STATIC_CLUSTER_PAYLOAD_MAGIC as QUANTIZED_CLUSTER_PAYLOAD_MAGIC,
    STATIC_CLUSTER_PAYLOAD_VERSION as QUANTIZED_CLUSTER_PAYLOAD_VERSION,
};
