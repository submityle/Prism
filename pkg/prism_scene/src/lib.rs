//! Prism Scene: the template / instance / override runtime (design §5-§15).
//!
//! A **Scene** is a first-class entity-subtree template. At runtime it is
//! represented in three layers (design §5):
//!
//! ```text
//! Template (immutable, shareable, disk/resident form)
//!    │ spawn_scene()
//!    ▼
//! Instance (live ECS subtree; its root carries SceneInstance)
//!    │
//!    ▼
//! Override (sparse delta: property overrides + structural ops)
//! ```
//!
//! This crate owns the correctness-critical heart of that model, all of it
//! dependency-free and deterministic:
//!
//! - [`identity`] — the four id kinds (design §6): [`LocalEntityId`] within a
//!   template, the template [`NameTable`], and the deterministic cross-session
//!   [`PersistentId`] derived from a template-GUID chain plus a local path.
//! - [`instance`] — [`SceneInstance`], the root anchor component of a live
//!   instance, and the [`ResidencyTier`] vocabulary (design §5.2, §11).
//! - [`path`] — [`FieldPath`], the reflect-style field path an override targets
//!   (`"transform.translation.x"`).
//! - [`plan`] — [`InstantiationPlan`], the flattened bake-to-runtime contract
//!   (archetype groups + columnar payloads + entity-valued field slots) and its
//!   structural validation (design §8.1).
//! - [`overrides`] — the crown (design §7): sparse [`PropertyOverride`] and
//!   [`StructuralOp`] deltas in an [`OverrideSet`], with unique-key dedup and
//!   orphan detection.
//! - [`layers`] — bottom-up composition of an override-layer stack (base →
//!   variant → … → instance), the Prefab Variant replay (design §7.3).
//! - [`remap`] — the per-instance [`RemapTable`] that keeps a template's
//!   internal references pointing inside *its own* instance (design §6.1).
//! - [`template`] — the immutable [`SceneTemplate`] descriptor and its nested
//!   instance [`NestedSlot`]s (design §5.1, §9).
//! - [`template_view`] — the zero-copy [`TemplateView`] that borrows PRST column
//!   payloads straight out of the wire buffer (design §22.1).
//! - [`runtime`] — transactional scene spawn, including typed structural replay
//!   when the `materialize` feature is enabled.
//! - [`streaming`] — deterministic residency admission and frame budgets.
//! - [`persistence`] / [`reload`] — ECS-free delta capture and template reload
//!   planning with persistent-id-first remapping.
//!
//! The crate is `no_std + alloc` and forbids `unsafe`. It depends only on
//! `prism_asset` (for the [`prism_asset::StableGuid`] identity shared with the
//! asset system) and `prism_ecs` (for the live [`prism_ecs::Entity`] handle),
//! and on no `bevy_*` crate.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

/// Runtime asset kind for compiled scene templates.
pub const SCENE_TEMPLATE_KIND: u128 = 0x5052_4953_4d5f_5343_454e_455f_544d_5031;
/// Current content schema for a scene template.
///
/// This is intentionally separate from the PRST wire version. Wire version 1
/// remains readable as content schema 1; the current publisher emits wire
/// version 2 with this schema field present.
pub const SCENE_TEMPLATE_SCHEMA: u32 = 2;

pub mod audio;
#[cfg(feature = "materialize")]
pub mod cascade_rebuild;
pub mod cost;
#[cfg(feature = "materialize")]
pub mod edit_history;
pub mod edit_log;
#[cfg(feature = "materialize")]
pub mod edit_log_world_replay;
#[cfg(feature = "materialize")]
pub mod entity_update;
#[cfg(feature = "materialize")]
pub mod export;
pub mod identity;
pub mod identity_migration;
pub mod instance;
pub mod instantiate;
pub mod layers;
pub mod manifest;
#[cfg(feature = "materialize")]
pub mod materialize;
#[cfg(feature = "materialize")]
pub mod nested_cascade;
#[cfg(feature = "materialize")]
pub mod nested_runtime;
#[cfg(feature = "materialize")]
pub mod override_replay;
pub mod overrides;
#[cfg(feature = "partition")]
pub mod partition;
pub mod path;
pub mod persistence;
pub mod persistence_codec;
pub mod picking;
pub mod plan;
pub mod plan_codec;
pub mod prefab_chain;
pub mod prefab_chain_codec;
pub mod prefab_override;
#[cfg(feature = "materialize")]
pub mod property_apply;
pub mod reload;
pub mod remap;
pub mod residency;
#[cfg(feature = "materialize")]
pub mod row_diff;
#[cfg(feature = "materialize")]
pub mod runtime;
pub mod schema;
pub mod spatial_index;
pub mod streaming;
pub mod template;
pub mod template_codec;
#[cfg(feature = "materialize")]
pub mod template_hot_reload;
pub mod template_view;
pub mod transform;

pub use audio::AudioSourceNode;
#[cfg(feature = "materialize")]
pub use cascade_rebuild::{
    apply_cascade_rebuild, cascade_rebuild, plan_cascade_rebuild, CascadeBudget,
    CascadeBudgetReject, CascadeBudgetScope, CascadeCause, CascadeCost, CascadeFailure,
    CascadeInstanceDetail, CascadeKey, CascadeOutcome, CascadePlan, CascadeReport, CascadeTarget,
    CascadeTreeDetail, RebuildReason, StalePlan, StalePlanCause, VariantDisposition,
};
pub use cost::ScenePlanCost;
#[cfg(feature = "materialize")]
pub use edit_history::{
    BarrierReceipt, BudgetScope, ClearReceipt, CommitReceipt, EditCommand, EditError, EditHistory,
    EditKind, EditLimits, InstanceRestorer, IrreversibleEdit, IrreversibleReason, OverflowPolicy,
    RedoReceipt, Reversibility, ReversibleEdit, RollbackReceipt, UndoReceipt,
};
pub use edit_log::{
    decode_record, decode_records, encode_record, record_frame_len, replay, rewind, EditLogBudget,
    EditLogBudgetKind, EditLogBuilder, EditLogError, EditOp, EditRecord, InstanceDelta,
    InstanceSeed, RecordedUnit, SceneEditState, ANCHOR_SLOT, EDIT_RECORD_HEADER_LEN,
    EDIT_RECORD_MAGIC, EDIT_RECORD_TRAILER_LEN, EDIT_RECORD_VERSION, EDIT_STATE_MAGIC,
    EDIT_STATE_VERSION,
};
#[cfg(feature = "materialize")]
pub use edit_log_world_replay::{
    diff_state_against_world, diff_states, prepare_state_apply, replay_units_into_world,
    state_from_world, world_matches_state, ApplyReport, DiffKind, PreparedStateApply, StateDiff,
    StateDiffEntry, WorldBindings, WorldReplayError,
};
#[cfg(feature = "materialize")]
pub use entity_update::{
    live_layout, migrate_instance, update_instance_in_place, update_scene_tree, CandidateKind,
    ComponentWrite, EntityUpdateError, EntityUpdateFailure, EntityUpdateOutcome,
    EntityUpdateReport, MigrateError, SlotClass, SlotDetail, SlotLayout, SlotUpdate,
    TreeUpdateDetail, TypedUpdate, UpdateCandidate, UpdateClass, UpdateRequest,
};
#[cfg(feature = "materialize")]
pub use export::{
    export_scene_template, ComponentEncoder, EncoderRegistrationError, EntityField, ExportError,
    ExportFailure, ExportLimits, ExportRequest, ExportStats, ExportedChild, ExportedTemplate,
    TemplateEncoderRegistry,
};
pub use identity::{LocalEntityId, NameTable, PersistentId, PersistentIdBuilder};
pub use identity_migration::{
    FieldIdentityMigration, FieldIdentityMigrationError, LocalEntityMigration,
    LocalEntityMigrationError,
};
pub use instance::SceneInstance;
pub use instantiate::{
    despawn_instance, spawn_from_view, spawn_plan, spawn_typed_from_view, spawn_typed_plan,
    spawn_typed_plan_view, InstantiateError, SceneAttachError, SceneSpawn, SpawnContext,
    SpawnContextError, TypedSpawnError, TypedSpawnPlan,
};
pub use layers::{compose_layers, OrphanKey, OverrideComposition, OverrideCompositionError};
pub use manifest::{
    decode_manifest, encode_manifest, ManifestDecodeLimits, ManifestError, SceneManifest,
};
#[cfg(feature = "materialize")]
pub use materialize::{
    materialize_plan, materialize_plan_with_limits, ComponentMaterializer, MaterializeError,
    MaterializeFailure, MaterializeLimits, MaterializerRegistry, RemappedEntityField, RowLayout,
};
#[cfg(feature = "materialize")]
pub use nested_cascade::{
    refresh_cascade_tree, refresh_cascade_trees, stage_cascade_replacement, variant_targets,
    CascadeScope, InstanceVariant, NestedCascadeBatchError, NestedCascadeError, NestedResolver,
    ResolvedChild, ResolvedTemplate,
};
#[cfg(feature = "materialize")]
pub use nested_runtime::{
    abandoned_nested_stage_leaks, reload_invalidated_nested_trees, replace_nested_typed,
    spawn_nested_typed, stage_nested_replacement, stage_nested_tree, NestedInstantiateError,
    NestedProviderError, NestedReloadBatchError, NestedReplaceError, NestedSceneProvider,
    NestedSpawnLimits, NestedStageLeaks, NestedTreeStage, SceneTreeChild, SceneTreeSpawn,
};
#[cfg(feature = "materialize")]
pub use override_replay::{
    replay_overrides, replay_overrides_with_registry, OverrideReplayError, StructuralDecodeFailure,
    StructuralDecoder, StructuralDecoderRegistrationError, StructuralDecoderRegistry,
};
pub use overrides::{
    ArchetypeSignature, ComponentTypeId, OverrideError, OverrideSet, OverrideValue,
    PropertyOverride, StructuralOp,
};
#[cfg(feature = "partition")]
pub use partition::{FileCellStore, PersistentEntityRef, PersistentPartition};
pub use path::{FieldPath, FieldSegment};
pub use persistence::{
    EntityBinding, PersistedPropertyOverride, PersistenceCapture, PersistenceDiagnostic,
    PersistenceError, PersistenceRestoreError, PersistentEntityMap, PersistentOverrideSet,
    SceneInstancePersistence,
};
pub use persistence_codec::{
    decode_persistence, encode_persistence, PersistenceCodecError, PersistenceDecodeLimits,
};
pub use picking::{
    DragCandidate, InstanceMasks, PickError, PickFace, PickFilter, PickFrustum, PickHit,
    PickLimits, Picker, Plane3, RectCoverage, RectHit, MAX_FRUSTUM_PLANES,
};
pub use plan::{ArchetypeGroup, Column, FieldSlot, InstantiationPlan, PlanError};
pub use plan_codec::{
    decode_plan, decode_plan_view, encode_plan, ArchetypeGroupView, ColumnView, PlanCodecError,
    PlanDecodeLimits, PlanView,
};
pub use prefab_chain::{
    ChainHeaderField, ChainInstance, FieldOrigin, PrefabChain, PrefabChainBudgets,
    PrefabChainError, PrefabId, PrefabNode, ResolvedField, ResolvedFields, INSTANCE_DEPTH,
};
pub use prefab_chain_codec::{
    decode_prefab_chain, encode_prefab_chain, prefab_chain_frame_len, CHAIN_FORMAT_VERSION,
    CHAIN_HEADER_LEN, CHAIN_MAGIC, CHAIN_TRAILER_LEN,
};
pub use prefab_override::{
    decode_override_layers, encode_override_layers, merge_override_layers,
    override_layers_encoded_size, retain_across_plans, retain_override_set,
    retain_override_set_with, ComponentLayout, DeclaredField, DecodedLayers, DropReason,
    DroppedField, DroppedOverride, FieldKind, FieldMetadata, LayerEntry, LayerRank,
    MergedFieldOverride, MergedOverrides, OverrideBudgets, OverrideLayer, OverrideLayerStat,
    OverridePayloadError, OverridePlan, OverrideReport, OverrideRetention, OverrideSource,
    PrefabOverrideError, RetainOutcome, RetainedEntryKind, RetentionScope, DEFAULT_GENERATION,
    OVERRIDE_FORMAT_VERSION, OVERRIDE_MAGIC,
};
#[cfg(feature = "materialize")]
pub use property_apply::{apply_property_override, apply_property_overrides, PropertyApplyError};
pub use reload::{
    plan_reload, HierarchyChange, ReloadDiagnostic, ReloadError, ReloadOrphanReason,
    SceneReloadPlan, TemplateDelta,
};
pub use remap::RemapTable;
pub use residency::{ResidencyPlan, ResidencyTier};
#[cfg(feature = "materialize")]
pub use row_diff::{
    diff_rows, row_digest, RowChangeSet, RowCounts, RowDiffBudget, RowDiffCost, RowDiffReject,
    RowDiffScope, RowFallback, RowFallbackKind, RowGroupDiff, RowWidths,
};
#[cfg(feature = "materialize")]
pub use runtime::{spawn_scene, spawn_scene_with_registry, SceneSpawnError};
pub use schema::{SchemaMigration, SchemaMigrationError, SchemaMigrationRegistry};
#[cfg(feature = "materialize")]
pub use spatial_index::{build_instance_index, build_tree_index, WorldBounds};
pub use spatial_index::{
    Aabb3, BuildReport, IndexChange, IndexVersion, InstanceEntry, InstanceRef, InvariantError,
    PreparedUpdate, QueryStats, Ray3, RayHit, RayParam, RefreshMode, RefreshReport, SlotPath,
    SpatialIndex, SpatialIndexError, SpatialIndexLimits, UpdatePlan, UpdateReport,
};
pub use streaming::{
    ResidencyAction, ResidencyBudget, ResidencyCommitError, ResidencyRequest, ResidencyScheduler,
};
pub use template::{NestedSlot, SceneTemplate, TemplateError};
pub use template_codec::{
    decode_template, decode_template_view, encode_template, TemplateCodecError,
    TemplateDecodeLimits, TemplateView,
};
#[cfg(feature = "materialize")]
pub use template_hot_reload::{
    apply_prepared_hot_reload, plan_hot_reload, prepare_hot_reload, reload_template,
    ComponentChangePolicy, LocalDelta, PlannedLocal, PreparedReload, ReloadBudget,
    ReloadBudgetScope, ReloadCost, ReloadFailure, ReloadFailureKind, ReloadInstanceDetail,
    ReloadInstancePlan, ReloadLocalDetail, ReloadPlan, ReloadReject, ReloadRejectReason,
    ReloadReport, ReloadRequest, ReloadSchema, ReloadValues, TemplateVersion, VersionRelation,
};
pub use transform::{
    Affine3, Axis3, Children, FrameReport, HierarchyNode, SceneInstanceBounds, SceneTransforms,
    TransformBudget, TransformBudgetReject, TransformBudgetScope, TransformError,
    TransformHierarchy, TransformReport, BOUNDS_WORK, COMPOSE_WORK, FIXED_FRACTION_BITS, FIXED_ONE,
    MAX_BASIS_Q16, VISIT_WORK,
};

/// The common types most consumers import.
pub mod prelude {
    pub use crate::audio::AudioSourceNode;
    pub use crate::cost::ScenePlanCost;
    #[cfg(feature = "materialize")]
    pub use crate::edit_history::{
        BarrierReceipt, BudgetScope, ClearReceipt, CommitReceipt, EditCommand, EditError,
        EditHistory, EditKind, EditLimits, InstanceRestorer, IrreversibleEdit, IrreversibleReason,
        OverflowPolicy, RedoReceipt, Reversibility, ReversibleEdit, RollbackReceipt, UndoReceipt,
    };
    #[cfg(feature = "materialize")]
    pub use crate::export::{
        export_scene_template, ComponentEncoder, EncoderRegistrationError, EntityField,
        ExportError, ExportFailure, ExportLimits, ExportRequest, ExportStats, ExportedChild,
        ExportedTemplate, TemplateEncoderRegistry,
    };
    pub use crate::identity::{LocalEntityId, NameTable, PersistentId, PersistentIdBuilder};
    pub use crate::instance::SceneInstance;
    pub use crate::instantiate::{
        despawn_instance, spawn_from_view, spawn_plan, spawn_typed_from_view, spawn_typed_plan,
        spawn_typed_plan_view, InstantiateError, SceneAttachError, SceneSpawn, SpawnContext,
        SpawnContextError, TypedSpawnError, TypedSpawnPlan,
    };
    pub use crate::layers::{
        compose_layers, OrphanKey, OverrideComposition, OverrideCompositionError,
    };
    #[cfg(feature = "materialize")]
    pub use crate::materialize::{
        materialize_plan, materialize_plan_with_limits, ComponentMaterializer, MaterializeError,
        MaterializeFailure, MaterializeLimits, MaterializerRegistry, RemappedEntityField,
        RowLayout,
    };
    #[cfg(feature = "materialize")]
    pub use crate::override_replay::{
        replay_overrides, replay_overrides_with_registry, OverrideReplayError,
        StructuralDecodeFailure, StructuralDecoder, StructuralDecoderRegistrationError,
        StructuralDecoderRegistry,
    };
    pub use crate::overrides::{
        ArchetypeSignature, ComponentTypeId, OverrideError, OverrideSet, OverrideValue,
        PropertyOverride, StructuralOp,
    };
    #[cfg(feature = "partition")]
    pub use crate::partition::{FileCellStore, PersistentEntityRef, PersistentPartition};
    pub use crate::path::{FieldPath, FieldSegment};
    pub use crate::persistence::{
        EntityBinding, PersistedPropertyOverride, PersistenceCapture, PersistenceDiagnostic,
        PersistenceError, PersistentEntityMap, PersistentOverrideSet, SceneInstancePersistence,
    };
    pub use crate::persistence_codec::{
        decode_persistence, encode_persistence, PersistenceCodecError, PersistenceDecodeLimits,
    };
    pub use crate::plan::{ArchetypeGroup, Column, FieldSlot, InstantiationPlan, PlanError};
    pub use crate::plan_codec::{
        decode_plan, decode_plan_view, encode_plan, ArchetypeGroupView, ColumnView, PlanCodecError,
        PlanDecodeLimits, PlanView,
    };
    pub use crate::prefab_chain::{
        ChainHeaderField, ChainInstance, FieldOrigin, PrefabChain, PrefabChainBudgets,
        PrefabChainError, PrefabId, PrefabNode, ResolvedFields, INSTANCE_DEPTH,
    };
    pub use crate::prefab_chain_codec::{
        decode_prefab_chain, encode_prefab_chain, prefab_chain_frame_len, CHAIN_FORMAT_VERSION,
        CHAIN_HEADER_LEN, CHAIN_MAGIC, CHAIN_TRAILER_LEN,
    };
    pub use crate::prefab_override::{
        merge_override_layers, retain_across_plans, retain_override_set, retain_override_set_with,
        ComponentLayout, DroppedOverride, LayerEntry, LayerRank, MergedFieldOverride,
        MergedOverrides, OverrideBudgets, OverrideLayer, OverridePlan, OverrideRetention,
        OverrideSource, PrefabOverrideError, RetentionScope,
    };
    pub use crate::reload::{
        plan_reload, HierarchyChange, ReloadDiagnostic, ReloadError, ReloadOrphanReason,
        SceneReloadPlan, TemplateDelta,
    };
    pub use crate::remap::RemapTable;
    pub use crate::residency::{ResidencyPlan, ResidencyTier};
    #[cfg(feature = "materialize")]
    pub use crate::runtime::{spawn_scene, spawn_scene_with_registry, SceneSpawnError};
    pub use crate::streaming::{
        ResidencyAction, ResidencyBudget, ResidencyCommitError, ResidencyRequest,
        ResidencyScheduler,
    };
    pub use crate::template::{NestedSlot, SceneTemplate, TemplateError};
    pub use crate::template_codec::{
        decode_template, decode_template_view, encode_template, TemplateCodecError,
        TemplateDecodeLimits, TemplateView,
    };
    pub use crate::transform::{
        Affine3, FrameReport, HierarchyNode, SceneInstanceBounds, SceneTransforms, TransformBudget,
        TransformError, TransformHierarchy,
    };
}

#[cfg(test)]
#[path = "../text/unit/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../text/unit/template_view.rs"]
mod template_view_tests;

#[cfg(test)]
#[path = "../text/unit/typed_view_spawn.rs"]
mod typed_view_spawn_tests;

#[cfg(test)]
#[path = "../text/unit/audio.rs"]
mod audio_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/cascade_rebuild.rs"]
mod cascade_rebuild_tests;

#[cfg(test)]
#[path = "../text/unit/cost.rs"]
mod cost_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/edit_history.rs"]
mod edit_history_tests;

#[cfg(test)]
#[path = "../text/unit/edit_log.rs"]
mod edit_log_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/entity_update.rs"]
mod entity_update_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/export.rs"]
mod export_tests;

#[cfg(test)]
#[path = "../text/unit/identity.rs"]
mod identity_tests;

#[cfg(test)]
#[path = "../text/unit/identity_migration.rs"]
mod identity_migration_tests;

#[cfg(test)]
#[path = "../text/unit/instance.rs"]
mod instance_tests;

#[cfg(test)]
#[path = "../text/unit/instantiate.rs"]
mod instantiate_tests;

#[cfg(test)]
#[path = "../text/unit/layers.rs"]
mod layers_tests;

#[cfg(test)]
#[path = "../text/unit/manifest.rs"]
mod manifest_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/materialize.rs"]
mod materialize_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/nested_cascade.rs"]
mod nested_cascade_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/nested_runtime.rs"]
mod nested_runtime_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/nested_stage.rs"]
mod nested_stage_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/override_replay.rs"]
mod override_replay_tests;

#[cfg(test)]
#[path = "../text/unit/overrides.rs"]
mod overrides_tests;

#[cfg(test)]
#[path = "../text/unit/path.rs"]
mod path_tests;

#[cfg(test)]
#[path = "../text/unit/persistence.rs"]
mod persistence_tests;

#[cfg(test)]
#[path = "../text/unit/persistence_codec.rs"]
mod persistence_codec_tests;

#[cfg(test)]
#[path = "../text/unit/picking.rs"]
mod picking_tests;

#[cfg(test)]
#[path = "../text/unit/plan.rs"]
mod plan_tests;

#[cfg(test)]
#[path = "../text/unit/plan_codec.rs"]
mod plan_codec_tests;

#[cfg(test)]
#[path = "../text/unit/prefab_override.rs"]
mod prefab_override_tests;

#[cfg(test)]
#[path = "../text/unit/prefab_chain.rs"]
mod prefab_chain_tests;

#[cfg(test)]
#[path = "../text/unit/prefab_chain_codec.rs"]
mod prefab_chain_codec_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/property_apply.rs"]
mod property_apply_tests;

#[cfg(test)]
#[path = "../text/unit/reload.rs"]
mod reload_tests;

#[cfg(test)]
#[path = "../text/unit/remap.rs"]
mod remap_tests;

#[cfg(test)]
#[path = "../text/unit/residency.rs"]
mod residency_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/runtime.rs"]
mod runtime_tests;

#[cfg(test)]
#[path = "../text/unit/schema.rs"]
mod schema_tests;

#[cfg(test)]
#[path = "../text/unit/streaming.rs"]
mod streaming_tests;

#[cfg(test)]
#[path = "../text/unit/template.rs"]
mod template_tests;

#[cfg(test)]
#[path = "../text/unit/template_codec.rs"]
mod template_codec_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/template_hot_reload.rs"]
mod template_hot_reload_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/spatial_index.rs"]
mod spatial_index_tests;

#[cfg(test)]
#[path = "../text/unit/spatial_index_incremental.rs"]
mod spatial_index_incremental_tests;

#[cfg(test)]
#[path = "../text/unit/transform.rs"]
mod transform_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/row_diff.rs"]
mod row_diff_tests;

#[cfg(all(test, feature = "materialize"))]
#[path = "../text/unit/edit_log_world_replay.rs"]
mod edit_log_world_replay_tests;
