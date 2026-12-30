//! Template hot-reload: versioned revisions, an executable reload plan, and an
//! all-or-nothing apply over the live instances of surviving scene trees.
//!
//! Design §13 asks for hot reload with override preservation: when a template's
//! *content* changes, every instance that is already alive must reach the new
//! revision without silently invalidating the handles other subsystems hold.
//! [`crate::entity_update`] answers *how* one live subtree may absorb a change;
//! this module answers *which* answer every surviving instance gets, in three
//! phases that never overlap:
//!
//! 1. **Version.** [`TemplateVersion`] hashes the complete content of a
//!    [`TemplateView`] — plan structure, column payloads, hierarchy, nested
//!    slots, names, residency hints and dependencies — into one `u64` digest.
//!    The digest is a pure function of the bytes, so it is deterministic across
//!    runs and machines, and [`TemplateVersion::relate`] turns a pair of
//!    versions into the only three answers hot reload needs: unchanged content,
//!    changed content of the *same* template, or a different template
//!    altogether (which is not a reload and is rejected).
//! 2. **Plan.** [`plan_hot_reload`] is read-only: it classifies every instance as
//!    [`UpdateClass::InPlace`], [`UpdateClass::Migrated`] or
//!    [`UpdateClass::Rebuilt`] (or rejects the batch), prices the work against a
//!    [`ReloadBudget`], and can be previewed, logged, stored and replayed
//!    without touching the world. The plan is **self-contained**: neither
//!    [`prepare_hot_reload`] nor [`apply_prepared_hot_reload`] reads the two views
//!    again, so a plan computed today can be applied tomorrow and still mean the
//!    same thing.
//! 3. **Apply.** [`prepare_hot_reload`] turns the plan into one
//!    [`UpdateRequest`](crate::entity_update::UpdateRequest) per instance and
//!    delegates *every* per-slot decision to
//!    [`prepare_scene_tree`](crate::entity_update::prepare_scene_tree);
//!    [`apply_prepared_hot_reload`] lands the whole batch with
//!    [`apply_prepared_scene_tree`](crate::entity_update::apply_prepared_scene_tree).
//!
//! # Failure leaves the world bit-identical
//!
//! `World` cannot be cloned, so there is no rollback path and none is needed:
//! every rejectable decision happens in phase 1 or 2, before the first component
//! is written. A [`ReloadFailure`] is returned with the still-authoritative
//! previous trees, in the caller's order, and with every staged generation
//! discarded, so `entity_count`, every archetype and
//! [`abandoned_nested_stage_leaks`](crate::nested_runtime::abandoned_nested_stage_leaks)
//! are unchanged.
//!
//! The apply phase itself has exactly one fallible arm,
//! [`apply_prepared_scene_tree`](crate::entity_update::apply_prepared_scene_tree),
//! whose own documentation states that writes which landed cannot be undone and
//! whose only failure mode ([`EntityUpdateFailure::Invariant`]) is structurally
//! unreachable through that module's API. This module closes the remaining
//! crack — a migration write that would make the ECS pull in an *undeclared*
//! required component, which would surface as
//! [`EntityUpdateError::LayoutNotApplied`](crate::entity_update::EntityUpdateError::LayoutNotApplied)
//! *after* the write landed — by checking each write's transitive required
//! closure against the slot's previous and target sets during phase 2 (see
//! [`required_closure`]). With that check in place the apply phase of a
//! [`PreparedReload`] cannot fail, and the [`ReloadFailureKind::Invariant`] arm
//! is documented as unreachable rather than silently assumed away.
//!
//! # Why the component sets are declared, not derived
//!
//! A baked template's archetype signatures name component *types*
//! ([`ComponentTypeId`](crate::overrides::ComponentTypeId)) while the live
//! archetype names [`ComponentId`]s; the two spaces are bridged only by
//! reflection, which this crate does not enable by default. Worse, the typed
//! spawner refuses any plan that carries column payloads
//! ([`InstantiateError::TypedSpawnRequired`](crate::instantiate::InstantiateError::TypedSpawnRequired)),
//! so a template whose content lives in typed components has an *empty*
//! signature. [`ReloadSchema`] is therefore the caller's declaration of "which
//! components does this revision of this template put on local *N*", in the
//! `ComponentId` space the world actually speaks, one schema per revision. That
//! single declaration is what makes the delta computable without reflection and
//! without a second classification rule: removals are bounded to components the
//! *previous* schema claimed, so a hot reload can never strip a component the
//! template never owned.
//!
//! # What is not covered
//!
//! Nested child instances are not reloaded recursively: a node's child slots are
//! restaged only as part of a whole-instance [`UpdateClass::Rebuilt`] of that
//! node, and their own templates are untouched by this plan. Reloading a child
//! template is a second plan against the child's views.

use alloc::vec::Vec;

use prism_asset::StableGuid;
use prism_ecs::component::ComponentId;
use prism_ecs::entity::Entity;
use prism_ecs::world::World;

use crate::entity_update::{
    apply_prepared_scene_tree, live_layout, prepare_scene_tree, ComponentWrite, EntityUpdateError,
    EntityUpdateFailure, MigrateError, PreparedSceneTree, SlotLayout, SlotUpdate, TypedUpdate,
    UpdateCandidate, UpdateClass, UpdateRequest,
};
use crate::identity::LocalEntityId;
use crate::instance::SceneInstance;
use crate::nested_runtime::{
    NestedInstantiateError, NestedSceneProvider, NestedSpawnLimits, SceneTreeSpawn,
};
use crate::residency::ResidencyTier;
use crate::row_diff::{diff_rows, RowChangeSet, RowDiffBudget, RowDiffReject, RowWidths};
use crate::template::TemplateError;
use crate::template_view::TemplateView;

/// The content identity of one template revision.
///
/// Two revisions share a [`digest`](Self::digest) exactly when every baked byte
/// the runtime can observe is equal: the wire version, the template GUID, the
/// content schema, the plan structure (group signatures, group locals, column
/// payloads, entity-valued field slots, hierarchy, reserved local base), the
/// name table, the nested slots, the residency hints and the dependency list.
///
/// Collections whose order carries no meaning (hierarchy pairs, names, nested
/// slots, residency hints, dependencies, entity-valued field slots) are hashed
/// as sorted per-element digests, so the digest is invariant under permutation.
/// Group order *is* meaningful — a [`FieldSlot`](crate::plan::FieldSlot) indexes
/// its group — and is hashed in declaration order.
///
/// The digest is a pure function of the view's bytes: no `DefaultHasher`, no
/// address, no clock, no pointer identity. Re-running [`of`](Self::of) on the
/// same bytes always yields the same number, on every platform.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TemplateVersion {
    digest: u64,
    guid: StableGuid,
    schema: u32,
    entity_count: u32,
}

impl TemplateVersion {
    /// Hashes one template revision.
    #[must_use]
    pub fn of(view: &TemplateView<'_>) -> Self {
        let mut hasher = Digester::new();
        hasher.u16(view.wire_version);
        hasher.u128(view.guid.to_u128());
        hasher.u32(view.schema);
        hasher.u32(view.plan.entity_count);
        hasher.u32(view.plan.reserved_local_base);

        // Group order is content: `FieldSlot::group` indexes it.
        for group in view.plan.groups.iter() {
            let mut group_hasher = Digester::new();
            for component in group.signature.components() {
                group_hasher.u64(component.raw());
            }
            for local in group.locals.iter() {
                group_hasher.u32(local.0);
            }
            for column in group.columns.iter() {
                group_hasher.u64(column.component.raw());
                group_hasher.bytes(column.bytes);
            }
            hasher.u64(group_hasher.finish());
        }

        let mut fields: Vec<u64> = Vec::with_capacity(view.plan.entity_valued_fields.len());
        for field in view.plan.entity_valued_fields.iter() {
            let mut slot_hasher = Digester::new();
            slot_hasher.u32(field.local.0);
            slot_hasher.u32(field.group);
            slot_hasher.u32(field.column);
            slot_hasher.u32(field.byte_offset);
            fields.push(slot_hasher.finish());
        }
        hasher.fold(fields);

        let mut edges: Vec<u64> = Vec::with_capacity(view.plan.hierarchy.len());
        for (child, parent) in view.plan.hierarchy.iter() {
            let mut edge_hasher = Digester::new();
            edge_hasher.u32(child.0);
            edge_hasher.u32(parent.0);
            edges.push(edge_hasher.finish());
        }
        hasher.fold(edges);

        let mut names: Vec<u64> = Vec::with_capacity(view.names.len());
        for (name, local) in view.names.iter() {
            let mut name_hasher = Digester::new();
            name_hasher.str(name);
            name_hasher.u32(local.0);
            names.push(name_hasher.finish());
        }
        hasher.fold(names);

        let mut nested: Vec<u64> = Vec::with_capacity(view.nested.len());
        for slot in view.nested.iter() {
            let mut slot_hasher = Digester::new();
            slot_hasher.u32(slot.root.0);
            slot_hasher.u128(slot.template.to_u128());
            nested.push(slot_hasher.finish());
        }
        hasher.fold(nested);

        let mut tiers: Vec<u64> = Vec::with_capacity(view.tiers.len());
        for (local, tier) in view.tiers.iter() {
            let mut tier_hasher = Digester::new();
            tier_hasher.u32(local.0);
            tier_hasher.byte(match tier {
                ResidencyTier::Interactive => 0,
                ResidencyTier::Streamed => 1,
                ResidencyTier::Proxy => 2,
            });
            tiers.push(tier_hasher.finish());
        }
        hasher.fold(tiers);

        let mut deps: Vec<u64> = Vec::with_capacity(view.deps.len());
        for dependency in view.deps.iter() {
            let mut dep_hasher = Digester::new();
            dep_hasher.u128(dependency.to_u128());
            deps.push(dep_hasher.finish());
        }
        hasher.fold(deps);

        Self {
            digest: hasher.finish(),
            guid: view.guid,
            schema: view.schema,
            entity_count: view.plan.entity_count,
        }
    }

    /// The content digest.
    #[must_use]
    pub const fn digest(self) -> u64 {
        self.digest
    }

    /// The template identity both revisions must share to be reloads of the
    /// same template.
    #[must_use]
    pub const fn guid(self) -> StableGuid {
        self.guid
    }

    /// The content schema the revision was published with.
    #[must_use]
    pub const fn schema(self) -> u32 {
        self.schema
    }

    /// Number of template locals in the revision.
    #[must_use]
    pub const fn entity_count(self) -> u32 {
        self.entity_count
    }

    /// How `self` (the previous revision) relates to `next`.
    #[must_use]
    pub fn relate(self, next: Self) -> VersionRelation {
        if self.guid != next.guid {
            VersionRelation::DifferentTemplate
        } else if self.digest != next.digest || self.schema != next.schema {
            VersionRelation::ContentChanged
        } else {
            VersionRelation::Unchanged
        }
    }
}

/// The three answers a pair of template versions can give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VersionRelation {
    /// Byte-identical content: reloading would rewrite values from the same
    /// source and change nothing.
    Unchanged,
    /// Same template identity, different content: this is a hot reload.
    ContentChanged,
    /// Different template identities: not a reload, refused.
    DifferentTemplate,
}

/// The component set the caller associates with one revision of a template.
///
/// The schema is declared in the live [`ComponentId`] space, because that is
/// what a migration target must speak: a baked template's signature names
/// component *types*, and templates whose payload lives in typed components
/// carry an empty signature (the typed spawner refuses opaque columns). One
/// schema is declared per revision, and the *pair* of schemas is what bounds a
/// reload's changes:
///
/// - a component is **removed** only if the previous schema claimed it and the
///   next schema does not — a hot reload can never strip a component the
///   template never owned;
/// - a component is **added** only if the next schema claims it;
/// - anything live that neither schema mentions (relations, engine components,
///   per-entity marks) is left alone and only travels along in the preserved
///   layout.
///
/// Entries are kept sorted and deduplicated, so declaration order is irrelevant.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReloadSchema {
    entries: Vec<(LocalEntityId, ComponentId)>,
}

impl ReloadSchema {
    /// An empty schema.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Declares one component for one template local.
    #[must_use]
    pub fn with(mut self, local: LocalEntityId, component: ComponentId) -> Self {
        let entry = (local, component);
        if let Err(position) = self.entries.binary_search(&entry) {
            self.entries.insert(position, entry);
        }
        self
    }

    /// Declares every component of `components` for `local`.
    #[must_use]
    pub fn with_all(
        mut self,
        local: LocalEntityId,
        components: impl IntoIterator<Item = ComponentId>,
    ) -> Self {
        for component in components {
            self = self.with(local, component);
        }
        self
    }

    /// The declared components of `local`, sorted and deduplicated.
    #[must_use]
    pub fn components(&self, local: LocalEntityId) -> Vec<ComponentId> {
        self.entries
            .iter()
            .filter(|(entry_local, _)| *entry_local == local)
            .map(|(_, component)| *component)
            .collect()
    }

    /// Whether `local` is declared at all.
    #[must_use]
    pub fn contains_local(&self, local: LocalEntityId) -> bool {
        self.entries
            .iter()
            .any(|(entry_local, _)| *entry_local == local)
    }

    /// Every declared local, sorted and deduplicated.
    #[must_use]
    pub fn locals(&self) -> Vec<LocalEntityId> {
        let mut locals: Vec<LocalEntityId> = self.entries.iter().map(|(local, _)| *local).collect();
        locals.dedup();
        locals
    }

    /// Number of declared `(local, component)` pairs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing is declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Hard bounds a reload plan must fit in before anything is written.
///
/// Every bound is checked while the plan is built, *before* the first write, so
/// an over-budget batch is refused with the world untouched. A bound of zero is
/// legal and fails closed for any non-empty plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReloadBudget {
    /// Maximum number of live scene instances the batch may cover (nested
    /// children included).
    pub max_instances: usize,
    /// Maximum number of slot migrations the batch may classify.
    pub max_slots: usize,
    /// Maximum number of work units. One unit is one classified slot, or one
    /// respawned instance plus one declared local for a rebuilt instance.
    pub max_work: usize,
}

impl Default for ReloadBudget {
    fn default() -> Self {
        Self {
            max_instances: 1_024,
            max_slots: 65_536,
            max_work: 262_144,
        }
    }
}

impl ReloadBudget {
    /// A budget with explicit bounds.
    #[must_use]
    pub const fn new(max_instances: usize, max_slots: usize, max_work: usize) -> Self {
        Self {
            max_instances,
            max_slots,
            max_work,
        }
    }
}

/// Which budget a plan exceeded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReloadBudgetScope {
    /// [`ReloadBudget::max_instances`].
    Instances,
    /// [`ReloadBudget::max_slots`].
    Slots,
    /// [`ReloadBudget::max_work`].
    Work,
}

impl ReloadBudgetScope {
    /// The bound this scope names.
    #[must_use]
    pub const fn limit(self, budget: ReloadBudget) -> usize {
        match self {
            Self::Instances => budget.max_instances,
            Self::Slots => budget.max_slots,
            Self::Work => budget.max_work,
        }
    }

    /// The matching counter.
    #[must_use]
    pub const fn used(self, cost: ReloadCost) -> usize {
        match self {
            Self::Instances => cost.instances,
            Self::Slots => cost.slots,
            Self::Work => cost.work,
        }
    }
}

/// What a plan costs against a [`ReloadBudget`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReloadCost {
    /// Live scene instances covered.
    pub instances: usize,
    /// Slot migrations classified.
    pub slots: usize,
    /// Work units (see [`ReloadBudget::max_work`]).
    pub work: usize,
}

/// How a reload treats a component-set change on a surviving instance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ComponentChangePolicy {
    /// Keep the entity and migrate the layout (the default: identity survives).
    #[default]
    Migrate,
    /// Retire and respawn the instance even for a pure component-set change.
    ///
    /// Used by callers whose component handles are as strong as entity handles
    /// and who would rather pay a respawn than observe a layout move.
    Rebuild,
}

/// Everything a reload needs that is not a live world.
///
/// Two views, one schema per revision, a budget, the nested-spawn bounds and the
/// component-change policy. Builder methods keep the common case short.
#[derive(Clone, Debug)]
pub struct ReloadRequest<'a, 'view> {
    /// The revision the live instances were spawned from.
    pub previous: &'a TemplateView<'view>,
    /// The revision to move them to.
    pub next: &'a TemplateView<'view>,
    /// Components the previous revision claims per local.
    pub previous_schema: &'a ReloadSchema,
    /// Components the next revision claims per local.
    pub next_schema: &'a ReloadSchema,
    /// Hard bounds, checked while the plan is built.
    pub budget: ReloadBudget,
    /// Nested-spawn bounds forwarded to a rebuild.
    pub limits: NestedSpawnLimits,
    /// How a component-set change is absorbed.
    pub component_change: ComponentChangePolicy,
    /// Row layout ABI for the row-level diff, if one is wanted.
    ///
    /// `None` means "no row-level metadata": the plan then answers at whole-group
    /// granularity, exactly as before this module existed. Supplying the table
    /// the materializer was registered with adds a [`RowChangeSet`] to the plan
    /// which names the rows that provably need no rewrite.
    pub row_widths: Option<&'a RowWidths>,
    /// Bounds for the row-level diff, checked before any row is hashed.
    pub row_budget: RowDiffBudget,
}

/// The schema [`ReloadRequest::new`] starts from: nothing declared.
static EMPTY_SCHEMA: ReloadSchema = ReloadSchema {
    entries: Vec::new(),
};

impl<'a, 'view> ReloadRequest<'a, 'view> {
    /// A request with empty schemas and [`ReloadBudget::default`].
    ///
    /// An empty schema pair means "this template declares no components", which
    /// classifies every instance of a structurally unchanged revision as
    /// [`UpdateClass::InPlace`] — useful for value-only revisions whose values
    /// come from [`ReloadValues`] rather than from a component delta.
    #[must_use]
    pub fn new(previous: &'a TemplateView<'view>, next: &'a TemplateView<'view>) -> Self {
        Self {
            previous,
            next,
            previous_schema: &EMPTY_SCHEMA,
            next_schema: &EMPTY_SCHEMA,
            budget: ReloadBudget::default(),
            limits: NestedSpawnLimits::default(),
            component_change: ComponentChangePolicy::Migrate,
            row_widths: None,
            row_budget: RowDiffBudget::default(),
        }
    }

    /// Sets both schemas at once.
    #[must_use]
    pub fn with_schemas(
        mut self,
        previous_schema: &'a ReloadSchema,
        next_schema: &'a ReloadSchema,
    ) -> Self {
        self.previous_schema = previous_schema;
        self.next_schema = next_schema;
        self
    }

    /// Sets the budget.
    #[must_use]
    pub fn with_budget(mut self, budget: ReloadBudget) -> Self {
        self.budget = budget;
        self
    }

    /// Sets the nested-spawn bounds.
    #[must_use]
    pub fn with_limits(mut self, limits: NestedSpawnLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Sets the component-change policy.
    #[must_use]
    pub fn with_component_change(mut self, policy: ComponentChangePolicy) -> Self {
        self.component_change = policy;
        self
    }

    /// Requests row-level change metadata, using `widths` as the row ABI.
    ///
    /// The table must declare the same [`RowLayout`](crate::materialize::RowLayout)
    /// the columns were baked with. A column whose component is absent, or whose
    /// declared width does not divide its payload into whole rows, is reported as
    /// a fallback and marked as a whole group — never guessed at.
    #[must_use]
    pub fn with_row_widths(mut self, widths: &'a RowWidths) -> Self {
        self.row_widths = Some(widths);
        self
    }

    /// Sets the row-diff budget. Ignored unless [`with_row_widths`](Self::with_row_widths)
    /// supplied a table.
    ///
    /// Exhausting a bound rejects the whole plan
    /// ([`ReloadRejectReason::RowBudget`]) instead of returning partial row
    /// metadata, and the check runs on metadata before a single row is hashed.
    #[must_use]
    pub fn with_row_budget(mut self, budget: RowDiffBudget) -> Self {
        self.row_budget = budget;
        self
    }
}

/// The per-local component delta a [`ReloadValues`] source is asked to realize.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalDelta {
    /// The template local being migrated.
    pub local: LocalEntityId,
    /// The live component set before the reload, sorted.
    pub previous: Vec<ComponentId>,
    /// The declared component set after the reload, sorted.
    pub target: Vec<ComponentId>,
    /// Components the next schema adds to the live set, sorted.
    pub added: Vec<ComponentId>,
    /// Components the next schema no longer claims, sorted.
    pub removed: Vec<ComponentId>,
}

impl LocalDelta {
    /// Whether the component set changes at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty()
    }
}

/// The caller's source of component values for a reload.
///
/// The trait exists instead of a component-typed generic parameter because a
/// hot reload must move *typed* values it has never heard of, and because
/// [`ComponentWrite`] is intentionally opaque. An implementation typically reads
/// the live components of the entity and returns one
/// [`ComponentWrite::insert`] per added or refreshed component and one
/// [`ComponentWrite::remove`] per removed one.
///
/// `writes` runs during the prepare phase with `&World` only: it must not write,
/// and everything it returns is applied later by the apply phase. Returning a
/// [`MigrateError`] rejects the whole batch before anything is written.
pub trait ReloadValues {
    /// Builds the writes that turn `delta.previous` into `delta.target` on the
    /// live `entity` of `delta.local`.
    ///
    /// `entity` is the live entity the local currently resolves to, so the
    /// implementation can read the values it means to carry over — a reload that
    /// bumps a counter, or that copies a field from one component into another,
    /// needs exactly that handle.
    ///
    /// # Errors
    /// Any [`MigrateError`] aborts the reload with the world untouched.
    fn writes(
        &self,
        world: &World,
        entity: Entity,
        local: LocalEntityId,
        delta: &LocalDelta,
    ) -> Result<Vec<ComponentWrite>, MigrateError>;
}

/// One template local's classification inside a previewed plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedLocal {
    /// The template local.
    pub local: LocalEntityId,
    /// The live component set at plan time, sorted.
    pub previous: Vec<ComponentId>,
    /// The declared component set after the reload, sorted.
    pub target: Vec<ComponentId>,
    /// Components the next schema adds, sorted.
    pub added: Vec<ComponentId>,
    /// Components the next schema drops, sorted.
    pub removed: Vec<ComponentId>,
}

/// One surviving instance's classification inside a previewed plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReloadInstancePlan {
    /// How the instance will be handled.
    pub class: UpdateClass,
    /// The template identity the instance belongs to (unchanged by a reload).
    pub template: StableGuid,
    /// Child slot locals the instance is expected to own.
    pub nested: Vec<LocalEntityId>,
    /// Per-local component deltas. Empty for a rebuilt instance, whose component
    /// sets are not diffed at all.
    pub locals: Vec<PlannedLocal>,
}

impl ReloadInstancePlan {
    /// Whether the instance keeps every `Entity`.
    #[must_use]
    pub fn is_identity_preserving(&self) -> bool {
        self.class.is_identity_preserving()
    }
}

/// A read-only, self-contained, replayable description of a hot reload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReloadPlan {
    version: VersionRelation,
    previous: StableGuid,
    next: StableGuid,
    limits: NestedSpawnLimits,
    instances: Vec<ReloadInstancePlan>,
    cost: ReloadCost,
    row_diff: Option<RowChangeSet>,
}

impl ReloadPlan {
    /// How the two revisions relate.
    #[must_use]
    pub const fn version(&self) -> VersionRelation {
        self.version
    }

    /// The template identity before the reload.
    #[must_use]
    pub const fn previous(&self) -> StableGuid {
        self.previous
    }

    /// The template identity after the reload.
    ///
    /// Equal to [`previous`](Self::previous): a reload never changes identity.
    #[must_use]
    pub const fn next(&self) -> StableGuid {
        self.next
    }

    /// The nested-spawn bounds recorded in the plan.
    #[must_use]
    pub const fn limits(&self) -> NestedSpawnLimits {
        self.limits
    }

    /// One entry per surviving instance, in batch order.
    #[must_use]
    pub fn instances(&self) -> &[ReloadInstancePlan] {
        &self.instances
    }

    /// The priced cost of the plan.
    #[must_use]
    pub const fn cost(&self) -> ReloadCost {
        self.cost
    }

    /// Row-level change metadata, present only when
    /// [`ReloadRequest::with_row_widths`] supplied a row ABI.
    ///
    /// The metadata is *advisory for the caller's write set*: a row it reports
    /// as unchanged needs no rewrite, and a group it reports as a fallback must
    /// be rewritten whole. The instance classification is unaffected — a plan
    /// that says [`UpdateClass::InPlace`] for an instance still does, and a
    /// caller that ignores this record gets exactly the pre-row-diff behavior.
    #[must_use]
    pub const fn row_diff(&self) -> Option<&RowChangeSet> {
        self.row_diff.as_ref()
    }

    /// Number of surviving instances in the plan.
    #[must_use]
    pub fn len(&self) -> usize {
        self.instances.len()
    }

    /// Whether the plan covers no instance.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// Number of slots classified in place or migrated.
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.cost.slots
    }

    /// Number of instances classified as `class`.
    #[must_use]
    pub fn counted(&self, class: UpdateClass) -> usize {
        self.instances
            .iter()
            .filter(|instance| instance.class == class)
            .count()
    }

    /// Whether every instance keeps its entities.
    #[must_use]
    pub fn is_identity_preserving(&self) -> bool {
        self.instances
            .iter()
            .all(ReloadInstancePlan::is_identity_preserving)
    }
}

/// Why a reload was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReloadRejectReason {
    /// The two views describe different templates, so this is not a reload.
    DifferentTemplate {
        /// The previous template identity.
        previous: StableGuid,
        /// The next template identity.
        next: StableGuid,
    },
    /// A view failed its own structural validation.
    InvalidTemplate {
        /// Which view failed.
        template: StableGuid,
        /// The structural error.
        error: TemplateError,
    },
    /// A declared schema local does not exist in its revision.
    SchemaLocalNotInTemplate {
        /// Which revision's schema.
        template: StableGuid,
        /// The undeclared local.
        local: LocalEntityId,
    },
    /// A surviving instance is not an instance of the previous template.
    NotOfTemplate {
        /// The template the plan is for.
        template: StableGuid,
        /// The template the instance actually carries, if any.
        found: Option<StableGuid>,
    },
    /// A surviving instance has no live root entity.
    MissingInstanceRoot,
    /// A declared local has no live entity in this instance.
    ///
    /// A structural override that tombstoned the local lands here: the reload
    /// fails closed instead of resurrecting the entity behind the caller's back.
    MissingLiveLocal {
        /// The local that could not be resolved.
        local: LocalEntityId,
    },
    /// A bound of the [`ReloadBudget`] is exhausted.
    Budget {
        /// Which bound.
        scope: ReloadBudgetScope,
        /// The bound.
        limit: usize,
        /// What the plan needed.
        required: usize,
    },
    /// A component written by [`ReloadValues`] would make the ECS pull in a
    /// required component that is neither live nor declared.
    ///
    /// The apply phase could not express such a layout change without landing a
    /// write it cannot undo, so the plan refuses it up front.
    RequiredComponents {
        /// The migrated local.
        local: LocalEntityId,
        /// The written component that requires `missing`.
        component: ComponentId,
        /// The required component that is neither live nor declared.
        missing: ComponentId,
    },
    /// The plan and the instance batch disagree in length.
    InstanceCountMismatch {
        /// Instances the plan covers.
        planned: usize,
        /// Instances the caller provided.
        provided: usize,
    },
    /// The requested row-level diff exhausted a [`RowDiffBudget`] bound.
    ///
    /// Checked before the instance loop because the bound is plan-global, so
    /// this rejection always carries `instance: 0`. No partial row metadata is
    /// ever produced.
    RowBudget {
        /// The refused diff: which bound, its value, and what was needed.
        reject: RowDiffReject,
    },
}

/// A refused reload plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReloadReject {
    /// Index of the instance that caused the refusal.
    pub instance: usize,
    /// Why.
    pub reason: ReloadRejectReason,
}

impl ReloadReject {
    /// Builds a rejection.
    #[must_use]
    pub const fn new(instance: usize, reason: ReloadRejectReason) -> Self {
        Self { instance, reason }
    }
}

/// Why a prepared reload could not be produced or applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReloadFailureKind {
    /// A phase-1, phase-2 or plan/batch mismatch refusal: nothing was written.
    Rejected(ReloadRejectReason),
    /// [`prepare_scene_tree`](crate::entity_update::prepare_scene_tree) refused
    /// the translated request: nothing was written.
    Refused(EntityUpdateError),
    /// A rebuild could not be staged: the previous generation is untouched.
    Rebuild(NestedInstantiateError),
    /// The post-write invariant of
    /// [`apply_prepared_scene_tree`](crate::entity_update::apply_prepared_scene_tree)
    /// fired.
    ///
    /// Structurally unreachable: this module runs every rejectable check before
    /// the first write and closes the required-component hole (see
    /// [`ReloadRejectReason::RequiredComponents`]), which is the only documented
    /// way to reach that invariant. If it ever fires, the trees returned in
    /// [`ReloadFailure::trees`] are the ones whose writes landed.
    Invariant(EntityUpdateError),
}

/// A failed reload, with every tree it touched handed straight back.
///
/// The trees are in the caller's original order and are still the authoritative
/// generation: a reload that fails never leaves a half-applied batch behind.
#[derive(Debug)]
pub struct ReloadFailure {
    /// Index of the instance that failed.
    pub instance: usize,
    /// Why.
    pub kind: ReloadFailureKind,
    /// Every surviving tree that is still authoritative, in the caller's order.
    pub trees: Vec<SceneTreeSpawn>,
}

impl ReloadFailure {
    /// The refusal reason, when the failure was a refusal.
    #[must_use]
    pub fn reason(&self) -> Option<&ReloadRejectReason> {
        match &self.kind {
            ReloadFailureKind::Rejected(reason) => Some(reason),
            _ => None,
        }
    }

    /// The number of trees handed back.
    #[must_use]
    pub fn len(&self) -> usize {
        self.trees.len()
    }

    /// Whether no tree was handed back (only possible for an empty batch).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.trees.is_empty()
    }
}

/// One instance's share of a prepared batch.
struct PreparedItem {
    tree: PreparedSceneTree,
    planned: UpdateClass,
    template: StableGuid,
    locals: Vec<PlannedLocal>,
}

/// A batch of instances whose reload has been proven but not yet written.
///
/// Staging a rebuild has already happened, so the value must be either applied
/// or explicitly [discarded](Self::discard) — the `#[must_use]` is what makes
/// that choice explicit. Discarding returns the previous trees and leaves the
/// world exactly as it was.
#[must_use]
pub struct PreparedReload {
    plan: ReloadPlan,
    items: Vec<PreparedItem>,
}

impl PreparedReload {
    /// The plan this batch realizes.
    #[must_use]
    pub fn plan(&self) -> &ReloadPlan {
        &self.plan
    }

    /// Number of prepared instances.
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether nothing is prepared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Live instances owned by the prepared trees.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.items
            .iter()
            .map(|item| item.tree.instance_count())
            .sum()
    }

    /// Whether no instance needs a rebuild.
    #[must_use]
    pub fn is_pure_update(&self) -> bool {
        self.items
            .iter()
            .all(|item| item.planned != UpdateClass::Rebuilt)
    }

    /// Throws the batch away and returns the previous trees, unchanged.
    ///
    /// Every staged generation is discarded, so the leak counter is not moved.
    #[must_use]
    pub fn discard(self, world: &mut World) -> Vec<SceneTreeSpawn> {
        let mut trees = Vec::with_capacity(self.items.len());
        for item in self.items {
            trees.push(item.tree.discard(world));
        }
        trees
    }
}

/// One local's entity mapping across a reload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReloadLocalDetail {
    /// The template local.
    pub local: LocalEntityId,
    /// The entity before the reload, when the local was live.
    pub previous: Option<Entity>,
    /// The entity after the reload, when the local is live.
    pub current: Option<Entity>,
    /// Whether the same entity survived.
    pub preserved: bool,
}

/// One instance's outcome across a reload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReloadInstanceDetail {
    /// How the instance was actually handled.
    pub class: UpdateClass,
    /// How the plan said it would be handled.
    pub planned: UpdateClass,
    /// The template identity after the reload.
    pub template: StableGuid,
    /// The instance root before the reload.
    pub previous_root: Option<Entity>,
    /// The instance root after the reload.
    pub current_root: Option<Entity>,
    /// Per-local entity mapping.
    pub locals: Vec<ReloadLocalDetail>,
    /// Slots rewritten with an unchanged layout.
    pub in_place_slots: usize,
    /// Slots whose layout changed.
    pub migrated_slots: usize,
}

impl ReloadInstanceDetail {
    /// Whether every `Entity` of the instance survived, i.e. external handles
    /// into it are still valid.
    #[must_use]
    pub fn identity_preserved(&self) -> bool {
        self.class.is_identity_preserving()
    }

    /// The mapping of one local.
    #[must_use]
    pub fn local(&self, local: LocalEntityId) -> Option<&ReloadLocalDetail> {
        self.locals.iter().find(|detail| detail.local == local)
    }

    /// Number of locals whose entity survived.
    #[must_use]
    pub fn preserved_locals(&self) -> usize {
        self.locals.iter().filter(|detail| detail.preserved).count()
    }
}

/// What a reload did, including the answer to "did identity survive?".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReloadReport {
    version: VersionRelation,
    template: StableGuid,
    instances: Vec<ReloadInstanceDetail>,
    in_place: usize,
    migrated: usize,
    rebuilt: usize,
}

impl ReloadReport {
    /// How the two revisions related.
    #[must_use]
    pub const fn version(&self) -> VersionRelation {
        self.version
    }

    /// The template identity after the reload.
    #[must_use]
    pub const fn template(&self) -> StableGuid {
        self.template
    }

    /// One entry per instance, in batch order.
    #[must_use]
    pub fn instances(&self) -> &[ReloadInstanceDetail] {
        &self.instances
    }

    /// One instance's detail.
    #[must_use]
    pub fn instance(&self, index: usize) -> Option<&ReloadInstanceDetail> {
        self.instances.get(index)
    }

    /// Instances handled in place.
    #[must_use]
    pub const fn in_place(&self) -> usize {
        self.in_place
    }

    /// Instances migrated.
    #[must_use]
    pub const fn migrated(&self) -> usize {
        self.migrated
    }

    /// Instances rebuilt.
    #[must_use]
    pub const fn rebuilt(&self) -> usize {
        self.rebuilt
    }

    /// Number of instances handled as `class`.
    #[must_use]
    pub const fn counted(&self, class: UpdateClass) -> usize {
        match class {
            UpdateClass::InPlace => self.in_place,
            UpdateClass::Migrated => self.migrated,
            UpdateClass::Rebuilt => self.rebuilt,
        }
    }

    /// Number of instances in the report.
    #[must_use]
    pub fn len(&self) -> usize {
        self.instances.len()
    }

    /// Whether the batch covered no instance.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// Number of instances whose entities all survived.
    #[must_use]
    pub fn identity_preserved(&self) -> usize {
        self.instances
            .iter()
            .filter(|detail| detail.identity_preserved())
            .count()
    }

    /// Number of local mappings recorded across every instance.
    #[must_use]
    pub fn locals(&self) -> usize {
        self.instances
            .iter()
            .map(|detail| detail.locals.len())
            .sum()
    }

    /// The mapping of one local of one instance.
    #[must_use]
    pub fn local(&self, instance: usize, local: LocalEntityId) -> Option<&ReloadLocalDetail> {
        self.instance(instance)?.local(local)
    }
}

/// Classifies every surviving instance against a new template revision.
///
/// Read-only: the world is never written, so a rejection leaves it bit-identical
/// by construction. The rules, in order:
///
/// - different template identities, an invalid view, a schema local that does
///   not exist in its revision, or an instance that is not of the previous
///   template refuse the batch;
/// - a **structural** change — a different set of template locals, a different
///   hierarchy, or a different set of nested slots — classifies the instance as
///   [`UpdateClass::Rebuilt`]: identity cannot be preserved when the shape moved;
/// - otherwise each live local is diffed against the two schemas. A local is
///   unchanged when its target set equals its live set, and needs a migration
///   when it does not — either because the next schema adds or drops a
///   component, or because the live entity had drifted away from the previous
///   schema. An instance is [`UpdateClass::Migrated`] when at least one local
///   needs a migration (or [`UpdateClass::Rebuilt`] under
///   [`ComponentChangePolicy::Rebuild`]).
///
/// The slot-level decision is *not* re-derived here: it is expressed as a
/// [`SlotLayout`] later and re-proved by
/// [`prepare_scene_tree`](crate::entity_update::prepare_scene_tree) against the
/// live archetype before anything is written.
///
/// # Errors
/// Returns [`ReloadReject`] with the index of the instance that caused the
/// refusal.
pub fn plan_hot_reload(
    world: &World,
    trees: &[SceneTreeSpawn],
    request: &ReloadRequest<'_, '_>,
) -> Result<ReloadPlan, ReloadReject> {
    let version = TemplateVersion::of(request.previous).relate(TemplateVersion::of(request.next));
    if version == VersionRelation::DifferentTemplate {
        return Err(ReloadReject::new(
            0,
            ReloadRejectReason::DifferentTemplate {
                previous: request.previous.guid,
                next: request.next.guid,
            },
        ));
    }
    validate_view(request.previous)?;
    validate_view(request.next)?;
    validate_schema(request.previous, request.previous_schema)?;
    validate_schema(request.next, request.next_schema)?;

    // The row-level diff is priced and refused before the instance loop: its
    // bound is plan-global, so there is no instance to blame and nothing has
    // been built yet.
    let row_diff = match request.row_widths {
        Some(widths) => Some(
            diff_rows(
                &request.previous.plan,
                &request.next.plan,
                widths,
                request.row_budget,
            )
            .map_err(|reject| ReloadReject::new(0, ReloadRejectReason::RowBudget { reject }))?,
        ),
        None => None,
    };

    let structure = StructureDelta::between(request.previous, request.next);
    let locals = view_locals(request.next);
    let nested = nested_locals(request.next);

    let mut instances: Vec<ReloadInstancePlan> = Vec::with_capacity(trees.len());
    let mut cost = ReloadCost::default();
    for (index, tree) in trees.iter().enumerate() {
        if tree.root.root.is_none() {
            return Err(ReloadReject::new(
                index,
                ReloadRejectReason::MissingInstanceRoot,
            ));
        }
        let found = instance_template(world, tree);
        if found != Some(request.previous.guid) {
            return Err(ReloadReject::new(
                index,
                ReloadRejectReason::NotOfTemplate {
                    template: request.previous.guid,
                    found,
                },
            ));
        }
        // A structural change respawns the instance, so its new locals need not
        // exist yet; every other class rewrites live locals and therefore
        // requires the whole declared set to be resolvable now.
        let (class, planned) = if structure.is_changed() {
            let planned: Vec<PlannedLocal> = locals
                .iter()
                .map(|local| PlannedLocal {
                    local: *local,
                    previous: Vec::new(),
                    target: request.next_schema.components(*local),
                    added: Vec::new(),
                    removed: Vec::new(),
                })
                .collect();
            (UpdateClass::Rebuilt, planned)
        } else {
            let deltas = local_deltas(world, tree, &locals, request)
                .map_err(|reason| ReloadReject::new(index, reason))?;
            let changed = deltas.iter().any(|delta| {
                delta.target != delta.previous
                    || !delta.added.is_empty()
                    || !delta.removed.is_empty()
            });
            let class = match (changed, request.component_change) {
                (false, _) => UpdateClass::InPlace,
                (true, ComponentChangePolicy::Migrate) => UpdateClass::Migrated,
                (true, ComponentChangePolicy::Rebuild) => UpdateClass::Rebuilt,
            };
            (class, deltas)
        };

        let owned = tree.instance_count();
        cost.instances += owned;
        cost.slots += if class == UpdateClass::Rebuilt {
            0
        } else {
            planned.len()
        };
        cost.work += if class == UpdateClass::Rebuilt {
            owned + planned.len()
        } else {
            planned.len()
        };
        check_budget(cost, request.budget, index)?;
        instances.push(ReloadInstancePlan {
            class,
            template: request.next.guid,
            nested: nested.clone(),
            locals: planned,
        });
    }

    Ok(ReloadPlan {
        version,
        previous: request.previous.guid,
        next: request.next.guid,
        limits: request.limits,
        instances,
        cost,
        row_diff,
    })
}

/// Turns a plan into one proven [`UpdateRequest`] per instance.
///
/// Every migration function runs here, against `&World`, and every rebuild is
/// staged beside its previous tree. Nothing is written: the returned
/// [`PreparedReload`] either lands as a whole or is discarded.
///
/// The plan is self-contained, so this function reads neither the views nor the
/// schemas again — but the *world* must be the one the plan was computed
/// against. A drift between the two is caught by the delegated prepare phase
/// (which re-proves every declared layout) and leaves the world untouched.
///
/// # Errors
/// Returns [`ReloadFailure`] carrying every tree in the caller's order. On
/// failure the previously prepared items are discarded, so no staged generation
/// leaks.
pub fn prepare_hot_reload<V: ReloadValues, P: NestedSceneProvider>(
    world: &mut World,
    trees: Vec<SceneTreeSpawn>,
    plan: &ReloadPlan,
    values: &V,
    provider: &P,
) -> Result<PreparedReload, ReloadFailure> {
    if trees.len() != plan.instances.len() {
        return Err(ReloadFailure {
            instance: 0,
            kind: ReloadFailureKind::Rejected(ReloadRejectReason::InstanceCountMismatch {
                planned: plan.instances.len(),
                provided: trees.len(),
            }),
            trees,
        });
    }
    let mut pending = trees.into_iter();
    let mut items: Vec<PreparedItem> = Vec::with_capacity(plan.instances.len());
    let mut index = 0usize;
    while let Some(tree) = pending.next() {
        let Some(entry) = plan.instances.get(index) else {
            let mut returned: Vec<SceneTreeSpawn> = Vec::with_capacity(items.len() + 1);
            for item in items {
                returned.push(item.tree.discard(world));
            }
            returned.push(tree);
            returned.extend(pending.by_ref());
            return Err(ReloadFailure {
                instance: index,
                kind: ReloadFailureKind::Rejected(ReloadRejectReason::InstanceCountMismatch {
                    planned: plan.instances.len(),
                    provided: index + 1,
                }),
                trees: returned,
            });
        };

        let candidate = match entry.class {
            UpdateClass::Rebuilt => UpdateCandidate::rebuild(Vec::new(), plan.next),
            _ => {
                let mut update = TypedUpdate::new();
                for slot in entry.locals.iter() {
                    let Some(entity) = tree.root.resolve(slot.local) else {
                        let rest: Vec<SceneTreeSpawn> = pending.by_ref().collect();
                        return Err(assemble_failure(
                            world,
                            items,
                            Some(tree),
                            rest,
                            index,
                            ReloadFailureKind::Rejected(ReloadRejectReason::MissingLiveLocal {
                                local: slot.local,
                            }),
                        ));
                    };
                    let layout = match live_layout(world, &tree.root, slot.local) {
                        Some(live) => {
                            let mut layout =
                                SlotLayout::new(slot.local, slot.target.iter().copied());
                            if let Some(pairs) = live.pairs() {
                                layout = layout.with_pairs(pairs.iter().copied());
                            }
                            layout
                        }
                        None => SlotLayout::new(slot.local, slot.target.iter().copied()),
                    };
                    let delta = LocalDelta {
                        local: slot.local,
                        previous: slot.previous.clone(),
                        target: slot.target.clone(),
                        added: slot.added.clone(),
                        removed: slot.removed.clone(),
                    };
                    let writes = match values.writes(world, entity, slot.local, &delta) {
                        Ok(writes) => writes,
                        Err(error) => {
                            let rest: Vec<SceneTreeSpawn> = pending.by_ref().collect();
                            return Err(assemble_failure(
                                world,
                                items,
                                Some(tree),
                                rest,
                                index,
                                ReloadFailureKind::Refused(EntityUpdateError::MigrationFailed {
                                    local: slot.local,
                                    code: error.code,
                                }),
                            ));
                        }
                    };
                    if let Err(reason) = check_writes(world, slot, &writes) {
                        let rest: Vec<SceneTreeSpawn> = pending.by_ref().collect();
                        return Err(assemble_failure(
                            world,
                            items,
                            Some(tree),
                            rest,
                            index,
                            ReloadFailureKind::Rejected(reason),
                        ));
                    }
                    update = update.with(SlotUpdate::new(
                        layout,
                        move |_world: &World, _entity: Entity| Ok(writes),
                    ));
                }
                UpdateCandidate::update(Vec::new(), update, entry.nested.clone())
            }
        };

        let request = UpdateRequest::new().with(candidate);
        let prepared = match prepare_scene_tree(world, tree, request, provider, plan.limits) {
            Ok(prepared) => prepared,
            Err(failure) => {
                let (kind, previous) = split_failure(failure);
                let rest: Vec<SceneTreeSpawn> = pending.by_ref().collect();
                return Err(assemble_failure(
                    world,
                    items,
                    Some(previous),
                    rest,
                    index,
                    kind,
                ));
            }
        };
        items.push(PreparedItem {
            tree: prepared,
            planned: entry.class,
            template: entry.template,
            locals: entry.locals.clone(),
        });
        index += 1;
    }

    Ok(PreparedReload {
        plan: plan.clone(),
        items,
    })
}

/// Lands a prepared batch and reports what happened.
///
/// The writes themselves are the ones proven in [`prepare_hot_reload`]: this
/// function cannot refuse a layout, and its only error arm is the structurally
/// unreachable [`ReloadFailureKind::Invariant`] of the delegated apply phase.
///
/// # Errors
/// Returns [`ReloadFailure`] with the trees in the caller's order. For the
/// unreachable invariant arm the trees whose writes already landed are returned
/// as they now are, and the remaining prepared trees are discarded.
pub fn apply_prepared_hot_reload(
    world: &mut World,
    prepared: PreparedReload,
) -> Result<(Vec<SceneTreeSpawn>, ReloadReport), ReloadFailure> {
    let PreparedReload { plan, items } = prepared;
    let mut pending = items.into_iter();
    let mut trees: Vec<SceneTreeSpawn> = Vec::with_capacity(plan.instances.len());
    let mut details: Vec<ReloadInstanceDetail> = Vec::with_capacity(plan.instances.len());
    let mut in_place = 0usize;
    let mut migrated = 0usize;
    let mut rebuilt = 0usize;

    while let Some(item) = pending.next() {
        let index = details.len();
        let previous_root = item.tree.previous().root.root;
        let previous_locals: Vec<(LocalEntityId, Entity)> = item
            .locals
            .iter()
            .filter_map(|slot| {
                item.tree
                    .previous()
                    .root
                    .resolve(slot.local)
                    .map(|entity| (slot.local, entity))
            })
            .collect();

        match apply_prepared_scene_tree(world, item.tree) {
            Ok((tree, report)) => {
                let observed = report
                    .trees
                    .first()
                    .map_or(item.planned, |detail| detail.class);
                let mut locals: Vec<ReloadLocalDetail> = Vec::with_capacity(item.locals.len());
                if let Some(detail) = report.trees.first() {
                    for slot in detail.slots.iter() {
                        locals.push(ReloadLocalDetail {
                            local: slot.local,
                            previous: Some(slot.entity),
                            current: Some(slot.entity),
                            preserved: true,
                        });
                    }
                }
                if locals.is_empty() {
                    for slot in item.locals.iter() {
                        let previous = previous_locals
                            .iter()
                            .find(|(local, _)| *local == slot.local)
                            .map(|(_, entity)| *entity);
                        let current = tree.root.resolve(slot.local);
                        locals.push(ReloadLocalDetail {
                            local: slot.local,
                            previous,
                            current,
                            preserved: previous.is_some() && previous == current,
                        });
                    }
                }
                match observed {
                    UpdateClass::InPlace => in_place += 1,
                    UpdateClass::Migrated => migrated += 1,
                    UpdateClass::Rebuilt => rebuilt += 1,
                }
                details.push(ReloadInstanceDetail {
                    class: observed,
                    planned: item.planned,
                    template: item.template,
                    previous_root,
                    current_root: tree.root.root,
                    locals,
                    in_place_slots: report.in_place_slots,
                    migrated_slots: report.migrated_slots,
                });
                trees.push(tree);
            }
            Err(failure) => {
                let (kind, previous) = split_failure(failure);
                let rest: Vec<SceneTreeSpawn> = pending
                    .by_ref()
                    .map(|item| item.tree.discard(world))
                    .collect();
                trees.push(previous);
                trees.extend(rest);
                return Err(ReloadFailure {
                    instance: index,
                    kind,
                    trees,
                });
            }
        }
    }

    Ok((
        trees,
        ReloadReport {
            version: plan.version,
            template: plan.next,
            instances: details,
            in_place,
            migrated,
            rebuilt,
        },
    ))
}

/// Plans, prepares and applies a hot reload in one call.
///
/// This is the whole pipeline for callers that do not need a preview: a plan
/// refusal is returned as [`ReloadFailureKind::Rejected`] with every tree handed
/// back, so the failure type is uniform and the batch is never lost.
///
/// # Errors
/// Returns [`ReloadFailure`] with every tree in the caller's order.
pub fn reload_template<V: ReloadValues, P: NestedSceneProvider>(
    world: &mut World,
    trees: Vec<SceneTreeSpawn>,
    request: &ReloadRequest<'_, '_>,
    values: &V,
    provider: &P,
) -> Result<(Vec<SceneTreeSpawn>, ReloadReport), ReloadFailure> {
    let plan = match plan_hot_reload(world, &trees, request) {
        Ok(plan) => plan,
        Err(reject) => {
            return Err(ReloadFailure {
                instance: reject.instance,
                kind: ReloadFailureKind::Rejected(reject.reason),
                trees,
            });
        }
    };
    let prepared = prepare_hot_reload(world, trees, &plan, values, provider)?;
    apply_prepared_hot_reload(world, prepared)
}

/// Structural difference between two revisions, ignoring component sets.
struct StructureDelta {
    locals: bool,
    hierarchy: bool,
    nested: bool,
}

impl StructureDelta {
    /// Compares the shape of two revisions.
    fn between(previous: &TemplateView<'_>, next: &TemplateView<'_>) -> Self {
        Self {
            locals: view_locals(previous) != view_locals(next),
            hierarchy: sorted_edges(previous) != sorted_edges(next),
            nested: nested_locals(previous) != nested_locals(next),
        }
    }

    /// Whether the shape changed at all.
    fn is_changed(&self) -> bool {
        self.locals || self.hierarchy || self.nested
    }
}

/// Every template local of a revision, sorted and deduplicated.
fn view_locals(view: &TemplateView<'_>) -> Vec<LocalEntityId> {
    let mut locals: Vec<LocalEntityId> = Vec::with_capacity(view.plan.entity_count as usize);
    for group in view.plan.groups.iter() {
        locals.extend(group.locals.iter().copied());
    }
    locals.sort_unstable();
    locals.dedup();
    locals
}

/// Every `(child, parent)` edge of a revision, sorted.
fn sorted_edges(view: &TemplateView<'_>) -> Vec<(LocalEntityId, LocalEntityId)> {
    let mut edges: Vec<(LocalEntityId, LocalEntityId)> = view.plan.hierarchy.to_vec();
    edges.sort_unstable();
    edges.dedup();
    edges
}

/// Every nested slot root of a revision, sorted and deduplicated.
fn nested_locals(view: &TemplateView<'_>) -> Vec<LocalEntityId> {
    let mut locals: Vec<LocalEntityId> = view.nested.iter().map(|slot| slot.root).collect();
    locals.sort_unstable();
    locals.dedup();
    locals
}

/// The template a tree's root instance carries.
fn instance_template(world: &World, tree: &SceneTreeSpawn) -> Option<StableGuid> {
    let root = tree.root.root?;
    world
        .get::<SceneInstance>(root)
        .map(|instance| instance.template)
}

/// The live component set of one local, or why it cannot be read.
fn live_components(
    world: &World,
    tree: &SceneTreeSpawn,
    local: LocalEntityId,
) -> Result<Vec<ComponentId>, ReloadRejectReason> {
    if let Some(layout) = live_layout(world, &tree.root, local) {
        return Ok(layout.components().to_vec());
    }
    if tree.root.resolve(local).is_none() {
        return Err(ReloadRejectReason::MissingLiveLocal { local });
    }
    Ok(Vec::new())
}

/// Computes one local's target set and delta from the live set and two schemas.
fn component_delta(
    live: &[ComponentId],
    previous_schema: &[ComponentId],
    next_schema: &[ComponentId],
) -> (Vec<ComponentId>, Vec<ComponentId>, Vec<ComponentId>) {
    let mut removed: Vec<ComponentId> = live
        .iter()
        .copied()
        .filter(|component| {
            previous_schema.binary_search(component).is_ok()
                && next_schema.binary_search(component).is_err()
        })
        .collect();
    removed.sort_unstable();
    removed.dedup();

    let mut target: Vec<ComponentId> = live
        .iter()
        .copied()
        .filter(|component| removed.binary_search(component).is_err())
        .collect();
    for component in next_schema {
        if live.binary_search(component).is_err() {
            target.push(*component);
        }
    }
    target.sort_unstable();
    target.dedup();

    let mut added: Vec<ComponentId> = next_schema
        .iter()
        .copied()
        .filter(|component| live.binary_search(component).is_err())
        .collect();
    added.sort_unstable();
    added.dedup();
    (target, added, removed)
}

/// Computes the per-local deltas of one instance.
fn local_deltas(
    world: &World,
    tree: &SceneTreeSpawn,
    locals: &[LocalEntityId],
    request: &ReloadRequest<'_, '_>,
) -> Result<Vec<PlannedLocal>, ReloadRejectReason> {
    let mut planned = Vec::with_capacity(locals.len());
    for local in locals {
        let live = live_components(world, tree, *local)?;
        let (target, added, removed) = component_delta(
            &live,
            &request.previous_schema.components(*local),
            &request.next_schema.components(*local),
        );
        planned.push(PlannedLocal {
            local: *local,
            previous: live,
            target,
            added,
            removed,
        });
    }
    Ok(planned)
}

/// Refuses a view that does not validate.
fn validate_view(view: &TemplateView<'_>) -> Result<(), ReloadReject> {
    match view.validate() {
        Ok(()) => Ok(()),
        Err(error) => Err(ReloadReject::new(
            0,
            ReloadRejectReason::InvalidTemplate {
                template: view.guid,
                error,
            },
        )),
    }
}

/// Refuses a schema that names a local its revision does not declare.
fn validate_schema(view: &TemplateView<'_>, schema: &ReloadSchema) -> Result<(), ReloadReject> {
    for local in schema.locals() {
        if !view.contains_local(local) {
            return Err(ReloadReject::new(
                0,
                ReloadRejectReason::SchemaLocalNotInTemplate {
                    template: view.guid,
                    local,
                },
            ));
        }
    }
    Ok(())
}

/// Fails closed when a plan exceeds its budget.
fn check_budget(
    cost: ReloadCost,
    budget: ReloadBudget,
    instance: usize,
) -> Result<(), ReloadReject> {
    for scope in [
        ReloadBudgetScope::Instances,
        ReloadBudgetScope::Slots,
        ReloadBudgetScope::Work,
    ] {
        let limit = scope.limit(budget);
        let used = scope.used(cost);
        if used > limit {
            return Err(ReloadReject::new(
                instance,
                ReloadRejectReason::Budget {
                    scope,
                    limit,
                    required: used,
                },
            ));
        }
    }
    Ok(())
}

/// Refuses writes that would pull in an undeclared required component.
///
/// [`ComponentWrite::insert`] hands its value to the ECS, and the ECS also
/// inserts whatever that component type requires. The prepare phase of
/// [`crate::entity_update`] only knows the *declared* writes, so a pulled-in
/// component would make the post-write component set differ from the declared
/// one — [`EntityUpdateError::LayoutNotApplied`], raised after the write landed.
/// Checking the transitive required closure here, while the world is still
/// pristine, is what makes that arm unreachable: every component a write can
/// drag in must be either already live or explicitly written by this slot.
fn check_writes(
    world: &World,
    slot: &PlannedLocal,
    writes: &[ComponentWrite],
) -> Result<(), ReloadRejectReason> {
    let mut available: Vec<ComponentId> = slot.previous.clone();
    for write in writes {
        if !write.is_removal() {
            available.push(write.component());
        }
    }
    available.sort_unstable();
    available.dedup();
    for write in writes {
        if write.is_removal() {
            continue;
        }
        let component = write.component();
        for required in required_closure(world, component) {
            if available.binary_search(&required).is_err() {
                return Err(ReloadRejectReason::RequiredComponents {
                    local: slot.local,
                    component,
                    missing: required,
                });
            }
        }
    }
    Ok(())
}

/// The transitive required-component closure of one component.
///
/// A component that is not registered has no closure: its write would already
/// have been refused by [`ComponentWrite::insert`], which returns `None` for an
/// unregistered type.
fn required_closure(world: &World, component: ComponentId) -> Vec<ComponentId> {
    let mut closure: Vec<ComponentId> = Vec::new();
    let mut stack: Vec<ComponentId> = Vec::new();
    stack.push(component);
    while let Some(current) = stack.pop() {
        let Some(info) = world.components().info(current) else {
            continue;
        };
        let required = info.required();
        for requirement in required {
            let id = requirement.id();
            if closure.binary_search(&id).is_err() {
                closure.push(id);
                closure.sort_unstable();
                stack.push(id);
            }
        }
    }
    closure.sort_unstable();
    closure.dedup();
    closure
}

/// Split a delegated failure into its kind and the authoritative previous tree.
fn split_failure(failure: EntityUpdateFailure) -> (ReloadFailureKind, SceneTreeSpawn) {
    match failure {
        EntityUpdateFailure::Refused { cause, previous } => {
            (ReloadFailureKind::Refused(cause), *previous)
        }
        EntityUpdateFailure::Rebuild { cause, previous } => {
            (ReloadFailureKind::Rebuild(cause), *previous)
        }
        EntityUpdateFailure::Invariant { cause, previous } => {
            (ReloadFailureKind::Invariant(cause), *previous)
        }
    }
}

/// Assembles a failure whose trees are back in the caller's order.
///
/// The prepared items are discarded first (they are indices `0..index`), then
/// the tree that failed, then the untouched remainder.
fn assemble_failure(
    world: &mut World,
    items: Vec<PreparedItem>,
    current: Option<SceneTreeSpawn>,
    rest: Vec<SceneTreeSpawn>,
    index: usize,
    kind: ReloadFailureKind,
) -> ReloadFailure {
    let mut trees: Vec<SceneTreeSpawn> = Vec::with_capacity(items.len() + rest.len() + 1);
    for item in items {
        trees.push(item.tree.discard(world));
    }
    if let Some(tree) = current {
        trees.push(tree);
    }
    trees.extend(rest);
    ReloadFailure {
        instance: index,
        kind,
        trees,
    }
}

/// One FNV-1a 64 hasher, fed field by field.
///
/// FNV-1a is used instead of a random-seeded hasher precisely because a template
/// version must be assertable across runs and platforms: the digest may only
/// depend on the bytes.
struct Digester {
    state: u64,
}

impl Digester {
    /// The FNV-1a 64 offset basis.
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    /// The FNV-1a 64 prime.
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    /// A fresh digester.
    const fn new() -> Self {
        Self {
            state: Self::OFFSET,
        }
    }

    /// Feeds one byte.
    fn byte(&mut self, byte: u8) {
        self.state ^= u64::from(byte);
        self.state = self.state.wrapping_mul(Self::PRIME);
    }

    /// Feeds a fixed-width integer, little endian.
    fn u16(&mut self, value: u16) {
        for byte in value.to_le_bytes() {
            self.byte(byte);
        }
    }

    /// Feeds a fixed-width integer, little endian.
    fn u32(&mut self, value: u32) {
        for byte in value.to_le_bytes() {
            self.byte(byte);
        }
    }

    /// Feeds a fixed-width integer, little endian.
    fn u64(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.byte(byte);
        }
    }

    /// Feeds a fixed-width integer, little endian.
    fn u128(&mut self, value: u128) {
        for byte in value.to_le_bytes() {
            self.byte(byte);
        }
    }

    /// Feeds a length-prefixed byte string.
    fn bytes(&mut self, bytes: &[u8]) {
        let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        self.u64(len);
        for byte in bytes {
            self.byte(*byte);
        }
    }

    /// Feeds a length-prefixed string.
    fn str(&mut self, text: &str) {
        self.bytes(text.as_bytes());
    }

    /// Folds a set of element digests in sorted order, so the result does not
    /// depend on the order the elements were visited in.
    fn fold(&mut self, mut items: Vec<u64>) {
        items.sort_unstable();
        let len = u64::try_from(items.len()).unwrap_or(u64::MAX);
        self.u64(len);
        for item in items {
            self.u64(item);
        }
    }

    /// The finished digest.
    const fn finish(self) -> u64 {
        self.state
    }
}
