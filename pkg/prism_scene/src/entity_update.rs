//! Identity-preserving in-place scene updates and typed component migration.
//!
//! A scene subtree is normally replaced as a whole: the old generation is
//! retired and a freshly spawned one takes over, which means every `Entity`
//! handle into the old tree dies with it (design §9.4). That is the correct
//! answer when the *shape* of the subtree changed, and the wrong one when it did
//! not: a template revision that only retunes component values must not
//! invalidate the handles an external subsystem holds.
//!
//! This module adds the second answer, in two steps:
//!
//! - [`update_instance_in_place`] rewrites the columns of a live instance and
//!   keeps every `Entity` identity. It is allowed only when the caller's
//!   declared target layout *is* the live layout, i.e. the component set and —
//!   when declared — the archetype identity already match slot by slot.
//! - [`migrate_instance`] additionally lets the layout change: the caller
//!   supplies a typed migration per slot that derives the new component values
//!   from the old ones, so a template revision can add, drop, or retype
//!   components while the entities survive.
//!
//! Both build on a **prepare / apply** split: every migration function and every
//! layout check runs against `&World` before a single component is written. A
//! rejected or failing migration therefore leaves the world bit-for-bit as it
//! was without needing a rollback path — there is nothing to roll back.
//!
//! [`update_scene_tree`] is the tree-level entry point. It accepts a batch of
//! candidates addressed by slot path and reports, per subtree, whether it was
//! updated in place, migrated, or rebuilt:
//!
//! - an **in-place** subtree kept its layout and every entity identity;
//! - a **migrated** subtree kept every entity identity but changed a layout;
//! - a **rebuilt** subtree is only ever produced for a candidate the caller
//!   declared as [`CandidateKind::Rebuild`]. A structural mismatch is refused,
//!   never silently repaired, because a rebuild is the one outcome that
//!   invalidates external handles and must stay a caller decision.
//!
//! Rebuilds reuse the stage-only primitives: [`stage_nested_tree`] /
//! [`stage_nested_replacement`] build the replacement beside the old tree and
//! [`NestedTreeStage::commit`] is the single retirement point, so a failure
//! before the commit phase leaves the previous generation authoritative and
//! [`abandoned_nested_stage_leaks`](crate::nested_runtime::abandoned_nested_stage_leaks)
//! untouched.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::identity::LocalEntityId;
use crate::instance::SceneInstance;
use crate::instantiate::SceneSpawn;
use crate::nested_runtime::{
    stage_nested_replacement, stage_nested_tree, NestedInstantiateError, NestedSceneProvider,
    NestedSpawnLimits, NestedTreeStage, SceneTreeSpawn,
};
use prism_asset::StableGuid;
use prism_ecs::archetype::{ArchetypeId, RelationPair};
use prism_ecs::component::{Component, ComponentId, ComponentSet};
use prism_ecs::entity::Entity;
use prism_ecs::hierarchy::ChildOf;
use prism_ecs::world::World;

/// A caller-declared migration step failed.
///
/// The code is opaque to this module and chosen by the caller, so a migration
/// can distinguish "the old value was missing" from "the derived value is out of
/// range" and surface that distinction unchanged in
/// [`EntityUpdateError::MigrationFailed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MigrateError {
    /// Caller-defined, stable failure code.
    pub code: u32,
}

impl MigrateError {
    /// Code used when the migrated value's component type is not registered.
    ///
    /// A component type must be registered with
    /// [`World::register_component`] before a migration can write it, because
    /// the prepare phase has to match the write against a declared
    /// [`ComponentId`].
    pub const UNREGISTERED: u32 = u32::MAX;

    /// Constructs a migration failure with a caller-defined code.
    #[must_use]
    pub const fn new(code: u32) -> Self {
        Self { code }
    }
}

/// One type-erased component write prepared against the live world.
///
/// Writes are produced by a [`SlotUpdate`]'s migration function during the pure
/// prepare phase and applied during the apply phase, where they cannot fail:
/// they only touch a live entity this module resolved before the phase
/// boundary.
pub struct ComponentWrite {
    component: ComponentId,
    removed: bool,
    apply: Box<dyn FnOnce(&mut World, Entity) -> bool>,
}

impl ComponentWrite {
    /// Prepares a write of `value` onto the target entity.
    ///
    /// Returns `None` when `C` has never been registered in `world`: an
    /// unregistered type has no [`ComponentId`], so the write could not be
    /// matched against the slot's declared layout. Register the type first, the
    /// same way a typed spawn plan does.
    #[must_use]
    pub fn insert<C: Component>(world: &World, value: C) -> Option<Self> {
        let component = world.components().id_of::<C>()?;
        Some(Self {
            component,
            removed: false,
            apply: Box::new(move |world: &mut World, entity: Entity| world.insert(entity, value)),
        })
    }

    /// Prepares a removal of `C` from the target entity.
    ///
    /// Returns `None` when `C` has never been registered in `world`, which also
    /// means no live entity can carry it and the removal is already satisfied.
    #[must_use]
    pub fn remove<C: Component>(world: &World) -> Option<Self> {
        let component = world.components().id_of::<C>()?;
        Some(Self {
            component,
            removed: true,
            apply: Box::new(|world: &mut World, entity: Entity| world.remove::<C>(entity)),
        })
    }

    /// The component this write targets.
    #[must_use]
    pub fn component(&self) -> ComponentId {
        self.component
    }

    /// Whether this write removes the component instead of setting it.
    #[must_use]
    pub fn is_removal(&self) -> bool {
        self.removed
    }

    /// Commits the prepared write onto `entity`.
    ///
    /// This is the single point where a `ComponentWrite` touches the world, so
    /// everything a caller validated while preparing it still holds. It reports
    /// whether the world changed, which is `false` for a removal of a component
    /// the entity does not carry — the state the write asked for is already
    /// there, but nothing was written.
    ///
    /// Taking `self` by value is deliberate: a prepared write is consumed by the
    /// commit, and a caller that needs to write twice prepares twice. The edit
    /// journal does exactly that, keeping one prepared write per direction.
    #[must_use]
    pub fn apply(self, world: &mut World, entity: Entity) -> bool {
        (self.apply)(world, entity)
    }
}

/// The declared post-update layout of one slot.
///
/// `components` is the exact component set the slot must carry after the update,
/// sorted and de-duplicated. `pairs` optionally pins the fragmenting relation
/// pairs, which are part of archetype identity: declaring them turns an update
/// into a check that the slot still sits in the same archetype *variant*, not
/// merely on the same component set. Leaving `pairs` undeclared skips that check
/// and is only appropriate when the caller does not model relation identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotLayout {
    local: LocalEntityId,
    components: Vec<ComponentId>,
    pairs: Option<Vec<RelationPair>>,
}

impl SlotLayout {
    /// Declares the target component set of `local`.
    ///
    /// The iterator is sorted and de-duplicated, so callers may pass ids in any
    /// order.
    #[must_use]
    pub fn new(local: LocalEntityId, components: impl IntoIterator<Item = ComponentId>) -> Self {
        let mut components = components.into_iter().collect::<Vec<_>>();
        components.sort_unstable();
        components.dedup();
        Self {
            local,
            components,
            pairs: None,
        }
    }

    /// Pins the fragmenting relation pairs of the slot's archetype.
    ///
    /// Callers holding a live slot handle should prefer [`live_layout`], which
    /// copies the live pairs; this builder exists for declaring the *expected*
    /// pairs of a slot whose archetype identity must be verified.
    #[must_use]
    pub fn with_pairs(mut self, pairs: impl IntoIterator<Item = RelationPair>) -> Self {
        self.pairs = Some(canonical_pairs(pairs));
        self
    }

    /// Adds one component to the declared set, keeping the pinned pairs.
    ///
    /// This is the usual way to build a migration target: start from
    /// [`live_layout`] and add the components the new template introduces.
    #[must_use]
    pub fn with_component(mut self, component: ComponentId) -> Self {
        self.components.push(component);
        self.components.sort_unstable();
        self.components.dedup();
        self
    }

    /// Declares a layout from a live [`ComponentSet`].
    #[must_use]
    pub fn from_set(local: LocalEntityId, set: &ComponentSet) -> Self {
        Self::new(local, set.ids().iter().copied())
    }

    /// The slot this layout describes.
    #[must_use]
    pub fn local(&self) -> LocalEntityId {
        self.local
    }

    /// The declared component set, sorted ascending.
    #[must_use]
    pub fn components(&self) -> &[ComponentId] {
        &self.components
    }

    /// The declared relation pairs, if the caller pinned them.
    #[must_use]
    pub fn pairs(&self) -> Option<&[RelationPair]> {
        self.pairs.as_deref()
    }
}

/// One slot's declared target layout plus the migration that produces it.
pub struct SlotUpdate {
    layout: SlotLayout,
    prepare: Box<dyn FnOnce(&World, Entity) -> Result<Vec<ComponentWrite>, MigrateError>>,
}

impl SlotUpdate {
    /// Builds a slot update from a declared layout and a migration function.
    ///
    /// `prepare` runs during the prepare phase, before any write is applied. It
    /// receives the live entity and must return the writes that turn the old
    /// value into the declared layout; returning an error aborts the whole
    /// update with the world untouched.
    pub fn new(
        layout: SlotLayout,
        prepare: impl FnOnce(&World, Entity) -> Result<Vec<ComponentWrite>, MigrateError> + 'static,
    ) -> Self {
        Self {
            layout,
            prepare: Box::new(prepare),
        }
    }

    /// Builds a slot update that rewrites exactly one component from a derived
    /// value.
    ///
    /// `derive` reads the live entity (typically the old component it replaces)
    /// and returns the new value.
    pub fn replace<C: Component>(
        layout: SlotLayout,
        derive: impl FnOnce(&World, Entity) -> Result<C, MigrateError> + 'static,
    ) -> Self {
        Self::new(layout, move |world, entity| {
            let value = derive(world, entity)?;
            let write = ComponentWrite::insert(world, value)
                .ok_or(MigrateError::new(MigrateError::UNREGISTERED))?;
            Ok(alloc::vec![write])
        })
    }

    /// The declared layout this update targets.
    #[must_use]
    pub fn layout(&self) -> &SlotLayout {
        &self.layout
    }
}

/// Per-slot migration functions for one scene instance.
#[derive(Default)]
pub struct TypedUpdate {
    slots: Vec<SlotUpdate>,
}

impl TypedUpdate {
    /// An update that touches no slot.
    #[must_use]
    pub fn new() -> Self {
        Self { slots: Vec::new() }
    }

    /// Appends one slot update.
    #[must_use]
    pub fn with(mut self, slot: SlotUpdate) -> Self {
        self.slots.push(slot);
        self
    }

    /// Appends a single-component rewrite for one slot.
    #[must_use]
    pub fn with_replace<C: Component>(
        self,
        layout: SlotLayout,
        derive: impl FnOnce(&World, Entity) -> Result<C, MigrateError> + 'static,
    ) -> Self {
        self.with(SlotUpdate::replace(layout, derive))
    }

    /// Number of declared slots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether no slot is declared, in which case an update is a no-op.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// How one slot was updated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotClass {
    /// The slot kept its component set and archetype; only values changed.
    InPlace,
    /// The slot kept its `Entity` identity but changed layout.
    Migrated,
}

/// What a slot looks like after the update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotDetail {
    /// Slot local within its instance.
    pub local: LocalEntityId,
    /// The entity handle, identical before and after the update.
    pub entity: Entity,
    /// Whether the slot was rewritten in place or migrated.
    pub class: SlotClass,
    /// Archetype before the update.
    pub archetype_before: ArchetypeId,
    /// Archetype after the update; equal to `archetype_before` for
    /// [`SlotClass::InPlace`].
    pub archetype_after: ArchetypeId,
    /// Number of prepared writes that took effect.
    pub rewritten: usize,
}

/// Result of updating a single instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntityUpdateOutcome {
    /// One entry per declared slot, in declaration order.
    pub slots: Vec<SlotDetail>,
    /// Number of slots whose archetype changed.
    pub archetype_moved: usize,
}

/// How one subtree was handled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateClass {
    /// Every slot kept its layout and its `Entity` identity.
    InPlace,
    /// Every `Entity` identity survived; at least one slot changed layout.
    Migrated,
    /// The subtree was retired and replaced from a new template generation.
    Rebuilt,
}

impl UpdateClass {
    /// Whether external `Entity` handles into this subtree are still valid.
    #[must_use]
    pub fn is_identity_preserving(self) -> bool {
        matches!(self, Self::InPlace | Self::Migrated)
    }
}

/// Per-subtree detail of a tree-level update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeUpdateDetail {
    /// Slot path of the candidate; empty for the tree's own root instance.
    pub path: Vec<LocalEntityId>,
    /// How the subtree was handled.
    pub class: UpdateClass,
    /// Per-slot details for an updated subtree; empty for a rebuild.
    pub slots: Vec<SlotDetail>,
    /// Number of scene instances the subtree owns after the update.
    pub instances: usize,
    /// Template identity of the subtree after the update.
    pub template: Option<StableGuid>,
}

/// Aggregate cost report for a tree-level update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntityUpdateReport {
    /// One entry per candidate, in request order.
    pub trees: Vec<TreeUpdateDetail>,
    /// Subtrees updated without any layout change.
    pub in_place: usize,
    /// Subtrees updated with at least one layout change.
    pub migrated: usize,
    /// Subtrees retired and respawned.
    pub rebuilt: usize,
    /// Total slots rewritten in place across every subtree.
    pub in_place_slots: usize,
    /// Total slots migrated across every subtree.
    pub migrated_slots: usize,
}

impl EntityUpdateReport {
    /// Number of subtrees classified as `class`.
    #[must_use]
    pub fn counted(&self, class: UpdateClass) -> usize {
        match class {
            UpdateClass::InPlace => self.in_place,
            UpdateClass::Migrated => self.migrated,
            UpdateClass::Rebuilt => self.rebuilt,
        }
    }

    /// Total slots described by the report.
    #[must_use]
    pub fn total_slots(&self) -> usize {
        self.in_place_slots.saturating_add(self.migrated_slots)
    }

    /// Whether no candidate was declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.trees.is_empty()
    }

    /// The detail recorded for `path`.
    #[must_use]
    pub fn detail(&self, path: &[LocalEntityId]) -> Option<&TreeUpdateDetail> {
        self.trees.iter().find(|tree| tree.path == path)
    }
}

/// Why an update was refused.
///
/// Every variant is raised during the prepare phase, so a refused update never
/// touches the world: the rejected candidate's entities, component values, and
/// [`World::entity_count`] are unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EntityUpdateError {
    /// The slot local is not part of the instance's remap table.
    MissingSlot {
        /// Slot local that could not be resolved.
        local: LocalEntityId,
    },
    /// The slot local resolved to an entity that is no longer live.
    StaleSlot {
        /// Slot local that was resolved.
        local: LocalEntityId,
        /// The stale handle the remap table still records.
        entity: Entity,
    },
    /// The declared component set is not the live component set.
    ComponentSetMismatch {
        /// Slot local.
        local: LocalEntityId,
        /// Declared ids the live entity does not carry.
        missing: Vec<ComponentId>,
        /// Live ids the layout does not declare.
        unexpected: Vec<ComponentId>,
    },
    /// The declared relation pairs are not the live archetype's pairs.
    ///
    /// The component sets agree, so the slot lives in a different archetype
    /// variant: same columns, different identity. Updating it in place would
    /// move the entity out of the variant the caller believes it is in, so the
    /// update is refused instead.
    ArchetypeMismatch {
        /// Slot local.
        local: LocalEntityId,
        /// Declared pairs.
        expected: Vec<RelationPair>,
        /// Live pairs.
        actual: Vec<RelationPair>,
    },
    /// The live archetype carries shared component bindings.
    ///
    /// Shared values participate in archetype identity but cannot be expressed
    /// by a [`SlotLayout`], so this module cannot prove that the target layout
    /// yields the same archetype variant and refuses rather than guess.
    SharedBindingUnsupported {
        /// Slot local.
        local: LocalEntityId,
    },
    /// The prepared writes do not produce the declared layout.
    LayoutNotProduced {
        /// Slot local.
        local: LocalEntityId,
        /// Component set the writes would actually leave behind.
        produced: Vec<ComponentId>,
        /// Component set the layout declares.
        declared: Vec<ComponentId>,
    },
    /// The written slot does not carry the component set the layout declares.
    ///
    /// Only reachable when writing a component pulled in required components of
    /// its own, which is why the class of the slot is re-checked after writing
    /// rather than trusted from the preparation phase.
    LayoutNotApplied {
        /// Slot local.
        local: LocalEntityId,
        /// Component set the slot carries after the writes.
        observed: Vec<ComponentId>,
        /// Component set the layout declares.
        declared: Vec<ComponentId>,
    },
    /// Two slot updates declare the same local.
    DuplicateSlot {
        /// Slot local declared twice.
        local: LocalEntityId,
    },
    /// A migration function returned an error.
    MigrationFailed {
        /// Slot local whose migration failed.
        local: LocalEntityId,
        /// Caller-defined code from [`MigrateError::code`].
        code: u32,
    },
    /// A slot declared [`SlotClass::InPlace`] changed archetype anyway.
    ///
    /// Structurally unreachable: an archetype is keyed by its component set,
    /// relation pairs, and shared bindings, and an in-place slot re-produces all
    /// three, so the ECS cannot relocate the entity. The variant exists so that
    /// a future change to either invariant surfaces as a diagnostic instead of a
    /// silent misclassification.
    ArchetypeMoved {
        /// Slot local.
        local: LocalEntityId,
        /// Archetype before the writes.
        before: ArchetypeId,
        /// Archetype after the writes.
        after: ArchetypeId,
    },
    /// A candidate path does not address a node of the previous tree.
    MissingNode {
        /// The path that failed to resolve.
        path: Vec<LocalEntityId>,
    },
    /// A node's live nested slots differ from the declared ones.
    ///
    /// This is also how a nesting *depth* difference surfaces: depth is the
    /// recursive shape of the child slot sets, so a candidate that expects one
    /// more level than the live tree has declares a child slot the node does not
    /// own and gets this error.
    NestedStructureMismatch {
        /// Path of the node whose children disagree.
        path: Vec<LocalEntityId>,
        /// Declared child slot locals.
        expected: Vec<LocalEntityId>,
        /// Live child slot locals.
        actual: Vec<LocalEntityId>,
    },
    /// Two candidates address the same path.
    DuplicatePath {
        /// The duplicated path.
        path: Vec<LocalEntityId>,
    },
    /// A candidate addresses a node inside another candidate's rebuilt subtree.
    ///
    /// A rebuild retires every entity of its subtree, so an update declared
    /// inside it would address entities that are about to die.
    OverlappingCandidates {
        /// Path of the conflicting candidate.
        path: Vec<LocalEntityId>,
    },
}

/// Why a tree-level update could not be applied.
///
/// Every variant except [`Self::Invariant`] is raised before the commit phase,
/// so the old generation is still authoritative and every old `Entity` is still
/// live.
#[derive(Debug)]
pub enum EntityUpdateFailure {
    /// An update candidate was refused during the prepare phase.
    Refused {
        /// The refusal reason.
        cause: EntityUpdateError,
        /// The untouched previous tree.
        previous: Box<SceneTreeSpawn>,
    },
    /// A declared rebuild could not be staged.
    ///
    /// The staged generations built before the failure have been discarded, so
    /// the previous tree is untouched.
    Rebuild {
        /// The staging failure.
        cause: NestedInstantiateError,
        /// The untouched previous tree.
        previous: Box<SceneTreeSpawn>,
    },
    /// The post-write in-place invariant fired.
    ///
    /// Structurally unreachable (see [`EntityUpdateError::ArchetypeMoved`]); if
    /// it ever fires, the writes of every prepared slot are applied, every
    /// staged rebuild is discarded, and the returned tree is still one
    /// consistent generation — only the classification was wrong.
    Invariant {
        /// The invariant that failed.
        cause: EntityUpdateError,
        /// The tree after the applied writes.
        previous: Box<SceneTreeSpawn>,
    },
}

/// What one candidate asks for.
pub enum CandidateKind {
    /// Update the node's slots, preserving every `Entity` identity.
    Update {
        /// Per-slot layouts and migrations.
        update: TypedUpdate,
        /// Child slot locals the node is expected to own. Must match the live
        /// tree exactly; any difference is refused.
        nested: Vec<LocalEntityId>,
    },
    /// Retire the node's subtree and respawn it from `template`.
    ///
    /// A rebuild is never inferred: it is the only outcome that invalidates
    /// external handles, so the caller has to declare it.
    Rebuild {
        /// Template the replacement subtree is staged from.
        template: StableGuid,
    },
}

/// One candidate subtree plus what should happen to it.
pub struct UpdateCandidate {
    path: Vec<LocalEntityId>,
    kind: CandidateKind,
}

impl UpdateCandidate {
    /// Declares an identity-preserving update of the node at `path`.
    ///
    /// `nested` lists the child slot locals the node is expected to own; pass an
    /// empty vector for a leaf.
    #[must_use]
    pub fn update(
        path: impl Into<Vec<LocalEntityId>>,
        update: TypedUpdate,
        nested: impl Into<Vec<LocalEntityId>>,
    ) -> Self {
        Self {
            path: path.into(),
            kind: CandidateKind::Update {
                update,
                nested: nested.into(),
            },
        }
    }

    /// Declares a rebuild of the node at `path` from `template`.
    #[must_use]
    pub fn rebuild(path: impl Into<Vec<LocalEntityId>>, template: StableGuid) -> Self {
        Self {
            path: path.into(),
            kind: CandidateKind::Rebuild { template },
        }
    }

    /// The slot path this candidate addresses.
    #[must_use]
    pub fn path(&self) -> &[LocalEntityId] {
        &self.path
    }

    /// What the candidate asks for.
    #[must_use]
    pub fn kind(&self) -> &CandidateKind {
        &self.kind
    }
}

/// A batch of candidate subtrees for [`update_scene_tree`].
#[derive(Default)]
pub struct UpdateRequest {
    candidates: Vec<UpdateCandidate>,
}

impl UpdateRequest {
    /// A request with no candidate.
    #[must_use]
    pub fn new() -> Self {
        Self {
            candidates: Vec::new(),
        }
    }

    /// Appends one candidate.
    #[must_use]
    pub fn with(mut self, candidate: UpdateCandidate) -> Self {
        self.candidates.push(candidate);
        self
    }

    /// Number of declared candidates.
    #[must_use]
    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    /// Whether no candidate is declared; the tree is then returned unchanged.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    /// The declared candidates, in declaration order.
    ///
    /// This is the read-only view a caller needs when it has to classify a
    /// request before deciding whether to hand it over (for example: "does this
    /// request declare any rebuild?"), because
    /// [`prepare_scene_tree`] consumes the request.
    #[must_use]
    pub fn candidates(&self) -> &[UpdateCandidate] {
        &self.candidates
    }
}

/// The live layout of `local`, or `None` when the slot is unmapped or dead.
///
/// The returned layout copies both the live component set and the live relation
/// pairs, so handing it back as a slot's declared layout asserts that the slot
/// must stay in exactly the archetype it is in now.
#[must_use]
pub fn live_layout(world: &World, spawn: &SceneSpawn, local: LocalEntityId) -> Option<SlotLayout> {
    let entity = spawn.resolve(local)?;
    let location = world.entities().location(entity)?;
    if location.is_empty() {
        return None;
    }
    let archetype = world.archetypes().get(location.archetype_id)?;
    Some(SlotLayout {
        local,
        components: archetype.components().ids().to_vec(),
        pairs: Some(canonical_pairs(archetype.relation_pairs().iter().copied())),
    })
}

/// Whether an update may only rewrite values or may also change layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// The declared layout must already be the live layout.
    InPlace,
    /// The declared layout may differ; the writes must produce it exactly.
    Migrate,
}

/// One slot prepared against the live world, not yet written.
struct PreparedSlot {
    local: LocalEntityId,
    entity: Entity,
    class: SlotClass,
    archetype_before: ArchetypeId,
    declared: Vec<ComponentId>,
    writes: Vec<ComponentWrite>,
}

/// Sorts and de-duplicates relation pairs into a comparable form.
fn canonical_pairs(pairs: impl IntoIterator<Item = RelationPair>) -> Vec<RelationPair> {
    let mut pairs = pairs.into_iter().collect::<Vec<_>>();
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

/// `a \ b` for two ascending, de-duplicated id slices.
fn difference(a: &[ComponentId], b: &[ComponentId]) -> Vec<ComponentId> {
    a.iter()
        .copied()
        .filter(|id| b.binary_search(id).is_err())
        .collect()
}

/// The component set left behind by `live` plus `produced` minus `removed`.
fn produced_set(
    live: &[ComponentId],
    produced: &[ComponentId],
    removed: &[ComponentId],
) -> Vec<ComponentId> {
    let mut set = live.to_vec();
    set.extend(produced.iter().copied());
    set.sort_unstable();
    set.dedup();
    set.retain(|id| removed.binary_search(id).is_err());
    set
}

/// The live component set of `entity`, or an empty set when it is not placed.
fn entity_components(world: &World, entity: Entity) -> Vec<ComponentId> {
    world
        .entities()
        .location(entity)
        .and_then(|location| world.archetypes().get(location.archetype_id))
        .map_or_else(Vec::new, |archetype| archetype.components().ids().to_vec())
}

/// Turns one declared slot into prepared writes, or refuses it.
fn prepare_slot(
    world: &World,
    entity: Entity,
    slot: SlotUpdate,
    mode: Mode,
) -> Result<PreparedSlot, EntityUpdateError> {
    let SlotUpdate { layout, prepare } = slot;
    let local = layout.local;
    let location = world
        .entities()
        .location(entity)
        .filter(|location| !location.is_empty())
        .ok_or(EntityUpdateError::StaleSlot { local, entity })?;
    let archetype = world
        .archetypes()
        .get(location.archetype_id)
        .ok_or(EntityUpdateError::StaleSlot { local, entity })?;
    if !archetype.shared_bindings().is_empty() {
        return Err(EntityUpdateError::SharedBindingUnsupported { local });
    }
    let live = archetype.components().ids().to_vec();
    let actual_pairs = canonical_pairs(archetype.relation_pairs().iter().copied());
    if let Some(declared_pairs) = layout.pairs.as_ref()
        && *declared_pairs != actual_pairs
    {
        return Err(EntityUpdateError::ArchetypeMismatch {
            local,
            expected: declared_pairs.clone(),
            actual: actual_pairs,
        });
    }
    let declared = layout.components.clone();
    if mode == Mode::InPlace && live != declared {
        return Err(EntityUpdateError::ComponentSetMismatch {
            local,
            missing: difference(&declared, &live),
            unexpected: difference(&live, &declared),
        });
    }
    let writes = prepare(world, entity).map_err(|error| EntityUpdateError::MigrationFailed {
        local,
        code: error.code,
    })?;
    let mut produced: Vec<ComponentId> = Vec::new();
    let mut removed: Vec<ComponentId> = Vec::new();
    for write in &writes {
        if write.removed {
            removed.push(write.component);
        } else {
            produced.push(write.component);
        }
    }
    produced.sort_unstable();
    produced.dedup();
    removed.sort_unstable();
    removed.dedup();
    let result = produced_set(&live, &produced, &removed);
    if result != declared {
        return Err(EntityUpdateError::LayoutNotProduced {
            local,
            produced: result,
            declared,
        });
    }
    let class = if result == live {
        SlotClass::InPlace
    } else {
        SlotClass::Migrated
    };
    Ok(PreparedSlot {
        local,
        entity,
        class,
        archetype_before: location.archetype_id,
        declared,
        writes,
    })
}

/// Prepares every declared slot without touching the world.
fn prepare_update(
    world: &World,
    spawn: &SceneSpawn,
    update: TypedUpdate,
    mode: Mode,
) -> Result<Vec<PreparedSlot>, EntityUpdateError> {
    let mut declared: Vec<LocalEntityId> = Vec::with_capacity(update.len());
    let mut prepared: Vec<PreparedSlot> = Vec::with_capacity(update.len());
    for slot in update.slots {
        let local = slot.layout.local;
        if declared.contains(&local) {
            return Err(EntityUpdateError::DuplicateSlot { local });
        }
        declared.push(local);
        let entity = spawn
            .resolve(local)
            .ok_or(EntityUpdateError::MissingSlot { local })?;
        prepared.push(prepare_slot(world, entity, slot, mode)?);
    }
    Ok(prepared)
}

/// Applies one prepared slot; this cannot fail.
fn apply_slot(world: &mut World, prepared: PreparedSlot) -> Result<SlotDetail, EntityUpdateError> {
    let PreparedSlot {
        local,
        entity,
        class,
        archetype_before,
        declared,
        writes,
    } = prepared;
    let mut rewritten: usize = 0;
    for write in writes {
        if (write.apply)(world, entity) {
            rewritten = rewritten.saturating_add(1);
        }
    }
    let archetype_after = world
        .entities()
        .location(entity)
        .map_or(ArchetypeId::INVALID, |location| location.archetype_id);
    // Writing a component may pull in its required components, so the layout the
    // writes actually produced is re-read instead of being assumed.
    let observed = entity_components(world, entity);
    if observed != declared {
        return Err(EntityUpdateError::LayoutNotApplied {
            local,
            observed,
            declared,
        });
    }
    Ok(SlotDetail {
        local,
        entity,
        class,
        archetype_before,
        archetype_after,
        rewritten,
    })
}

/// Applies prepared slots in declaration order and checks the in-place
/// invariant for each of them.
fn apply_prepared(
    world: &mut World,
    prepared: Vec<PreparedSlot>,
) -> Result<Vec<SlotDetail>, EntityUpdateError> {
    let mut details = Vec::with_capacity(prepared.len());
    for slot in prepared {
        let detail = apply_slot(world, slot)?;
        if detail.class == SlotClass::InPlace && detail.archetype_after != detail.archetype_before {
            return Err(EntityUpdateError::ArchetypeMoved {
                local: detail.local,
                before: detail.archetype_before,
                after: detail.archetype_after,
            });
        }
        details.push(detail);
    }
    Ok(details)
}

/// Shared body of the two instance-level entry points.
fn run_instance(
    world: &mut World,
    spawn: &SceneSpawn,
    update: TypedUpdate,
    mode: Mode,
) -> Result<EntityUpdateOutcome, EntityUpdateError> {
    let prepared = prepare_update(world, spawn, update, mode)?;
    let slots = apply_prepared(world, prepared)?;
    let archetype_moved = slots
        .iter()
        .filter(|slot| slot.archetype_before != slot.archetype_after)
        .count();
    Ok(EntityUpdateOutcome {
        slots,
        archetype_moved,
    })
}

/// Rewrites the declared slots of a live instance, keeping every `Entity`.
///
/// Every slot's declared layout must equal its live layout: the component set
/// must match exactly, and the relation pairs must match when the layout pins
/// them. A slot that cannot be updated that way is refused with
/// [`EntityUpdateError::ComponentSetMismatch`] or
/// [`EntityUpdateError::ArchetypeMismatch`]; nothing is written and no entity is
/// moved.
///
/// This is the entry point for "the template only changed values". Callers whose
/// new template adds, drops, or retypes components want [`migrate_instance`].
///
/// # Errors
/// Returns [`EntityUpdateError`] when a slot cannot be resolved, when a declared
/// layout differs from the live one, or when the prepared writes do not produce
/// the declared layout. Every error leaves the world unchanged.
pub fn update_instance_in_place(
    world: &mut World,
    spawn: &SceneSpawn,
    update: TypedUpdate,
) -> Result<EntityUpdateOutcome, EntityUpdateError> {
    run_instance(world, spawn, update, Mode::InPlace)
}

/// Rewrites the declared slots of a live instance, migrating their layouts.
///
/// Every slot keeps its `Entity` identity, but the component set may change: the
/// writes a slot produces must yield exactly its declared layout, which lets a
/// template revision add, drop, or retype components on entities an external
/// subsystem already holds.
///
/// # Errors
/// Returns [`EntityUpdateError`] when a slot cannot be resolved, when the live
/// archetype cannot be expressed by a layout, when a migration function fails, or
/// when the writes do not produce the declared layout. Every error leaves the
/// world unchanged: the migration functions all run before the first write.
pub fn migrate_instance(
    world: &mut World,
    spawn: &SceneSpawn,
    update: TypedUpdate,
) -> Result<EntityUpdateOutcome, EntityUpdateError> {
    run_instance(world, spawn, update, Mode::Migrate)
}

/// One candidate after the prepare phase.
enum NodePlan {
    /// A node whose slots were prepared but not written.
    Update {
        /// Slot path of the node.
        path: Vec<LocalEntityId>,
        /// Template identity before the update (unchanged by it).
        template: Option<StableGuid>,
        /// Instances the node owns.
        instances: usize,
        /// Prepared slots, taken by the apply phase.
        prepared: Vec<PreparedSlot>,
    },
    /// A node declared for a rebuild.
    Rebuild {
        /// Slot path of the node.
        path: Vec<LocalEntityId>,
        /// Template the replacement is staged from.
        template: StableGuid,
        /// Template the node carries now.
        old_template: Option<StableGuid>,
        /// Entity the replacement root is attached to.
        parent: Option<Entity>,
    },
}

/// A staged rebuild waiting for the commit phase.
struct StagedRebuild {
    path: Vec<LocalEntityId>,
    template: StableGuid,
    parent: Option<Entity>,
    manual_retire: bool,
    stage: NestedTreeStage,
}

/// Whether `prefix` is a path prefix of `path`.
fn is_prefix(prefix: &[LocalEntityId], path: &[LocalEntityId]) -> bool {
    prefix.len() <= path.len() && path[..prefix.len()] == *prefix
}

/// Rejects candidate paths that address the same node or a rebuilt subtree.
fn check_paths(candidates: &[UpdateCandidate]) -> Result<(), EntityUpdateError> {
    for (index, candidate) in candidates.iter().enumerate() {
        for earlier in &candidates[..index] {
            if earlier.path == candidate.path {
                return Err(EntityUpdateError::DuplicatePath {
                    path: candidate.path.clone(),
                });
            }
            let (rebuilt, other) = match (&earlier.kind, &candidate.kind) {
                (CandidateKind::Rebuild { .. }, _) => (&earlier.path, &candidate.path),
                (_, CandidateKind::Rebuild { .. }) => (&candidate.path, &earlier.path),
                (CandidateKind::Update { .. }, CandidateKind::Update { .. }) => continue,
            };
            if is_prefix(rebuilt, other) {
                return Err(EntityUpdateError::OverlappingCandidates {
                    path: other.clone(),
                });
            }
        }
    }
    Ok(())
}

/// Resolves the node a slot path addresses.
fn node_of<'a>(tree: &'a SceneTreeSpawn, path: &[LocalEntityId]) -> Option<&'a SceneTreeSpawn> {
    let mut node = tree;
    for step in path {
        node = &node
            .children
            .iter()
            .find(|child| child.slot_root == *step)?
            .tree;
    }
    Some(node)
}

/// The entity a child node at `path` is attached to.
fn parent_entity(tree: &SceneTreeSpawn, path: &[LocalEntityId]) -> Option<Entity> {
    let (slot, rest) = path.split_last()?;
    node_of(tree, rest)?.root.resolve(*slot)
}

/// The template identity recorded on a node's root instance.
fn node_template(world: &World, node: &SceneTreeSpawn) -> Option<StableGuid> {
    let root = node.root.root?;
    world
        .get::<SceneInstance>(root)
        .map(|instance| instance.template)
}

/// Prepare-phase walk over the request; touches no entity.
fn plan_candidates(
    world: &World,
    previous: &SceneTreeSpawn,
    candidates: Vec<UpdateCandidate>,
) -> Result<Vec<NodePlan>, EntityUpdateError> {
    let mut plans: Vec<NodePlan> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let UpdateCandidate { path, kind } = candidate;
        let node = node_of(previous, &path)
            .ok_or_else(|| EntityUpdateError::MissingNode { path: path.clone() })?;
        match kind {
            CandidateKind::Update { update, nested } => {
                let mut expected = nested;
                expected.sort_unstable();
                expected.dedup();
                let mut actual = node
                    .children
                    .iter()
                    .map(|child| child.slot_root)
                    .collect::<Vec<_>>();
                actual.sort_unstable();
                if expected != actual {
                    return Err(EntityUpdateError::NestedStructureMismatch {
                        path,
                        expected,
                        actual,
                    });
                }
                let prepared = prepare_update(world, &node.root, update, Mode::Migrate)?;
                plans.push(NodePlan::Update {
                    path,
                    template: node_template(world, node),
                    instances: node.instance_count(),
                    prepared,
                });
            }
            CandidateKind::Rebuild { template } => {
                plans.push(NodePlan::Rebuild {
                    path: path.clone(),
                    template,
                    old_template: node_template(world, node),
                    parent: parent_entity(previous, &path),
                });
            }
        }
    }
    Ok(plans)
}

/// Stages one declared rebuild, keeping every previous entity live.
fn stage_rebuild<P: NestedSceneProvider>(
    world: &mut World,
    previous: &SceneTreeSpawn,
    path: &[LocalEntityId],
    target: StableGuid,
    old_template: Option<StableGuid>,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<(NestedTreeStage, bool), NestedInstantiateError> {
    let template = provider
        .template(target)
        .ok_or(NestedInstantiateError::MissingTemplate(target))?;
    let plan = provider
        .typed_plan(target)
        .map_err(NestedInstantiateError::Provider)?;
    let node = node_of(previous, path).ok_or(NestedInstantiateError::MissingAttachmentEntity)?;
    if old_template == Some(target) {
        let stage = stage_nested_replacement(world, node, template, plan, provider, limits)?;
        Ok((stage, false))
    } else {
        let stage = stage_nested_tree(world, template, plan, provider, limits)?;
        Ok((stage, true))
    }
}

/// Discards every staged generation and reports the staging failure.
fn abort_rebuild(
    world: &mut World,
    mut staged: Vec<StagedRebuild>,
    cause: NestedInstantiateError,
    previous: SceneTreeSpawn,
) -> EntityUpdateFailure {
    for entry in staged.drain(..).rev() {
        entry.stage.discard(world);
    }
    EntityUpdateFailure::Rebuild {
        cause,
        previous: Box::new(previous),
    }
}

/// Discards every staged generation and reports the failing invariant.
fn abort_invariant(
    world: &mut World,
    mut staged: Vec<StagedRebuild>,
    cause: EntityUpdateError,
    previous: SceneTreeSpawn,
) -> EntityUpdateFailure {
    for entry in staged.drain(..).rev() {
        entry.stage.discard(world);
    }
    EntityUpdateFailure::Invariant {
        cause,
        previous: Box::new(previous),
    }
}

/// Replaces the node at `path` and returns the displaced node.
fn swap_node(
    tree: &mut SceneTreeSpawn,
    path: &[LocalEntityId],
    replacement: SceneTreeSpawn,
    template: StableGuid,
) -> Option<SceneTreeSpawn> {
    let Some((first, rest)) = path.split_first() else {
        return Some(core::mem::replace(tree, replacement));
    };
    let child = tree
        .children
        .iter_mut()
        .find(|child| child.slot_root == *first)?;
    if rest.is_empty() {
        child.template = template;
        return Some(core::mem::replace(&mut child.tree, replacement));
    }
    swap_node(&mut child.tree, rest, replacement, template)
}

/// A tree update whose plan is complete and whose component writes have not
/// landed yet.
///
/// This is the first half of [`update_scene_tree`], exposed on its own so a
/// caller that owns a larger transaction can run **every** rejectable check of a
/// whole batch before the first write of any tree in it. Nothing in the plan
/// mutates a live entity: [`prepare_scene_tree`] resolves slots, compares
/// layouts, runs migrations and stages declared rebuilds beside the previous
/// generation, and every one of those steps either records a [`ComponentWrite`]
/// that has not been applied or is additive.
///
/// The value must be consumed exactly once, by
/// [`apply_prepared_scene_tree`] or by [`Self::discard`]; dropping it leaks
/// whatever rebuild generations it staged.
#[must_use = "a prepared tree update must be applied or discarded; dropping it leaks every staged generation"]
pub struct PreparedSceneTree {
    previous: SceneTreeSpawn,
    plans: Vec<NodePlan>,
    staged: Vec<StagedRebuild>,
}

impl PreparedSceneTree {
    /// Number of node candidates in the plan.
    #[must_use]
    pub fn len(&self) -> usize {
        self.plans.len()
    }

    /// Whether the plan declares no candidate at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.plans.is_empty()
    }

    /// Number of candidates declared as [`CandidateKind::Rebuild`].
    #[must_use]
    pub fn rebuilds(&self) -> usize {
        self.plans
            .iter()
            .filter(|plan| matches!(plan, NodePlan::Rebuild { .. }))
            .count()
    }

    /// Whether the plan only rewrites entities that already exist.
    ///
    /// A pure update stages nothing: applying it cannot add or retire an entity,
    /// so every `Entity` of the previous tree survives.
    #[must_use]
    pub fn is_pure_update(&self) -> bool {
        self.staged.is_empty()
    }

    /// Instances the staged rebuilds already own, and therefore the instances
    /// applying this plan adds to the world before retiring anything.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.staged
            .iter()
            .map(|entry| entry.stage.instance_count())
            .sum()
    }

    /// The previous generation this plan was prepared against.
    #[must_use]
    pub fn previous(&self) -> &SceneTreeSpawn {
        &self.previous
    }

    /// Discards every staged generation and hands the previous tree back
    /// untouched, leaving the world exactly as it was before preparation.
    ///
    /// Use this when the plan itself succeeded but the transaction it belongs to
    /// is abandoned: no component write has happened yet, so there is nothing
    /// else to undo.
    pub fn discard(self, world: &mut World) -> SceneTreeSpawn {
        let Self {
            previous,
            plans: _,
            staged,
        } = self;
        for entry in staged.into_iter().rev() {
            entry.stage.discard(world);
        }
        previous
    }
}

/// Runs every rejectable check of a tree update without writing a component.
///
/// The request is a batch of candidates addressed by slot path. Update
/// candidates are prepared — layouts checked, migrations evaluated — producing
/// [`ComponentWrite`] values that are **not** applied; rebuild candidates are
/// staged beside the old generation, additively, exactly like
/// [`stage_nested_tree`]. Neither step retires anything.
///
/// The returned plan is the proof that the update will be accepted: the only
/// remaining failure mode of [`apply_prepared_scene_tree`] is the
/// structurally-unreachable invariant that the live column set changed between
/// prepare and apply.
///
/// # The contract between the two phases
///
/// This function is the boundary that lets a larger transaction stay
/// single-commit and zero-change-on-failure:
///
/// * **prepare writes no column.** Every effect is either an unapplied
///   [`ComponentWrite`] held by the returned plan, or an additive staged
///   rebuild beside the previous generation;
/// * **apply is unfailable by construction.** It re-reads exactly what this
///   function validated, in a world this function has already inspected, so
///   nothing in the plan can be refused there;
/// * **nothing may run between the two calls.** No provider callback, no despawn
///   hook, no other module's world mutation. Any of those voids the second
///   guarantee and re-arms [`EntityUpdateError::LayoutNotApplied`], whose writes
///   cannot be rolled back — which is precisely why the pair is designed to be
///   called back to back inside one critical section.
///
/// # Errors
/// Returns [`EntityUpdateFailure`] carrying the untouched previous tree when a
/// candidate is refused ([`EntityUpdateFailure::Refused`]) or when a declared
/// rebuild cannot be staged ([`EntityUpdateFailure::Rebuild`]). Both leave the
/// world bit-for-bit as it was.
pub fn prepare_scene_tree<P: NestedSceneProvider>(
    world: &mut World,
    previous: SceneTreeSpawn,
    request: UpdateRequest,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<PreparedSceneTree, EntityUpdateFailure> {
    let candidates = request.candidates;
    if let Err(cause) = check_paths(&candidates) {
        return Err(EntityUpdateFailure::Refused {
            cause,
            previous: Box::new(previous),
        });
    }
    let plans = match plan_candidates(world, &previous, candidates) {
        Ok(plans) => plans,
        Err(cause) => {
            return Err(EntityUpdateFailure::Refused {
                cause,
                previous: Box::new(previous),
            });
        }
    };

    let mut staged: Vec<StagedRebuild> = Vec::new();
    let mut spent = 0usize;
    for plan in &plans {
        let NodePlan::Rebuild {
            path,
            template,
            old_template,
            parent,
        } = plan
        else {
            continue;
        };
        let mut remaining = limits;
        remaining.max_instances = limits.max_instances.saturating_sub(spent);
        let staged_result = stage_rebuild(
            world,
            &previous,
            path,
            *template,
            *old_template,
            provider,
            remaining,
        );
        let (stage, manual_retire) = match staged_result {
            Ok(value) => value,
            Err(cause) => return Err(abort_rebuild(world, staged, cause, previous)),
        };
        spent = spent.saturating_add(stage.instance_count());
        if spent > limits.max_instances {
            staged.push(StagedRebuild {
                path: path.clone(),
                template: *template,
                parent: *parent,
                manual_retire,
                stage,
            });
            let cause = NestedInstantiateError::InstanceLimit;
            return Err(abort_rebuild(world, staged, cause, previous));
        }
        staged.push(StagedRebuild {
            path: path.clone(),
            template: *template,
            parent: *parent,
            manual_retire,
            stage,
        });
    }
    Ok(PreparedSceneTree {
        previous,
        plans,
        staged,
    })
}

/// Lands a prepared tree update: rewrites the prepared slots, then commits every
/// staged rebuild.
///
/// This is the apply phase of [`update_scene_tree`] and it holds every step that
/// changes a live tree: the prepared [`ComponentWrite`] values are applied
/// first, in candidate order, and each committed rebuild replaces its node and
/// retires the displaced generation.
///
/// **It is unfailable by construction**, not by rollback: [`prepare_scene_tree`]
/// already proved that every declared layout matches the live archetype and that
/// every migration succeeded, and this function re-reads nothing but the columns
/// that proof covered. The guarantee is conditional on the caller not mutating
/// the world between the two calls (see the contract documented on
/// [`prepare_scene_tree`]); writes that have landed cannot be undone, so a
/// caller that needs "failure leaves the world bit-identical" must run every
/// rejectable step before this one.
///
/// # Errors
/// Returns [`EntityUpdateFailure::Invariant`] only when the live column set
/// changed between prepare and apply, which no caller can trigger through this
/// module's API: every mutation between the two phases belongs to the plan
/// itself. The error is still reported instead of being silently absorbed, and
/// it carries the previous tree; the writes of this plan may already have
/// landed, which is exactly what
/// [`EntityUpdateFailure::Invariant`] documents.
pub fn apply_prepared_scene_tree(
    world: &mut World,
    prepared: PreparedSceneTree,
) -> Result<(SceneTreeSpawn, EntityUpdateReport), EntityUpdateFailure> {
    let PreparedSceneTree {
        previous,
        mut plans,
        staged,
    } = prepared;

    let mut applied: Vec<Option<Vec<SlotDetail>>> = plans.iter().map(|_| None).collect();
    for (index, plan) in plans.iter_mut().enumerate() {
        if let NodePlan::Update { prepared, .. } = plan {
            let prepared = core::mem::take(prepared);
            match apply_prepared(world, prepared) {
                Ok(details) => applied[index] = Some(details),
                Err(cause) => return Err(abort_invariant(world, staged, cause, previous)),
            }
        }
    }

    let mut tree = previous;
    for entry in staged {
        let StagedRebuild {
            path,
            template,
            parent,
            manual_retire,
            stage,
        } = entry;
        let new_tree = stage.commit(world);
        let displaced = swap_node(&mut tree, &path, new_tree, template);
        if manual_retire && let Some(displaced) = displaced {
            displaced.despawn_tree(world);
        }
        if let Some(parent) = parent
            && let Some(root) = swap_target_root(&tree, &path)
        {
            world.register_child_of();
            world.add_relation::<ChildOf>(root, parent);
        }
    }

    let mut report = EntityUpdateReport {
        trees: Vec::with_capacity(plans.len()),
        in_place: 0,
        migrated: 0,
        rebuilt: 0,
        in_place_slots: 0,
        migrated_slots: 0,
    };
    for (index, plan) in plans.into_iter().enumerate() {
        match plan {
            NodePlan::Update {
                path,
                template,
                instances,
                prepared: _,
            } => {
                let slots = applied[index].take().unwrap_or_default();
                let class = if slots.iter().all(|slot| slot.class == SlotClass::InPlace) {
                    UpdateClass::InPlace
                } else {
                    UpdateClass::Migrated
                };
                for slot in &slots {
                    match slot.class {
                        SlotClass::InPlace => {
                            report.in_place_slots = report.in_place_slots.saturating_add(1);
                        }
                        SlotClass::Migrated => {
                            report.migrated_slots = report.migrated_slots.saturating_add(1);
                        }
                    }
                }
                match class {
                    UpdateClass::InPlace => {
                        report.in_place = report.in_place.saturating_add(1);
                    }
                    UpdateClass::Migrated | UpdateClass::Rebuilt => {
                        report.migrated = report.migrated.saturating_add(1);
                    }
                }
                report.trees.push(TreeUpdateDetail {
                    path,
                    class,
                    slots,
                    instances,
                    template,
                });
            }
            NodePlan::Rebuild { path, template, .. } => {
                let instances = node_of(&tree, &path).map_or(0, SceneTreeSpawn::instance_count);
                report.rebuilt = report.rebuilt.saturating_add(1);
                report.trees.push(TreeUpdateDetail {
                    path,
                    class: UpdateClass::Rebuilt,
                    slots: Vec::new(),
                    instances,
                    template: Some(template),
                });
            }
        }
    }
    Ok((tree, report))
}

/// Applies a declared update plan to a live tree.
///
/// The request is a batch of candidates addressed by slot path. Update
/// candidates are prepared — layouts checked, migrations evaluated — before any
/// write; rebuild candidates are staged beside the old generation; the write and
/// commit phases only run once every candidate has succeeded. A refused update
/// or a failed stage therefore returns the previous tree with every old `Entity`
/// still live.
///
/// This is [`prepare_scene_tree`] followed by [`apply_prepared_scene_tree`]. A
/// caller that has to coordinate several trees — or a whole transaction — should
/// call those two directly: preparing every tree before applying any of them is
/// the difference between "a refused candidate wrote nothing" and "a refused
/// candidate wrote nothing *and* no sibling tree wrote either".
///
/// A rebuild is performed only for [`CandidateKind::Rebuild`]: a node whose
/// structure no longer corresponds is refused with
/// [`EntityUpdateError::NestedStructureMismatch`] rather than respawned behind
/// the caller's back, because respawning is exactly the operation that
/// invalidates the handles this module exists to preserve.
///
/// # Errors
/// Returns [`EntityUpdateFailure`] carrying the untouched previous tree when a
/// candidate is refused ([`EntityUpdateFailure::Refused`]) or when a declared
/// rebuild cannot be staged ([`EntityUpdateFailure::Rebuild`]).
pub fn update_scene_tree<P: NestedSceneProvider>(
    world: &mut World,
    previous: SceneTreeSpawn,
    request: UpdateRequest,
    provider: &P,
    limits: NestedSpawnLimits,
) -> Result<(SceneTreeSpawn, EntityUpdateReport), EntityUpdateFailure> {
    let prepared = prepare_scene_tree(world, previous, request, provider, limits)?;
    apply_prepared_scene_tree(world, prepared)
}

/// The root entity of the node at `path`.
fn swap_target_root(tree: &SceneTreeSpawn, path: &[LocalEntityId]) -> Option<Entity> {
    node_of(tree, path)?.root.root
}
