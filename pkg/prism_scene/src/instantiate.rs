//! Deterministic scene instantiation using public `prism_ecs` APIs.
//!
//! Opaque serialized column bytes are never reinterpreted as Rust values.
//! Plans with payload columns or entity-valued byte slots must be materialized
//! through `TypedSpawnPlan`, which constructs actual typed Bundles.

use crate::audio::AudioSourceNode;
use crate::identity::LocalEntityId;
use crate::instance::SceneInstance;
use crate::plan::{InstantiationPlan, PlanError};
use crate::plan_codec::PlanView;
use crate::remap::RemapTable;
use crate::residency::ResidencyTier;
use crate::template::TemplateError;
use crate::template_view::TemplateView;
use alloc::boxed::Box;
use alloc::vec::Vec;
use prism_asset::StableGuid;
use prism_ecs::bundle::Bundle;
use prism_ecs::entity::Entity;
use prism_ecs::hierarchy::ChildOf;
use prism_ecs::world::World;

type SpawnFn = Box<
    dyn FnOnce(&mut SpawnContext<'_>, Entity, &RemapTable) -> Result<(), TypedSpawnError>
        + Send
        + Sync,
>;

/// Restricted world access granted to a typed scene constructor.
///
/// A constructor can materialize its own reserved entity and add a
/// `ChildOf` relation between entities in the same instance. It cannot spawn,
/// despawn, reserve, or mutate arbitrary external entities, which keeps a
/// returned constructor error transactional for the instance-owned state.
pub struct SpawnContext<'a> {
    world: &'a mut World,
    owned: &'a RemapTable,
    owner: Entity,
}

impl SpawnContext<'_> {
    /// Materializes one entity reserved for this scene instance.
    pub fn spawn_at<B: Bundle>(
        &mut self,
        entity: Entity,
        bundle: B,
    ) -> Result<(), SpawnContextError> {
        if entity != self.owner {
            return Err(SpawnContextError::EntityNotCurrent(entity));
        }
        if !self.owned.entities().any(|(_, owned)| owned == entity)
            || !self.world.entities().contains(entity)
        {
            return Err(SpawnContextError::EntityNotOwned(entity));
        }
        if !self
            .world
            .entities()
            .location(entity)
            .is_some_and(prism_ecs::entity::EntityLocation::is_empty)
        {
            return Err(SpawnContextError::EntityAlreadyMaterialized(entity));
        }
        self.world.spawn_at(entity, bundle);
        Ok(())
    }

    /// Adds an instance-local `ChildOf` relation.
    pub fn add_child_of(&mut self, child: Entity, parent: Entity) -> Result<(), SpawnContextError> {
        if !self.owned.entities().any(|(_, owned)| owned == child)
            || !self.owned.entities().any(|(_, owned)| owned == parent)
            || !self.world.entities().contains(child)
            || !self.world.entities().contains(parent)
            || self
                .world
                .entities()
                .location(child)
                .is_none_or(prism_ecs::entity::EntityLocation::is_empty)
            || self
                .world
                .entities()
                .location(parent)
                .is_none_or(prism_ecs::entity::EntityLocation::is_empty)
        {
            return Err(SpawnContextError::EntityNotOwned(child));
        }
        if child == parent || would_create_child_cycle(self.world, child, parent) {
            return Err(SpawnContextError::HierarchyCycle { child, parent });
        }
        self.world.register_child_of();
        self.world.add_relation::<ChildOf>(child, parent);
        Ok(())
    }
}

/// Error returned when a restricted constructor addresses an external entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpawnContextError {
    /// The entity is not owned by the scene instance being materialized.
    EntityNotOwned(Entity),
    /// The instance-owned entity was already materialized by an earlier
    /// constructor invocation.
    EntityAlreadyMaterialized(Entity),
    /// The constructor attempted to materialize a different local entity.
    EntityNotCurrent(Entity),
    /// The relation would make the instance hierarchy cyclic.
    HierarchyCycle {
        /// Proposed child entity.
        child: Entity,
        /// Proposed parent entity.
        parent: Entity,
    },
}

/// Explicit failure returned by a typed entity constructor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypedSpawnError {
    /// Caller-defined stable diagnostic code.
    pub code: u32,
}

/// Typed per-entity materializers for one instantiation plan.
#[derive(Default)]
pub struct TypedSpawnPlan {
    entries: Vec<(LocalEntityId, SpawnFn)>,
}

impl TypedSpawnPlan {
    /// Creates an empty typed plan.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an actual Bundle value for a planned local entity.
    #[must_use]
    pub fn with_bundle<B: Bundle>(mut self, local: LocalEntityId, bundle: B) -> Self {
        self.entries.push((
            local,
            Box::new(move |context, entity, _| {
                context
                    .spawn_at(entity, bundle)
                    .map_err(|_| TypedSpawnError { code: u32::MAX })
            }),
        ));
        self
    }

    /// Materializes a scene audio source descriptor as a concrete component.
    /// The descriptor is data-only; a runtime audio bridge must still resolve
    /// its bank entry and build a real source route.
    #[must_use]
    pub fn with_audio_source(mut self, local: LocalEntityId, source: AudioSourceNode) -> Self {
        self.entries.push((
            local,
            Box::new(move |context, entity, _| {
                context
                    .spawn_at(entity, source)
                    .map_err(|_| TypedSpawnError { code: u32::MAX })
            }),
        ));
        self
    }

    /// Adds a constructor with access to the complete remap.
    ///
    /// The constructor is expected to return errors rather than panic. Since
    /// this crate is `no_std`, unwinding cannot be caught portably; a panic
    /// during materialization does not provide the rollback guarantee of a
    /// returned [`TypedSpawnError`].
    #[must_use]
    pub fn with_constructor(
        mut self,
        local: LocalEntityId,
        constructor: impl FnOnce(&mut SpawnContext<'_>, Entity, &RemapTable) -> Result<(), TypedSpawnError>
            + Send
            + Sync
            + 'static,
    ) -> Self {
        self.entries.push((local, Box::new(constructor)));
        self
    }
}

/// A live instance and its independent local-to-world mapping.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneSpawn {
    /// Local zero is the root; empty plans have no root.
    pub root: Option<Entity>,
    /// The crate-internal local-to-world mapping. Use [`Self::resolve`] or
    /// [`Self::remap`] for read-only access; callers outside the crate cannot
    /// register arbitrary entities as instance-owned through the spawn result.
    pub(crate) remap: RemapTable,
    /// Locals removed by a structural override. The remap keeps its dense
    /// storage so reserved ids remain stable, while resolution hides tombstones.
    removed: alloc::collections::BTreeSet<LocalEntityId>,
}

impl SceneSpawn {
    #[cfg(feature = "materialize")]
    pub(crate) fn from_remap(remap: RemapTable) -> Self {
        let root = remap.get(LocalEntityId::new(0));
        Self {
            root,
            remap,
            removed: alloc::collections::BTreeSet::new(),
        }
    }

    /// Builds the instance anchor once the caller supplies the template identity
    /// that is intentionally absent from `InstantiationPlan`.
    #[must_use]
    pub fn scene_instance(&self, template: StableGuid, tier: ResidencyTier) -> SceneInstance {
        SceneInstance::new(template, self.remap.clone(), tier).with_removed(self.removed.clone())
    }

    /// Attaches the live instance anchor to this spawn's root entity.
    pub fn attach_instance(
        &self,
        world: &mut World,
        template: StableGuid,
        tier: ResidencyTier,
    ) -> Result<Entity, SceneAttachError> {
        let root = self.root.ok_or(SceneAttachError::EmptyScene)?;
        if !world.entities().contains(root)
            || world
                .entities()
                .location(root)
                .is_none_or(prism_ecs::entity::EntityLocation::is_empty)
        {
            return Err(SceneAttachError::StaleRoot(root));
        }
        if world.get::<SceneInstance>(root).is_some() {
            return Err(SceneAttachError::AlreadyAttached(root));
        }
        if !world.insert(root, self.scene_instance(template, tier)) {
            return Err(SceneAttachError::InsertRejected(root));
        }
        Ok(root)
    }

    /// Resolves one local entity to its live handle.
    #[must_use]
    pub fn resolve(&self, local: LocalEntityId) -> Option<Entity> {
        if self.removed.contains(&local) {
            None
        } else {
            self.remap.get(local)
        }
    }

    /// Returns the immutable local-to-world mapping for inspection.
    #[must_use]
    pub fn remap(&self) -> &RemapTable {
        &self.remap
    }

    #[cfg(feature = "materialize")]
    pub(crate) fn is_removed(&self, local: LocalEntityId) -> bool {
        self.removed.contains(&local)
    }

    #[cfg(feature = "materialize")]
    pub(crate) fn add_reserved_mapping(&mut self, local: LocalEntityId, entity: Entity) -> bool {
        if !local.is_reserved() || self.removed.contains(&local) {
            return false;
        }
        self.remap.set(local, entity)
    }

    #[cfg(feature = "materialize")]
    pub(crate) fn mark_removed(&mut self, local: LocalEntityId) -> bool {
        if self.remap.get(local).is_none() || self.removed.contains(&local) {
            return false;
        }
        self.removed.insert(local);
        true
    }
}

/// Failure while attaching the root [`SceneInstance`] anchor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneAttachError {
    /// The plan produced no root entity.
    EmptyScene,
    /// The root was stale, despawned, or still only reserved.
    StaleRoot(Entity),
    /// The ECS rejected the component insertion for the root.
    InsertRejected(Entity),
    /// The root already carried a scene anchor and was not overwritten.
    AlreadyAttached(Entity),
}

/// Strongly typed instantiation failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstantiateError {
    /// Plan structure is invalid.
    InvalidPlan(PlanError),
    /// Opaque column data requires a typed materializer.
    TypedSpawnRequired {
        /// Component whose payload could not be materialized generically.
        component: crate::overrides::ComponentTypeId,
    },
    /// Opaque entity-reference bytes require a typed materializer.
    TypedFieldRemapRequired,
    /// Child appears under multiple parents.
    MultipleParents {
        /// Local entity with conflicting parent declarations.
        child: LocalEntityId,
    },
    /// Hierarchy contains a cycle.
    HierarchyCycle {
        /// Local entity at which the cycle was detected.
        local: LocalEntityId,
    },
    /// Typed constructor set does not exactly match plan locals.
    TypedLocalsMismatch {
        /// Local entity missing from, or unexpectedly present in, the constructors.
        local: LocalEntityId,
    },
    /// The World already has deferred entity reservations, so this spawn
    /// cannot safely establish ownership of the reservation range.
    OutstandingReservations,
    /// Constructor failed; all reserved instance entities were rolled back.
    TypedSpawnFailed {
        /// Local entity whose constructor failed.
        local: LocalEntityId,
        /// Caller-defined constructor error code.
        code: u32,
    },
    /// A constructor relation conflicts with the plan's hierarchy.
    DynamicHierarchyCycle {
        /// The child local id.
        child: LocalEntityId,
        /// The parent local id.
        parent: LocalEntityId,
    },
    /// The borrowed template view failed semantic validation.
    InvalidTemplate(TemplateError),
}

/// Spawns a plan with no opaque component payloads or entity-reference slots.
pub fn spawn_plan(
    world: &mut World,
    plan: &InstantiationPlan,
) -> Result<SceneSpawn, InstantiateError> {
    plan.validate().map_err(InstantiateError::InvalidPlan)?;
    reject_opaque_plan(plan)?;
    let locals = plan_locals(plan);
    let typed = unit_constructors(&locals);
    spawn_locals_core(world, plan.entity_count, &locals, &plan.hierarchy, typed)
}

/// Spawns a validated template view, borrowing its column metadata.
///
/// This is the mmap-friendly counterpart of [`spawn_plan`]: it consumes
/// [`TemplateView`] directly, so no owned [`SceneTemplate`](crate::SceneTemplate)
/// intermediate is built and no column payload is copied. Only the structural
/// tables (locals, hierarchy) are materialized.
///
/// Transactional semantics are identical to [`spawn_plan`]: every instance
/// entity is reserved up front, any failure rolls the whole instance back, and
/// no partially instantiated subtree is observable afterwards.
///
/// # Scope
///
/// A view whose plan carries opaque column payloads or entity-valued byte slots
/// is rejected with [`InstantiateError::TypedSpawnRequired`] or
/// [`InstantiateError::TypedFieldRemapRequired`], exactly like [`spawn_plan`].
/// Turning borrowed column bytes into typed components needs a materializer that
/// owns the row layout, which is outside this crate slice.
///
/// # Errors
///
/// Returns [`InstantiateError::InvalidTemplate`] when the view fails semantic
/// validation, and the same structural errors [`spawn_plan`] reports.
pub fn spawn_from_view(
    world: &mut World,
    view: &TemplateView<'_>,
) -> Result<SceneSpawn, InstantiateError> {
    view.validate().map_err(InstantiateError::InvalidTemplate)?;
    let plan = &view.plan;
    if let Some(column) = plan
        .groups
        .iter()
        .flat_map(|group| group.columns.iter())
        .next()
    {
        return Err(InstantiateError::TypedSpawnRequired {
            component: column.component,
        });
    }
    if !plan.entity_valued_fields.is_empty() {
        return Err(InstantiateError::TypedFieldRemapRequired);
    }
    let locals: Vec<LocalEntityId> = plan
        .groups
        .iter()
        .flat_map(|group| group.locals.iter().copied())
        .collect();
    let typed = unit_constructors(&locals);
    spawn_locals_core(world, plan.entity_count, &locals, &plan.hierarchy, typed)
}

/// Rejects plans whose payload this spawner cannot materialize generically.
fn reject_opaque_plan(plan: &InstantiationPlan) -> Result<(), InstantiateError> {
    // The current materializer is deliberately typed-only: accepting a plan
    // with opaque columns or entity-valued byte slots here would silently drop
    // payloads and references. Keep that contract explicit at this boundary.
    if let Some(column) = plan
        .groups
        .iter()
        .flat_map(|group| group.columns.iter())
        .next()
    {
        return Err(InstantiateError::TypedSpawnRequired {
            component: column.component,
        });
    }
    if !plan.entity_valued_fields.is_empty() {
        return Err(InstantiateError::TypedFieldRemapRequired);
    }
    Ok(())
}

/// Every base local the plan declares, in group order.
fn plan_locals(plan: &InstantiationPlan) -> Vec<LocalEntityId> {
    plan.groups
        .iter()
        .flat_map(|group| group.locals.iter().copied())
        .collect()
}

/// One empty-bundle constructor per local, which materializes structure only.
fn unit_constructors(locals: &[LocalEntityId]) -> TypedSpawnPlan {
    let mut typed = TypedSpawnPlan::new();
    for &local in locals {
        typed.entries.push((
            local,
            Box::new(|context, entity, _| {
                context
                    .spawn_at(entity, ())
                    .map_err(|_| TypedSpawnError { code: u32::MAX })
            }),
        ));
    }
    typed
}

/// Spawns typed bundles deterministically. All entities are reserved first, so
/// constructors can remap references even when their targets are later locals.
pub fn spawn_typed_plan(
    world: &mut World,
    plan: &InstantiationPlan,
    typed: TypedSpawnPlan,
) -> Result<SceneSpawn, InstantiateError> {
    plan.validate().map_err(InstantiateError::InvalidPlan)?;
    reject_opaque_plan(plan)?;
    let locals = plan_locals(plan);
    spawn_locals_core(world, plan.entity_count, &locals, &plan.hierarchy, typed)
}

/// Spawns a borrowed plan view with caller-supplied typed constructors.
///
/// This is the mmap-friendly counterpart of [`spawn_typed_plan`]: the
/// structural tables are borrowed from the wire buffer, no owned
/// [`InstantiationPlan`] is materialized, and no column payload is copied.
/// Transactional semantics are identical — the whole instance range is reserved
/// first and any constructor failure rolls every reserved entity back.
///
/// # Errors
///
/// Returns [`InstantiateError::InvalidPlan`] when the view fails structural
/// validation, and the same guard errors [`spawn_typed_plan`] reports for opaque
/// payloads or entity-valued byte slots.
pub fn spawn_typed_plan_view(
    world: &mut World,
    plan: &PlanView<'_>,
    typed: TypedSpawnPlan,
) -> Result<SceneSpawn, InstantiateError> {
    plan.validate().map_err(InstantiateError::InvalidPlan)?;
    spawn_typed_view_core(world, plan, typed)
}

/// Spawns a validated template view with caller-supplied typed constructors.
///
/// Equivalent to [`spawn_from_view`] except that the caller provides the
/// per-local component constructors, so templates whose payloads need a typed
/// materializer are accepted as long as the constructors cover them.
///
/// # Errors
///
/// Returns [`InstantiateError::InvalidTemplate`] when the view fails semantic
/// validation, plus the structural errors of [`spawn_typed_plan`].
pub fn spawn_typed_from_view(
    world: &mut World,
    view: &TemplateView<'_>,
    typed: TypedSpawnPlan,
) -> Result<SceneSpawn, InstantiateError> {
    view.validate().map_err(InstantiateError::InvalidTemplate)?;
    spawn_typed_view_core(world, &view.plan, typed)
}

/// Shared core for the borrowed typed entry points.
///
/// The caller has already validated the view, so only the guards that depend on
/// the typed materializer's coverage remain.
fn spawn_typed_view_core(
    world: &mut World,
    plan: &PlanView<'_>,
    typed: TypedSpawnPlan,
) -> Result<SceneSpawn, InstantiateError> {
    reject_opaque_view(plan)?;
    let locals: Vec<LocalEntityId> = plan
        .groups
        .iter()
        .flat_map(|group| group.locals.iter().copied())
        .collect();
    spawn_locals_core(world, plan.entity_count, &locals, &plan.hierarchy, typed)
}

/// Rejects borrowed views whose payload this spawner cannot materialize.
fn reject_opaque_view(plan: &PlanView<'_>) -> Result<(), InstantiateError> {
    if let Some(column) = plan
        .groups
        .iter()
        .flat_map(|group| group.columns.iter())
        .next()
    {
        return Err(InstantiateError::TypedSpawnRequired {
            component: column.component,
        });
    }
    if !plan.entity_valued_fields.is_empty() {
        return Err(InstantiateError::TypedFieldRemapRequired);
    }
    Ok(())
}

/// Reserves the whole instance range, then runs constructors and hierarchy.
///
/// Both the owned-plan and borrowed-view entry points funnel through this
/// single transaction so their failure behavior cannot drift apart.
fn spawn_locals_core(
    world: &mut World,
    entity_count: u32,
    locals: &[LocalEntityId],
    hierarchy: &[(LocalEntityId, LocalEntityId)],
    mut typed: TypedSpawnPlan,
) -> Result<SceneSpawn, InstantiateError> {
    if world.entities().has_outstanding_reservations() {
        return Err(InstantiateError::OutstandingReservations);
    }
    let mut planned_locals = locals.to_vec();
    planned_locals.sort_unstable();
    typed.entries.sort_unstable_by_key(|(id, _)| *id);
    let mut planned = planned_locals.iter().copied();
    let mut provided = typed.entries.iter().map(|(id, _)| *id);
    loop {
        match (planned.next(), provided.next()) {
            (Some(expected), Some(actual)) if expected == actual => {}
            (Some(expected), Some(actual)) => {
                return Err(InstantiateError::TypedLocalsMismatch {
                    local: expected.min(actual),
                });
            }
            (Some(local), None) | (None, Some(local)) => {
                return Err(InstantiateError::TypedLocalsMismatch { local });
            }
            (None, None) => break,
        }
    }
    let mut remap = RemapTable::with_base_capacity(entity_count as usize);
    for _ in 0..entity_count {
        remap.push_base(world.entities().reserve_entity());
    }
    world.flush_reserved();

    for (local, constructor) in typed.entries {
        let Some(entity) = remap.get(local) else {
            rollback(world, &remap, hierarchy);
            return Err(InstantiateError::TypedSpawnFailed {
                local,
                code: u32::MAX,
            });
        };
        let result = {
            let mut context = SpawnContext {
                world,
                owned: &remap,
                owner: entity,
            };
            constructor(&mut context, entity, &remap)
        };
        if let Err(error) = result {
            rollback(world, &remap, hierarchy);
            return Err(InstantiateError::TypedSpawnFailed {
                local,
                code: error.code,
            });
        }
        if !world.contains(entity)
            || world
                .entities()
                .location(entity)
                .is_none_or(prism_ecs::entity::EntityLocation::is_empty)
        {
            rollback(world, &remap, hierarchy);
            return Err(InstantiateError::TypedSpawnFailed {
                local,
                code: u32::MAX,
            });
        }
    }
    world.register_child_of();
    for &(child, parent) in hierarchy.iter() {
        let (Some(child_entity), Some(parent_entity)) = (remap.get(child), remap.get(parent))
        else {
            rollback(world, &remap, hierarchy);
            return Err(InstantiateError::InvalidPlan(
                PlanError::HierarchyUnknownLocal { local: child },
            ));
        };
        if would_create_child_cycle(world, child_entity, parent_entity) {
            rollback(world, &remap, hierarchy);
            return Err(InstantiateError::DynamicHierarchyCycle { child, parent });
        }
        world.add_relation::<ChildOf>(child_entity, parent_entity);
    }

    let root = remap.get(LocalEntityId::new(0));
    Ok(SceneSpawn {
        root,
        remap,
        removed: alloc::collections::BTreeSet::new(),
    })
}

pub(crate) fn would_create_child_cycle(world: &World, child: Entity, parent: Entity) -> bool {
    let mut cursor = parent;
    loop {
        if cursor == child {
            return true;
        }
        let Some(next) = world.relation_targets::<ChildOf>(cursor).first().copied() else {
            return false;
        };
        cursor = next;
    }
}

fn rollback(world: &mut World, remap: &RemapTable, hierarchy: &[(LocalEntityId, LocalEntityId)]) {
    for &(child, parent) in hierarchy.iter() {
        if let (Some(child), Some(parent)) = (remap.get(child), remap.get(parent)) {
            world.remove_relation::<ChildOf>(child, parent);
        }
    }
    for (_, entity) in remap.entities() {
        world.despawn(entity);
    }
}

/// Despawns exactly the entities owned by the instance.
pub fn despawn_instance(world: &mut World, spawn: &SceneSpawn) -> usize {
    for (_, child) in spawn.remap.entities() {
        let parents: Vec<_> = world.relation_targets::<ChildOf>(child).to_vec();
        for parent in parents {
            world.remove_relation::<ChildOf>(child, parent);
        }
    }
    // ChildOf deletes children when its target is destroyed. Detach external
    // children first so this operation cannot cascade outside the instance.
    for (_, parent) in spawn.remap.entities() {
        let children: Vec<_> = world.relation_sources::<ChildOf>(parent).to_vec();
        for child in children {
            world.remove_relation::<ChildOf>(child, parent);
        }
    }
    let mut removed = 0;
    for (_, entity) in spawn.remap.entities() {
        if world.despawn(entity) {
            removed += 1;
        }
    }
    removed
}
