//! ECS lifecycle and generational remapping for rigid assemblies.
//!
//! # Ownership invariants
//!
//! Every participating entity resolves to exactly one body handle at a time
//! through [`PhysicsBindings`]: either its own `BodyHandle` or the assembly
//! proxy. Between the tick boundary and the next core split report the proxy is
//! the only live simulation body; member entities are retired into it and are
//! rebound, with fresh generations, by a validated core report or by an
//! explicit split request the core accepted.
//!
//! * One proxy per member. A member handle never appears in two assemblies and
//!   a proxy never belongs to another assembly (`RigidAssemblies::by_member`
//!   and `by_proxy` are kept consistent by construction).
//! * Handles change only through a validated report or an accepted split.
//!   `binding.handle` is the proxy while merged and is rewritten from the
//!   report's `current` handles afterwards; generation checks reject recycled,
//!   foreign, or aliased handles before any mutation (`remap_targets_available`).
//! * Release is all-or-nothing. When the core rejects a split the ECS keeps the
//!   proxy, records `release_pending`, and retries after the graph is repaired;
//!   the drained report is kept in `PendingAssemblySplits` and consumed exactly
//!   once, never twice and never discarded.
//! * Every ownership ending is a typed [`AssemblyIssue`]. Nothing panics,
//!   silently clamps a limit, or drops an entity; diagnostics describe one tick
//!   and are cleared by `begin_tick` before any report is applied.
//!
//! # Breakable connections
//!
//! A break limit lives on the authored core connection
//! (`prism_physics_core::dynamics::assembly::Connection`), never on the ECS
//! side. Merging retires the internal edge into the proxy: the connection count
//! drops to zero, the member joint is retained but disabled, and its break
//! policy stays registered. A solver boundary that exceeds the limit breaks the
//! weld, and the resulting report restores exactly one connection with the
//! authored id, kind, limit, and endpoints, re-enables the joint, and migrates
//! member motion including the `w x r` offset. A connection authored without a
//! joint has no solver identity to measure and is rejected with
//! [`AssemblyIssue::BreakableJointUnsupported`].
//!
//! # Sensors
//!
//! Sensor response belongs to the collapsed body, not to an individual leaf, and
//! core resolves it per member leaf before it mutates anything. A request whose
//! members all resolve as sensors merges into a sensor proxy with zero mass and
//! inverse inertia: the proxy reports trigger overlaps, never a solid contact
//! response, and can never accelerate even if a later path forgets the contact
//! gate. A request that mixes sensor and solid leaves cannot be one body, so it
//! is refused with [`AssemblyIssue::MixedSensorMembers`], naming the first
//! sensor member, the first solid member, and the sensor count. A member whose
//! own registered leaves disagree is refused with
//! [`AssemblyIssue::ConflictingSensorLeaves`]. Both are core decisions raised
//! before the merge transaction, so a refusal leaves the world unchanged.
//!
//! # Aerodynamics
//!
//! A member's aero model is whatever its authoring composes: a body-level
//! [`RigidBodyAero`](crate::RigidBodyAero) config, an
//! [`AeroFunctionalComponents`](crate::AeroFunctionalComponents) set, and every
//! surface, thruster, and buoyancy component targeting it, all folded in one
//! canonical `(source kind, entity)` order by `field::reconcile`. That
//! composition runs in [`crate::SyncStage::Composition`], strictly before this
//! module consumes the request queue in [`crate::SyncStage::Merge`], so the
//! model registered on each member body at merge time *is* the model the body
//! simulates.
//!
//! Core aggregates those member models into one proxy model inside the merge
//! transaction — surface areas are summed and every coefficient is
//! area-weighted, so a heavy surface cannot be diluted by a light one — and
//! registers it on the proxy, where the solver samples it on every fixed step.
//! The ECS reconcilers never register a per-member model on a shared proxy: a
//! welded member's composed model is recorded in the assembly and restored on
//! the member's *new* generational handle after a split.
//!
//! [`AssemblyIssue::AeroOwned`] therefore covers only the two states the single
//! aggregated proxy model genuinely cannot express:
//!
//! * a requested member whose composed model is not the model registered on its
//!   body (rejected input, or a registration another owner replaced), because
//!   the reduction would silently drop it; and
//! * a welded member whose composition changed since the merge, because the
//!   proxy would keep simulating the stale aggregate; the weld is released
//!   instead, and the edited model is registered on the member's own handle.
//!
//! Authoring that composes nothing (a bare `AeroFunctionalComponents::default()`)
//! registers no model at all, so it neither claims a body nor blocks a merge.

pub(crate) mod rigid;

use std::collections::{BTreeMap, BTreeSet};

use prism_ecs::prelude::*;
use prism_physics_core::aero::AeroAggregationError;
use prism_physics_core::world::AssemblyWorldError;
use prism_physics_core::BodyHandle;

use crate::assembly::rigid::RigidAssemblies;
use crate::{PhysicsBindings, PhysicsWorldResource, RigidBody};

// The core transaction has committed when a report is drained. ECS owns the
// report until *all* of its bindings can migrate; never split its retired proxy
// a second time or discard the only record of the new generational handles.
#[derive(Resource, Default)]
struct PendingAssemblySplits(BTreeMap<(u32, u32), prism_physics_core::AssemblySplitReport>);

#[derive(Clone, Copy, PartialEq, Eq)]
enum BreakReportOutcome {
    Unowned,
    Applied,
    Retry,
}

fn pending_split(world: &World, proxy: BodyHandle) -> bool {
    world
        .get_resource::<PendingAssemblySplits>()
        .is_some_and(|reports| reports.0.contains_key(&body_key(proxy)))
}

// Check both directions, including aliases: an apparently vacant reverse map
// must not let a restored member steal a handle from another forward binding.
fn remap_targets_available(
    bindings: &PhysicsBindings,
    report: &prism_physics_core::AssemblySplitReport,
    entities: &[Entity],
) -> bool {
    entities.iter().zip(&report.members).all(|(entity, remap)| {
        let key = body_key(remap.current);
        !bindings
            .entities
            .get(&key)
            .is_some_and(|owner| owner != entity)
            && !bindings
                .assembly_entities
                .get(&key)
                .is_some_and(|owner| owner != entity)
            && !bindings
                .bodies
                .iter()
                .any(|(owner, binding)| owner != entity && binding.handle == remap.current)
            && !bindings
                .assembly_bodies
                .iter()
                .any(|(owner, handle)| owner != entity && *handle == remap.current)
    })
}

/// Starts one fixed tick at the ownership handoff boundary: retires the previous
/// tick's diagnostics and then settles every pending core split report before
/// ordinary reconciliation can observe a retired proxy. Explicit ECS split
/// requests remain synchronous and are handled by [`process`].
pub(crate) fn begin_tick(world: &mut World) {
    world.init_resource::<AssemblyDiagnostics>();
    world.resource_mut::<AssemblyDiagnostics>().issues.clear();
    consume_break_reports(world);
}

/// Consume core-generated split reports before ordinary reconciliation can
/// observe a retired proxy. This is the ownership handoff boundary for
/// automatic breakage; explicit ECS split requests remain synchronous.
///
/// Reports and the diagnostics they produce are appended, never cleared here:
/// this function is also called from Step and Writeback, and a report settled
/// there must stay observable until the next [`begin_tick`].
pub(crate) fn consume_break_reports(world: &mut World) {
    world.init_resource::<RigidAssemblies>();
    world.init_resource::<ManagedAssemblies>();
    world.init_resource::<AssemblyDiagnostics>();
    world.init_resource::<PendingAssemblySplits>();
    let mut physics = world.remove_resource::<PhysicsWorldResource>().unwrap();
    let mut bindings = world.remove_resource::<PhysicsBindings>().unwrap();
    let mut rigid_assemblies = world.remove_resource::<RigidAssemblies>().unwrap();
    let mut managed = world.remove_resource::<ManagedAssemblies>().unwrap();
    let mut diagnostics = world.remove_resource::<AssemblyDiagnostics>().unwrap();
    let mut pending = world.remove_resource::<PendingAssemblySplits>().unwrap();
    for report in physics.drain_assembly_split_reports() {
        let key = body_key(report.proxy);
        if let Some(existing) = pending.0.get(&key) {
            if existing != &report {
                issue(&mut diagnostics, None, AssemblyIssue::OwnershipLost);
            }
        } else {
            pending.0.insert(key, report);
        }
    }

    for (key, report) in std::mem::take(&mut pending.0) {
        let mut outcome = rigid::apply_break_report(
            world,
            &physics,
            &mut bindings,
            &mut rigid_assemblies,
            &report,
            &mut diagnostics,
        );
        if outcome == BreakReportOutcome::Unowned {
            outcome = apply_managed_break_report(
                world,
                &physics,
                &mut bindings,
                &mut managed,
                &report,
                &mut diagnostics,
            );
        }
        match outcome {
            BreakReportOutcome::Retry => {
                pending.0.insert(key, report);
            }
            // World-owned bodies need not have ECS aliases at all.
            BreakReportOutcome::Unowned | BreakReportOutcome::Applied => {}
        }
    }

    world.insert_resource(physics);
    world.insert_resource(bindings);
    world.insert_resource(rigid_assemblies);
    world.insert_resource(managed);
    world.insert_resource(diagnostics);
    world.insert_resource(pending);
}

/// Entity-side reference to a body owned by [`PhysicsWorldResource`].
///
/// Do not put this component on an ordinary [`RigidBody`]. Those entities can
/// use the same request queue without an alias, retaining ECS body ownership.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssemblyBody {
    /// Current generational core handle. During a merge, every member points
    /// to the shared proxy; after split each member receives its own handle.
    pub handle: BodyHandle,
}

/// An explicit request to merge entity-bound core bodies or split a merged
/// proxy. Requests are processed in insertion order at the fixed Sync phase.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssemblyRequestResult {
    /// Merge request in caller-provided entity order; processing canonicalizes it.
    Merge(Vec<Entity>),
    /// Split the assembly containing this entity.
    Split(Entity),
}

/// Queue of assembly lifecycle requests.
#[derive(Resource, Default)]
pub struct AssemblyRequestQueue {
    requests: Vec<AssemblyRequestResult>,
}

impl AssemblyRequestQueue {
    /// Queue a merge. At processing time all entities must be distinct,
    /// either all carry [`AssemblyBody`] or all be synchronized ordinary
    /// [`RigidBody`] entities. Mixing ownership modes is not allowed.
    pub fn merge(&mut self, entities: impl IntoIterator<Item = Entity>) {
        self.requests
            .push(AssemblyRequestResult::Merge(entities.into_iter().collect()));
    }

    /// Queue a split for the assembly currently containing `entity`.
    pub fn split(&mut self, entity: Entity) {
        self.requests.push(AssemblyRequestResult::Split(entity));
    }

    /// Number of requests awaiting the next fixed Sync phase.
    #[must_use]
    pub fn len(&self) -> usize {
        self.requests.len()
    }

    /// Whether the queue has no pending requests.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }
}

/// Assembly lifecycle failures reported during the latest fixed Sync phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssemblyIssue {
    /// Merge request has fewer than one entity, duplicate entities, or stale/missing bindings.
    InvalidMembers,
    /// An entity ambiguously carries both ordinary and core-alias ownership.
    RigidBodyOwned,
    /// The entity's body is already an alias of another assembly, or an
    /// untracked joint leaves the ownership modes ambiguous.
    OwnershipConflict,
    /// The entity's authored aero model cannot be reduced into one proxy model.
    /// Two states qualify, both describing a model that would be dropped rather
    /// than aggregated: a requested member whose composed model is not the
    /// model registered on its body (the merge transaction can only reduce
    /// registered models), and a welded member whose composition changed since
    /// the merge (the proxy would keep simulating the stale aggregate, so the
    /// weld is released and the edit lands on the member's own handle). A
    /// composed-empty authoring set is not aero ownership and never triggers it.
    AeroOwned,
    /// The entity is part of an articulation handoff, which keeps its own
    /// generational body records. Merging would let two owners write the same
    /// handle, so the request is refused.
    ArticulationOwned,
    /// A requested entity is a part of an authored [`EcsRagdoll`]. Ragdoll
    /// constraints operate on per-part bodies, which a shared proxy cannot
    /// represent; split the part first or attach the ragdoll before merging.
    RagdollOwned,
    /// A graph-only break limit lacks a solver joint identity for boundary loads.
    BreakableJointUnsupported,
    /// A joint that core collapsed as an ordinary weld gained a break policy
    /// after the merge. The proxy cannot measure loads for a disabled weld, so
    /// the assembly is released before its next solver boundary and the joint
    /// becomes effective again on the restored bodies.
    BreakableJointRegistered,
    /// The member set mixes sensor and solid leaves, which one proxy body
    /// cannot represent. Core resolves the leaves before mutating, so the world
    /// is unchanged; split the request into an all-sensor and a solid assembly.
    MixedSensorMembers {
        /// First member whose resolved leaf is a sensor.
        sensor: BodyHandle,
        /// First member whose resolved leaf is solid.
        rigid: BodyHandle,
        /// How many requested members resolve as sensors.
        sensor_members: u32,
    },
    /// A member's own registered compound leaves disagree about the sensor
    /// flag, so core cannot resolve a single proxy response for it.
    ConflictingSensorLeaves {
        /// The member whose registered leaves disagree.
        member: BodyHandle,
    },
    /// Core could not reduce the member aero models into one proxy model
    /// (mixed fluids, conflicting models, or a non-finite/negative quantity).
    AeroAggregation(AeroAggregationError),
    /// A managed proxy was changed externally without an ECS split report.
    OwnershipLost,
    /// A body is already part of another ECS-managed assembly.
    AlreadyManaged,
    /// Core rejected the merge (for example, the set is not a connected dynamic component).
    MergeRejected(AssemblyWorldError),
    /// Entity is not currently mapped to a managed merged proxy.
    NotMerged,
    /// Core rejected a requested split.
    SplitRejected(AssemblyWorldError),
    /// A member lost its entity binding and the core rejected automatic release of the proxy.
    MemberLostSplitRejected(AssemblyWorldError),
}

/// Map a core merge rejection onto the ECS-facing issue vocabulary.
///
/// Core already decides every one of these cases before it mutates, so the
/// caller only has to report the mapped issue: the world is unchanged and no
/// clamping or panic is involved. Anything core can still reject outside this
/// list stays visible as [`AssemblyIssue::MergeRejected`].
#[must_use]
pub(crate) fn merge_issue(error: AssemblyWorldError) -> AssemblyIssue {
    match error {
        AssemblyWorldError::MixedSensorMembers {
            sensor,
            rigid,
            sensor_members,
        } => AssemblyIssue::MixedSensorMembers {
            sensor,
            rigid,
            sensor_members,
        },
        AssemblyWorldError::ConflictingSensorLeaves { member } => {
            AssemblyIssue::ConflictingSensorLeaves { member }
        }
        AssemblyWorldError::Aero(error) => AssemblyIssue::AeroAggregation(error),
        other => AssemblyIssue::MergeRejected(other),
    }
}

/// One assembly diagnostic, optionally associated with an entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssemblyDiagnostic {
    /// Entity causing the failed request, when identifiable.
    pub entity: Option<Entity>,
    /// Failure classification.
    pub issue: AssemblyIssue,
}

/// Latest fixed Sync assembly diagnostics. The vector is replaced each tick.
#[derive(Resource, Default)]
pub struct AssemblyDiagnostics {
    /// Failures observed since the last [`begin_tick`]. Reports settled during
    /// Step or Writeback stay visible until the next fixed Sync, so a rejection
    /// is never lost to the phase that produced it.
    pub issues: Vec<AssemblyDiagnostic>,
}

#[derive(Clone, Debug)]
struct ManagedAssembly {
    proxy: BodyHandle,
    members: Vec<(Entity, BodyHandle)>,
    canonical_entity: Entity,
}

#[derive(Resource, Default)]
struct ManagedAssemblies(BTreeMap<(u32, u32), ManagedAssembly>);

fn body_key(body: BodyHandle) -> (u32, u32) {
    (body.index(), body.generation())
}

fn issue(diagnostics: &mut AssemblyDiagnostics, entity: Option<Entity>, issue: AssemblyIssue) {
    diagnostics
        .issues
        .push(AssemblyDiagnostic { entity, issue });
}

/// Fixed Sync system, ordered after ordinary rigid-body reconciliation and
/// after [`crate::SyncStage::Composition`].
///
/// Every request below is one core transaction that reduces the models
/// registered *now* into a proxy, so the composition epoch is verified first: a
/// schedule that drains the queue before aero composition is a programming
/// error, not a degraded mode.
pub(crate) fn process(world: &mut World) {
    world.init_resource::<AssemblyRequestQueue>();
    world.init_resource::<AssemblyDiagnostics>();
    world.init_resource::<ManagedAssemblies>();
    let tick = world.resource::<crate::PhysicsDiagnostics>().tick;
    let composed_tick = world.resource::<crate::field::AeroComposeEpoch>().0;
    assert_eq!(
        composed_tick, tick,
        "aero composition must be published before assembly requests are consumed: run \
         `field::reconcile` in `SyncStage::Composition`, before `assembly::process` in \
         `SyncStage::Merge`"
    );
    let requests = std::mem::take(&mut world.resource_mut::<AssemblyRequestQueue>().requests);
    let mut physics = world.remove_resource::<PhysicsWorldResource>().unwrap();
    let mut bindings = world.remove_resource::<PhysicsBindings>().unwrap();
    let mut assemblies = world.remove_resource::<ManagedAssemblies>().unwrap();
    let mut diagnostics = world.remove_resource::<AssemblyDiagnostics>().unwrap();

    // A lost member releases the whole proxy back to its original core bodies.
    // This keeps a despawn/removal from stranding every surviving member on a
    // proxy whose ECS identity no longer exists.
    let lost: Vec<_> = assemblies
        .0
        .values()
        .filter(|assembly| {
            !pending_split(world, assembly.proxy)
                && assembly.members.iter().any(|(entity, _)| {
                    world
                        .get::<AssemblyBody>(*entity)
                        .is_none_or(|binding| binding.handle != assembly.proxy)
                })
        })
        .map(|assembly| body_key(assembly.proxy))
        .collect();
    for key in lost {
        if let Some(assembly) = assemblies.0.get(&key).cloned() {
            if let Err(error) = split_managed(
                world,
                &mut physics,
                &mut bindings,
                &mut assemblies,
                assembly.proxy,
            ) {
                issue(
                    &mut diagnostics,
                    None,
                    AssemblyIssue::MemberLostSplitRejected(error),
                );
                forget_managed(&mut bindings, &mut assemblies, &assembly);
            }
        }
    }

    for request in requests {
        match request {
            AssemblyRequestResult::Merge(mut entities) => {
                entities.sort();
                if entities.is_empty() || entities.windows(2).any(|pair| pair[0] == pair[1]) {
                    issue(&mut diagnostics, None, AssemblyIssue::InvalidMembers);
                    continue;
                }
                if entities.iter().any(|entity| {
                    world.get::<RigidBody>(*entity).is_some()
                        || bindings.bodies.contains_key(entity)
                }) {
                    // The models registered on the member bodies are the models
                    // this transaction reduces, so compare against the same
                    // composition instead of re-reading authoring.
                    let composed = crate::field::composed(world);
                    rigid::merge(
                        world,
                        &mut physics,
                        &mut bindings,
                        &mut diagnostics,
                        &entities,
                        &composed,
                    );
                    continue;
                }
                let requested_count = entities.len();
                let mut members = Vec::with_capacity(entities.len());
                let mut invalid = false;
                for entity in entities {
                    if world.get::<RigidBody>(entity).is_some()
                        || bindings.bodies.contains_key(&entity)
                    {
                        issue(
                            &mut diagnostics,
                            Some(entity),
                            AssemblyIssue::RigidBodyOwned,
                        );
                        invalid = true;
                        continue;
                    }
                    let Some(member) = world.get::<AssemblyBody>(entity).copied() else {
                        issue(
                            &mut diagnostics,
                            Some(entity),
                            AssemblyIssue::InvalidMembers,
                        );
                        invalid = true;
                        continue;
                    };
                    if bindings
                        .bodies
                        .values()
                        .any(|body| body.handle == member.handle)
                    {
                        issue(
                            &mut diagnostics,
                            Some(entity),
                            AssemblyIssue::OwnershipConflict,
                        );
                        invalid = true;
                        continue;
                    }
                    if assemblies.0.contains_key(&body_key(member.handle))
                        || assemblies
                            .0
                            .values()
                            .any(|assembly| assembly.members.iter().any(|(e, _)| *e == entity))
                    {
                        issue(
                            &mut diagnostics,
                            Some(entity),
                            AssemblyIssue::AlreadyManaged,
                        );
                        invalid = true;
                        continue;
                    }
                    members.push((entity, member.handle));
                }
                if invalid || members.len() != requested_count {
                    continue;
                }
                members
                    .sort_by_key(|(entity, handle)| (handle.index(), handle.generation(), *entity));
                if members.windows(2).any(|pair| pair[0].1 == pair[1].1) {
                    issue(&mut diagnostics, None, AssemblyIssue::InvalidMembers);
                    continue;
                }
                let handles: Vec<_> = members.iter().map(|(_, handle)| *handle).collect();
                if let Some(failure) = rigid::joint_policy(&physics, &handles) {
                    issue(&mut diagnostics, None, failure);
                    continue;
                }
                match physics.merge_assembly(&handles) {
                    Ok(proxy) => {
                        let canonical_entity = members
                            .iter()
                            .map(|(entity, _)| *entity)
                            .min()
                            .expect("validated nonempty assembly");
                        for (entity, _) in &members {
                            if let Some(mut member) = world.get_mut::<AssemblyBody>(*entity) {
                                member.handle = proxy;
                            }
                            bindings.assembly_bodies.insert(*entity, proxy);
                        }
                        bindings
                            .assembly_entities
                            .insert(body_key(proxy), canonical_entity);
                        assemblies.0.insert(
                            body_key(proxy),
                            ManagedAssembly {
                                proxy,
                                members,
                                canonical_entity,
                            },
                        );
                    }
                    Err(error) => {
                        issue(&mut diagnostics, None, AssemblyIssue::MergeRejected(error))
                    }
                }
            }
            AssemblyRequestResult::Split(entity) => {
                if bindings
                    .body(entity)
                    .is_some_and(|proxy| pending_split(world, proxy))
                {
                    issue(&mut diagnostics, Some(entity), AssemblyIssue::OwnershipLost);
                    continue;
                }
                if rigid::contains(world, entity) {
                    rigid::split(world, &mut physics, &mut bindings, &mut diagnostics, entity);
                    continue;
                }
                let Some(proxy) = bindings.assembly_bodies.get(&entity).copied() else {
                    issue(&mut diagnostics, Some(entity), AssemblyIssue::NotMerged);
                    continue;
                };
                if let Err(error) =
                    split_managed(world, &mut physics, &mut bindings, &mut assemblies, proxy)
                {
                    issue(
                        &mut diagnostics,
                        Some(entity),
                        AssemblyIssue::SplitRejected(error),
                    );
                }
            }
        }
    }

    sync_unmerged_aliases(
        world,
        &physics,
        &mut bindings,
        &assemblies,
        &mut diagnostics,
    );
    world.insert_resource(physics);
    world.insert_resource(bindings);
    world.insert_resource(assemblies);
    world.insert_resource(diagnostics);
}

fn sync_unmerged_aliases(
    world: &mut World,
    physics: &PhysicsWorldResource,
    bindings: &mut PhysicsBindings,
    assemblies: &ManagedAssemblies,
    diagnostics: &mut AssemblyDiagnostics,
) {
    let query = world.query::<(Entity, &AssemblyBody)>();
    let mut authored: Vec<_> = query
        .iter(world)
        .map(|(entity, body)| (entity, body.handle))
        .collect();
    authored.sort_by_key(|(entity, _)| *entity);
    let merged_entities: BTreeSet<_> = assemblies
        .0
        .values()
        .flat_map(|assembly| assembly.members.iter().map(|(entity, _)| *entity))
        .collect();
    let proxy_keys: BTreeSet<_> = assemblies.0.keys().copied().collect();
    bindings
        .assembly_bodies
        .retain(|entity, _| merged_entities.contains(entity));
    bindings
        .assembly_entities
        .retain(|key, _| proxy_keys.contains(key));

    let mut seen_handles = BTreeMap::new();
    for (entity, handle) in authored {
        if merged_entities.contains(&entity) {
            continue;
        }
        if world.get::<RigidBody>(entity).is_some() || bindings.bodies.contains_key(&entity) {
            issue(diagnostics, Some(entity), AssemblyIssue::RigidBodyOwned);
            continue;
        }
        if !physics.bodies.contains(handle) {
            issue(diagnostics, Some(entity), AssemblyIssue::InvalidMembers);
            continue;
        }
        if seen_handles.insert(body_key(handle), entity).is_some()
            || bindings
                .entities
                .get(&body_key(handle))
                .is_some_and(|mapped| *mapped != entity)
        {
            issue(diagnostics, Some(entity), AssemblyIssue::AlreadyManaged);
            continue;
        }
        bindings.assembly_bodies.insert(entity, handle);
        bindings.assembly_entities.insert(body_key(handle), entity);
    }
}

fn split_managed(
    world: &mut World,
    physics: &mut PhysicsWorldResource,
    bindings: &mut PhysicsBindings,
    assemblies: &mut ManagedAssemblies,
    proxy: BodyHandle,
) -> Result<(), AssemblyWorldError> {
    let Some(assembly) = assemblies.0.get(&body_key(proxy)).cloned() else {
        return Err(AssemblyWorldError::NotMerged);
    };
    let handles = physics.split_assembly(proxy)?;
    forget_managed(bindings, assemblies, &assembly);
    for ((entity, original), handle) in assembly.members.iter().zip(handles) {
        if world.get::<AssemblyBody>(*entity).is_some() {
            if let Some(mut member) = world.get_mut::<AssemblyBody>(*entity) {
                member.handle = handle;
            }
            bindings.assembly_bodies.insert(*entity, handle);
            bindings.assembly_entities.insert(body_key(handle), *entity);
        } else {
            // Entity is gone or explicitly detached; the core body remains
            // world-owned and intentionally has no ECS alias.
            let _ = original;
        }
    }
    Ok(())
}

fn apply_managed_break_report(
    world: &mut World,
    physics: &PhysicsWorldResource,
    bindings: &mut PhysicsBindings,
    assemblies: &mut ManagedAssemblies,
    report: &prism_physics_core::AssemblySplitReport,
    diagnostics: &mut AssemblyDiagnostics,
) -> BreakReportOutcome {
    let key = body_key(report.proxy);
    let Some(assembly) = assemblies.0.get(&key).cloned() else {
        return BreakReportOutcome::Unowned;
    };
    let valid = assembly.proxy == report.proxy
        && !physics.bodies.contains(report.proxy)
        && assembly.members.len() == report.members.len()
        && assembly
            .members
            .iter()
            .zip(&report.members)
            .all(|((_, original), remap)| *original == remap.original)
        && report
            .members
            .iter()
            .all(|remap| physics.bodies.contains(remap.current))
        && report
            .members
            .iter()
            .map(|remap| body_key(remap.current))
            .collect::<BTreeSet<_>>()
            .len()
            == report.members.len()
        && remap_targets_available(
            bindings,
            report,
            &assembly
                .members
                .iter()
                .map(|(entity, _)| *entity)
                .collect::<Vec<_>>(),
        );
    if !valid {
        issue(diagnostics, None, AssemblyIssue::OwnershipLost);
        return BreakReportOutcome::Retry;
    }

    let canonical = assembly.canonical_entity;
    bindings.assembly_entities.remove(&key);
    bindings.retired.insert(key, canonical);
    assemblies.0.remove(&key);
    for ((entity, _), remap) in assembly.members.iter().zip(&report.members) {
        // A detach, despawn or explicit replacement between Step and report
        // consumption is not permission to overwrite new authoring.
        let still_owned = world
            .get::<AssemblyBody>(*entity)
            .is_some_and(|member| member.handle == report.proxy)
            && world.get::<RigidBody>(*entity).is_none()
            && !bindings.bodies.contains_key(entity);
        if still_owned {
            let mut member = world.get_mut::<AssemblyBody>(*entity).unwrap();
            member.handle = remap.current;
            bindings.assembly_bodies.insert(*entity, remap.current);
            bindings
                .assembly_entities
                .insert(body_key(remap.current), *entity);
        } else {
            bindings.assembly_bodies.remove(entity);
        }
    }
    BreakReportOutcome::Applied
}

fn forget_managed(
    bindings: &mut PhysicsBindings,
    assemblies: &mut ManagedAssemblies,
    assembly: &ManagedAssembly,
) {
    assemblies.0.remove(&body_key(assembly.proxy));
    bindings.assembly_entities.remove(&body_key(assembly.proxy));
    for (entity, _) in &assembly.members {
        bindings.assembly_bodies.remove(entity);
    }
    let _ = assembly.canonical_entity;
}
