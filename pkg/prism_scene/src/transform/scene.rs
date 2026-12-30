//! Scene transforms coupled to the spatial index.
//!
//! [`SceneTransforms`] owns one [`TransformHierarchy`], one cache entry per
//! indexed instance, and the [`SpatialIndex`] those instances live in. A frame
//! ([`SceneTransforms::apply`]) does four things in one `&mut self` call:
//!
//! 1. composes the dirty transform closure (`Dirty` and `Work` budgets);
//! 2. maps each recomposed *indexed* instance box through its new world
//!    transform, counting the mapping as [`BOUNDS_WORK`] on top of the transform
//!    work;
//! 3. validates the index batch against [`TransformBudget::max_index_updates`]
//!    and the combined work against [`TransformBudget::max_work`];
//! 4. prepares and commits the index batch, then publishes the world transforms.
//!
//! # Why there is no index/transform window
//!
//! The index batch is committed *before* the world transforms are published, and
//! both mutations happen inside one `&mut self` call. Queries take `&mut self`
//! too ([`SceneTransforms::query_aabb`]), so no observer can run between the two
//! steps: a caller either sees the previous frame (old transforms, old bounds) or
//! the new one (new transforms, new bounds), never a mix. A frame rejected at any
//! budget check returns without touching either side — the cache, the world
//! transforms and the index version are all still the previous frame's.
//!
//! # Determinism
//!
//! The change set is built by walking the closure in pre-order, the batch is
//! committed through the index's own deterministic `prepare_update`, and
//! composition is fixed point, so the same locals replayed twice produce the same
//! [`FrameReport`] and the same world transforms bit for bit.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use prism_ecs::entity::Entity;

use super::affine::Affine3;
use super::hierarchy::{HierarchyNode, TransformHierarchy};
use super::{check_budget, TransformBudget, TransformBudgetScope, TransformError, BOUNDS_WORK};
use crate::identity::LocalEntityId;
use crate::spatial_index::{
    Aabb3, IndexChange, IndexVersion, InstanceEntry, InstanceRef, SlotPath, SpatialIndex,
    SpatialIndexLimits,
};

/// The static description of one indexed instance.
///
/// `local` must name a node of the hierarchy the scene is built over; `bounds` is
/// in the *local* space of that node, and the world box is
/// `world_transform_of(local)` applied to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneInstanceBounds {
    /// The instance root's local id, which must be the node's `local`.
    pub local: LocalEntityId,
    /// Scene path of the instance; [`SlotPath::root`] for a flat instance.
    pub path: SlotPath,
    /// Live entity that owns the instance.
    pub entity: Entity,
    /// Bounds in the node's local space, in millimetres.
    pub bounds: Aabb3,
}

/// What one [`SceneTransforms::apply`] frame did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameReport {
    /// How many nodes were marked dirty.
    pub requested: usize,
    /// The recomposed instances that the index tracks, in pre-order.
    pub recomputed: Vec<LocalEntityId>,
    /// How many of those had a world box different from the cached one.
    pub moved: usize,
    /// Work spent composing world transforms;
    /// [`VISIT_WORK`](crate::transform::VISIT_WORK) +
    /// [`COMPOSE_WORK`](crate::transform::COMPOSE_WORK) per recomposed hierarchy
    /// node.
    pub transform_work: usize,
    /// Work spent mapping boxes; [`BOUNDS_WORK`] per recomposed indexed instance.
    pub bounds_work: usize,
    /// Total work, `transform_work + bounds_work`.
    pub work: usize,
    /// Deepest depth among the recomposed nodes.
    pub max_depth: u32,
    /// Number of index bounds replacements committed.
    pub index_updates: usize,
    /// Work the index itself reports for the batch.
    pub index_work: usize,
    /// The index version after the frame.
    pub index_version: IndexVersion,
}

/// The per-instance state the scene keeps beside the index.
#[derive(Clone, Debug)]
struct InstanceSlot {
    reference: InstanceRef,
    local_bounds: Aabb3,
    world_bounds: Aabb3,
}

/// A scene's transform tree plus the spatial index over its instances.
#[derive(Debug)]
pub struct SceneTransforms {
    hierarchy: TransformHierarchy,
    instances: BTreeMap<LocalEntityId, InstanceSlot>,
    index: SpatialIndex,
    limits: SpatialIndexLimits,
}

impl SceneTransforms {
    /// Builds the hierarchy, composes every world transform once and builds the
    /// index over the world boxes.
    ///
    /// # Errors
    ///
    /// Returns a [`TransformError`] when the hierarchy is invalid
    /// ([`TransformError::DuplicateLocal`], [`TransformError::MissingParent`],
    /// [`TransformError::Cycle`]), an instance names an unknown node
    /// ([`TransformError::UnknownInstance`]) or repeats a local id
    /// ([`TransformError::DuplicateInstance`]), a box mapping leaves the
    /// representable range ([`TransformError::ArithmeticOverflow`]), or the index
    /// build is refused ([`TransformError::Index`]).
    pub fn new(
        nodes: impl IntoIterator<Item = HierarchyNode>,
        instances: impl IntoIterator<Item = SceneInstanceBounds>,
        limits: SpatialIndexLimits,
    ) -> Result<Self, TransformError> {
        let hierarchy = TransformHierarchy::new(nodes)?;
        let mut instances: Vec<SceneInstanceBounds> = instances.into_iter().collect();
        instances.sort_by_key(|instance| instance.local);
        if let Some(pair) = instances
            .windows(2)
            .find(|pair| pair[0].local == pair[1].local)
        {
            return Err(TransformError::DuplicateInstance(pair[0].local));
        }

        let mut entries = Vec::with_capacity(instances.len());
        for instance in &instances {
            let world = match hierarchy.world_transform_of(instance.local) {
                Ok(world) => world,
                Err(TransformError::UnknownLocal(local)) => {
                    return Err(TransformError::UnknownInstance(local));
                }
                Err(error) => return Err(error),
            };
            let bounds = world
                .transform_aabb(&instance.bounds)
                .ok_or(TransformError::ArithmeticOverflow)?;
            entries.push(InstanceEntry {
                path: instance.path.clone(),
                local: instance.local,
                entity: instance.entity,
                bounds,
            });
        }
        let index = SpatialIndex::build(limits, entries)?;

        let mut slots = BTreeMap::new();
        for instance in &instances {
            let reference = index
                .reference_of(&instance.path, instance.local, instance.entity)
                .ok_or(TransformError::MissingIndexInstance {
                    local: instance.local,
                })?;
            slots.insert(
                instance.local,
                InstanceSlot {
                    reference,
                    local_bounds: instance.bounds,
                    world_bounds: index.bounds_of(reference).ok_or(
                        TransformError::MissingIndexInstance {
                            local: instance.local,
                        },
                    )?,
                },
            );
        }

        Ok(Self {
            hierarchy,
            instances: slots,
            index,
            limits,
        })
    }

    /// The transform hierarchy.
    #[must_use]
    pub fn hierarchy(&self) -> &TransformHierarchy {
        &self.hierarchy
    }

    /// The spatial index.
    #[must_use]
    pub fn index(&self) -> &SpatialIndex {
        &self.index
    }

    /// How many instances the index tracks.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    /// How many nodes carry an unpublished local change.
    #[must_use]
    pub fn dirty_count(&self) -> usize {
        self.hierarchy.dirty_count()
    }

    /// The current index version.
    #[must_use]
    pub fn index_version(&self) -> IndexVersion {
        self.index.version()
    }

    /// The cached world box of one indexed instance.
    #[must_use]
    pub fn bounds_of(&self, local: LocalEntityId) -> Option<Aabb3> {
        self.instances.get(&local).map(|slot| slot.world_bounds)
    }

    /// The published world transform of one node.
    ///
    /// # Errors
    ///
    /// Mirrors [`TransformHierarchy::world_transform_of`].
    pub fn world_transform_of(&self, local: LocalEntityId) -> Result<Affine3, TransformError> {
        self.hierarchy.world_transform_of(local)
    }

    /// Marks a node's subtree dirty, as [`TransformHierarchy::mark_dirty`].
    ///
    /// # Errors
    ///
    /// Returns [`TransformError::UnknownLocal`] for an unknown id.
    pub fn mark_dirty(&mut self, local: LocalEntityId) -> Result<bool, TransformError> {
        self.hierarchy.mark_dirty(local)
    }

    /// Stores a local transform and marks its subtree dirty.
    ///
    /// # Errors
    ///
    /// Returns [`TransformError::UnknownLocal`] for an unknown id.
    pub fn set_local_transform(
        &mut self,
        local: LocalEntityId,
        transform: Affine3,
    ) -> Result<bool, TransformError> {
        self.hierarchy.set_local_transform(local, transform)
    }

    /// Recomputes the dirty closure and keeps the index in step.
    ///
    /// A successful frame rewrites exactly the world transforms in
    /// [`FrameReport::recomputed`] and exactly the index boxes in
    /// [`FrameReport::index_updates`]; a rejected frame rewrites nothing.
    ///
    /// # Errors
    ///
    /// Returns [`TransformError::Budget`] (dirty, work or index updates),
    /// [`TransformError::ArithmeticOverflow`] when a composition or box mapping
    /// leaves the representable range, and [`TransformError::Index`] when the
    /// index refuses the batch.
    pub fn apply(&mut self, budget: &TransformBudget) -> Result<FrameReport, TransformError> {
        let prepared = self.hierarchy.prepare_worlds(budget)?;

        let mut staged: Vec<(LocalEntityId, Aabb3)> = Vec::new();
        let mut recomputed = Vec::with_capacity(prepared.locals.len());
        let mut indexed_recomputed = 0usize;
        for (local, world) in prepared.locals.iter().zip(prepared.worlds.iter()) {
            let Some(slot) = self.instances.get(local) else {
                continue;
            };
            indexed_recomputed += 1;
            recomputed.push(*local);
            let bounds = world
                .transform_aabb(&slot.local_bounds)
                .ok_or(TransformError::ArithmeticOverflow)?;
            if bounds != slot.world_bounds {
                staged.push((*local, bounds));
            }
        }

        let bounds_work = indexed_recomputed
            .checked_mul(BOUNDS_WORK)
            .ok_or(TransformError::ArithmeticOverflow)?;
        let work = prepared
            .work
            .checked_add(bounds_work)
            .ok_or(TransformError::ArithmeticOverflow)?;
        check_budget(TransformBudgetScope::Work, budget.max_work, work)?;
        check_budget(
            TransformBudgetScope::IndexUpdates,
            budget.max_index_updates,
            staged.len(),
        )?;

        let mut changes = Vec::with_capacity(staged.len());
        for (local, bounds) in &staged {
            let slot = self
                .instances
                .get(local)
                .ok_or(TransformError::MissingIndexInstance { local: *local })?;
            changes.push(IndexChange::SetBounds {
                instance: slot.reference,
                bounds: *bounds,
            });
        }

        // Index first, worlds second: both inside this `&mut self`, and queries
        // need `&mut self` too, so the two steps are atomic to any observer.
        let update = self.index.prepare_update(&changes)?;
        let report = self.index.commit_update(update)?;
        self.hierarchy.commit_worlds(&prepared);
        for (local, bounds) in staged {
            if let Some(slot) = self.instances.get_mut(&local) {
                slot.world_bounds = bounds;
            }
        }

        Ok(FrameReport {
            requested: prepared.closure.requested,
            moved: changes.len(),
            recomputed,
            transform_work: prepared.work,
            bounds_work,
            work,
            max_depth: prepared.closure.max_depth,
            index_updates: report.bounds_updates,
            index_work: report.work,
            index_version: report.version,
        })
    }

    /// Queries the index for instances whose box intersects `bounds`.
    ///
    /// # Errors
    ///
    /// Returns [`TransformError::Index`] when the index refuses the query.
    pub fn query_aabb(&mut self, bounds: &Aabb3) -> Result<&[InstanceRef], TransformError> {
        Ok(self.index.query_aabb(bounds)?)
    }

    /// Queries the index against an expected version, refusing a stale one.
    ///
    /// # Errors
    ///
    /// Returns [`TransformError::Index`] when the index refuses the query,
    /// including [`crate::spatial_index::SpatialIndexError::Stale`].
    pub fn query_aabb_at(
        &mut self,
        version: IndexVersion,
        bounds: &Aabb3,
    ) -> Result<&[InstanceRef], TransformError> {
        Ok(self.index.query_aabb_at(version, bounds)?)
    }

    /// The index build limits this scene was created with.
    #[must_use]
    pub fn limits(&self) -> SpatialIndexLimits {
        self.limits
    }
}
