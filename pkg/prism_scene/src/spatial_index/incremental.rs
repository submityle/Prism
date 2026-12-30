//! Incremental maintenance for a [`SpatialIndex`].
//!
//! The whole-tree entry points ([`SpatialIndex::build`],
//! [`SpatialIndex::refresh`]) answer "the world moved, rebuild everything". This
//! module answers "one entity moved, touch `O(depth)` nodes":
//!
//! - [`IndexChange`] names one of the three mutations an index can absorb:
//!   insert an instance, remove an instance, replace an instance's bounds (a
//!   move, a resize, or both).
//! - [`SpatialIndex::prepare_update`] is the read-only gate. It validates the
//!   whole batch, counts the work it may spend and refuses an over-budget batch
//!   without touching the index, which is what makes
//!   [`SpatialIndex::apply_changes`] zero-change on failure.
//! - [`SpatialIndex::commit_update`] applies a prepared batch in the given
//!   order. It also rejects a prepared batch whose index version has moved on,
//!   so a plan can never be committed against a state it was not validated for.
//!
//! # Algorithm
//!
//! Insertion descends from the root, at every branch choosing the child whose
//! box grows least (measured as the change in summed extent, so an instance that
//! already fits inside a child leaves it untouched). A leaf with room takes the
//! slot inline; a full leaf splits its `LEAF_CAPACITY + 1` slots on the widest
//! centroid axis and becomes a branch over two leaves. Removal deletes the slot
//! from its leaf and prunes a leaf that became empty: the parent adopts the
//! sibling's content, and both nodes go on the free list for the next split.
//! Every mutation then refits the touched path to the root and stops early as
//! soon as a node's bounds and height are unchanged.
//!
//! # Equivalence
//!
//! An incrementally maintained index is *not* bitwise identical to a rebuild —
//! the split order differs, so the trees differ in shape. The invariant that
//! does hold is observational: the same `(scene path, local id, entity)` triples
//! with the same bounds, hence the same query answers.
//! [`SpatialIndex::same_contents`] asserts exactly that, and
//! [`SpatialIndex::check_invariants`] asserts the structure stayed a well-formed
//! hierarchy, so a test can prove both halves separately.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use super::{
    effective_instance_limit, payload_bounds, spread_axis, Aabb3, BvhNode, IndexVersion,
    IndexedInstance, InstanceEntry, InstanceRef, LocalEntityId, NodeKind, SlotPath, SpatialIndex,
    SpatialIndexError, NO_NODE, TOMBSTONE,
};

/// One maintenance operation applied to a [`SpatialIndex`].
///
/// A batch may mix the three kinds freely; the only ordering rule is that an
/// instance must exist before a batch asks to remove it or to change its bounds.
/// Inserting an instance and changing its bounds in the *same* batch is not
/// supported — supply the final bounds in the [`IndexChange::Insert`] instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IndexChange {
    /// Add one instance; its scene path is appended to the path table when it is
    /// new.
    Insert(InstanceEntry),
    /// Drop one instance and release its slot.
    Remove(InstanceRef),
    /// Replace the world bounds of one instance: a move, a resize, or both.
    SetBounds {
        /// The instance whose bounds changed.
        instance: InstanceRef,
        /// The new world bounds in millimetres.
        bounds: Aabb3,
    },
}

/// The read-only admission decision for one batch.
///
/// [`SpatialIndex::prepare_update`] produces it without mutating the index, so a
/// caller can log or assert on the projected cost before committing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UpdatePlan {
    /// Number of changes in the batch.
    pub changes: usize,
    /// Number of [`IndexChange::Insert`] changes.
    pub inserts: usize,
    /// Number of [`IndexChange::Remove`] changes.
    pub removes: usize,
    /// Number of [`IndexChange::SetBounds`] changes.
    pub bounds_updates: usize,
    /// Instance count after the batch.
    pub final_instances: usize,
    /// `BVH` nodes the batch may need beyond the free list.
    pub nodes_needed: usize,
    /// Worst-case work the batch may spend, on the same scale as
    /// [`crate::spatial_index::BuildReport::work`].
    pub work_bound: usize,
}

/// The outcome of one committed batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UpdateReport {
    /// Number of changes applied.
    pub changes: usize,
    /// Number of insertions applied.
    pub inserts: usize,
    /// Number of removals applied.
    pub removes: usize,
    /// Number of bounds replacements applied.
    pub bounds_updates: usize,
    /// Work actually spent: nodes visited plus slots read, written or freed.
    pub work: usize,
    /// Live node count after the batch.
    pub nodes: usize,
    /// Tree depth in nodes after the batch.
    pub depth: usize,
    /// Version the index holds after the batch.
    pub version: IndexVersion,
}

/// A batch validated against one index version, ready to commit.
///
/// It is only constructible through [`SpatialIndex::prepare_update`], which is
/// what makes [`SpatialIndex::commit_update`] infallible apart from the stale
/// check: every rejection already happened, so the index either absorbs the
/// whole batch or is untouched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedUpdate {
    changes: Vec<IndexChange>,
    plan: UpdatePlan,
    version: IndexVersion,
}

impl PreparedUpdate {
    /// The admission decision this batch was validated with.
    #[must_use]
    pub fn plan(&self) -> UpdatePlan {
        self.plan
    }

    /// The index version the batch was validated against.
    #[must_use]
    pub fn version(&self) -> IndexVersion {
        self.version
    }

    /// Number of changes in the batch.
    #[must_use]
    pub fn len(&self) -> usize {
        self.changes.len()
    }

    /// Whether the batch holds no change.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.changes.is_empty()
    }
}

/// A structural inconsistency found by [`SpatialIndex::check_invariants`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvariantError {
    /// A leaf payload names a slot outside the entry array, names it twice, or
    /// leaves a slot unowned.
    LeafPayload,
    /// A node's bounds are not the exact union of what it covers.
    Bounds {
        /// Offending node index.
        node: u32,
    },
    /// A node's height is not one above its tallest child, or a leaf is not
    /// height one.
    Height {
        /// Offending node index.
        node: u32,
    },
    /// An entry slot is not owned by the leaf that names it.
    Owner {
        /// Offending entry slot.
        slot: u32,
    },
    /// A child does not point back at its parent.
    Parent {
        /// Offending node index.
        node: u32,
    },
    /// A live node is unreachable from the root, or reachable twice.
    Unreachable {
        /// Offending node index.
        node: u32,
    },
    /// The canonical table and the entry array disagree.
    Canonical,
}

impl SpatialIndex {
    /// Validates `changes` against the index without mutating it.
    ///
    /// Every rejection is decided here: unknown instances, a duplicate instance,
    /// and the instance, node and work budgets. A batch that returns `Ok` is
    /// guaranteed to commit.
    ///
    /// # Errors
    ///
    /// [`SpatialIndexError::UnknownInstance`] when a removal or a bounds change
    /// names an instance the index does not hold (or one this batch already
    /// removed), [`SpatialIndexError::DuplicateInstance`] when two changes name
    /// one `(scene path, local id)`, and the budget errors when the projected
    /// cost exceeds [`super::SpatialIndexLimits`].
    pub fn prepare_update(
        &self,
        changes: &[IndexChange],
    ) -> Result<PreparedUpdate, SpatialIndexError> {
        let plan = self.plan_update(changes)?;
        Ok(PreparedUpdate {
            changes: changes.to_vec(),
            plan,
            version: self.version(),
        })
    }

    /// Applies `changes` in order, or leaves the index untouched.
    ///
    /// The batch is validated as a whole before the first mutation, so a failure
    /// changes neither the instances nor the version.
    ///
    /// # Errors
    ///
    /// Every error of [`SpatialIndex::prepare_update`].
    pub fn apply_changes(
        &mut self,
        changes: &[IndexChange],
    ) -> Result<UpdateReport, SpatialIndexError> {
        let prepared = self.prepare_update(changes)?;
        self.commit_update(prepared)
    }

    /// Applies one change.
    ///
    /// # Errors
    ///
    /// Every error of [`SpatialIndex::apply_changes`].
    pub fn apply_change(&mut self, change: IndexChange) -> Result<UpdateReport, SpatialIndexError> {
        let prepared = self.prepare_update(core::slice::from_ref(&change))?;
        self.commit_update(prepared)
    }

    /// Commits a batch that [`SpatialIndex::prepare_update`] validated.
    ///
    /// # Errors
    ///
    /// [`SpatialIndexError::Stale`] when the index moved past the version the
    /// batch was prepared against.
    pub fn commit_update(
        &mut self,
        prepared: PreparedUpdate,
    ) -> Result<UpdateReport, SpatialIndexError> {
        self.check_version(prepared.version)?;
        let mut work = 0;
        let mut report = UpdateReport {
            changes: prepared.changes.len(),
            ..UpdateReport::default()
        };
        for change in &prepared.changes {
            match change {
                IndexChange::Insert(entry) => {
                    self.insert_entry(entry.clone(), &mut work);
                    report.inserts += 1;
                }
                IndexChange::Remove(instance) => {
                    self.remove_instance(*instance, &mut work)?;
                    report.removes += 1;
                }
                IndexChange::SetBounds { instance, bounds } => {
                    self.set_bounds(*instance, *bounds, &mut work)?;
                    report.bounds_updates += 1;
                }
            }
        }
        if !prepared.changes.is_empty() {
            self.bump_version();
        }
        report.work = work;
        report.nodes = self.node_count();
        report.depth = self.depth();
        report.version = self.version();
        Ok(report)
    }

    /// Checks that the tree is a well-formed hierarchy over the entry array.
    ///
    /// The post-condition of both build and incremental maintenance: every live
    /// node is reachable exactly once, branch bounds are the exact union of their
    /// children, leaf bounds are the exact union of their payload, heights are
    /// consistent, every entry slot is owned by exactly one leaf, and the
    /// canonical table maps every entry back to itself.
    ///
    /// # Errors
    ///
    /// The first [`InvariantError`] found.
    pub fn check_invariants(&self) -> Result<(), InvariantError> {
        let data = &self.data;
        if data.entries.is_empty() {
            if data.nodes.is_empty() && data.keys.is_empty() && data.owners.is_empty() {
                return Ok(());
            }
            return Err(InvariantError::Canonical);
        }
        let Some(root) = data.nodes.first() else {
            return Err(InvariantError::Canonical);
        };
        if data.parents.first().copied() != Some(NO_NODE) || root.height == 0 {
            return Err(InvariantError::Unreachable { node: 0 });
        }
        let mut visited = alloc::vec![false; data.nodes.len()];
        let mut seen_slots = alloc::vec![false; data.entries.len()];
        let mut stack = alloc::vec![0_u32];
        let mut live = 0_usize;
        while let Some(index) = stack.pop() {
            let Some(node) = data.nodes.get(index as usize).copied() else {
                return Err(InvariantError::Unreachable { node: index });
            };
            let Some(flag) = visited.get_mut(index as usize) else {
                return Err(InvariantError::Unreachable { node: index });
            };
            if *flag || node.height == 0 {
                return Err(InvariantError::Unreachable { node: index });
            }
            *flag = true;
            live += 1;
            match node.kind {
                NodeKind::Leaf { .. } => {
                    let payload = node.kind.payload();
                    if payload.is_empty() {
                        return Err(InvariantError::LeafPayload);
                    }
                    let mut union: Option<Aabb3> = None;
                    for &slot in payload {
                        let Some(entry) = data.entries.get(slot as usize) else {
                            return Err(InvariantError::LeafPayload);
                        };
                        let Some(seen) = seen_slots.get_mut(slot as usize) else {
                            return Err(InvariantError::LeafPayload);
                        };
                        if *seen {
                            return Err(InvariantError::LeafPayload);
                        }
                        *seen = true;
                        if data.owners.get(slot as usize).copied() != Some(index) {
                            return Err(InvariantError::Owner { slot });
                        }
                        union = Some(match union {
                            Some(current) => current.union(&entry.bounds),
                            None => entry.bounds,
                        });
                    }
                    if union != Some(node.bounds) {
                        return Err(InvariantError::Bounds { node: index });
                    }
                    if node.height != 1 {
                        return Err(InvariantError::Height { node: index });
                    }
                }
                NodeKind::Branch { left, right } => {
                    let (Some(left_node), Some(right_node)) = (
                        data.nodes.get(left as usize).copied(),
                        data.nodes.get(right as usize).copied(),
                    ) else {
                        return Err(InvariantError::Unreachable { node: index });
                    };
                    let union = left_node.bounds.union(&right_node.bounds);
                    if union != node.bounds {
                        return Err(InvariantError::Bounds { node: index });
                    }
                    let height = left_node.height.max(right_node.height).saturating_add(1);
                    if node.height != height {
                        return Err(InvariantError::Height { node: index });
                    }
                    if data.parents.get(left as usize).copied() != Some(index) {
                        return Err(InvariantError::Parent { node: left });
                    }
                    if data.parents.get(right as usize).copied() != Some(index) {
                        return Err(InvariantError::Parent { node: right });
                    }
                    stack.push(right);
                    stack.push(left);
                }
            }
        }
        if live != data.live_nodes() {
            return Err(InvariantError::Unreachable { node: 0 });
        }
        if seen_slots.iter().any(|seen| !seen) {
            return Err(InvariantError::LeafPayload);
        }
        if data.keys.len() != data.entries.len() {
            return Err(InvariantError::Canonical);
        }
        for (&(path, local), &(entity, slot)) in &data.keys {
            let Some(entry) = data.entries.get(slot as usize) else {
                return Err(InvariantError::Canonical);
            };
            let reference = entry.reference;
            if reference.path_index() != path
                || reference.local() != local
                || reference.entity() != entity
            {
                return Err(InvariantError::Canonical);
            }
        }
        Ok(())
    }

    fn plan_update(&self, changes: &[IndexChange]) -> Result<UpdatePlan, SpatialIndexError> {
        let mut plan = UpdatePlan {
            changes: changes.len(),
            ..UpdatePlan::default()
        };
        let mut live = self.len();
        let mut pending: BTreeSet<(SlotPath, LocalEntityId)> = BTreeSet::new();
        let mut released: BTreeSet<(SlotPath, LocalEntityId)> = BTreeSet::new();
        let mut removed: BTreeSet<InstanceRef> = BTreeSet::new();
        for change in changes {
            match change {
                IndexChange::Insert(entry) => {
                    let key = (entry.path.clone(), entry.local);
                    let taken = match self.data.path_slots.get(&entry.path) {
                        Some(&path) => {
                            !released.contains(&key)
                                && self.data.keys.contains_key(&(path, entry.local))
                        }
                        None => false,
                    };
                    if taken || pending.contains(&key) {
                        return Err(SpatialIndexError::DuplicateInstance {
                            path: entry.path.clone(),
                            local: entry.local,
                        });
                    }
                    pending.insert(key);
                    plan.inserts += 1;
                    live += 1;
                }
                IndexChange::Remove(instance) => {
                    self.require_live(*instance, &removed)?;
                    if let Some(path) = self.data.paths.get(instance.path_index() as usize) {
                        released.insert((path.clone(), instance.local()));
                    }
                    removed.insert(*instance);
                    plan.removes += 1;
                    live = live.saturating_sub(1);
                }
                IndexChange::SetBounds { instance, .. } => {
                    self.require_live(*instance, &removed)?;
                    plan.bounds_updates += 1;
                }
            }
        }
        plan.final_instances = live;
        let instance_limit = effective_instance_limit(&self.limits);
        if live > instance_limit {
            return Err(SpatialIndexError::InstanceBudget {
                limit: instance_limit,
                count: live,
            });
        }
        let worst_depth = self
            .depth()
            .saturating_add(ceil_log2(plan.inserts.saturating_add(1)))
            .saturating_add(1);
        plan.nodes_needed = plan
            .inserts
            .saturating_mul(2)
            .saturating_sub(self.data.spare_nodes.len());
        let nodes = self.node_count().saturating_add(plan.nodes_needed);
        if nodes > self.limits.max_nodes {
            return Err(SpatialIndexError::NodeBudget {
                limit: self.limits.max_nodes,
                count: nodes,
            });
        }
        plan.work_bound = plan
            .inserts
            .saturating_add(plan.removes)
            .saturating_mul(worst_depth.saturating_mul(3).saturating_add(8))
            .saturating_add(
                plan.bounds_updates
                    .saturating_mul(worst_depth.saturating_add(2)),
            );
        if plan.work_bound > self.limits.max_build_work {
            return Err(SpatialIndexError::BuildWorkBudget {
                limit: self.limits.max_build_work,
                work: plan.work_bound,
            });
        }
        Ok(plan)
    }

    fn require_live(
        &self,
        instance: InstanceRef,
        removed: &BTreeSet<InstanceRef>,
    ) -> Result<(), SpatialIndexError> {
        if removed.contains(&instance) || self.data.slot_of_reference(instance).is_none() {
            return Err(SpatialIndexError::UnknownInstance { instance });
        }
        Ok(())
    }

    /// Appends one instance, splitting the least-enlarged leaf when it is full.
    fn insert_entry(&mut self, entry: InstanceEntry, work: &mut usize) {
        let path_index = match self.data.path_slots.get(&entry.path) {
            Some(&index) => index,
            None => {
                let index = self.data.paths.len() as u32;
                self.data.paths.push(entry.path.clone());
                self.data.path_slots.insert(entry.path.clone(), index);
                *work = work.saturating_add(1);
                index
            }
        };
        let reference = InstanceRef {
            path: path_index,
            local: entry.local,
            entity: entry.entity,
        };
        let slot = self.data.entries.len() as u32;
        self.data.entries.push(IndexedInstance {
            reference,
            bounds: entry.bounds,
        });
        self.data.owners.push(NO_NODE);
        self.data
            .keys
            .insert((path_index, entry.local), (entry.entity, slot));
        *work = work.saturating_add(1);
        if self.data.nodes.is_empty() {
            let mut slots = [0_u32; super::LEAF_CAPACITY];
            slots[0] = slot;
            self.data.nodes.push(BvhNode {
                bounds: entry.bounds,
                height: 1,
                kind: NodeKind::Leaf { slots, len: 1 },
            });
            self.data.parents.push(NO_NODE);
            self.data.owners[slot as usize] = 0;
            *work = work.saturating_add(1);
            return;
        }
        let leaf = self.descend(entry.bounds, work);
        self.place_in_leaf(leaf, slot, entry.bounds, work);
    }

    /// Walks down to the leaf that grows least for `bounds`.
    fn descend(&self, bounds: Aabb3, work: &mut usize) -> u32 {
        let mut current = 0_u32;
        loop {
            *work = work.saturating_add(1);
            let Some(node) = self.data.nodes.get(current as usize) else {
                return current;
            };
            let NodeKind::Branch { left, right } = node.kind else {
                return current;
            };
            let (Some(left_node), Some(right_node)) = (
                self.data.nodes.get(left as usize),
                self.data.nodes.get(right as usize),
            ) else {
                return current;
            };
            let left_cost = enlargement(&left_node.bounds, &bounds);
            let right_cost = enlargement(&right_node.bounds, &bounds);
            current = if right_cost < left_cost { right } else { left };
        }
    }

    /// Adds `slot` to `leaf`, splitting it when it is full.
    fn place_in_leaf(&mut self, leaf: u32, slot: u32, bounds: Aabb3, work: &mut usize) {
        let node = self.data.nodes[leaf as usize];
        let len = node.kind.payload().len();
        if len < super::LEAF_CAPACITY {
            let mut slots = node.kind.slot_array();
            slots[len] = slot;
            self.data.nodes[leaf as usize] = BvhNode {
                bounds: node.bounds.union(&bounds),
                height: 1,
                kind: NodeKind::Leaf {
                    slots,
                    len: (len + 1) as u32,
                },
            };
            self.data.owners[slot as usize] = leaf;
            *work = work.saturating_add(1);
        } else {
            let mut five = [0_u32; super::LEAF_CAPACITY + 1];
            let existing = node.kind.payload();
            five[..existing.len()].copy_from_slice(existing);
            five[super::LEAF_CAPACITY] = slot;
            *work = work.saturating_add(five.len());
            let axis = spread_axis(
                five.iter()
                    .map(|&candidate| self.data.entries[candidate as usize].bounds.centre()),
            );
            five.sort_unstable_by(|&left, &right| {
                let left_entry = self.data.entries[left as usize];
                let right_entry = self.data.entries[right as usize];
                left_entry.bounds.centre()[axis]
                    .cmp(&right_entry.bounds.centre()[axis])
                    .then_with(|| left_entry.reference.cmp(&right_entry.reference))
            });
            *work = work.saturating_add(ceil_log2(five.len()).saturating_add(five.len()));
            let mid = five.len() / 2;
            let left_node = self.alloc_leaf(&five[..mid], work);
            let right_node = self.alloc_leaf(&five[mid..], work);
            let left_bounds = self.data.nodes[left_node as usize].bounds;
            let right_bounds = self.data.nodes[right_node as usize].bounds;
            self.data.nodes[leaf as usize] = BvhNode {
                bounds: left_bounds.union(&right_bounds),
                height: 2,
                kind: NodeKind::Branch {
                    left: left_node,
                    right: right_node,
                },
            };
            self.data.parents[left_node as usize] = leaf;
            self.data.parents[right_node as usize] = leaf;
            for &candidate in &five[..mid] {
                self.data.owners[candidate as usize] = left_node;
            }
            for &candidate in &five[mid..] {
                self.data.owners[candidate as usize] = right_node;
            }
            *work = work.saturating_add(2);
        }
        let parent = self.data.parents[leaf as usize];
        self.refit_from(parent, work);
    }

    /// Moves a slot out of the entry array and prunes the leaf if it emptied.
    fn remove_instance(
        &mut self,
        reference: InstanceRef,
        work: &mut usize,
    ) -> Result<(), SpatialIndexError> {
        let slot =
            self.data
                .slot_of_reference(reference)
                .ok_or(SpatialIndexError::UnknownInstance {
                    instance: reference,
                })?;
        let leaf = self.data.owners[slot as usize];
        let node = self.data.nodes[leaf as usize];
        let len = node.kind.payload().len();
        let mut slots = node.kind.slot_array();
        let Some(position) = slots[..len].iter().position(|candidate| *candidate == slot) else {
            return Err(SpatialIndexError::UnknownInstance {
                instance: reference,
            });
        };
        for index in position..len.saturating_sub(1) {
            slots[index] = slots[index + 1];
        }
        slots[len.saturating_sub(1)] = 0;
        let remaining = len.saturating_sub(1);
        self.data.nodes[leaf as usize] = BvhNode {
            bounds: node.bounds,
            height: 1,
            kind: NodeKind::Leaf {
                slots,
                len: remaining as u32,
            },
        };
        *work = work.saturating_add(len);
        self.data
            .keys
            .remove(&(reference.path_index(), reference.local()));
        let last = self.data.entries.len().saturating_sub(1);
        self.data.entries.swap_remove(slot as usize);
        self.data.owners.swap_remove(slot as usize);
        *work = work.saturating_add(1);
        if slot as usize != last {
            let moved = self.data.entries[slot as usize].reference;
            self.data
                .keys
                .insert((moved.path_index(), moved.local()), (moved.entity(), slot));
            let moved_leaf = self.data.owners[slot as usize];
            let moved_node = self.data.nodes[moved_leaf as usize];
            let moved_len = moved_node.kind.payload().len();
            let mut moved_slots = moved_node.kind.slot_array();
            for candidate in moved_slots.iter_mut().take(moved_len) {
                if *candidate == last as u32 {
                    *candidate = slot;
                }
            }
            self.data.nodes[moved_leaf as usize] = BvhNode {
                bounds: moved_node.bounds,
                height: 1,
                kind: NodeKind::Leaf {
                    slots: moved_slots,
                    len: moved_len as u32,
                },
            };
            *work = work.saturating_add(moved_len.saturating_add(1));
        }
        if self.data.entries.is_empty() {
            self.data.clear();
            return Ok(());
        }
        if remaining == 0 {
            let start = self.prune_leaf(leaf, work);
            self.refit_from(start, work);
        } else {
            self.refit_from(leaf, work);
        }
        Ok(())
    }

    /// Makes `leaf`'s parent adopt the sibling's content, freeing both nodes.
    ///
    /// Returns the node whose ancestors now need a refit (the grandparent, or
    /// [`NO_NODE`] when the parent is the root).
    fn prune_leaf(&mut self, leaf: u32, work: &mut usize) -> u32 {
        let parent = self.data.parents[leaf as usize];
        if parent == NO_NODE {
            return NO_NODE;
        }
        let sibling = match self.data.nodes[parent as usize].kind {
            NodeKind::Branch { left, right } => {
                if left == leaf {
                    right
                } else {
                    left
                }
            }
            NodeKind::Leaf { .. } => return NO_NODE,
        };
        let sibling_node = self.data.nodes[sibling as usize];
        let grandparent = self.data.parents[parent as usize];
        *work = work.saturating_add(1);
        self.data.nodes[parent as usize] = sibling_node;
        match sibling_node.kind {
            NodeKind::Branch { left, right } => {
                self.data.parents[left as usize] = parent;
                self.data.parents[right as usize] = parent;
                *work = work.saturating_add(2);
            }
            NodeKind::Leaf { .. } => {
                for &slot in sibling_node.kind.payload() {
                    self.data.owners[slot as usize] = parent;
                    *work = work.saturating_add(1);
                }
            }
        }
        self.free_node(leaf);
        self.free_node(sibling);
        grandparent
    }

    /// Replaces the bounds of one instance and refits the path above it.
    fn set_bounds(
        &mut self,
        instance: InstanceRef,
        bounds: Aabb3,
        work: &mut usize,
    ) -> Result<(), SpatialIndexError> {
        let slot = self
            .data
            .slot_of_reference(instance)
            .ok_or(SpatialIndexError::UnknownInstance { instance })?;
        self.data.entries[slot as usize].bounds = bounds;
        *work = work.saturating_add(1);
        let leaf = self.data.owners[slot as usize];
        self.refit_from(leaf, work);
        Ok(())
    }

    /// Allocates a leaf over `slots`, reusing a freed node first.
    fn alloc_leaf(&mut self, slots: &[u32], work: &mut usize) -> u32 {
        let mut array = [0_u32; super::LEAF_CAPACITY];
        array[..slots.len()].copy_from_slice(slots);
        let node = BvhNode {
            bounds: payload_bounds(&self.data.entries, slots),
            height: 1,
            kind: NodeKind::Leaf {
                slots: array,
                len: slots.len() as u32,
            },
        };
        *work = work.saturating_add(1);
        self.push_node(node)
    }

    fn push_node(&mut self, node: BvhNode) -> u32 {
        match self.data.spare_nodes.pop() {
            Some(index) => {
                self.data.nodes[index as usize] = node;
                self.data.parents[index as usize] = NO_NODE;
                index
            }
            None => {
                let index = self.data.nodes.len() as u32;
                self.data.nodes.push(node);
                self.data.parents.push(NO_NODE);
                index
            }
        }
    }

    fn free_node(&mut self, index: u32) {
        self.data.nodes[index as usize] = TOMBSTONE;
        self.data.parents[index as usize] = NO_NODE;
        self.data.spare_nodes.push(index);
    }

    /// Recomputes bounds and height from `start` upwards, stopping early once a
    /// node no longer changed.
    fn refit_from(&mut self, start: u32, work: &mut usize) {
        let mut current = start;
        while current != NO_NODE {
            *work = work.saturating_add(1);
            let node = self.data.nodes[current as usize];
            let (bounds, height) = match node.kind {
                NodeKind::Leaf { .. } => {
                    (payload_bounds(&self.data.entries, node.kind.payload()), 1)
                }
                NodeKind::Branch { left, right } => {
                    let left_node = self.data.nodes[left as usize];
                    let right_node = self.data.nodes[right as usize];
                    (
                        left_node.bounds.union(&right_node.bounds),
                        left_node.height.max(right_node.height).saturating_add(1),
                    )
                }
            };
            let unchanged = node.bounds == bounds && node.height == height;
            self.data.nodes[current as usize] = BvhNode {
                bounds,
                height,
                kind: node.kind,
            };
            if unchanged {
                break;
            }
            current = self.data.parents[current as usize];
        }
    }
}

/// How much the summed extent of `current` grows when it has to cover `added`.
fn enlargement(current: &Aabb3, added: &Aabb3) -> i128 {
    let grown = current.union(added);
    extent_sum(&grown) - extent_sum(current)
}

fn extent_sum(bounds: &Aabb3) -> i128 {
    let extent = bounds.extent();
    i128::from(extent[0]) + i128::from(extent[1]) + i128::from(extent[2])
}

/// `ceil(log2(value))`, and zero for `value <= 1`.
fn ceil_log2(value: usize) -> usize {
    if value <= 1 {
        return 0;
    }
    usize::BITS as usize - (value - 1).leading_zeros() as usize
}
