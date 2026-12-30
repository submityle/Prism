//! Transform hierarchy storage and dirty propagation.
//!
//! The hierarchy is structure-of-arrays: every column is a `Vec` addressed by a
//! dense *node position*, never by the caller's [`LocalEntityId`]. That keeps one
//! tree in five cache-linear arrays and makes "the subtree of node `p`" a
//! contiguous slice of [`TransformHierarchy::order`].
//!
//! `order` is a depth-first pre-order over roots ascending by local id and
//! children ascending by local id, so it is a pure function of the tree: parents
//! always precede their descendants, and a node's whole subtree occupies one
//! `[position, subtree_end)` interval. `subtree_end` is stored per node, so
//! propagating a dirty subtree is a range walk rather than a recursion.
//!
//! Children are stored compressed-sparse-row: `child_offsets[p..=p+1]` bounds a
//! slice of `child_list` holding `p`'s children ascending by local id. The
//! subtree interval and the child slices are two views of the same pre-order, so
//! they cannot disagree.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use super::affine::Affine3;
use super::{
    check_budget, locals_at, TransformBudget, TransformBudgetScope, TransformError,
    TransformReport, COMPOSE_WORK, VISIT_WORK,
};
use crate::identity::LocalEntityId;

/// One node a caller declares when building a [`TransformHierarchy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HierarchyNode {
    /// The node's identity inside its template.
    pub local: LocalEntityId,
    /// The parent's local id, or `None` for a root.
    pub parent: Option<LocalEntityId>,
    /// The transform from this node's space into its parent's space.
    pub transform: Affine3,
}

/// The dirty closure of one frame: the marked subtrees, merged and flattened in
/// pre-order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DirtyClosure {
    /// How many nodes were explicitly marked.
    pub(crate) requested: usize,
    /// Node positions to recompose, ascending, parents first.
    pub(crate) positions: Vec<u32>,
    /// Deepest depth among `positions`.
    pub(crate) max_depth: u32,
}

impl DirtyClosure {
    /// How many nodes the closure recomposes.
    pub(crate) fn len(&self) -> usize {
        self.positions.len()
    }
}

/// A composed-but-unpublished frame.
///
/// [`SceneTransforms`](super::SceneTransforms) prepares a frame, uses the
/// composed worlds to stage index bounds, commits the index, and only then
/// publishes the worlds, so a frame that is rejected anywhere never moves either
/// side.
#[derive(Clone, Debug)]
pub(crate) struct PreparedWorlds {
    pub(crate) closure: DirtyClosure,
    pub(crate) locals: Vec<LocalEntityId>,
    pub(crate) worlds: Vec<Affine3>,
    pub(crate) work: usize,
}

/// The transforms of a scene instance tree.
///
/// Construction composes every world transform once, in pre-order, so a fresh
/// hierarchy is never stale. After that only [`Self::propagate`] rewrites world
/// transforms, and it only rewrites the dirty closure.
#[derive(Clone, Debug)]
pub struct TransformHierarchy {
    locals: Vec<LocalEntityId>,
    parents: Vec<Option<u32>>,
    depths: Vec<u32>,
    local: Vec<Affine3>,
    world: Vec<Affine3>,
    order: Vec<u32>,
    positions: Vec<u32>,
    subtree_end: Vec<u32>,
    child_offsets: Vec<u32>,
    child_list: Vec<u32>,
    index_of: BTreeMap<LocalEntityId, u32>,
    dirty: BTreeSet<u32>,
}

impl TransformHierarchy {
    /// Builds a hierarchy from flat nodes and composes all world transforms.
    ///
    /// Nodes may arrive in any order and the result is identical: nodes are
    /// sorted by local id before anything else happens. Duplicate ids, dangling
    /// parents and cycles are rejected with a [`TransformError`], and an
    /// out-of-range composition (see [`Affine3`]) is
    /// [`TransformError::ArithmeticOverflow`].
    ///
    /// # Errors
    ///
    /// Returns [`TransformError::DuplicateLocal`],
    /// [`TransformError::MissingParent`], [`TransformError::Cycle`],
    /// [`TransformError::TooManyNodes`] or
    /// [`TransformError::ArithmeticOverflow`].
    pub fn new(nodes: impl IntoIterator<Item = HierarchyNode>) -> Result<Self, TransformError> {
        let mut nodes: Vec<HierarchyNode> = nodes.into_iter().collect();
        nodes.sort_by_key(|node| node.local);
        if let Some(pair) = nodes.windows(2).find(|pair| pair[0].local == pair[1].local) {
            return Err(TransformError::DuplicateLocal(pair[0].local));
        }
        let count = nodes.len();
        let mut index_of = BTreeMap::new();
        for (position, node) in nodes.iter().enumerate() {
            let position = u32::try_from(position).map_err(|_| TransformError::TooManyNodes)?;
            index_of.insert(node.local, position);
        }

        let mut parents = Vec::with_capacity(count);
        let mut depths = vec![0_u32; count];
        let mut local = Vec::with_capacity(count);
        let mut locals = Vec::with_capacity(count);
        for node in &nodes {
            locals.push(node.local);
            local.push(node.transform);
            let parent = match node.parent {
                Some(parent) => {
                    Some(*index_of.get(&parent).ok_or(TransformError::MissingParent {
                        child: node.local,
                        parent,
                    })?)
                }
                None => None,
            };
            parents.push(parent);
        }

        // Children as compressed sparse row, ascending by local id: build the
        // count per parent, prefix-sum it into offsets, then fill.
        let mut child_offsets = vec![0_u32; count + 1];
        for parent in parents.iter().flatten() {
            let slot = &mut child_offsets[*parent as usize + 1];
            *slot = slot.checked_add(1).ok_or(TransformError::TooManyNodes)?;
        }
        for position in 0..count {
            let next = child_offsets[position + 1]
                .checked_add(child_offsets[position])
                .ok_or(TransformError::TooManyNodes)?;
            child_offsets[position + 1] = next;
        }
        let mut cursor = child_offsets.clone();
        let mut child_list = vec![0_u32; child_offsets[count] as usize];
        for (position, parent) in parents.iter().enumerate() {
            if let Some(parent) = parent {
                let slot = &mut cursor[*parent as usize];
                child_list[*slot as usize] =
                    u32::try_from(position).map_err(|_| TransformError::TooManyNodes)?;
                *slot += 1;
            }
        }

        let mut order = Vec::with_capacity(count);
        let mut stack: Vec<u32> = Vec::new();
        for (position, parent) in parents.iter().enumerate() {
            if parent.is_none() {
                stack.push(u32::try_from(position).map_err(|_| TransformError::TooManyNodes)?);
            }
        }
        stack.reverse();
        while let Some(position) = stack.pop() {
            order.push(position);
            let start = child_offsets[position as usize] as usize;
            let end = child_offsets[position as usize + 1] as usize;
            for &child in child_list[start..end].iter().rev() {
                depths[child as usize] = depths[position as usize]
                    .checked_add(1)
                    .ok_or(TransformError::TooManyNodes)?;
                stack.push(child);
            }
        }
        if order.len() != count {
            let reached: BTreeSet<u32> = order.iter().copied().collect();
            let unreachable = (0..count).find(|position| {
                u32::try_from(*position).is_ok_and(|position| !reached.contains(&position))
            });
            return Err(match unreachable {
                Some(position) => TransformError::Cycle(locals[position]),
                None => TransformError::Cycle(locals[count - 1]),
            });
        }

        let mut positions = vec![0_u32; count];
        for (position, node) in order.iter().enumerate() {
            positions[*node as usize] =
                u32::try_from(position).map_err(|_| TransformError::TooManyNodes)?;
        }
        let mut sizes = vec![1_u32; count];
        for &node in order.iter().rev() {
            if let Some(parent) = parents[node as usize] {
                let child_size = sizes[node as usize];
                sizes[parent as usize] = sizes[parent as usize]
                    .checked_add(child_size)
                    .ok_or(TransformError::TooManyNodes)?;
            }
        }
        let mut subtree_end = vec![0_u32; count];
        for &node in &order {
            let node = node as usize;
            subtree_end[node] = positions[node]
                .checked_add(sizes[node])
                .ok_or(TransformError::TooManyNodes)?;
        }

        // Initial composition, parents first because `order` is pre-order.
        let mut world = vec![Affine3::IDENTITY; count];
        for &node in &order {
            let composed = match parents[node as usize] {
                Some(parent) => world[parent as usize]
                    .compose(&local[node as usize])
                    .ok_or(TransformError::ArithmeticOverflow)?,
                None => local[node as usize],
            };
            world[node as usize] = composed;
        }

        Ok(Self {
            locals,
            parents,
            depths,
            local,
            world,
            order,
            positions,
            subtree_end,
            child_offsets,
            child_list,
            index_of,
            dirty: BTreeSet::new(),
        })
    }

    /// How many nodes the hierarchy holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.locals.len()
    }

    /// Whether the hierarchy is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.locals.is_empty()
    }

    /// The dense node position of `local`, if it exists.
    #[must_use]
    pub fn position_of(&self, local: LocalEntityId) -> Option<u32> {
        self.index_of.get(&local).copied()
    }

    /// The parent of `local`, or `None` for a root or an unknown local id.
    #[must_use]
    pub fn parent_of(&self, local: LocalEntityId) -> Option<LocalEntityId> {
        let position = self.position_of(local)?;
        let parent = self.parents[position as usize]?;
        self.locals.get(parent as usize).copied()
    }

    /// The root-to-node depth of `local`, counting a root as depth `0`.
    #[must_use]
    pub fn depth_of(&self, local: LocalEntityId) -> Option<u32> {
        self.position_of(local)
            .map(|position| self.depths[position as usize])
    }

    /// How many nodes the subtree rooted at `local` holds.
    #[must_use]
    pub fn subtree_size(&self, local: LocalEntityId) -> Option<u32> {
        let position = self.position_of(local)?;
        let start = self.positions[position as usize];
        Some(self.subtree_end[position as usize] - start)
    }

    /// The local transform stored for `local`.
    #[must_use]
    pub fn local_transform_of(&self, local: LocalEntityId) -> Option<Affine3> {
        self.position_of(local)
            .map(|position| self.local[position as usize])
    }

    /// The published world transform of `local`.
    ///
    /// # Errors
    ///
    /// Returns [`TransformError::UnknownLocal`] for an unknown id, and
    /// [`TransformError::Stale`] when `local` or any ancestor has an unpublished
    /// local change, because then the cached world transform does not describe
    /// the current locals.
    pub fn world_transform_of(&self, local: LocalEntityId) -> Result<Affine3, TransformError> {
        let position = self
            .position_of(local)
            .ok_or(TransformError::UnknownLocal(local))?;
        if self.is_stale(local) {
            return Err(TransformError::Stale { local });
        }
        Ok(self.world[position as usize])
    }

    /// Whether `local` or any of its ancestors has a pending change.
    #[must_use]
    pub fn is_stale(&self, local: LocalEntityId) -> bool {
        let mut cursor = self.position_of(local);
        while let Some(position) = cursor {
            if self.dirty.contains(&position) {
                return true;
            }
            cursor = self.parents[position as usize];
        }
        false
    }

    /// All roots, ascending by local id.
    pub fn roots(&self) -> impl Iterator<Item = LocalEntityId> + '_ {
        self.parents
            .iter()
            .enumerate()
            .filter(|(_, parent)| parent.is_none())
            .filter_map(|(position, _)| self.locals.get(position).copied())
    }

    /// The children of `local`, ascending by local id.
    ///
    /// Returns `None` for an unknown local id, and an empty iterator for a leaf.
    #[must_use]
    pub fn children_of(&self, local: LocalEntityId) -> Option<Children<'_>> {
        let position = self.position_of(local)?;
        let start = self.child_offsets[position as usize] as usize;
        let end = self.child_offsets[position as usize + 1] as usize;
        Some(Children {
            locals: &self.locals,
            positions: self.child_list[start..end].iter(),
        })
    }

    /// How many nodes currently carry an unpublished local change.
    ///
    /// This counts the marked nodes, not their descendants; call
    /// [`Self::pending_closure`] for the number of world transforms a
    /// [`Self::propagate`] would rewrite.
    #[must_use]
    pub fn dirty_count(&self) -> usize {
        self.dirty.len()
    }

    /// Whether `local` itself is marked, ignoring its ancestors.
    ///
    /// Returns `false` for an unknown local id.
    #[must_use]
    pub fn is_marked(&self, local: LocalEntityId) -> bool {
        self.position_of(local)
            .is_some_and(|position| self.dirty.contains(&position))
    }

    /// How many world transforms a [`Self::propagate`] would rewrite right now.
    #[must_use]
    pub fn pending_closure(&self) -> usize {
        self.dirty_closure().len()
    }

    /// Marks `local` and its whole subtree as needing recomposition.
    ///
    /// Returns whether the mark was new: marking an already-dirty node (or a node
    /// under a dirty ancestor) is a no-op for the closure but still returns
    /// `false` so a caller can tell a redundant mark from a real one.
    ///
    /// # Errors
    ///
    /// Returns [`TransformError::UnknownLocal`] for an unknown id.
    pub fn mark_dirty(&mut self, local: LocalEntityId) -> Result<bool, TransformError> {
        let position = self
            .position_of(local)
            .ok_or(TransformError::UnknownLocal(local))?;
        Ok(self.insert_mark(position))
    }

    /// Stores a new local transform and marks its subtree dirty.
    ///
    /// Returns whether the mark was new, with the same meaning as
    /// [`Self::mark_dirty`].
    ///
    /// # Errors
    ///
    /// Returns [`TransformError::UnknownLocal`] for an unknown id.
    pub fn set_local_transform(
        &mut self,
        local: LocalEntityId,
        transform: Affine3,
    ) -> Result<bool, TransformError> {
        let position = self
            .position_of(local)
            .ok_or(TransformError::UnknownLocal(local))?;
        self.local[position as usize] = transform;
        Ok(self.insert_mark(position))
    }

    /// Records a mark, reporting whether the node was not already covered.
    fn insert_mark(&mut self, position: u32) -> bool {
        // Already covered by a dirty ancestor: the closure will rewrite this node
        // anyway, so a second insertion would only repeat work.
        let mut cursor = Some(position);
        while let Some(current) = cursor {
            if self.dirty.contains(&current) {
                return false;
            }
            cursor = self.parents[current as usize];
        }
        self.dirty.insert(position)
    }

    /// Recomputes exactly the dirty closure and publishes it.
    ///
    /// The frame is bounded by `budget`, checked in the order
    /// [`TransformBudgetScope::Dirty`] (recomposed nodes),
    /// [`TransformBudgetScope::Work`] (one [`VISIT_WORK`] plus one
    /// [`COMPOSE_WORK`] per node), then [`TransformBudgetScope::IndexUpdates`] (never used here; a
    /// hierarchy alone owns no index). A rejection publishes nothing and keeps
    /// the marks.
    ///
    /// # Errors
    ///
    /// Returns [`TransformError::Budget`] when a limit is exceeded and
    /// [`TransformError::ArithmeticOverflow`] when a composition leaves the
    /// representable range; in both cases no world transform changed.
    pub fn propagate(
        &mut self,
        budget: &TransformBudget,
    ) -> Result<TransformReport, TransformError> {
        let prepared = self.prepare_worlds(budget)?;
        self.commit_worlds(&prepared);
        Ok(TransformReport {
            requested: prepared.closure.requested,
            recomputed: prepared.locals,
            work: prepared.work,
            max_depth: prepared.closure.max_depth,
        })
    }

    /// Composes the dirty closure under `budget` without publishing anything.
    pub(crate) fn prepare_worlds(
        &self,
        budget: &TransformBudget,
    ) -> Result<PreparedWorlds, TransformError> {
        let closure = self.dirty_closure();
        check_budget(TransformBudgetScope::Dirty, budget.max_dirty, closure.len())?;
        let work = closure
            .len()
            .checked_mul(VISIT_WORK + COMPOSE_WORK)
            .ok_or(TransformError::ArithmeticOverflow)?;
        check_budget(TransformBudgetScope::Work, budget.max_work, work)?;
        let worlds = self.compose_closure(&closure)?;
        Ok(PreparedWorlds {
            locals: locals_at(&self.order, &self.locals, &closure.positions),
            closure,
            worlds,
            work,
        })
    }

    /// Publishes a previously prepared frame and clears its marks.
    pub(crate) fn commit_worlds(&mut self, prepared: &PreparedWorlds) {
        self.publish(&prepared.closure, &prepared.worlds);
    }

    /// The merged, flattened dirty closure.
    pub(crate) fn dirty_closure(&self) -> DirtyClosure {
        let mut merged: Vec<(u32, u32)> = self
            .dirty
            .iter()
            .map(|&position| {
                (
                    self.positions[position as usize],
                    self.subtree_end[position as usize],
                )
            })
            .collect();
        // Marks arrive by node position, which is unrelated to pre-order, so the
        // intervals have to be sorted before they can be merged.
        merged.sort_unstable();
        let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(merged.len());
        for (start, end) in merged {
            match ranges.last_mut() {
                // Overlapping or adjacent intervals collapse into one walk.
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => ranges.push((start, end)),
            }
        }
        let mut max_depth = 0;
        for (start, end) in &ranges {
            for preorder in *start..*end {
                let position = self.order[preorder as usize];
                max_depth = max_depth.max(self.depths[position as usize]);
            }
        }
        let capacity = ranges
            .iter()
            .map(|(start, end)| (*end - *start) as usize)
            .sum();
        let mut positions = Vec::with_capacity(capacity);
        for (start, end) in ranges {
            positions.extend(start..end);
        }
        DirtyClosure {
            requested: self.dirty.len(),
            positions,
            max_depth,
        }
    }

    /// Composes the closure into a detached world buffer, parents first.
    fn compose_closure(&self, closure: &DirtyClosure) -> Result<Vec<Affine3>, TransformError> {
        let mut worlds = Vec::with_capacity(closure.len());
        // Parents always precede their descendants in pre-order, so a parent that
        // is itself inside the closure has already been composed here and must be
        // read from this frame, never from the stale published column.
        let mut composed: BTreeMap<u32, Affine3> = BTreeMap::new();
        for &preorder in &closure.positions {
            let position = self.order[preorder as usize];
            let local = self.local[position as usize];
            let world = match self.parents[position as usize] {
                Some(parent) => match composed.get(&parent) {
                    Some(parent_world) => parent_world.compose(&local),
                    // A parent outside the closure is clean, so its published
                    // world is current.
                    None => self.world[parent as usize].compose(&local),
                },
                None => Some(local),
            };
            let world = world.ok_or(TransformError::ArithmeticOverflow)?;
            composed.insert(position, world);
            worlds.push(world);
        }
        Ok(worlds)
    }

    /// Publishes a composed closure and clears its marks.
    pub(crate) fn publish(&mut self, closure: &DirtyClosure, worlds: &[Affine3]) {
        for (&preorder, &world) in closure.positions.iter().zip(worlds.iter()) {
            let position = self.order[preorder as usize];
            self.world[position as usize] = world;
        }
        // Every mark's subtree is part of the closure, so publishing it consumes
        // all marks at once.
        self.dirty.clear();
    }
}

/// The children of one node, ascending by local id.
#[derive(Clone, Debug)]
pub struct Children<'a> {
    locals: &'a [LocalEntityId],
    positions: core::slice::Iter<'a, u32>,
}

impl Iterator for Children<'_> {
    type Item = LocalEntityId;

    fn next(&mut self) -> Option<Self::Item> {
        let position = self.positions.next()?;
        self.locals.get(*position as usize).copied()
    }
}
