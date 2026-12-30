//! The per-instance [`RemapTable`] (design §6.1).
//!
//! A template's internal entity-valued fields store [`LocalEntityId`]s, not
//! live handles. Instantiation reserves the entities once, then a `RemapTable`
//! maps each local id to *this instance's* live [`Entity`]. Because every
//! instance carries its own table, a template's internal references always
//! resolve inside that instance — instantiating the same template twice yields
//! two independent subtrees and never crosses a reference between them.
//!
//! Base-segment ids and reserved-segment ids (structural additions) are stored
//! in two dense runs, so lookup is O(1) with no filler handle needed.

use alloc::vec::Vec;

use prism_ecs::entity::Entity;

use crate::identity::LocalEntityId;

/// Maps a template-local id to the live ECS entity of one instance (design §6.1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemapTable {
    base: Vec<Entity>,
    reserved: Vec<Entity>,
}

impl RemapTable {
    /// An empty table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty table with room for `base_capacity` base entries.
    #[must_use]
    pub(crate) fn with_base_capacity(base_capacity: usize) -> Self {
        Self {
            base: Vec::with_capacity(base_capacity),
            reserved: Vec::new(),
        }
    }

    /// Appends the next base-segment mapping (id = current base length),
    /// returning the local id it was assigned.
    pub(crate) fn push_base(&mut self, entity: Entity) -> LocalEntityId {
        let id = LocalEntityId::new(self.base.len() as u32);
        self.base.push(entity);
        id
    }

    /// Records a reserved-segment mapping at `offset` (0-based). The offset must
    /// be at most the current reserved length; a larger offset is rejected so a
    /// gap can never be silently introduced.
    #[cfg(any(feature = "materialize", test))]
    pub(crate) fn set_reserved(&mut self, offset: u32, entity: Entity) -> bool {
        let index = offset as usize;
        if index < self.reserved.len() {
            self.reserved[index] = entity;
            true
        } else if index == self.reserved.len() {
            self.reserved.push(entity);
            true
        } else {
            false
        }
    }

    /// Sets the mapping for `local`, routing to the base or reserved run by its
    /// segment. A base id must be within the current base length (or exactly
    /// one past it, which appends). Returns whether the mapping was stored.
    #[cfg(any(feature = "materialize", test))]
    pub(crate) fn set(&mut self, local: LocalEntityId, entity: Entity) -> bool {
        if local.is_reserved() {
            self.set_reserved(local.index() - LocalEntityId::RESERVED_BASE, entity)
        } else {
            let index = local.index() as usize;
            if index < self.base.len() {
                self.base[index] = entity;
                true
            } else if index == self.base.len() {
                self.base.push(entity);
                true
            } else {
                false
            }
        }
    }

    /// Resolves a local id to its live entity, if mapped.
    #[must_use]
    pub fn get(&self, local: LocalEntityId) -> Option<Entity> {
        if local.is_reserved() {
            self.reserved
                .get((local.index() - LocalEntityId::RESERVED_BASE) as usize)
                .copied()
        } else {
            self.base.get(local.index() as usize).copied()
        }
    }

    /// Iterates mapped base entities in deterministic local-id order.
    pub fn base_entities(&self) -> impl ExactSizeIterator<Item = (LocalEntityId, Entity)> + '_ {
        self.base
            .iter()
            .copied()
            .enumerate()
            .map(|(index, entity)| (LocalEntityId::new(index as u32), entity))
    }

    /// Iterates structural-override entities in deterministic local-id order.
    pub fn reserved_entities(&self) -> impl ExactSizeIterator<Item = (LocalEntityId, Entity)> + '_ {
        self.reserved
            .iter()
            .copied()
            .enumerate()
            .map(|(index, entity)| (LocalEntityId::reserved(index as u32), entity))
    }

    /// Iterates all entities owned by this instance.
    pub fn entities(&self) -> impl Iterator<Item = (LocalEntityId, Entity)> + '_ {
        self.base_entities().chain(self.reserved_entities())
    }

    /// Number of mapped base entities.
    #[must_use]
    pub fn base_len(&self) -> usize {
        self.base.len()
    }

    /// Number of mapped reserved (structurally-added) entities.
    #[must_use]
    pub fn reserved_len(&self) -> usize {
        self.reserved.len()
    }

    /// Total mapped entities.
    #[must_use]
    pub fn len(&self) -> usize {
        self.base.len() + self.reserved.len()
    }

    /// Whether no entity is mapped.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.base.is_empty() && self.reserved.is_empty()
    }
}
