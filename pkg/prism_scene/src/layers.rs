//! Override-layer composition (design §7.3, Prefab Variant).
//!
//! A nested variant is not a copy of its parent: variant `B` "inherits" `A`
//! purely as *a set of overrides over `A`*. Instantiating a variant therefore
//! replays a stack of sparse layers bottom-up — base template, then each variant
//! layer, then the instance layer:
//!
//! ```text
//! A  (base)   ← B variant overrides   ← C variant overrides   ← instance overrides
//! ```
//!
//! Composition applies the documented conflict rules:
//!
//! - a property override on an upper layer **replaces** the same key on a lower
//!   layer (last-write-wins);
//! - structural ops concatenate in layer order (lower first);
//! - an entity removed by *any* layer makes every property override still
//!   targeting it an **orphan**, which is dropped and reported (design §7.3
//!   `OrphanOverride`) — this is what keeps an upper removal from being
//!   resurrected by a lower override.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::identity::LocalEntityId;
use crate::overrides::{ComponentTypeId, OverrideSet, StructuralOp};
use crate::path::FieldPath;

/// The `(target, component, path)` key of an override dropped as an orphan
/// during composition (design §7.3).
pub type OrphanKey = (LocalEntityId, ComponentTypeId, FieldPath);

/// A structural conflict found while composing otherwise independently valid
/// layers.
///
/// A layer is allowed to use the same local id or component operation as a
/// different layer because it cannot see the other layer.  Once layers are
/// replayed as one override set, however, repeating the same structural
/// operation is invalid.  The layer indices are zero-based and refer to the
/// input passed to [`compose_layers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverrideCompositionError {
    /// The same entity was added more than once.
    DuplicateAddEntity {
        /// The reserved local id repeated by the additions.
        local: LocalEntityId,
        /// The layer containing the first addition.
        first_layer: usize,
        /// The layer containing the repeated addition.
        layer: usize,
    },
    /// The same entity was removed more than once.
    DuplicateRemoveEntity {
        /// The local id repeated by the removals.
        local: LocalEntityId,
        /// The layer containing the first removal.
        first_layer: usize,
        /// The layer containing the repeated removal.
        layer: usize,
    },
    /// The same component was added to the same entity more than once.
    DuplicateAddComponent {
        /// The target entity.
        target: LocalEntityId,
        /// The component repeated on the target.
        component: ComponentTypeId,
        /// The layer containing the first addition.
        first_layer: usize,
        /// The layer containing the repeated addition.
        layer: usize,
    },
    /// The same component was removed from the same entity more than once.
    DuplicateRemoveComponent {
        /// The target entity.
        target: LocalEntityId,
        /// The component repeated on the target.
        component: ComponentTypeId,
        /// The layer containing the first removal.
        first_layer: usize,
        /// The layer containing the repeated removal.
        layer: usize,
    },
    /// An entity was added under a parent removed by an earlier layer.
    AddedEntityParentRemoved {
        /// The entity that could not be added.
        local: LocalEntityId,
        /// The parent removed before this operation.
        parent: LocalEntityId,
        /// The layer containing the invalid addition.
        layer: usize,
    },
    /// A component operation targeted an entity removed by an earlier layer.
    ComponentTargetRemoved {
        /// The entity that is no longer alive.
        target: LocalEntityId,
        /// The component operation's component.
        component: ComponentTypeId,
        /// The layer containing the invalid operation.
        layer: usize,
    },
    /// Removing an entity would leave an added child with a dangling parent.
    RemoveEntityWouldOrphanChild {
        /// The parent that cannot be removed.
        parent: LocalEntityId,
        /// The live added child that refers to `parent`.
        child: LocalEntityId,
        /// The layer containing the invalid removal.
        layer: usize,
    },
}

/// The result of composing an override-layer stack (design §7.3).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OverrideComposition {
    /// The single effective override set after replaying every layer.
    pub effective: OverrideSet,
    /// Property-override keys dropped because their target was removed by some
    /// layer or because their component was removed by the final structural
    /// state.
    pub orphans: Vec<OrphanKey>,
    /// Structural conflicts found while replaying the layers.
    ///
    /// For a deterministic best-effort result, the first occurrence of a
    /// duplicate structural operation is retained in [`Self::effective`] and
    /// later duplicates are omitted.  Callers that require a valid authored
    /// composition must treat a non-empty list as an error rather than
    /// accepting the best-effort result.
    pub errors: Vec<OverrideCompositionError>,
}

/// Composes override layers bottom-up: `layers[0]` is the base-most layer and
/// the last element is the instance layer (design §7.3).
///
/// Later layers win on a property key; structural ops keep layer order;
/// duplicate structural ops are reported and omitted after their first
/// occurrence; orphan property overrides are dropped and reported.
#[must_use]
pub fn compose_layers(layers: &[OverrideSet]) -> OverrideComposition {
    let mut effective = OverrideSet::new();
    let mut errors = Vec::new();
    let mut added_entities = BTreeMap::new();
    let mut removed_entities = BTreeMap::new();
    let mut added_components = BTreeMap::new();
    let mut removed_components = BTreeMap::new();
    let mut entity_state = BTreeMap::new();
    let mut added_entity_parents = BTreeMap::new();

    for (layer_index, layer) in layers.iter().enumerate() {
        for property in layer.properties() {
            effective.set_property(property.clone());
        }
        for op in layer.structural() {
            let duplicate = match op {
                StructuralOp::AddEntity { local, .. } => {
                    if let Some(&first_layer) = added_entities.get(local) {
                        errors.push(OverrideCompositionError::DuplicateAddEntity {
                            local: *local,
                            first_layer,
                            layer: layer_index,
                        });
                        true
                    } else {
                        added_entities.insert(*local, layer_index);
                        false
                    }
                }
                StructuralOp::RemoveEntity { local } => {
                    if let Some(&first_layer) = removed_entities.get(local) {
                        errors.push(OverrideCompositionError::DuplicateRemoveEntity {
                            local: *local,
                            first_layer,
                            layer: layer_index,
                        });
                        true
                    } else if let Some((&child, _)) =
                        added_entity_parents.iter().find(|(child, parent)| {
                            **parent == *local && entity_state.get(*child) != Some(&false)
                        })
                    {
                        errors.push(OverrideCompositionError::RemoveEntityWouldOrphanChild {
                            parent: *local,
                            child,
                            layer: layer_index,
                        });
                        true
                    } else {
                        removed_entities.insert(*local, layer_index);
                        entity_state.insert(*local, false);
                        false
                    }
                }
                StructuralOp::AddComponent {
                    target, component, ..
                } => {
                    let key = (*target, *component);
                    if let Some(&first_layer) = added_components.get(&key) {
                        errors.push(OverrideCompositionError::DuplicateAddComponent {
                            target: *target,
                            component: *component,
                            first_layer,
                            layer: layer_index,
                        });
                        true
                    } else if entity_state.get(target) == Some(&false) {
                        errors.push(OverrideCompositionError::ComponentTargetRemoved {
                            target: *target,
                            component: *component,
                            layer: layer_index,
                        });
                        true
                    } else {
                        removed_components.remove(&key);
                        added_components.insert(key, layer_index);
                        false
                    }
                }
                StructuralOp::RemoveComponent { target, component } => {
                    let key = (*target, *component);
                    if let Some(&first_layer) = removed_components.get(&key) {
                        errors.push(OverrideCompositionError::DuplicateRemoveComponent {
                            target: *target,
                            component: *component,
                            first_layer,
                            layer: layer_index,
                        });
                        true
                    } else if entity_state.get(target) == Some(&false) {
                        errors.push(OverrideCompositionError::ComponentTargetRemoved {
                            target: *target,
                            component: *component,
                            layer: layer_index,
                        });
                        true
                    } else {
                        added_components.remove(&key);
                        removed_components.insert(key, layer_index);
                        false
                    }
                }
            };
            if duplicate {
                continue;
            }
            if let StructuralOp::AddEntity { local, parent, .. } = op {
                if entity_state.get(parent) == Some(&false) {
                    errors.push(OverrideCompositionError::AddedEntityParentRemoved {
                        local: *local,
                        parent: *parent,
                        layer: layer_index,
                    });
                    continue;
                }
                entity_state.insert(*local, true);
                added_entity_parents.insert(*local, *parent);
            }
            effective.push_structural(op.clone());
        }
    }
    let orphans = effective.drop_orphans();
    OverrideComposition {
        effective,
        orphans,
        errors,
    }
}
