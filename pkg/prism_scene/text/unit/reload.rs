//! Unit tests for the `reload` module (migrated from `src/reload.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/reload.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::overrides::{
    ArchetypeSignature, ComponentTypeId, OverrideSet, OverrideValue, PropertyOverride,
};
use crate::path::FieldPath;
use crate::persistence::{PersistentEntityMap, SceneInstancePersistence};
use crate::plan::{ArchetypeGroup, InstantiationPlan};
use crate::reload::{plan_reload, ReloadDiagnostic, ReloadOrphanReason};
use crate::template::SceneTemplate;
use alloc::boxed::Box;
use alloc::vec;
use prism_asset::StableGuid;

fn template(guid: u128, count: u32) -> SceneTemplate {
    SceneTemplate::new(
        StableGuid::from_u128(guid),
        InstantiationPlan {
            entity_count: count,
            groups: Box::new([ArchetypeGroup::new(
                ArchetypeSignature::new(vec![ComponentTypeId::from_raw(1)]),
                (0..count).map(LocalEntityId::new).collect(),
                Box::new([crate::Column::new(
                    ComponentTypeId::from_raw(1),
                    vec![1; count as usize],
                )]),
            )]),
            entity_valued_fields: Box::new([]),
            hierarchy: (1..count)
                .map(|local| (LocalEntityId::new(local), LocalEntityId::new(0)))
                .collect(),
            reserved_local_base: LocalEntityId::RESERVED_BASE,
        },
    )
}

#[test]
fn reload_prefers_persistent_id_and_reports_removed_property() {
    let old = template(1, 2);
    let new = template(2, 1);
    let old_map = PersistentEntityMap::for_template(&old);
    let mut source = OverrideSet::new();
    source.set_property(PropertyOverride::new(
        LocalEntityId::new(1),
        ComponentTypeId::from_raw(1),
        FieldPath::parse("value").unwrap(),
        OverrideValue::U64(4),
    ));
    let snapshot = SceneInstancePersistence::capture(&old, None, &source, &old_map).snapshot;
    let new_map = PersistentEntityMap::default();
    let plan = plan_reload(&old, &new, &snapshot, &new_map).unwrap();
    assert!(plan.overrides.is_empty());
    assert!(plan.diagnostics.iter().any(|diagnostic| matches!(
        diagnostic,
        ReloadDiagnostic::OrphanedProperty {
            reason: ReloadOrphanReason::TargetMissing,
            ..
        }
    )));
    assert_eq!(plan.delta.removed_entities, vec![LocalEntityId::new(1)]);
}

#[test]
fn reload_preserves_property_when_persistent_id_moves_local() {
    let old = template(1, 1);
    let new = template(2, 2);
    let old_map = PersistentEntityMap::for_template(&old);
    let persistent = old_map.persistent_for_local(LocalEntityId::new(0)).unwrap();
    let mut source = OverrideSet::new();
    source.set_property(PropertyOverride::new(
        LocalEntityId::new(0),
        ComponentTypeId::from_raw(1),
        FieldPath::parse("value").unwrap(),
        OverrideValue::U64(7),
    ));
    let snapshot = SceneInstancePersistence::capture(&old, None, &source, &old_map).snapshot;
    let new_map = PersistentEntityMap::new(vec![crate::EntityBinding::new(
        LocalEntityId::new(1),
        persistent,
    )])
    .unwrap();
    let plan = plan_reload(&old, &new, &snapshot, &new_map).unwrap();
    assert_eq!(plan.overrides.properties()[0].target, LocalEntityId::new(1));
    assert!(plan.diagnostics.is_empty());
}

#[test]
fn diff_marks_entities_in_changed_groups() {
    let old = template(3, 4);
    let mut new = template(4, 4);
    new.plan.groups[0].columns[0] = crate::Column::new(ComponentTypeId::from_raw(1), vec![9; 4]);

    let plan = plan_reload(
        &old,
        &new,
        &SceneInstancePersistence {
            template: old.guid,
            instance: None,
            properties: Vec::new(),
            structural: Vec::new(),
        },
        &PersistentEntityMap::for_template(&old),
    )
    .unwrap();
    assert_eq!(
        plan.delta.changed_entities,
        (0..4).map(LocalEntityId::new).collect::<Vec<_>>()
    );
}

#[test]
fn diff_detects_signature_changes_even_when_local_ids_are_stable() {
    let old = template(5, 2);
    let mut new = template(6, 2);
    new.plan.groups[0].signature = ArchetypeSignature::new(vec![ComponentTypeId::from_raw(2)]);
    new.plan.groups[0].columns[0] = crate::Column::new(ComponentTypeId::from_raw(2), vec![1; 2]);

    let plan = plan_reload(
        &old,
        &new,
        &SceneInstancePersistence {
            template: old.guid,
            instance: None,
            properties: Vec::new(),
            structural: Vec::new(),
        },
        &PersistentEntityMap::for_template(&old),
    )
    .unwrap();
    assert_eq!(
        plan.delta.changed_entities,
        vec![LocalEntityId::new(0), LocalEntityId::new(1)]
    );
}
