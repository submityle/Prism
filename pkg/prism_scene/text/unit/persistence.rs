//! Unit tests for the `persistence` module (migrated from `src/persistence.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/persistence.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::{LocalEntityId, PersistentId};
use crate::overrides::{ComponentTypeId, OverrideSet, OverrideValue, PropertyOverride};
use crate::path::FieldPath;
use crate::persistence::{
    EntityBinding, PersistedPropertyOverride, PersistenceRestoreError, PersistentEntityMap,
    SceneInstancePersistence,
};
use crate::plan::InstantiationPlan;
use crate::template::SceneTemplate;
use alloc::boxed::Box;
use prism_asset::StableGuid;

fn template() -> SceneTemplate {
    SceneTemplate::new(
        StableGuid::from_u128(7),
        InstantiationPlan {
            entity_count: 1,
            groups: Box::new([crate::ArchetypeGroup::new(
                crate::ArchetypeSignature::default(),
                Box::new([LocalEntityId::new(0)]),
                Box::new([]),
            )]),
            entity_valued_fields: Box::new([]),
            hierarchy: Box::new([]),
            reserved_local_base: LocalEntityId::RESERVED_BASE,
        },
    )
}

#[test]
fn capture_preserves_local_and_persistent_keys() {
    let template = template();
    let identities = PersistentEntityMap::for_template(&template);
    let mut overrides = OverrideSet::new();
    overrides.set_property(PropertyOverride::new(
        LocalEntityId::new(0),
        ComponentTypeId::from_raw(3),
        FieldPath::parse("value").unwrap(),
        OverrideValue::U64(9),
    ));

    let captured = SceneInstancePersistence::capture(
        &template,
        Some(PersistentId::from_u128(99)),
        &overrides,
        &identities,
    );
    assert!(captured.diagnostics.is_empty());
    assert_eq!(captured.snapshot.properties[0].local, LocalEntityId::new(0));
    assert_eq!(
        captured.snapshot.properties[0].persistent,
        identities.persistent_for_local(LocalEntityId::new(0))
    );
}

#[test]
fn explicit_identity_map_supports_local_reassignment() {
    let map = PersistentEntityMap::new(vec![EntityBinding::new(
        LocalEntityId::new(4),
        PersistentId::from_u128(8),
    )])
    .unwrap();
    assert_eq!(
        map.local_for_persistent(PersistentId::from_u128(8)),
        Some(LocalEntityId::new(4))
    );
    assert_eq!(
        map.persistent_for_local(LocalEntityId::new(4)),
        Some(PersistentId::from_u128(8))
    );
    assert_eq!(
        map.bindings(),
        &[EntityBinding::new(
            LocalEntityId::new(4),
            PersistentId::from_u128(8)
        )]
    );
}

#[test]
fn reverse_identity_index_is_sorted_and_bijective() {
    let map = PersistentEntityMap::new(vec![
        EntityBinding::new(LocalEntityId::new(17), PersistentId::from_u128(2)),
        EntityBinding::new(LocalEntityId::new(3), PersistentId::from_u128(91)),
        EntityBinding::new(LocalEntityId::new(9), PersistentId::from_u128(7)),
    ])
    .unwrap();
    assert_eq!(
        map.bindings()
            .iter()
            .map(|entry| entry.local)
            .collect::<Vec<_>>(),
        vec![
            LocalEntityId::new(3),
            LocalEntityId::new(9),
            LocalEntityId::new(17)
        ]
    );
    for binding in map.bindings() {
        assert_eq!(
            map.persistent_for_local(binding.local),
            Some(binding.persistent)
        );
        assert_eq!(
            map.local_for_persistent(binding.persistent),
            Some(binding.local)
        );
    }
}

#[test]
fn restore_rebinds_properties_by_persistent_identity_after_local_reorder() {
    let source_guid = StableGuid::from_u128(7);
    let current_guid = StableGuid::from_u128(8);
    let persistent = PersistentId::from_u128(77);
    let snapshot = SceneInstancePersistence {
        template: source_guid,
        instance: Some(PersistentId::from_u128(99)),
        properties: vec![PersistedPropertyOverride {
            local: LocalEntityId::new(1),
            persistent: Some(persistent),
            component: ComponentTypeId::from_raw(3),
            path: FieldPath::parse("value").unwrap(),
            value: OverrideValue::U64(42),
        }],
        structural: Vec::new(),
    };
    let identities =
        PersistentEntityMap::new(vec![EntityBinding::new(LocalEntityId::new(9), persistent)])
            .unwrap();

    let current_template = SceneTemplate::new(
        current_guid,
        InstantiationPlan {
            entity_count: 10,
            groups: Box::new([crate::ArchetypeGroup::new(
                crate::ArchetypeSignature::default(),
                (0..10)
                    .map(LocalEntityId::new)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                Box::new([]),
            )]),
            entity_valued_fields: Box::new([]),
            hierarchy: (1..10)
                .map(|local| (LocalEntityId::new(local), LocalEntityId::new(local - 1)))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            reserved_local_base: LocalEntityId::RESERVED_BASE,
        },
    );
    let restored = snapshot
        .restore_overrides(&current_template, &identities)
        .unwrap();
    assert_eq!(restored.property_count(), 1);
    assert_eq!(restored.properties()[0].target, LocalEntityId::new(9));
    assert_eq!(restored.properties()[0].value, OverrideValue::U64(42));
}

#[test]
fn restore_fails_closed_for_missing_identity_or_unmigrated_structure() {
    let source_guid = StableGuid::from_u128(7);
    let current_guid = StableGuid::from_u128(8);
    let snapshot = SceneInstancePersistence {
        template: source_guid,
        instance: None,
        properties: vec![PersistedPropertyOverride {
            local: LocalEntityId::new(0),
            persistent: Some(PersistentId::from_u128(77)),
            component: ComponentTypeId::from_raw(3),
            path: FieldPath::parse("value").unwrap(),
            value: OverrideValue::U64(42),
        }],
        structural: Vec::new(),
    };
    assert_eq!(
        snapshot.restore_overrides(
            &template_with_guid(current_guid),
            &PersistentEntityMap::default()
        ),
        Err(PersistenceRestoreError::MissingPersistentEntity {
            persistent: PersistentId::from_u128(77)
        })
    );

    let structural = SceneInstancePersistence {
        template: source_guid,
        instance: None,
        properties: Vec::new(),
        structural: vec![crate::StructuralOp::RemoveEntity {
            local: LocalEntityId::new(2),
        }],
    };
    assert_eq!(
        structural.restore_overrides(
            &template_with_guid(current_guid),
            &PersistentEntityMap::default()
        ),
        Err(PersistenceRestoreError::StructuralTemplateMismatch {
            snapshot: source_guid,
            current: current_guid
        })
    );
}

#[test]
fn restore_keeps_structural_replay_order_for_same_template() {
    let template = StableGuid::from_u128(7);
    let snapshot = SceneInstancePersistence {
        template,
        instance: None,
        properties: Vec::new(),
        structural: vec![crate::StructuralOp::AddEntity {
            local: LocalEntityId::reserved(0),
            parent: LocalEntityId::new(0),
            archetype: crate::ArchetypeSignature::default(),
            data: Vec::new(),
        }],
    };
    let restored = snapshot
        .restore_overrides(
            &template_with_guid(template),
            &PersistentEntityMap::default(),
        )
        .unwrap();
    assert_eq!(restored.structural(), snapshot.structural);
}

fn template_with_guid(guid: StableGuid) -> SceneTemplate {
    SceneTemplate::new(
        guid,
        InstantiationPlan {
            entity_count: 3,
            groups: Box::new([crate::ArchetypeGroup::new(
                crate::ArchetypeSignature::default(),
                Box::new([
                    LocalEntityId::new(0),
                    LocalEntityId::new(1),
                    LocalEntityId::new(2),
                ]),
                Box::new([]),
            )]),
            entity_valued_fields: Box::new([]),
            hierarchy: vec![
                (LocalEntityId::new(1), LocalEntityId::new(0)),
                (LocalEntityId::new(2), LocalEntityId::new(1)),
            ]
            .into_boxed_slice(),
            reserved_local_base: LocalEntityId::RESERVED_BASE,
        },
    )
}
