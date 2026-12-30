//! Unit tests for the `identity_migration` module (migrated from `src/identity_migration.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/identity_migration.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::identity_migration::*;
use crate::overrides::{OverrideSet, StructuralOp};
use crate::persistence::SceneInstancePersistence;
use crate::template::SceneTemplate;
use crate::{
    ArchetypeGroup, ArchetypeSignature, Column, ComponentTypeId, FieldPath, FieldSlot,
    InstantiationPlan, OverrideValue, PropertyOverride,
};
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use prism_asset::StableGuid;

fn template() -> SceneTemplate {
    let component = ComponentTypeId::from_raw(7);
    let mut blob = Vec::new();
    for target in [1u32, 2, 0] {
        blob.extend_from_slice(&target.to_le_bytes());
        blob.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    }
    let mut template = SceneTemplate::new(
        StableGuid::from_u128(9),
        InstantiationPlan {
            entity_count: 3,
            groups: Box::new([ArchetypeGroup::new(
                ArchetypeSignature::new(vec![component]),
                Box::new([
                    LocalEntityId::new(0),
                    LocalEntityId::new(1),
                    LocalEntityId::new(2),
                ]),
                Box::new([Column::new(component, Arc::<[u8]>::from(blob))]),
            )]),
            entity_valued_fields: Box::new([FieldSlot {
                local: LocalEntityId::new(0),
                group: 0,
                column: 0,
                byte_offset: 0,
            }]),
            hierarchy: Box::new([
                (LocalEntityId::new(1), LocalEntityId::new(0)),
                (LocalEntityId::new(2), LocalEntityId::new(0)),
            ]),
            reserved_local_base: LocalEntityId::RESERVED_BASE,
        },
    );
    template.names.insert("root", LocalEntityId::new(0));
    template.names.insert("child", LocalEntityId::new(1));
    template.with_tier(LocalEntityId::new(2), crate::ResidencyTier::Proxy)
}

#[test]
fn rejects_incomplete_and_non_bijective_mapping_before_template_work() {
    assert_eq!(
        LocalEntityMigration::new(2, [(LocalEntityId::new(0), LocalEntityId::new(0))]),
        Err(LocalEntityMigrationError::MissingSource(
            LocalEntityId::new(1)
        ))
    );
    assert_eq!(
        LocalEntityMigration::new(
            2,
            [
                (LocalEntityId::new(0), LocalEntityId::new(0)),
                (LocalEntityId::new(1), LocalEntityId::new(0)),
            ]
        ),
        Err(LocalEntityMigrationError::DuplicateTarget(
            LocalEntityId::new(0)
        ))
    );
    assert!(matches!(
        LocalEntityMigration::new(
            2,
            [
                (LocalEntityId::new(0), LocalEntityId::new(1)),
                (LocalEntityId::new(1), LocalEntityId::new(0)),
            ]
        ),
        Err(LocalEntityMigrationError::RootIdentityChanged { .. })
    ));
}

#[test]
fn migrates_all_template_references_and_registered_entity_field_rows() {
    let migration = LocalEntityMigration::new(
        3,
        [
            (LocalEntityId::new(0), LocalEntityId::new(0)),
            (LocalEntityId::new(1), LocalEntityId::new(2)),
            (LocalEntityId::new(2), LocalEntityId::new(1)),
        ],
    )
    .unwrap();
    let old = template();
    let migrated = migration.migrate_template(&old).unwrap();
    assert_eq!(migrated.names.get("root"), Some(LocalEntityId::new(0)));
    assert_eq!(migrated.names.get("child"), Some(LocalEntityId::new(2)));
    assert_eq!(
        migrated.tiers.tier_of(LocalEntityId::new(1)),
        crate::ResidencyTier::Proxy
    );
    assert_eq!(
        migrated.tiers.tier_of(LocalEntityId::new(2)),
        crate::ResidencyTier::Interactive
    );
    assert_eq!(
        migrated.plan.hierarchy.as_ref(),
        &[
            (LocalEntityId::new(2), LocalEntityId::new(0)),
            (LocalEntityId::new(1), LocalEntityId::new(0))
        ]
    );
    assert_eq!(
        migrated.plan.entity_valued_fields[0].local,
        LocalEntityId::new(0)
    );
    let bytes = &migrated.plan.groups[0].columns[0].blob;
    assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 0);
    assert_eq!(&bytes[4..8], &[0xAA, 0xBB, 0xCC, 0xDD]);
}

#[test]
fn migrates_persistence_and_structural_ids_but_preserves_reserved_ids_and_values() {
    let migration = LocalEntityMigration::new(
        3,
        [
            (LocalEntityId::new(0), LocalEntityId::new(0)),
            (LocalEntityId::new(1), LocalEntityId::new(2)),
            (LocalEntityId::new(2), LocalEntityId::new(1)),
        ],
    )
    .unwrap();
    let old = template();
    let mut overrides = OverrideSet::new();
    overrides.set_property(PropertyOverride::new(
        LocalEntityId::new(0),
        ComponentTypeId::from_raw(7),
        FieldPath::parse("x").unwrap(),
        OverrideValue::U64(42),
    ));
    overrides.push_structural(StructuralOp::AddEntity {
        local: LocalEntityId::reserved(0),
        parent: LocalEntityId::new(1),
        archetype: ArchetypeSignature::default(),
        data: vec![1, 2],
    });
    overrides.push_structural(StructuralOp::RemoveEntity {
        local: LocalEntityId::reserved(0),
    });
    let migrated = migration.migrate_overrides(&overrides).unwrap();
    assert_eq!(migrated.properties()[0].target, LocalEntityId::new(0));
    assert_eq!(migrated.properties()[0].value, OverrideValue::U64(42));
    assert!(
        matches!(migrated.structural()[0], StructuralOp::AddEntity { local, parent, .. }
        if local == LocalEntityId::reserved(0) && parent == LocalEntityId::new(2))
    );

    let map = crate::PersistentEntityMap::for_template(&old);
    let snapshot = SceneInstancePersistence::capture(&old, None, &overrides, &map).snapshot;
    let migrated_snapshot = migration.migrate_persistence(&snapshot).unwrap();
    assert_eq!(migrated_snapshot.properties[0].local, LocalEntityId::new(0));
    assert_eq!(
        migrated_snapshot.properties[0].persistent,
        snapshot.properties[0].persistent
    );
}

#[test]
fn migrates_component_and_field_identity_without_changing_values() {
    let entities = LocalEntityMigration::identity(1);
    let old_component = ComponentTypeId::from_raw(7);
    let new_component = ComponentTypeId::from_raw(8);
    let old_path = FieldPath::parse("translation.x").unwrap();
    let new_path = FieldPath::parse("position.horizontal").unwrap();
    let fields = FieldIdentityMigration::new([(
        (old_component, old_path.clone()),
        (new_component, new_path.clone()),
    )])
    .unwrap();
    let source = PropertyOverride::new(
        LocalEntityId::new(0),
        old_component,
        old_path,
        OverrideValue::F32(3.5),
    );
    let migrated = entities.migrate_property(&source, &fields).unwrap();
    assert_eq!(migrated.component, new_component);
    assert_eq!(migrated.path, new_path);
    assert_eq!(migrated.value, OverrideValue::F32(3.5));
    assert!(matches!(
        entities.migrate_property(&source, &FieldIdentityMigration::default()),
        Err(FieldIdentityMigrationError::MissingField { .. })
    ));
    assert!(matches!(
        FieldIdentityMigration::new([
            (
                (old_component, FieldPath::parse("a").unwrap()),
                (new_component, FieldPath::parse("x").unwrap())
            ),
            (
                (old_component, FieldPath::parse("b").unwrap()),
                (new_component, FieldPath::parse("x").unwrap())
            ),
        ]),
        Err(FieldIdentityMigrationError::DuplicateTarget { .. })
    ));

    let mut overrides = OverrideSet::new();
    overrides.set_property(source.clone());
    let snapshot = SceneInstancePersistence {
        template: StableGuid::from_u128(9),
        instance: None,
        properties: vec![crate::PersistedPropertyOverride {
            local: LocalEntityId::new(0),
            persistent: None,
            component: old_component,
            path: FieldPath::parse("translation.x").unwrap(),
            value: OverrideValue::F32(3.5),
        }],
        structural: Vec::new(),
    };
    let migrated_snapshot = entities
        .migrate_persistence_with_fields(&snapshot, &fields)
        .unwrap();
    assert_eq!(migrated_snapshot.properties[0].component, new_component);
    assert_eq!(migrated_snapshot.properties[0].path, new_path);
    assert_eq!(
        migrated_snapshot.properties[0].value,
        OverrideValue::F32(3.5)
    );
    assert_eq!(
        entities
            .migrate_overrides_with_fields(&overrides, &fields)
            .unwrap()
            .properties()[0]
            .path,
        FieldPath::parse("position.horizontal").unwrap()
    );
}
