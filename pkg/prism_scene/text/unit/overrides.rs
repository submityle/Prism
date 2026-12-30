//! Unit tests for the `overrides` module (migrated from `src/overrides.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/overrides.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::overrides::{
    ArchetypeSignature, ComponentTypeId, OverrideSet, OverrideValue, PropertyOverride, StructuralOp,
};
use crate::path::FieldPath;
use alloc::vec;

struct Transform;
struct Health;

fn ov(target: u32, component: ComponentTypeId, path: &str, value: f32) -> PropertyOverride {
    PropertyOverride::new(
        LocalEntityId::new(target),
        component,
        FieldPath::parse(path).unwrap(),
        OverrideValue::F32(value),
    )
}

#[test]
fn component_type_id_is_stable_and_distinct() {
    assert_eq!(
        ComponentTypeId::of::<Transform>(),
        ComponentTypeId::of::<Transform>()
    );
    assert_ne!(
        ComponentTypeId::of::<Transform>(),
        ComponentTypeId::of::<Health>()
    );
    assert_eq!(ComponentTypeId::from_raw(7).raw(), 7);
}

#[test]
fn archetype_signature_sorts_and_dedups() {
    let a = ComponentTypeId::of::<Transform>();
    let b = ComponentTypeId::of::<Health>();
    let s = ArchetypeSignature::new(vec![b, a, b]);
    assert_eq!(s.len(), 2);
    assert!(s.contains(a) && s.contains(b));
    assert_eq!(s, ArchetypeSignature::new(vec![a, b]));
    assert!(ArchetypeSignature::default().is_empty());
}

#[test]
fn property_override_dedups_last_write_wins() {
    let t = ComponentTypeId::of::<Transform>();
    let mut set = OverrideSet::new();
    assert!(set.is_empty());

    assert_eq!(set.set_property(ov(1, t, "translation.x", 1.0)), None);
    let previous = set
        .set_property(ov(1, t, "translation.x", 2.0))
        .expect("second write replaces the first");
    assert_eq!(previous.value, OverrideValue::F32(1.0));
    assert_eq!(set.property_count(), 1, "the key is unique");

    // A different path is a distinct key.
    set.set_property(ov(1, t, "translation.y", 3.0));
    assert_eq!(set.property_count(), 2);

    let path = FieldPath::parse("translation.x").unwrap();
    assert_eq!(
        set.property(LocalEntityId::new(1), t, &path).unwrap().value,
        OverrideValue::F32(2.0)
    );
}

#[test]
fn remove_property_matches_key() {
    let t = ComponentTypeId::of::<Transform>();
    let mut set = OverrideSet::new();
    set.set_property(ov(1, t, "translation.x", 1.0));
    set.set_property(ov(1, t, "translation.y", 2.0));

    let path = FieldPath::parse("translation.x").unwrap();
    let removed = set.remove_property(LocalEntityId::new(1), t, &path);
    assert!(removed.is_some());
    assert_eq!(set.property_count(), 1);
    assert_eq!(set.remove_property(LocalEntityId::new(1), t, &path), None);
}

#[test]
fn drop_orphans_evicts_overrides_for_removed_entities() {
    let t = ComponentTypeId::of::<Transform>();
    let mut set = OverrideSet::new();
    set.set_property(ov(1, t, "translation.x", 1.0));
    set.set_property(ov(2, t, "translation.x", 2.0));
    set.push_structural(StructuralOp::RemoveEntity {
        local: LocalEntityId::new(1),
    });

    assert_eq!(set.removed_entities(), vec![LocalEntityId::new(1)]);
    let orphans = set.drop_orphans();
    assert_eq!(orphans.len(), 1);
    assert_eq!(orphans[0].0, LocalEntityId::new(1));
    assert_eq!(set.property_count(), 1, "the surviving target is kept");
    assert!(set.property_count() == 1);
    // The kept override is the one for target 2.
    assert_eq!(set.properties()[0].target, LocalEntityId::new(2));
}

#[test]
fn drop_orphans_is_a_noop_without_removals() {
    let t = ComponentTypeId::of::<Transform>();
    let mut set = OverrideSet::new();
    set.set_property(ov(1, t, "translation.x", 1.0));
    assert!(set.drop_orphans().is_empty());
    assert_eq!(set.property_count(), 1);
}

#[test]
fn drop_orphans_evicts_properties_for_removed_components() {
    let component = ComponentTypeId::from_raw(9);
    let mut set = OverrideSet::new();
    set.set_property(ov(0, component, "value", 1.0));
    set.push_structural(StructuralOp::RemoveComponent {
        target: LocalEntityId::new(0),
        component,
    });
    let orphans = set.drop_orphans();
    assert_eq!(orphans.len(), 1);
    assert_eq!(orphans[0].1, component);
    assert!(set.properties().is_empty());
}

#[test]
fn structural_ops_are_ordered_and_non_empty() {
    let h = ComponentTypeId::of::<Health>();
    let mut set = OverrideSet::new();
    set.push_structural(StructuralOp::RemoveComponent {
        target: LocalEntityId::new(0),
        component: h,
    });
    set.push_structural(StructuralOp::RemoveEntity {
        local: LocalEntityId::new(0),
    });
    assert_eq!(set.structural_count(), 2);
    assert!(!set.is_empty());
}

fn add_entity(set: &mut OverrideSet, local: u32, parent: u32) {
    set.push_structural(StructuralOp::AddEntity {
        local: LocalEntityId::new(local),
        parent: LocalEntityId::new(parent),
        archetype: ArchetypeSignature::default(),
        data: vec![],
    });
}

#[test]
fn validate_accepts_base_and_declared_added_property_targets() {
    let component = ComponentTypeId::from_raw(1);
    let mut set = OverrideSet::new();
    add_entity(&mut set, LocalEntityId::RESERVED_BASE, 0);
    set.set_property(ov(0, component, "x", 1.0));
    set.set_property(ov(LocalEntityId::RESERVED_BASE, component, "x", 2.0));
    assert_eq!(set.validate_for_template(1), Ok(()));
}

#[test]
fn validate_rejects_property_target_outside_base_and_additions() {
    let mut set = OverrideSet::new();
    set.set_property(ov(2, ComponentTypeId::from_raw(1), "x", 1.0));
    assert_eq!(
        set.validate_for_template(2),
        Err(crate::overrides::OverrideError::PropertyTargetMissing {
            target: LocalEntityId::new(2)
        })
    );
}

#[test]
fn validate_rejects_non_reserved_added_id() {
    let mut set = OverrideSet::new();
    add_entity(&mut set, 1, 0);
    assert_eq!(
        set.validate_for_template(2),
        Err(crate::overrides::OverrideError::AddedEntityIdNotReserved {
            local: LocalEntityId::new(1)
        })
    );
}

#[test]
fn validate_rejects_duplicate_added_id() {
    let mut set = OverrideSet::new();
    add_entity(&mut set, LocalEntityId::RESERVED_BASE, 0);
    add_entity(&mut set, LocalEntityId::RESERVED_BASE, 0);
    assert_eq!(
        set.validate_for_template(1),
        Err(crate::overrides::OverrideError::DuplicateAddedEntity {
            local: LocalEntityId::new(LocalEntityId::RESERVED_BASE)
        })
    );
}

#[test]
fn validate_requires_add_parent_to_exist_before_add() {
    let mut set = OverrideSet::new();
    add_entity(
        &mut set,
        LocalEntityId::RESERVED_BASE,
        LocalEntityId::RESERVED_BASE + 1,
    );
    assert_eq!(
        set.validate_for_template(1),
        Err(crate::overrides::OverrideError::AddedEntityParentMissing {
            local: LocalEntityId::new(LocalEntityId::RESERVED_BASE),
            parent: LocalEntityId::new(LocalEntityId::RESERVED_BASE + 1)
        })
    );
}

#[test]
fn validate_rejects_self_parent() {
    let mut set = OverrideSet::new();
    add_entity(
        &mut set,
        LocalEntityId::RESERVED_BASE,
        LocalEntityId::RESERVED_BASE,
    );
    assert_eq!(
        set.validate_for_template(1),
        Err(crate::overrides::OverrideError::ParentIsSelf {
            local: LocalEntityId::new(LocalEntityId::RESERVED_BASE)
        })
    );
}

#[test]
fn validate_rejects_reserved_id_successor_overflow() {
    let mut set = OverrideSet::new();
    add_entity(&mut set, u32::MAX, 0);
    assert_eq!(
        set.validate_for_template(1),
        Err(crate::overrides::OverrideError::ReservedIdOverflow {
            local: LocalEntityId::new(u32::MAX)
        })
    );
}

#[test]
fn validate_rejects_sparse_reserved_id() {
    let mut set = OverrideSet::new();
    add_entity(&mut set, LocalEntityId::RESERVED_BASE + 1, 0);
    assert_eq!(
        set.validate_for_template(1),
        Err(crate::overrides::OverrideError::ReservedIdNotDense {
            expected: LocalEntityId::reserved(0),
            found: LocalEntityId::reserved(1),
        })
    );
}

#[test]
fn hierarchy_aware_validation_rejects_dangling_child() {
    let mut set = OverrideSet::new();
    set.push_structural(StructuralOp::RemoveEntity {
        local: LocalEntityId::new(0),
    });
    assert_eq!(
        set.validate_for_template_with_hierarchy(
            2,
            &[(LocalEntityId::new(1), LocalEntityId::new(0))],
        ),
        Err(crate::overrides::OverrideError::RemoveEntityHasLiveChild {
            parent: LocalEntityId::new(0),
            child: LocalEntityId::new(1),
        })
    );
}

#[test]
fn validate_rejects_missing_or_repeated_entity_removal() {
    let mut missing = OverrideSet::new();
    missing.push_structural(StructuralOp::RemoveEntity {
        local: LocalEntityId::new(4),
    });
    assert_eq!(
        missing.validate_for_template(1),
        Err(crate::overrides::OverrideError::RemoveEntityMissing {
            local: LocalEntityId::new(4)
        })
    );

    let mut repeated = OverrideSet::new();
    for _ in 0..2 {
        repeated.push_structural(StructuralOp::RemoveEntity {
            local: LocalEntityId::new(1),
        });
    }
    assert_eq!(
        repeated.validate_for_template(2),
        Err(crate::overrides::OverrideError::DuplicateRemoveEntity {
            local: LocalEntityId::new(1)
        })
    );
}

#[test]
fn validate_component_ops_require_live_target() {
    let mut set = OverrideSet::new();
    set.push_structural(StructuralOp::AddComponent {
        target: LocalEntityId::new(2),
        component: ComponentTypeId::from_raw(1),
        data: vec![],
    });
    assert_eq!(
        set.validate_for_template(2),
        Err(crate::overrides::OverrideError::ComponentTargetMissing {
            target: LocalEntityId::new(2)
        })
    );
}

#[test]
fn plan_validation_rejects_add_of_existing_component_and_remove_of_absent() {
    use crate::plan::{ArchetypeGroup, InstantiationPlan};
    let component = ComponentTypeId::from_raw(7);
    let plan = InstantiationPlan {
        entity_count: 1,
        groups: vec![ArchetypeGroup::new(
            ArchetypeSignature::new(vec![component]),
            vec![LocalEntityId::new(0)].into_boxed_slice(),
            vec![crate::plan::Column::new(component, vec![0u8])].into_boxed_slice(),
        )]
        .into_boxed_slice(),
        entity_valued_fields: vec![].into_boxed_slice(),
        hierarchy: vec![].into_boxed_slice(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    };
    let mut add = OverrideSet::new();
    add.push_structural(StructuralOp::AddComponent {
        target: LocalEntityId::new(0),
        component,
        data: vec![],
    });
    assert!(matches!(
        add.validate_for_plan(&plan),
        Err(crate::overrides::OverrideError::DuplicateAddComponent { .. })
    ));

    let mut remove = OverrideSet::new();
    remove.push_structural(StructuralOp::RemoveComponent {
        target: LocalEntityId::new(0),
        component: ComponentTypeId::from_raw(99),
    });
    assert!(matches!(
        remove.validate_for_plan(&plan),
        Err(crate::overrides::OverrideError::DuplicateRemoveComponent { .. })
    ));
}

#[test]
fn validate_rejects_repeated_add_component() {
    let mut set = OverrideSet::new();
    for _ in 0..2 {
        set.push_structural(StructuralOp::AddComponent {
            target: LocalEntityId::new(0),
            component: ComponentTypeId::from_raw(7),
            data: vec![],
        });
    }
    assert_eq!(
        set.validate_for_template(1),
        Err(crate::overrides::OverrideError::DuplicateAddComponent {
            target: LocalEntityId::new(0),
            component: ComponentTypeId::from_raw(7)
        })
    );
}

#[test]
fn validate_rejects_repeated_remove_component() {
    let mut set = OverrideSet::new();
    for _ in 0..2 {
        set.push_structural(StructuralOp::RemoveComponent {
            target: LocalEntityId::new(0),
            component: ComponentTypeId::from_raw(7),
        });
    }
    assert_eq!(
        set.validate_for_template(1),
        Err(crate::overrides::OverrideError::DuplicateRemoveComponent {
            target: LocalEntityId::new(0),
            component: ComponentTypeId::from_raw(7)
        })
    );
}

#[test]
fn validate_rejects_component_op_after_entity_removal() {
    let mut set = OverrideSet::new();
    set.push_structural(StructuralOp::RemoveEntity {
        local: LocalEntityId::new(0),
    });
    set.push_structural(StructuralOp::RemoveComponent {
        target: LocalEntityId::new(0),
        component: ComponentTypeId::from_raw(7),
    });
    assert_eq!(
        set.validate_for_template(1),
        Err(crate::overrides::OverrideError::ComponentTargetMissing {
            target: LocalEntityId::new(0)
        })
    );
}
