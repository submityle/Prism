//! Unit tests for the `layers` module (migrated from `src/layers.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/layers.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::layers::{compose_layers, OverrideCompositionError};
use crate::overrides::{
    ComponentTypeId, OverrideSet, OverrideValue, PropertyOverride, StructuralOp,
};
use crate::path::FieldPath;
use alloc::vec;

fn prop(target: u32, component: u64, path: &str, value: f32) -> PropertyOverride {
    PropertyOverride::new(
        LocalEntityId::new(target),
        ComponentTypeId::from_raw(component),
        FieldPath::parse(path).unwrap(),
        OverrideValue::F32(value),
    )
}

#[test]
fn upper_layer_property_replaces_lower() {
    let mut base = OverrideSet::new();
    base.set_property(prop(0, 1, "scale.x", 1.0));
    base.set_property(prop(0, 1, "scale.y", 1.0));

    let mut variant = OverrideSet::new();
    variant.set_property(prop(0, 1, "scale.x", 3.0));

    let composed = compose_layers(&[base, variant]);
    assert!(composed.orphans.is_empty());
    assert_eq!(composed.effective.property_count(), 2);
    let x = FieldPath::parse("scale.x").unwrap();
    assert_eq!(
        composed
            .effective
            .property(LocalEntityId::new(0), ComponentTypeId::from_raw(1), &x)
            .unwrap()
            .value,
        OverrideValue::F32(3.0),
        "the upper layer's value wins"
    );
}

#[test]
fn removal_orphans_lower_property_and_reports_it() {
    let mut base = OverrideSet::new();
    base.set_property(prop(1, 2, "health", 50.0));

    let mut instance = OverrideSet::new();
    instance.push_structural(StructuralOp::RemoveEntity {
        local: LocalEntityId::new(1),
    });

    let composed = compose_layers(&[base, instance]);
    assert_eq!(composed.orphans.len(), 1);
    assert_eq!(composed.orphans[0].0, LocalEntityId::new(1));
    assert_eq!(composed.effective.property_count(), 0);
    assert_eq!(composed.effective.structural_count(), 1);
}

#[test]
fn three_layers_compose_in_order() {
    let mut a = OverrideSet::new();
    a.set_property(prop(0, 1, "v", 1.0));
    let mut b = OverrideSet::new();
    b.set_property(prop(0, 1, "w", 2.0));
    let mut c = OverrideSet::new();
    c.set_property(prop(0, 1, "v", 9.0));

    let composed = compose_layers(&[a, b, c]);
    assert_eq!(composed.effective.property_count(), 2);
    let v = FieldPath::parse("v").unwrap();
    assert_eq!(
        composed
            .effective
            .property(LocalEntityId::new(0), ComponentTypeId::from_raw(1), &v)
            .unwrap()
            .value,
        OverrideValue::F32(9.0)
    );
}

#[test]
fn empty_stack_composes_to_empty() {
    let composed = compose_layers(&[]);
    assert!(composed.effective.is_empty());
    assert!(composed.orphans.is_empty());
    assert!(composed.errors.is_empty());
}

#[test]
fn duplicate_remove_entity_across_layers_is_reported_and_not_replayed() {
    let mut lower = OverrideSet::new();
    lower.push_structural(StructuralOp::RemoveEntity {
        local: LocalEntityId::new(0),
    });
    let mut upper = OverrideSet::new();
    upper.push_structural(StructuralOp::RemoveEntity {
        local: LocalEntityId::new(0),
    });
    assert!(lower.validate_for_template(1).is_ok());
    assert!(upper.validate_for_template(1).is_ok());

    let composed = compose_layers(&[lower, upper]);
    assert_eq!(composed.effective.structural_count(), 1);
    assert_eq!(
        composed.errors,
        vec![OverrideCompositionError::DuplicateRemoveEntity {
            local: LocalEntityId::new(0),
            first_layer: 0,
            layer: 1,
        }]
    );
}

#[test]
fn duplicate_add_entity_across_layers_is_reported_and_not_replayed() {
    let add = || StructuralOp::AddEntity {
        local: LocalEntityId::reserved(0),
        parent: LocalEntityId::new(0),
        archetype: Default::default(),
        data: vec![],
    };
    let mut lower = OverrideSet::new();
    lower.push_structural(add());
    let mut upper = OverrideSet::new();
    upper.push_structural(add());
    assert!(lower.validate_for_template(1).is_ok());
    assert!(upper.validate_for_template(1).is_ok());

    let composed = compose_layers(&[lower, upper]);
    assert_eq!(composed.effective.structural_count(), 1);
    assert_eq!(
        composed.errors,
        vec![OverrideCompositionError::DuplicateAddEntity {
            local: LocalEntityId::reserved(0),
            first_layer: 0,
            layer: 1,
        }]
    );
}

#[test]
fn inverse_component_operations_across_layers_are_preserved() {
    let component = ComponentTypeId::from_raw(7);
    let mut add = OverrideSet::new();
    add.push_structural(StructuralOp::AddComponent {
        target: LocalEntityId::new(0),
        component,
        data: vec![1],
    });
    let mut remove = OverrideSet::new();
    remove.push_structural(StructuralOp::RemoveComponent {
        target: LocalEntityId::new(0),
        component,
    });
    let mut add_again = OverrideSet::new();
    add_again.push_structural(StructuralOp::AddComponent {
        target: LocalEntityId::new(0),
        component,
        data: vec![2],
    });

    let composed = compose_layers(&[add, remove, add_again]);
    assert!(composed.errors.is_empty());
    assert_eq!(composed.effective.structural_count(), 3);
    assert!(matches!(
        &composed.effective.structural()[2],
        StructuralOp::AddComponent { data, .. } if data == &vec![2]
    ));
}

#[test]
fn duplicate_component_removal_across_layers_is_reported() {
    let component = ComponentTypeId::from_raw(7);
    let mut lower = OverrideSet::new();
    lower.push_structural(StructuralOp::RemoveComponent {
        target: LocalEntityId::new(0),
        component,
    });
    let mut upper = OverrideSet::new();
    upper.push_structural(StructuralOp::RemoveComponent {
        target: LocalEntityId::new(0),
        component,
    });
    assert!(lower.validate_for_template(1).is_ok());
    assert!(upper.validate_for_template(1).is_ok());

    let composed = compose_layers(&[lower, upper]);
    assert_eq!(composed.effective.structural_count(), 1);
    assert_eq!(
        composed.errors,
        vec![OverrideCompositionError::DuplicateRemoveComponent {
            target: LocalEntityId::new(0),
            component,
            first_layer: 0,
            layer: 1,
        }]
    );
}

#[test]
fn remove_component_drops_property_override_and_reports_orphan() {
    let component = ComponentTypeId::from_raw(7);
    let mut lower = OverrideSet::new();
    lower.set_property(prop(0, 7, "health", 100.0));
    let mut upper = OverrideSet::new();
    upper.push_structural(StructuralOp::RemoveComponent {
        target: LocalEntityId::new(0),
        component,
    });

    let composed = compose_layers(&[lower, upper]);
    assert!(composed.errors.is_empty());
    assert_eq!(composed.effective.property_count(), 0);
    assert_eq!(composed.effective.structural_count(), 1);
    assert_eq!(
        composed.orphans,
        vec![(
            LocalEntityId::new(0),
            component,
            FieldPath::parse("health").unwrap()
        )]
    );
}
