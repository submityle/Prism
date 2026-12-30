//! Unit tests for the `property_apply` module (migrated from `src/property_apply.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/property_apply.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::overrides::ComponentTypeId;
use crate::overrides::{OverrideValue, PropertyOverride};
use crate::path::FieldPath;
use crate::property_apply::*;
use alloc::string::String;
use alloc::vec;
use prism_ecs::component::Component;
use prism_ecs::world::World;
use prism_reflect::Reflect;

#[derive(Clone, Debug, Reflect, PartialEq)]
struct Settings {
    speed: u64,
    enabled: bool,
    label: String,
    values: Vec<u64>,
}
impl Component for Settings {}

fn property(path: &str, value: OverrideValue) -> PropertyOverride {
    PropertyOverride::new(
        crate::identity::LocalEntityId::new(0),
        ComponentTypeId::of::<Settings>(),
        FieldPath::parse(path).unwrap(),
        value,
    )
}

#[test]
fn applies_exact_scalar_and_string_overrides() {
    let mut world = World::new();
    world.register_reflect_component::<Settings>();
    let entity = world.spawn(Settings {
        speed: 2,
        enabled: false,
        label: String::from("old"),
        values: vec![1, 2],
    });
    apply_property_override(
        &mut world,
        entity,
        &property("speed", OverrideValue::U64(9)),
    )
    .unwrap();
    apply_property_override(
        &mut world,
        entity,
        &property("label", OverrideValue::Str(String::from("new"))),
    )
    .unwrap();
    let settings = world.get::<Settings>(entity).unwrap();
    assert_eq!(settings.speed, 9);
    assert_eq!(settings.label, "new");
    apply_property_override(
        &mut world,
        entity,
        &property("values.1", OverrideValue::U64(8)),
    )
    .unwrap();
    assert_eq!(world.get::<Settings>(entity).unwrap().values, vec![1, 8]);
}

#[test]
fn rejects_mismatch_opaque_values_and_missing_components() {
    let mut world = World::new();
    world.register_reflect_component::<Settings>();
    let entity = world.spawn(Settings {
        speed: 2,
        enabled: false,
        label: String::from("old"),
        values: vec![1, 2],
    });
    assert_eq!(
        apply_property_override(
            &mut world,
            entity,
            &property("speed", OverrideValue::I64(9))
        ),
        Err(PropertyApplyError::TypeMismatch)
    );
    assert_eq!(
        apply_property_override(
            &mut world,
            entity,
            &property("speed", OverrideValue::Bytes(vec![9]))
        ),
        Err(PropertyApplyError::UnsupportedValue)
    );
    let other = world.spawn(());
    assert_eq!(
        apply_property_override(&mut world, other, &property("speed", OverrideValue::U64(9))),
        Err(PropertyApplyError::MissingComponent)
    );
}

#[test]
fn batch_application_is_atomic_on_later_failure() {
    let mut world = World::new();
    world.register_reflect_component::<Settings>();
    let entity = world.spawn(Settings {
        speed: 2,
        enabled: false,
        label: String::from("old"),
        values: vec![1, 2],
    });
    let valid = property("speed", OverrideValue::U64(9));
    let invalid = property("label", OverrideValue::I64(4));
    assert_eq!(
        apply_property_overrides(&mut world, entity, &[valid, invalid]),
        Err(PropertyApplyError::TypeMismatch)
    );
    let settings = world.get::<Settings>(entity).unwrap();
    assert_eq!(settings.speed, 2);
    assert_eq!(settings.label, "old");
}
