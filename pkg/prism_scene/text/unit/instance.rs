//! Unit tests for the `instance` module (migrated from `src/instance.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/instance.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::{LocalEntityId, PersistentId};
use crate::instance::SceneInstance;
use crate::overrides::{ComponentTypeId, OverrideValue, PropertyOverride};
use crate::path::FieldPath;
use crate::remap::RemapTable;
use crate::residency::ResidencyTier;
use prism_asset::StableGuid;
use prism_ecs::entity::Entity;

fn entity(index: u32, generation: u32) -> Entity {
    Entity::from_bits((u64::from(generation) << 32) | u64::from(index)).unwrap()
}

fn instance() -> SceneInstance {
    let mut remap = RemapTable::new();
    remap.push_base(entity(0, 1));
    remap.push_base(entity(1, 1));
    SceneInstance::new(
        StableGuid::from_u128(0x1234),
        remap,
        ResidencyTier::Interactive,
    )
}

#[test]
fn resolves_locals_through_the_remap() {
    let inst = instance();
    assert_eq!(inst.resolve(LocalEntityId::new(1)), Some(entity(1, 1)));
    assert_eq!(inst.resolve(LocalEntityId::new(9)), None);
}

#[test]
fn overrides_are_lazily_allocated() {
    let mut inst = instance();
    assert!(!inst.has_overrides());
    assert!(inst.overrides().is_none());

    inst.overrides_mut().set_property(PropertyOverride::new(
        LocalEntityId::new(0),
        ComponentTypeId::from_raw(1),
        FieldPath::parse("v").unwrap(),
        OverrideValue::I64(5),
    ));
    assert!(inst.has_overrides());
    assert_eq!(inst.overrides().unwrap().property_count(), 1);
}

#[test]
fn carries_persistent_id() {
    let inst = instance().with_persistent(PersistentId::from_u128(0xabc));
    assert_eq!(inst.persistent, Some(PersistentId::from_u128(0xabc)));
    assert_eq!(inst.tier, ResidencyTier::Interactive);
}
