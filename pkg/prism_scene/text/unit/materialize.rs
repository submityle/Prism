//! Unit tests for the `materialize` module (migrated from `src/materialize.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/materialize.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::materialize::*;
use crate::overrides::ArchetypeSignature;
use crate::overrides::ComponentTypeId;
use crate::plan::{ArchetypeGroup, Column};
use crate::plan::{FieldSlot, InstantiationPlan};
use crate::residency::ResidencyTier;
use alloc::boxed::Box;
use alloc::sync::Arc;
use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::world::World;
use prism_reflect::Reflect;

#[derive(Reflect, Clone, Debug, PartialEq, Eq)]
struct Payload {
    value: u32,
    target_bits: u64,
}
impl Component for Payload {}

fn row(value: u32, target: u32) -> [u8; 8] {
    let mut bytes = [0; 8];
    bytes[..4].copy_from_slice(&value.to_le_bytes());
    bytes[4..].copy_from_slice(&target.to_le_bytes());
    bytes
}

fn plan(blob: Vec<u8>, count: u32, slots: Vec<FieldSlot>) -> InstantiationPlan {
    let component = ComponentTypeId::of::<Payload>();
    InstantiationPlan {
        entity_count: count,
        groups: Box::new([ArchetypeGroup::new(
            ArchetypeSignature::new(alloc::vec![component]),
            (0..count).map(LocalEntityId::new).collect(),
            Box::new([Column::new(component, Arc::<[u8]>::from(blob))]),
        )]),
        entity_valued_fields: slots.into_boxed_slice(),
        hierarchy: (1..count)
            .map(|local| (LocalEntityId::new(local), LocalEntityId::new(0)))
            .collect(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

fn registry(world: &mut World, fail_on: Option<u32>) -> MaterializerRegistry {
    world.register_reflect_component::<Payload>();
    let mut registry = MaterializerRegistry::new();
    registry
        .register(
            ComponentTypeId::of::<Payload>(),
            ComponentMaterializer::new(
                RowLayout::new(8, 4),
                move |bytes| {
                    let value = u32::from_le_bytes(bytes[..4].try_into().unwrap());
                    if fail_on == Some(value) {
                        return Err(MaterializeFailure(9));
                    }
                    Ok(Payload {
                        value,
                        target_bits: 0,
                    })
                },
                |value, fields| {
                    if let Some(field) = fields.first() {
                        value.target_bits = field.entity.to_bits();
                    }
                    Ok(())
                },
            ),
        )
        .unwrap();
    registry
}

#[test]
fn materializes_rows_and_remaps_slots_to_runtime_entities() {
    let mut world = World::new();
    let registry = registry(&mut world, None);
    let slots = (0..2)
        .map(|local| FieldSlot {
            local: LocalEntityId::new(local),
            group: 0,
            column: 0,
            byte_offset: 4,
        })
        .collect();
    let scene = materialize_plan(
        &mut world,
        &plan([row(11, 1), row(22, 0)].concat(), 2, slots),
        &registry,
    )
    .unwrap();
    let first = scene.spawn.resolve(LocalEntityId::new(0)).unwrap();
    let second = scene.spawn.resolve(LocalEntityId::new(1)).unwrap();
    assert_eq!(world.get::<Payload>(first).unwrap().value, 11);
    assert_eq!(
        world.get::<Payload>(first).unwrap().target_bits,
        second.to_bits()
    );
    assert_eq!(world.get::<Payload>(second).unwrap().value, 22);
    assert_eq!(
        world.get::<Payload>(second).unwrap().target_bits,
        first.to_bits()
    );
    let root = scene
        .attach_instance(
            &mut world,
            StableGuid::from_u128(0xabc),
            ResidencyTier::Interactive,
        )
        .unwrap();
    assert_eq!(
        world.get::<crate::SceneInstance>(root).unwrap().template,
        StableGuid::from_u128(0xabc)
    );
}

#[test]
fn decode_error_rolls_back_reserved_entities_before_component_writes() {
    let mut world = World::new();
    let registry = registry(&mut world, Some(22));
    let before = world.entities().len();
    let error = materialize_plan(
        &mut world,
        &plan([row(11, 0), row(22, 0)].concat(), 2, Vec::new()),
        &registry,
    )
    .unwrap_err();
    assert!(matches!(error, MaterializeError::Decode { code: 9, .. }));
    assert_eq!(world.entities().len(), before);
}

#[test]
fn missing_registration_is_reported_before_reservation() {
    let mut world = World::new();
    let before = world.entities().len();
    let error = materialize_plan(
        &mut world,
        &plan(row(7, 0).to_vec(), 1, Vec::new()),
        &MaterializerRegistry::new(),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        MaterializeError::MissingRegistration { .. }
    ));
    assert_eq!(world.entities().len(), before);
}

#[test]
fn budget_preflight_rejects_before_reserving_world_entities() {
    let mut world = World::new();
    let registry = registry(&mut world, None);
    let before = world.entities().len();
    let error = materialize_plan_with_limits(
        &mut world,
        &plan([row(7, 0), row(8, 0)].concat(), 2, Vec::new()),
        &registry,
        MaterializeLimits {
            max_entities: 1,
            ..MaterializeLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(
        error,
        MaterializeError::ResourceLimit {
            kind: "entities",
            limit: 1,
            found: 2,
        }
    );
    assert_eq!(world.entities().len(), before);
}

#[test]
fn row_and_blob_budgets_are_checked_before_decode() {
    let mut world = World::new();
    let registry = registry(&mut world, None);
    let scene_plan = plan([row(7, 0), row(8, 0)].concat(), 2, Vec::new());

    let row_error = materialize_plan_with_limits(
        &mut world,
        &scene_plan,
        &registry,
        MaterializeLimits {
            max_rows: 1,
            ..MaterializeLimits::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        row_error,
        MaterializeError::ResourceLimit {
            kind: "rows",
            limit: 1,
            found: 2
        }
    ));

    let blob_error = materialize_plan_with_limits(
        &mut world,
        &scene_plan,
        &registry,
        MaterializeLimits {
            max_blob_bytes: 1,
            ..MaterializeLimits::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        blob_error,
        MaterializeError::ResourceLimit {
            kind: "blob_bytes",
            limit: 1,
            found: 16
        }
    ));
    assert_eq!(world.entities().len(), 0);
}
