//! Unit tests for the `runtime` module (migrated from `src/runtime.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/runtime.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::instantiate::{despawn_instance, TypedSpawnPlan};
use crate::override_replay::StructuralDecoderRegistry;
use crate::overrides::OverrideSet;
use crate::overrides::{ArchetypeSignature, ComponentTypeId, OverrideValue, StructuralOp};
use crate::path::FieldPath;
use crate::plan::{ArchetypeGroup, InstantiationPlan};
use crate::residency::ResidencyTier;
use crate::runtime::*;
use crate::template::SceneTemplate;
use alloc::boxed::Box;
use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::world::World;
use prism_reflect::Reflect;

#[derive(Clone, Debug, PartialEq, Reflect)]
struct RuntimeMarker {
    value: u64,
}
impl Component for RuntimeMarker {}

fn template() -> SceneTemplate {
    SceneTemplate::new(
        StableGuid::from_u128(0x55),
        InstantiationPlan {
            entity_count: 1,
            groups: Box::new([ArchetypeGroup::new(
                ArchetypeSignature::default(),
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
fn empty_scene_transaction_installs_and_cleans_up_anchor() {
    let mut world = World::new();
    let scene = template();
    let spawn = spawn_scene(
        &mut world,
        &scene,
        TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), ()),
        None,
        ResidencyTier::Interactive,
    )
    .unwrap();
    let root = spawn.root.unwrap();
    assert_eq!(
        world.get::<crate::SceneInstance>(root).unwrap().template,
        scene.guid
    );
    assert_eq!(despawn_instance(&mut world, &spawn), 1);
    assert_eq!(world.entity_count(), 0);
}

#[test]
fn registry_scene_transaction_replays_structure_and_properties() {
    let mut world = World::new();
    world.register_reflect_component::<RuntimeMarker>();
    let scene = template();
    let mut registry = StructuralDecoderRegistry::new();
    registry
        .register(ComponentTypeId::of::<RuntimeMarker>(), |bytes| {
            let bytes = bytes.get(..8).ok_or(crate::StructuralDecodeFailure(1))?;
            Ok(RuntimeMarker {
                value: u64::from_le_bytes(bytes.try_into().unwrap()),
            })
        })
        .unwrap();
    let component = ComponentTypeId::of::<RuntimeMarker>();
    let mut overrides = OverrideSet::new();
    overrides.push_structural(StructuralOp::AddComponent {
        target: LocalEntityId::new(0),
        component,
        data: 7u64.to_le_bytes().to_vec(),
    });
    overrides.set_property(crate::PropertyOverride::new(
        LocalEntityId::new(0),
        component,
        FieldPath::parse("value").unwrap(),
        OverrideValue::U64(9),
    ));

    let spawn = spawn_scene_with_registry(
        &mut world,
        &scene,
        TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), ()),
        Some(&overrides),
        &registry,
        ResidencyTier::Interactive,
    )
    .unwrap();
    assert_eq!(
        world.get::<RuntimeMarker>(spawn.root.unwrap()),
        Some(&RuntimeMarker { value: 9 })
    );
    assert_eq!(world.entity_count(), 1);
    assert_eq!(despawn_instance(&mut world, &spawn), 1);
}
