//! Unit tests for the `override_replay` module (migrated from `src/override_replay.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/override_replay.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::instantiate::{spawn_typed_plan, TypedSpawnPlan};
use crate::override_replay::*;
use crate::overrides::OverrideValue;
use crate::overrides::{ComponentTypeId, OverrideSet, PropertyOverride, StructuralOp};
use crate::path::FieldPath;
use crate::plan::{ArchetypeGroup, InstantiationPlan};
use prism_ecs::component::Component;
use prism_ecs::world::World;
use prism_reflect::Reflect;

#[derive(Clone, Debug, Reflect, PartialEq)]
struct Settings {
    speed: u64,
    label: String,
}
impl Component for Settings {}

fn plan(count: u32) -> InstantiationPlan {
    InstantiationPlan {
        entity_count: count,
        groups: if count == 0 {
            Box::new([])
        } else {
            Box::new([ArchetypeGroup::new(
                Default::default(),
                (0..count).map(LocalEntityId::new).collect(),
                Box::new([]),
            )])
        },
        entity_valued_fields: Box::new([]),
        hierarchy: (1..count)
            .map(|local| (LocalEntityId::new(local), LocalEntityId::new(0)))
            .collect(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

fn property(target: u32, path: &str, value: OverrideValue) -> PropertyOverride {
    PropertyOverride::new(
        LocalEntityId::new(target),
        ComponentTypeId::of::<Settings>(),
        FieldPath::parse(path).unwrap(),
        value,
    )
}

#[test]
fn replays_properties_through_instance_remap() {
    let mut world = World::new();
    world.register_reflect_component::<Settings>();
    let spawn = spawn_typed_plan(
        &mut world,
        &plan(1),
        TypedSpawnPlan::new().with_bundle(
            LocalEntityId::new(0),
            Settings {
                speed: 2,
                label: "old".into(),
            },
        ),
    )
    .unwrap();
    let mut overrides = OverrideSet::new();
    overrides.set_property(property(0, "speed", OverrideValue::U64(9)));
    overrides.set_property(property(0, "label", OverrideValue::Str("new".into())));

    replay_overrides(&mut world, &spawn, &overrides).unwrap();
    assert_eq!(
        world
            .get::<Settings>(spawn.resolve(LocalEntityId::new(0)).unwrap())
            .unwrap(),
        &Settings {
            speed: 9,
            label: "new".into()
        }
    );
}

#[test]
fn invalid_later_group_leaves_earlier_group_untouched() {
    let mut world = World::new();
    world.register_reflect_component::<Settings>();
    let spawn = spawn_typed_plan(
        &mut world,
        &plan(2),
        TypedSpawnPlan::new()
            .with_bundle(
                LocalEntityId::new(0),
                Settings {
                    speed: 2,
                    label: "a".into(),
                },
            )
            .with_bundle(
                LocalEntityId::new(1),
                Settings {
                    speed: 3,
                    label: "b".into(),
                },
            ),
    )
    .unwrap();
    let mut overrides = OverrideSet::new();
    overrides.set_property(property(0, "speed", OverrideValue::U64(9)));
    overrides.set_property(property(1, "speed", OverrideValue::I64(9)));

    assert!(matches!(
        replay_overrides(&mut world, &spawn, &overrides),
        Err(OverrideReplayError::Property(_))
    ));
    assert_eq!(
        world
            .get::<Settings>(spawn.resolve(LocalEntityId::new(0)).unwrap())
            .unwrap()
            .speed,
        2
    );
}

fn settings_decoder(bytes: &[u8]) -> Result<Settings, StructuralDecodeFailure> {
    if bytes.len() < 16 {
        return Err(StructuralDecodeFailure(1));
    }
    let speed = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let label_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let end = 16usize.saturating_add(label_len);
    let Some(label) = bytes.get(16..end) else {
        return Err(StructuralDecodeFailure(2));
    };
    let label = String::from_utf8(label.to_vec()).map_err(|_| StructuralDecodeFailure(3))?;
    Ok(Settings { speed, label })
}

#[test]
fn structural_component_replay_uses_registered_decoder_and_updates_state() {
    let mut world = World::new();
    world.register_reflect_component::<Settings>();
    let spawn = spawn_typed_plan(
        &mut world,
        &plan(1),
        TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), ()),
    )
    .unwrap();
    let mut registry = StructuralDecoderRegistry::new();
    registry
        .register(ComponentTypeId::of::<Settings>(), settings_decoder)
        .unwrap();
    let mut overrides = OverrideSet::new();
    overrides.push_structural(StructuralOp::AddComponent {
        target: LocalEntityId::new(0),
        component: ComponentTypeId::of::<Settings>(),
        data: [
            9u64.to_le_bytes().as_slice(),
            3u64.to_le_bytes().as_slice(),
            b"new".as_slice(),
        ]
        .concat(),
    });

    let mut live = spawn;
    replay_overrides_with_registry(&mut world, &mut live, &overrides, &registry).unwrap();
    assert_eq!(
        world.get::<Settings>(live.resolve(LocalEntityId::new(0)).unwrap()),
        Some(&Settings {
            speed: 9,
            label: "new".into()
        })
    );
}

#[test]
fn add_and_remove_entity_replay_preserves_local_mapping_invariants() {
    let mut world = World::new();
    let mut live = spawn_typed_plan(
        &mut world,
        &plan(1),
        TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), ()),
    )
    .unwrap();
    let local = LocalEntityId::reserved(0);
    let mut overrides = OverrideSet::new();
    overrides.push_structural(StructuralOp::AddEntity {
        local,
        parent: LocalEntityId::new(0),
        archetype: Default::default(),
        data: vec![],
    });
    replay_overrides_with_registry(
        &mut world,
        &mut live,
        &overrides,
        &StructuralDecoderRegistry::new(),
    )
    .unwrap();
    let added = live.resolve(local).unwrap();
    assert!(world.contains(added));
    assert!(world.has_relation::<prism_ecs::hierarchy::ChildOf>(
        added,
        live.resolve(LocalEntityId::new(0)).unwrap()
    ));

    let mut remove = OverrideSet::new();
    remove.push_structural(StructuralOp::RemoveEntity { local });
    replay_overrides_with_registry(
        &mut world,
        &mut live,
        &remove,
        &StructuralDecoderRegistry::new(),
    )
    .unwrap();
    assert!(!world.contains(added));
    assert!(live.resolve(local).is_none());
}
