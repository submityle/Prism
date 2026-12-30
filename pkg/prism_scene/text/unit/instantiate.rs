//! Unit tests for the `instantiate` module (migrated from `src/instantiate.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/instantiate.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::audio::AudioSourceNode;
use crate::identity::LocalEntityId;
use crate::instance::SceneInstance;
use crate::instantiate::*;
use crate::overrides::{ArchetypeSignature, ComponentTypeId};
use crate::plan::{ArchetypeGroup, FieldSlot};
use crate::plan::{InstantiationPlan, PlanError};
use crate::residency::ResidencyTier;
use alloc::boxed::Box;
use alloc::vec;
use core::mem::size_of;
use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::entity::Entity;
use prism_ecs::hierarchy::ChildOf;
use prism_ecs::world::World;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Marker(u32);
impl Component for Marker {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Link(Entity);
impl Component for Link {}

fn plan(locals: &[u32], hierarchy: &[(u32, u32)]) -> InstantiationPlan {
    InstantiationPlan {
        entity_count: locals.len() as u32,
        groups: if locals.is_empty() {
            Box::new([])
        } else {
            Box::new([ArchetypeGroup::new(
                ArchetypeSignature::default(),
                locals.iter().copied().map(LocalEntityId::new).collect(),
                Box::new([]),
            )])
        },
        entity_valued_fields: Box::new([]),
        hierarchy: if hierarchy.is_empty() && !locals.is_empty() {
            locals
                .iter()
                .copied()
                .filter(|&local| local != 0)
                .map(|local| (LocalEntityId::new(local), LocalEntityId::new(0)))
                .collect()
        } else {
            hierarchy
                .iter()
                .map(|&(c, p)| (LocalEntityId::new(c), LocalEntityId::new(p)))
                .collect()
        },
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

#[test]
fn empty_plan_spawns_and_despawns_nothing() {
    let mut world = World::new();
    let spawned = spawn_plan(&mut world, &plan(&[], &[])).unwrap();
    assert_eq!(spawned.root, None);
    assert!(spawned.remap.is_empty());
    assert_eq!(despawn_instance(&mut world, &spawned), 0);
    assert_eq!(
        spawned.attach_instance(
            &mut world,
            StableGuid::from_u128(1),
            ResidencyTier::Interactive,
        ),
        Err(SceneAttachError::EmptyScene)
    );
}

#[test]
fn attach_instance_installs_root_anchor_and_rejects_stale_roots() {
    let mut world = World::new();
    let spawned = spawn_plan(&mut world, &plan(&[0, 1], &[(1, 0)])).unwrap();
    let root = spawned
        .attach_instance(
            &mut world,
            StableGuid::from_u128(0xfeed),
            ResidencyTier::Interactive,
        )
        .unwrap();
    let anchor = world.get::<SceneInstance>(root).expect("root anchor");
    assert_eq!(anchor.template, StableGuid::from_u128(0xfeed));
    assert_eq!(
        anchor.resolve(LocalEntityId::new(1)),
        spawned.resolve(LocalEntityId::new(1))
    );
    assert_eq!(
        spawned.attach_instance(
            &mut world,
            StableGuid::from_u128(0xbeef),
            ResidencyTier::Interactive,
        ),
        Err(SceneAttachError::AlreadyAttached(root))
    );

    despawn_instance(&mut world, &spawned);
    assert_eq!(
        spawned.attach_instance(
            &mut world,
            StableGuid::from_u128(0xfeed),
            ResidencyTier::Interactive,
        ),
        Err(SceneAttachError::StaleRoot(root))
    );
}

#[test]
fn entity_only_hierarchy_is_remapped_and_despawned() {
    let mut world = World::new();
    let spawned = spawn_plan(&mut world, &plan(&[0, 1, 2], &[(1, 0), (2, 1)])).unwrap();
    let root = spawned.resolve(LocalEntityId::new(0)).unwrap();
    let child = spawned.resolve(LocalEntityId::new(1)).unwrap();
    let grandchild = spawned.resolve(LocalEntityId::new(2)).unwrap();
    assert_eq!(spawned.root, Some(root));
    assert!(world.has_relation::<ChildOf>(child, root));
    assert!(world.has_relation::<ChildOf>(grandchild, child));
    assert_eq!(despawn_instance(&mut world, &spawned), 3);
    assert!(!world.contains(root));
    assert!(!world.contains(child));
    assert!(!world.contains(grandchild));
}

#[test]
fn typed_bundle_and_two_instances_are_isolated() {
    let plan = plan(&[0, 1], &[]);
    let mut world = World::new();
    let a = spawn_typed_plan(
        &mut world,
        &plan,
        TypedSpawnPlan::new()
            .with_bundle(LocalEntityId::new(0), Marker(10))
            .with_bundle(LocalEntityId::new(1), Marker(11)),
    )
    .unwrap();
    let b = spawn_typed_plan(
        &mut world,
        &plan,
        TypedSpawnPlan::new()
            .with_bundle(LocalEntityId::new(0), Marker(20))
            .with_bundle(LocalEntityId::new(1), Marker(21)),
    )
    .unwrap();
    let a0 = a.resolve(LocalEntityId::new(0)).unwrap();
    let b0 = b.resolve(LocalEntityId::new(0)).unwrap();
    assert_ne!(a0, b0);
    assert_eq!(world.get::<Marker>(a0), Some(&Marker(10)));
    assert_eq!(world.get::<Marker>(b0), Some(&Marker(20)));
    assert_eq!(despawn_instance(&mut world, &a), 2);
    assert!(world.contains(b0));
}

#[test]
fn typed_audio_source_materializes_only_the_scene_descriptor() {
    let plan = plan(&[0], &[]);
    let source = AudioSourceNode::new(7, 11)
        .with_playing(false)
        .with_looping(true)
        .with_gain(0.25);
    let mut world = World::new();
    let spawned = spawn_typed_plan(
        &mut world,
        &plan,
        TypedSpawnPlan::new().with_audio_source(LocalEntityId::new(0), source),
    )
    .unwrap();
    let entity = spawned.resolve(LocalEntityId::new(0)).unwrap();

    assert_eq!(world.get::<AudioSourceNode>(entity), Some(&source));
    assert_eq!(world.get::<SceneInstance>(entity), None);
}

#[test]
fn typed_constructor_can_remap_a_later_local() {
    let plan = plan(&[0, 1], &[]);
    let mut world = World::new();
    let spawned = spawn_typed_plan(
        &mut world,
        &plan,
        TypedSpawnPlan::new()
            .with_constructor(LocalEntityId::new(0), |context, entity, remap| {
                let target = remap.get(LocalEntityId::new(1)).unwrap();
                context.spawn_at(entity, Link(target)).unwrap();
                Ok(())
            })
            .with_bundle(LocalEntityId::new(1), Marker(7)),
    )
    .unwrap();
    let source = spawned.resolve(LocalEntityId::new(0)).unwrap();
    let target = spawned.resolve(LocalEntityId::new(1)).unwrap();
    assert_eq!(world.get::<Link>(source), Some(&Link(target)));
}

#[test]
fn constructor_can_only_materialize_its_current_local() {
    let mut world = World::new();
    let result = spawn_typed_plan(
        &mut world,
        &plan(&[0, 1], &[]),
        TypedSpawnPlan::new()
            .with_constructor(LocalEntityId::new(0), |context, _, remap| {
                let other = remap.get(LocalEntityId::new(1)).unwrap();
                assert!(matches!(
                    context.spawn_at(other, Marker(1)),
                    Err(SpawnContextError::EntityNotCurrent(_))
                ));
                Err(TypedSpawnError { code: 7 })
            })
            .with_bundle(LocalEntityId::new(1), Marker(2)),
    );
    assert_eq!(
        result,
        Err(InstantiateError::TypedSpawnFailed {
            local: LocalEntityId::new(0),
            code: 7,
        })
    );
    assert_eq!(world.entity_count(), 0);
}

#[test]
fn constructor_must_materialize_its_owned_entity() {
    let mut world = World::new();
    let result = spawn_typed_plan(
        &mut world,
        &plan(&[0, 1], &[]),
        TypedSpawnPlan::new()
            .with_constructor(LocalEntityId::new(0), |_context, _entity, _remap| Ok(()))
            .with_bundle(LocalEntityId::new(1), Marker(2)),
    );
    assert_eq!(
        result,
        Err(InstantiateError::TypedSpawnFailed {
            local: LocalEntityId::new(0),
            code: u32::MAX,
        })
    );
    assert_eq!(world.entity_count(), 0);
}

#[test]
fn constructor_hierarchy_cycle_is_rejected_and_rolled_back() {
    let mut world = World::new();
    let result = spawn_typed_plan(
        &mut world,
        &plan(&[0, 1], &[(1, 0)]),
        TypedSpawnPlan::new()
            .with_bundle(LocalEntityId::new(0), Marker(0))
            .with_constructor(LocalEntityId::new(1), |context, entity, remap| {
                context.spawn_at(entity, Marker(1)).unwrap();
                context
                    .add_child_of(remap.get(LocalEntityId::new(0)).unwrap(), entity)
                    .unwrap();
                Ok(())
            }),
    );
    assert!(matches!(
        result,
        Err(InstantiateError::DynamicHierarchyCycle { .. })
    ));
    assert_eq!(world.entity_count(), 0);
}

#[test]
fn typed_materializer_rejects_opaque_plan_payloads() {
    let mut payload_plan = plan(&[0], &[]);
    payload_plan.groups[0].signature =
        ArchetypeSignature::new(vec![ComponentTypeId::of::<Marker>()]);
    payload_plan.groups[0].columns = Box::new([crate::plan::Column::new(
        ComponentTypeId::of::<Marker>(),
        vec![0; size_of::<Marker>()].into_boxed_slice(),
    )]);
    let mut world = World::new();
    let result = spawn_typed_plan(
        &mut world,
        &payload_plan,
        TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), Marker(5)),
    );
    assert!(matches!(
        result,
        Err(InstantiateError::TypedSpawnRequired { .. })
    ));
    assert_eq!(world.entity_count(), 0);
}

#[test]
fn spawn_refuses_to_flush_reservations_owned_by_the_caller() {
    let mut world = World::new();
    let pending = world.entities().reserve_entity();
    assert_eq!(
        spawn_plan(&mut world, &plan(&[0], &[])),
        Err(InstantiateError::OutstandingReservations)
    );
    assert!(world.entities().has_outstanding_reservations());
    world.flush_reserved();
    assert!(world.contains(pending));
}

#[test]
fn despawn_does_not_cascade_into_external_children() {
    let mut world = World::new();
    let spawned = spawn_plan(&mut world, &plan(&[0], &[])).unwrap();
    let root = spawned.root.unwrap();
    let external = world.spawn(());
    world.add_relation::<ChildOf>(external, root);

    assert_eq!(despawn_instance(&mut world, &spawned), 1);
    assert!(!world.contains(root));
    assert!(world.contains(external));
    assert!(!world.has_relation::<ChildOf>(external, root));
}

#[test]
fn despawn_removes_reserved_entities_owned_by_instance() {
    let mut world = World::new();
    let mut spawned = spawn_plan(&mut world, &plan(&[0], &[])).unwrap();
    let reserved = world.spawn(Marker(99));
    assert!(spawned.remap.set(LocalEntityId::reserved(0), reserved));

    assert_eq!(despawn_instance(&mut world, &spawned), 2);
    assert!(!world.contains(spawned.root.unwrap()));
    assert!(!world.contains(reserved));
}

#[test]
fn constructor_failure_rolls_back_every_reserved_entity() {
    let mut world = World::new();
    let before = world.entity_count();
    let result = spawn_typed_plan(
        &mut world,
        &plan(&[0, 1, 2], &[(1, 0), (2, 0)]),
        TypedSpawnPlan::new()
            .with_bundle(LocalEntityId::new(0), Marker(0))
            .with_constructor(LocalEntityId::new(1), |_, _, _| {
                Err(TypedSpawnError { code: 42 })
            })
            .with_bundle(LocalEntityId::new(2), Marker(2)),
    );
    assert_eq!(
        result,
        Err(InstantiateError::TypedSpawnFailed {
            local: LocalEntityId::new(1),
            code: 42
        })
    );
    assert_eq!(world.entity_count(), before);
    assert!(world.query::<&Marker>().iter(&world).next().is_none());
}

#[test]
fn rejects_opaque_payload_before_mutating_world() {
    let mut payload_plan = plan(&[0], &[]);
    payload_plan.groups[0].signature =
        ArchetypeSignature::new(vec![ComponentTypeId::of::<Marker>()]);
    payload_plan.groups[0].columns = Box::new([crate::plan::Column::new(
        ComponentTypeId::of::<Marker>(),
        vec![0; size_of::<Marker>()].into_boxed_slice(),
    )]);
    let mut world = World::new();
    assert!(matches!(
        spawn_plan(&mut world, &payload_plan),
        Err(InstantiateError::TypedSpawnRequired { .. })
    ));
    assert_eq!(world.entity_count(), 0);
}

#[test]
fn rejects_invalid_field_slot_before_mutating_world() {
    let mut value_plan = plan(&[0], &[]);
    value_plan.entity_valued_fields = Box::new([FieldSlot {
        local: LocalEntityId::new(0),
        group: 0,
        column: 0,
        byte_offset: 0,
    }]);
    let mut world = World::new();
    assert_eq!(
        spawn_plan(&mut world, &value_plan),
        Err(InstantiateError::InvalidPlan(
            PlanError::FieldSlotOutOfRange {
                slot: value_plan.entity_valued_fields[0],
            }
        ))
    );
    assert_eq!(world.entity_count(), 0);
}
