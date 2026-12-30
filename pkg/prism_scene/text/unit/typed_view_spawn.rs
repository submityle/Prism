//! Borrowed-view typed spawning: constructors consume the wire view directly.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::hierarchy::ChildOf;
use prism_ecs::world::World;

use crate::{
    decode_plan_view, decode_template_view, despawn_instance, encode_plan, encode_template,
    spawn_typed_from_view, spawn_typed_plan, spawn_typed_plan_view, ArchetypeGroup,
    ArchetypeSignature, Column, ComponentTypeId, InstantiateError, InstantiationPlan,
    LocalEntityId, PlanDecodeLimits, PlanError, SceneTemplate, TemplateDecodeLimits,
    TypedSpawnError, TypedSpawnPlan,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Marker(u32);

impl Component for Marker {}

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

fn plan_limits() -> PlanDecodeLimits {
    PlanDecodeLimits::default()
}

fn template_limits() -> TemplateDecodeLimits {
    TemplateDecodeLimits::default()
}

/// Builds one wire buffer holding a plan with a single opaque column.
fn plan_with_opaque_column(locals: &[u32]) -> Vec<u8> {
    let component = ComponentTypeId::from_raw(7);
    let group = ArchetypeGroup::new(
        ArchetypeSignature::new(vec![component]),
        locals.iter().copied().map(LocalEntityId::new).collect(),
        Box::new([Column::new(component, vec![0u8; 4 * locals.len()])]),
    );
    let plan = InstantiationPlan {
        entity_count: locals.len() as u32,
        groups: Box::new([group]),
        entity_valued_fields: Box::new([]),
        hierarchy: locals
            .iter()
            .copied()
            .filter(|&local| local != 0)
            .map(|local| (LocalEntityId::new(local), LocalEntityId::new(0)))
            .collect(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    };
    encode_plan(&plan).expect("encode opaque plan")
}

#[test]
fn typed_view_spawn_materializes_caller_bundles() {
    let owned = plan(&[0, 1, 2], &[(1, 0), (2, 1)]);
    let wire = encode_plan(&owned).expect("encode plan");
    let view = decode_plan_view(&wire, plan_limits()).expect("decode view");

    let mut world = World::new();
    let spawn = spawn_typed_plan_view(
        &mut world,
        &view,
        TypedSpawnPlan::new()
            .with_bundle(LocalEntityId::new(0), Marker(10))
            .with_bundle(LocalEntityId::new(1), Marker(11))
            .with_bundle(LocalEntityId::new(2), Marker(12)),
    )
    .expect("typed view spawn");

    for (local, value) in [(0u32, 10u32), (1, 11), (2, 12)] {
        let entity = spawn.resolve(LocalEntityId::new(local)).expect("resolved");
        assert_eq!(world.get::<Marker>(entity), Some(&Marker(value)));
    }
    let root = spawn.root.expect("root");
    let child = spawn.resolve(LocalEntityId::new(1)).expect("child");
    let grandchild = spawn.resolve(LocalEntityId::new(2)).expect("grandchild");
    assert!(world.has_relation::<ChildOf>(child, root));
    assert!(world.has_relation::<ChildOf>(grandchild, child));
    assert_eq!(despawn_instance(&mut world, &spawn), 3);
}

#[test]
fn typed_view_spawn_matches_owned_typed_plan() {
    let owned = plan(&[0, 1, 2], &[(1, 0), (2, 0)]);
    let wire = encode_plan(&owned).expect("encode plan");
    let view = decode_plan_view(&wire, plan_limits()).expect("decode view");

    let build = || {
        TypedSpawnPlan::new()
            .with_bundle(LocalEntityId::new(0), Marker(1))
            .with_bundle(LocalEntityId::new(1), Marker(2))
            .with_bundle(LocalEntityId::new(2), Marker(3))
    };

    let mut from_owned_world = World::new();
    let from_owned = spawn_typed_plan(&mut from_owned_world, &owned, build()).expect("owned spawn");

    let mut from_view_world = World::new();
    let from_view =
        spawn_typed_plan_view(&mut from_view_world, &view, build()).expect("view spawn");

    assert_eq!(
        from_owned_world.entity_count(),
        from_view_world.entity_count()
    );
    for local in 0..3u32 {
        let local = LocalEntityId::new(local);
        let owned_entity = from_owned.resolve(local).expect("owned local");
        let view_entity = from_view.resolve(local).expect("view local");
        assert_eq!(
            from_owned_world.get::<Marker>(owned_entity),
            from_view_world.get::<Marker>(view_entity)
        );
        let owned_parents = from_owned_world.relation_targets::<ChildOf>(owned_entity);
        let view_parents = from_view_world.relation_targets::<ChildOf>(view_entity);
        assert_eq!(owned_parents.len(), view_parents.len());
    }
    assert_eq!(from_owned.root.is_some(), from_view.root.is_some());
}

#[test]
fn typed_view_spawn_rejects_opaque_columns() {
    let wire = plan_with_opaque_column(&[0, 1]);
    let view = decode_plan_view(&wire, plan_limits()).expect("decode view");
    let mut world = World::new();
    let before = world.entity_count();
    let result = spawn_typed_plan_view(&mut world, &view, TypedSpawnPlan::new());
    assert_eq!(
        result.err(),
        Some(InstantiateError::TypedSpawnRequired {
            component: ComponentTypeId::from_raw(7)
        })
    );
    assert_eq!(world.entity_count(), before);
}

#[test]
fn typed_view_spawn_rejects_invalid_view() {
    let mut wire = encode_plan(&plan(&[0, 1], &[])).expect("encode plan");
    // Corrupt the trailing reserved local base so structural validation fails.
    let base_offset = wire.len() - 4;
    wire[base_offset..].copy_from_slice(&1u32.to_le_bytes());
    let mut world = World::new();
    match decode_plan_view(&wire, plan_limits()) {
        // The decoder may reject the corrupt base outright; either way nothing
        // is spawned and the caller sees a structural error.
        Err(_) => {}
        Ok(view) => {
            let result = spawn_typed_plan_view(&mut world, &view, TypedSpawnPlan::new());
            assert!(matches!(
                result.err(),
                Some(InstantiateError::InvalidPlan(
                    PlanError::ReservedBaseMismatch { .. }
                ))
            ));
        }
    }
    assert_eq!(world.entity_count(), 0);
}

#[test]
fn failing_constructor_rolls_back_the_whole_instance() {
    let wire = encode_plan(&plan(&[0, 1, 2], &[(1, 0), (2, 1)])).expect("encode plan");
    let view = decode_plan_view(&wire, plan_limits()).expect("decode view");
    let mut world = World::new();
    let before = world.entity_count();
    let result = spawn_typed_plan_view(
        &mut world,
        &view,
        TypedSpawnPlan::new()
            .with_bundle(LocalEntityId::new(0), Marker(1))
            .with_constructor(LocalEntityId::new(1), |_, _, _| {
                Err(TypedSpawnError { code: 0xdead })
            })
            .with_bundle(LocalEntityId::new(2), Marker(3)),
    );
    assert_eq!(
        result.err(),
        Some(InstantiateError::TypedSpawnFailed {
            local: LocalEntityId::new(1),
            code: 0xdead,
        })
    );
    assert_eq!(world.entity_count(), before);
}

#[test]
fn typed_template_view_spawn_matches_plan_view() {
    let template = SceneTemplate::new(StableGuid::from_u128(0x9a9a), plan(&[0, 1], &[(1, 0)]));
    let wire = encode_template(&template).expect("encode template");
    let view = decode_template_view(&wire, template_limits()).expect("decode template view");
    let plan_wire = encode_plan(&template.plan).expect("encode nested plan");
    let plan_view = decode_plan_view(&plan_wire, plan_limits()).expect("decode nested view");

    let build = || {
        TypedSpawnPlan::new()
            .with_bundle(LocalEntityId::new(0), Marker(4))
            .with_bundle(LocalEntityId::new(1), Marker(5))
    };

    let mut template_world = World::new();
    let from_template =
        spawn_typed_from_view(&mut template_world, &view, build()).expect("template view spawn");
    let mut plan_world = World::new();
    let from_plan =
        spawn_typed_plan_view(&mut plan_world, &plan_view, build()).expect("plan view spawn");

    assert_eq!(template_world.entity_count(), plan_world.entity_count());
    let root = from_template.root.expect("root");
    assert_eq!(template_world.get::<Marker>(root), Some(&Marker(4)));
    assert_eq!(from_plan.root.is_some(), from_template.root.is_some());
}

#[test]
fn typed_template_view_spawn_rejects_invalid_template() {
    let mut wire = encode_template(&SceneTemplate::new(
        StableGuid::from_u128(0x9b9b),
        plan(&[0], &[]),
    ))
    .expect("encode template");
    // Byte 4 is the wire version; an unknown version must fail closed.
    wire[4] = 0xff;
    let mut world = World::new();
    match decode_template_view(&wire, template_limits()) {
        Err(_) => assert_eq!(world.entity_count(), 0),
        Ok(view) => {
            let result = spawn_typed_from_view(&mut world, &view, TypedSpawnPlan::new());
            assert!(result.is_err());
        }
    }
    assert_eq!(world.entity_count(), 0);
}

#[test]
fn empty_view_spawns_nothing_and_is_not_an_error() {
    let wire = encode_plan(&plan(&[], &[])).expect("encode plan");
    let view = decode_plan_view(&wire, plan_limits()).expect("decode view");
    let mut world = World::new();
    let spawn = spawn_typed_plan_view(&mut world, &view, TypedSpawnPlan::new()).expect("spawn");
    assert_eq!(spawn.root, None);
    assert_eq!(world.entity_count(), 0);
    assert_eq!(despawn_instance(&mut world, &spawn), 0);
}
