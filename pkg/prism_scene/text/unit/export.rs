//! Unit tests for the `export` module.
//!
//! `CODE_RULES` §8.3: test bodies live in `text/` and are mounted from
//! `src/lib.rs`, never inside `src/`.
//!
//! The acceptance bar for this module is behavioural, not structural: an export
//! is correct only if the emitted PRST bytes decode through the existing readers
//! and, when materialized into a fresh world, reproduce the exported world field
//! by field. [`snapshot`] is that comparison, and every round-trip test asserts
//! on it.
use crate::export::{
    export_scene_template, ComponentEncoder, EncoderRegistrationError, EntityField, ExportError,
    ExportFailure, ExportLimits, ExportRequest, TemplateEncoderRegistry,
};
use crate::identity::{LocalEntityId, NameTable};
use crate::materialize::{
    materialize_plan, ComponentMaterializer, MaterializeFailure, MaterializerRegistry, RowLayout,
};
use crate::nested_runtime::{SceneTreeChild, SceneTreeSpawn};
use crate::overrides::{ArchetypeSignature, ComponentTypeId};
use crate::plan::{ArchetypeGroup, Column, FieldSlot, InstantiationPlan};
use crate::residency::ResidencyTier;
use crate::template::SceneTemplate;
use crate::template_codec::{decode_template, decode_template_view, TemplateDecodeLimits};
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::hierarchy::ChildOf;
use prism_ecs::relation::RelationKind;
use prism_ecs::world::World;
use prism_reflect::Reflect;

// ---------------------------------------------------------------------------
// Test fixtures
// ---------------------------------------------------------------------------

/// A plain value component: fixed 4-byte row, no entity references.
#[derive(Reflect, Clone, Debug, PartialEq, Eq)]
struct Hp {
    value: u32,
}
impl Component for Hp {}

/// A component carrying one entity-valued field (`offset 0`, 8 bytes).
#[derive(Reflect, Clone, Debug, PartialEq, Eq)]
struct Link {
    target_bits: u64,
}
impl Component for Link {}

/// Registered for reflection but deliberately left without an encoder.
#[derive(Reflect, Clone, Debug, PartialEq, Eq)]
struct Ghost {
    marker: u32,
}
impl Component for Ghost {}

/// Never registered for reflection at all.
#[expect(
    dead_code,
    reason = "inserted only to prove unregistered components are refused"
)]
struct Plain {
    marker: u32,
}
impl Component for Plain {}

/// A relation kind other than `ChildOf`.
struct Glow;
impl Component for Glow {}

fn guid(seed: u128) -> StableGuid {
    StableGuid::from_path(&format!("prism_scene/test/export/{seed}"))
}

fn hp() -> ComponentTypeId {
    ComponentTypeId::of::<Hp>()
}

fn link() -> ComponentTypeId {
    ComponentTypeId::of::<Link>()
}

fn u32_at(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// The write side: rows for `Hp` and `Link`.
fn encoders() -> TemplateEncoderRegistry {
    let mut registry = TemplateEncoderRegistry::new();
    registry
        .register(
            hp(),
            ComponentEncoder::without_entity_fields::<Hp>(RowLayout::new(4, 4), |hp, row| {
                row[..4].copy_from_slice(&hp.value.to_le_bytes());
                Ok(4)
            }),
        )
        .expect("hp encoder registers");
    registry
        .register(
            link(),
            ComponentEncoder::new::<Link>(
                RowLayout::new(8, 8),
                |link, row| {
                    row[..8].copy_from_slice(&link.target_bits.to_le_bytes());
                    Ok(8)
                },
                [EntityField::new(0)],
            ),
        )
        .expect("link encoder registers");
    registry
}

/// The read side: mirrors of [`encoders`], so one row ABI serves both ways.
fn materializers(world: &mut World) -> MaterializerRegistry {
    world.register_reflect_component::<Hp>();
    world.register_reflect_component::<Link>();
    world.register_reflect_component::<Ghost>();
    let mut registry = MaterializerRegistry::new();
    registry
        .register(
            hp(),
            ComponentMaterializer::new(
                RowLayout::new(4, 4),
                |bytes| {
                    Ok(Hp {
                        value: u32_at(bytes),
                    })
                },
                |_, _| Ok(()),
            ),
        )
        .expect("hp materializer registers");
    registry
        .register(
            link(),
            ComponentMaterializer::new(
                RowLayout::new(8, 8),
                |_| Ok(Link { target_bits: 0 }),
                |link, fields| {
                    if let Some(field) = fields.first() {
                        link.target_bits = field.entity.to_bits();
                    }
                    Ok(())
                },
            ),
        )
        .expect("link materializer registers");
    registry
}

/// Builds a plan from per-entity `(hp, link target local)` rows.
///
/// Groups are keyed by the sorted `ComponentTypeId` signature, and columns are
/// emitted in signature order, which is exactly the layout `PlanView::validate`
/// demands.
fn plan_of(rows: &[(Option<u32>, Option<u32>)], hierarchy: &[(u32, u32)]) -> InstantiationPlan {
    let mut groups: BTreeMap<Vec<ComponentTypeId>, Vec<LocalEntityId>> = BTreeMap::new();
    for (index, (value, target)) in rows.iter().enumerate() {
        let mut signature = Vec::new();
        if value.is_some() {
            signature.push(hp());
        }
        if target.is_some() {
            signature.push(link());
        }
        signature.sort_unstable();
        groups
            .entry(signature)
            .or_default()
            .push(LocalEntityId::new(index as u32));
    }
    let mut out: Vec<ArchetypeGroup> = Vec::new();
    let mut slots: Vec<FieldSlot> = Vec::new();
    for (signature, locals) in groups {
        let group = out.len() as u32;
        let mut columns: Vec<Column> = Vec::new();
        for component in signature.iter() {
            let mut blob: Vec<u8> = Vec::new();
            for local in locals.iter() {
                let (value, target) = rows[local.index() as usize];
                if *component == hp() {
                    blob.extend_from_slice(&value.unwrap_or(0).to_le_bytes());
                } else {
                    // Plan rows carry the target's *local* id in the low four
                    // bytes; the reader resolves it into a live handle.
                    blob.extend_from_slice(&target.unwrap_or(0).to_le_bytes());
                    blob.extend_from_slice(&[0; 4]);
                }
            }
            columns.push(Column::new(*component, blob));
        }
        if let Some(column) = signature.iter().position(|component| *component == link()) {
            for local in locals.iter() {
                slots.push(FieldSlot {
                    local: *local,
                    group,
                    column: column as u32,
                    byte_offset: 0,
                });
            }
        }
        out.push(ArchetypeGroup::new(
            ArchetypeSignature::new(signature),
            locals.into_boxed_slice(),
            columns.into_boxed_slice(),
        ));
    }
    InstantiationPlan {
        entity_count: rows.len() as u32,
        groups: out.into_boxed_slice(),
        entity_valued_fields: slots.into_boxed_slice(),
        hierarchy: hierarchy
            .iter()
            .map(|(child, parent)| (LocalEntityId::new(*child), LocalEntityId::new(*parent)))
            .collect(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

/// A structural plan with no column payload, for typed spawning.
fn structural_plan(entity_count: u32, hierarchy: &[(u32, u32)]) -> InstantiationPlan {
    let locals: Vec<LocalEntityId> = (0..entity_count).map(LocalEntityId::new).collect();
    InstantiationPlan {
        entity_count,
        groups: Box::new([ArchetypeGroup::new(
            ArchetypeSignature::new(Vec::new()),
            locals.into_boxed_slice(),
            Box::new([]),
        )]),
        entity_valued_fields: Box::new([]),
        hierarchy: hierarchy
            .iter()
            .map(|(child, parent)| (LocalEntityId::new(*child), LocalEntityId::new(*parent)))
            .collect(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

/// A live three-entity scene: root with `Hp`+`Link`, two children.
fn sample_plan() -> InstantiationPlan {
    plan_of(
        &[(Some(10), Some(1)), (Some(20), None), (None, Some(0))],
        &[(1, 0), (2, 0)],
    )
}

fn sample_world() -> (World, SceneTreeSpawn) {
    let mut world = World::new();
    let registry = materializers(&mut world);
    let scene =
        materialize_plan(&mut world, &sample_plan(), &registry).expect("sample materializes");
    (
        world,
        SceneTreeSpawn {
            root: scene.spawn,
            children: Vec::new(),
        },
    )
}

/// A one-entity scene whose only component is `Hp`, for encoder-failure tests.
fn hp_only_world() -> (World, SceneTreeSpawn) {
    let mut world = World::new();
    let registry = materializers(&mut world);
    let plan = plan_of(&[(Some(1), None)], &[]);
    let scene = materialize_plan(&mut world, &plan, &registry).expect("hp scene");
    (
        world,
        SceneTreeSpawn {
            root: scene.spawn,
            children: Vec::new(),
        },
    )
}

/// A typed plan with an empty bundle for every local, which is what
/// `spawn_typed_plan` requires: it refuses locals it has no constructor for.
fn typed_stream(count: u32) -> crate::instantiate::TypedSpawnPlan {
    let mut typed = crate::instantiate::TypedSpawnPlan::new();
    for index in 0..count {
        typed = typed.with_bundle(LocalEntityId::new(index), ());
    }
    typed
}

fn request(seed: u128) -> ExportRequest {
    ExportRequest::new(guid(seed))
}

// ---------------------------------------------------------------------------
// World snapshot: the "field by field equivalent" oracle
// ---------------------------------------------------------------------------

/// One entity, reduced to everything the template is supposed to preserve.
#[derive(Debug, PartialEq, Eq)]
struct EntityRow {
    local: u32,
    /// Component type names, so two worlds with different registration orders
    /// still compare equal.
    components: Vec<String>,
    hp: Option<u32>,
    /// `None` when the entity has no `Link`; `Some(None)` when its target is
    /// outside the instance.
    link: Option<Option<u32>>,
    parent: Option<u32>,
}

#[derive(Debug, PartialEq, Eq)]
struct Snapshot {
    rows: Vec<EntityRow>,
}

fn bits_to_local(spawn: &crate::instantiate::SceneSpawn) -> BTreeMap<u64, u32> {
    let mut map = BTreeMap::new();
    for (local, entity) in spawn.remap().entities() {
        if spawn.resolve(local).is_some() {
            map.insert(entity.to_bits(), local.index());
        }
    }
    map
}

/// Reduces a live instance to comparable rows (design intent: "same scene" is
/// defined by component values, component sets, entity links and hierarchy).
fn snapshot(world: &World, spawn: &crate::instantiate::SceneSpawn) -> Snapshot {
    let bits = bits_to_local(spawn);
    let mut rows: Vec<EntityRow> = Vec::new();
    for (local, entity) in spawn.remap().entities() {
        if spawn.resolve(local).is_none() {
            continue;
        }
        let location = world
            .entities()
            .location(entity)
            .expect("live entity has a location");
        let archetype = world
            .archetypes()
            .get(location.archetype_id)
            .expect("live entity has an archetype");
        let mut components: Vec<String> = archetype
            .components()
            .ids()
            .iter()
            .map(|component| {
                world
                    .components()
                    .info(*component)
                    .expect("registered component")
                    .name()
                    .to_string()
            })
            .collect();
        components.sort();
        let link = world
            .get::<Link>(entity)
            .map(|link| bits.get(&link.target_bits).copied());
        let parent = world
            .relation_targets::<ChildOf>(entity)
            .first()
            // A parent outside the instance (a nested instance's attachment
            // edge) is not part of this template's hierarchy.
            .and_then(|parent| bits.get(&parent.to_bits()).copied());
        rows.push(EntityRow {
            local: local.index(),
            components,
            hp: world.get::<Hp>(entity).map(|hp| hp.value),
            link,
            parent,
        });
    }
    Snapshot { rows }
}

/// Materializes a decoded root and child template into one world, attaching the
/// child instance under the root's slot root.
fn instantiate_pair(
    root: &SceneTemplate,
    child: &SceneTemplate,
) -> (World, SceneTreeSpawn, SceneTreeSpawn) {
    let mut world = World::new();
    let registry = materializers(&mut world);
    world.register_child_of();
    let root_scene = materialize_plan(&mut world, &root.plan, &registry).expect("root");
    let child_scene = materialize_plan(&mut world, &child.plan, &registry).expect("child");
    let slot = root_scene
        .spawn
        .resolve(LocalEntityId::new(1))
        .expect("slot");
    world.add_relation::<ChildOf>(child_scene.root.expect("child root"), slot);
    (
        world,
        SceneTreeSpawn {
            root: root_scene.spawn,
            children: Vec::new(),
        },
        SceneTreeSpawn {
            root: child_scene.spawn,
            children: Vec::new(),
        },
    )
}

/// Materializes a decoded template into a fresh world.
fn instantiate(template: &SceneTemplate) -> (World, SceneTreeSpawn) {
    let mut world = World::new();
    let registry = materializers(&mut world);
    let scene =
        materialize_plan(&mut world, &template.plan, &registry).expect("template materializes");
    (
        world,
        SceneTreeSpawn {
            root: scene.spawn,
            children: Vec::new(),
        },
    )
}

// ---------------------------------------------------------------------------
// Round trip: export → decode → spawn from zero
// ---------------------------------------------------------------------------

/// Invariant: the exported bytes decode through both readers, and a from-zero
/// instantiation of the decoded template is field-by-field equal to the world
/// that was exported. This is the acceptance criterion for the whole module.
#[test]
fn export_round_trips_a_live_world_field_by_field() {
    let (world, tree) = sample_world();
    let before = snapshot(&world, &tree.root);
    assert_eq!(before.rows.len(), 3);

    let export = export_scene_template(&world, &tree, &request(1), &encoders()).expect("export");
    assert_eq!(export.entity_count(), 3);
    assert_eq!(export.children().len(), 0);

    // Reader 1: the owned decoder.
    let decoded = decode_template(export.bytes(), TemplateDecodeLimits::default()).expect("decode");
    assert_eq!(&decoded, export.template());
    assert_eq!(decoded.guid, guid(1));
    assert_eq!(decoded.nested.len(), 0);
    assert!(decoded.deps.is_empty());

    // Reader 2: the zero-copy view reader agrees on structure.
    let view = decode_template_view(export.bytes(), TemplateDecodeLimits::default()).expect("view");
    assert_eq!(view.guid, guid(1));
    assert_eq!(view.entity_count(), 3);
    assert_eq!(view.nested_count(), 0);

    let (world2, tree2) = instantiate(&decoded);
    assert_eq!(before, snapshot(&world2, &tree2.root));
}

/// Invariant: every entity-valued field becomes a `FieldSlot`, so a from-zero
/// spawn re-resolves in-instance links instead of importing stale handles.
#[test]
fn export_emits_one_field_slot_per_entity_valued_row() {
    let (world, tree) = sample_world();
    let export = export_scene_template(&world, &tree, &request(2), &encoders()).expect("export");
    let slots = &export.template().plan.entity_valued_fields;
    assert_eq!(slots.len(), 2, "two rows carry a Link");
    assert!(slots.iter().all(|slot| slot.byte_offset == 0));
    // Slots are grouped by (group, column, row) and stay inside the plan.
    let plan = &export.template().plan;
    for slot in slots.iter() {
        let group = &plan.groups[slot.group as usize];
        assert!(group.locals.contains(&slot.local));
        assert_eq!(group.columns[slot.column as usize].component, link());
    }
}

/// Invariant: nested slots, per-child template identity, dependency closure and
/// post-override (variant) state all survive the round trip.
#[test]
fn export_round_trips_nested_slots_and_variant_state() {
    // Root: entity 0 with one slot root (entity 1).
    let root_plan = structural_plan(2, &[(1, 0)]);
    // Child: entity 0 with one child (entity 1) that the variant removes.
    let child_plan = structural_plan(2, &[(1, 0)]);
    let child_guid = guid(0x22);

    let mut world = World::new();
    let registry = materializers(&mut world);
    world.register_child_of();
    let root_scene = materialize_plan(&mut world, &root_plan, &registry).expect("root");
    let mut child_scene = materialize_plan(&mut world, &child_plan, &registry).expect("child");
    assert!(root_scene.root.is_some());
    let child_root = child_scene.root.expect("child entity");
    world.add_relation::<ChildOf>(
        child_root,
        root_scene
            .spawn
            .resolve(LocalEntityId::new(1))
            .expect("slot"),
    );
    // Variant state: a live property override plus a structural removal.
    let hp_entity = root_scene
        .spawn
        .resolve(LocalEntityId::new(1))
        .expect("slot");
    assert!(world.insert::<Hp>(hp_entity, Hp { value: 77 }));
    world.despawn(
        child_scene
            .spawn
            .resolve(LocalEntityId::new(1))
            .expect("child local 1"),
    );
    assert!(child_scene.spawn.mark_removed(LocalEntityId::new(1)));

    let tree = SceneTreeSpawn {
        root: root_scene.spawn,
        children: vec![SceneTreeChild {
            slot_root: LocalEntityId::new(1),
            template: child_guid,
            tree: SceneTreeSpawn {
                root: child_scene.spawn,
                children: Vec::new(),
            },
        }],
    };
    let export = export_scene_template(&world, &tree, &request(3), &encoders()).expect("export");
    assert_eq!(export.children().len(), 1);
    assert_eq!(export.template().nested.len(), 1);
    assert_eq!(export.template().nested[0].root, LocalEntityId::new(1));
    assert_eq!(export.template().nested[0].template, child_guid);
    assert_eq!(&*export.template().deps, &[child_guid]);
    // The child lost one entity to the structural override.
    assert_eq!(export.children()[0].export.entity_count(), 1);
    assert_eq!(export.instance_count(), 2);

    // Round trip: both templates are materialized into one world and the child
    // instance is attached under the parent slot exactly the way the nested
    // runtime attaches it, so the attachment edge is present on both sides.
    let decoded = decode_template(export.bytes(), TemplateDecodeLimits::default()).expect("decode");
    let child_export = &export.children()[0];
    let decoded_child =
        decode_template(child_export.export.bytes(), TemplateDecodeLimits::default())
            .expect("decode child");
    let (world2, tree2, child_tree2) = instantiate_pair(&decoded, &decoded_child);
    assert_eq!(snapshot(&world, &tree.root), snapshot(&world2, &tree2.root));
    assert_eq!(
        snapshot(&world, &tree.children[0].tree.root),
        snapshot(&world2, &child_tree2.root)
    );
    assert_eq!(
        world2.get::<Hp>(tree2.root.resolve(LocalEntityId::new(1)).expect("slot")),
        Some(&Hp { value: 77 })
    );
    assert_eq!(child_tree2.root.remap().len(), 1);
}

/// Invariant: an export of a re-instantiated export is byte-identical, i.e. the
/// format is a fixed point of the round trip.
#[test]
fn export_is_a_fixed_point_of_the_round_trip() {
    let (world, tree) = sample_world();
    let first = export_scene_template(&world, &tree, &request(4), &encoders()).expect("first");
    let decoded = decode_template(first.bytes(), TemplateDecodeLimits::default()).expect("decode");
    let (world2, tree2) = instantiate(&decoded);
    let second = export_scene_template(&world2, &tree2, &request(4), &encoders()).expect("second");
    assert_eq!(first.bytes(), second.bytes());
    assert_eq!(first.template(), second.template());
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

/// Invariant: the same logical scene exports to the same bytes twice, and the
/// output does not depend on where in the world the entities were allocated.
#[test]
fn export_is_byte_identical_and_allocation_order_independent() {
    let (world, tree) = sample_world();
    let first = export_scene_template(&world, &tree, &request(5), &encoders()).expect("first");
    let second = export_scene_template(&world, &tree, &request(5), &encoders()).expect("second");
    assert_eq!(first.bytes(), second.bytes());

    // Same scene, but this world allocated unrelated entities first, so every
    // entity id, generation and archetype row differs.
    let mut world2 = World::new();
    let registry = materializers(&mut world2);
    let noise = structural_plan(5, &[(1, 0), (2, 1), (3, 2), (4, 3)]);
    let noise_scene = materialize_plan(&mut world2, &noise, &registry).expect("noise");
    world2.despawn_recursive(noise_scene.root.expect("noise root"));
    let scene = materialize_plan(&mut world2, &sample_plan(), &registry).expect("sample");
    let tree2 = SceneTreeSpawn {
        root: scene.spawn,
        children: Vec::new(),
    };
    let third = export_scene_template(&world2, &tree2, &request(5), &encoders()).expect("third");
    assert_eq!(first.bytes(), third.bytes());
    assert_eq!(snapshot(&world, &tree.root), snapshot(&world2, &tree2.root));
}

/// Invariant: group and column order come from the sorted signature, not from
/// the order components happened to be inserted in, so column layout is stable.
#[test]
fn export_is_independent_of_component_insertion_order() {
    let build = |reverse: bool| {
        let mut world = World::new();
        let registry = materializers(&mut world);
        let plan = structural_plan(2, &[(1, 0)]);
        let scene = crate::instantiate::spawn_typed_plan(&mut world, &plan, typed_stream(2))
            .expect("typed spawn");
        let root = scene.resolve(LocalEntityId::new(0)).expect("root");
        let child = scene.resolve(LocalEntityId::new(1)).expect("child");
        if reverse {
            world.insert::<Link>(
                root,
                Link {
                    target_bits: child.to_bits(),
                },
            );
            world.insert::<Hp>(root, Hp { value: 5 });
        } else {
            world.insert::<Hp>(root, Hp { value: 5 });
            world.insert::<Link>(
                root,
                Link {
                    target_bits: child.to_bits(),
                },
            );
        }
        let _ = &registry;
        (
            world,
            SceneTreeSpawn {
                root: scene,
                children: Vec::new(),
            },
        )
    };
    let (world_a, tree_a) = build(false);
    let (world_b, tree_b) = build(true);
    let a = export_scene_template(&world_a, &tree_a, &request(6), &encoders()).expect("a");
    let b = export_scene_template(&world_b, &tree_b, &request(6), &encoders()).expect("b");
    assert_eq!(a.bytes(), b.bytes());
    assert_eq!(a.template().plan, b.template().plan);
}

// ---------------------------------------------------------------------------
// Budgets
// ---------------------------------------------------------------------------

/// Invariant: each of the three measured dimensions refuses `limit - 1`, and the
/// refusal names the dimension and both numbers — checked before allocation.
#[test]
fn export_refuses_one_unit_over_each_budget() {
    let (world, tree) = sample_world();
    let baseline =
        export_scene_template(&world, &tree, &request(7), &encoders()).expect("baseline");
    let stats = baseline.stats();
    assert_eq!(stats.entities, 3);
    assert_eq!(stats.groups, 3);
    assert_eq!(stats.component_rows, 4);
    // Rows: local 0 = Hp + Link, local 1 = Hp, local 2 = Link.
    assert_eq!(stats.column_bytes, 4 + 8 + 4 + 8);
    // Work also counts the four inspected ChildOf endpoints (two edges).
    assert_eq!(stats.work, 3 + 4 + 4);
    assert_eq!(stats.template_bytes, baseline.bytes().len());

    let cases = [
        (
            ExportLimits {
                max_entities: stats.entities - 1,
                ..ExportLimits::default()
            },
            "entities",
            stats.entities,
        ),
        (
            ExportLimits {
                max_column_bytes: stats.column_bytes - 1,
                ..ExportLimits::default()
            },
            "column_bytes",
            stats.column_bytes,
        ),
        (
            ExportLimits {
                max_work: stats.work - 1,
                ..ExportLimits::default()
            },
            "work",
            stats.work,
        ),
    ];
    for (limits, kind, found) in cases {
        let request = request(7).with_limits(limits);
        let limit = match kind {
            "entities" => limits.max_entities,
            "column_bytes" => limits.max_column_bytes,
            _ => limits.max_work,
        };
        assert_eq!(
            export_scene_template(&world, &tree, &request, &encoders()),
            Err(ExportError::ResourceLimit { kind, limit, found }),
            "{kind} budget must refuse one unit over"
        );
    }
}

// ---------------------------------------------------------------------------
// Explicit refusals
// ---------------------------------------------------------------------------

/// Invariant: a component that cannot be encoded is refused with its local and
/// component id — never dropped from the template.
#[test]
fn export_refuses_components_it_cannot_encode() {
    let mut world = World::new();
    let registry = materializers(&mut world);
    let scene =
        materialize_plan(&mut world, &structural_plan(2, &[(1, 0)]), &registry).expect("scene");
    let child = scene.spawn.resolve(LocalEntityId::new(1)).expect("child");

    // Reflected but unencodable.
    world.insert::<Ghost>(child, Ghost { marker: 1 });
    let tree = SceneTreeSpawn {
        root: scene.spawn,
        children: Vec::new(),
    };
    let ghost_id = world
        .components()
        .id_of::<Ghost>()
        .expect("ghost registered");
    assert_eq!(
        export_scene_template(&world, &tree, &request(8), &encoders()),
        Err(ExportError::UnregisteredComponent {
            local: LocalEntityId::new(1),
            component: ghost_id,
        })
    );

    // Not registered for reflection at all.
    world.remove::<Ghost>(child);
    world.insert::<Plain>(child, Plain { marker: 2 });
    let plain_id = world
        .components()
        .id_of::<Plain>()
        .expect("plain registered");
    assert_eq!(
        export_scene_template(&world, &tree, &request(8), &encoders()),
        Err(ExportError::NonReflectComponent {
            local: LocalEntityId::new(1),
            component: plain_id,
        })
    );
}

/// Invariant: a relation kind other than `ChildOf` is refused, because a flat
/// `(child, parent)` edge list cannot express it.
#[test]
fn export_refuses_unsupported_relations() {
    let mut world = World::new();
    let registry = materializers(&mut world);
    world.register_child_of();
    let scene =
        materialize_plan(&mut world, &structural_plan(2, &[(1, 0)]), &registry).expect("scene");
    let root = scene.root.expect("root");
    let child = scene.spawn.resolve(LocalEntityId::new(1)).expect("child");
    world.register_relation::<Glow>(RelationKind::new());
    world.add_relation::<Glow>(root, child);
    let glow = world.components().id_of::<Glow>().expect("glow registered");
    let tree = SceneTreeSpawn {
        root: scene.spawn,
        children: Vec::new(),
    };
    assert_eq!(
        export_scene_template(&world, &tree, &request(9), &encoders()),
        Err(ExportError::UnsupportedRelation {
            local: LocalEntityId::new(0),
            relation: glow,
        })
    );
}

/// Invariant: an entity-valued field pointing outside the instance has no local
/// id, so the export refuses instead of writing a dangling slot.
#[test]
fn export_refuses_entity_fields_that_leave_the_instance() {
    let mut world = World::new();
    let registry = materializers(&mut world);
    let scene =
        materialize_plan(&mut world, &structural_plan(2, &[(1, 0)]), &registry).expect("scene");
    let root = scene.root.expect("root");
    let outside = world.spawn(());
    world.insert::<Link>(
        root,
        Link {
            target_bits: outside.to_bits(),
        },
    );
    let tree = SceneTreeSpawn {
        root: scene.spawn,
        children: Vec::new(),
    };
    assert_eq!(
        export_scene_template(&world, &tree, &request(10), &encoders()),
        Err(ExportError::UnresolvedEntityField {
            local: LocalEntityId::new(0),
            component: link(),
            byte_offset: 0,
        })
    );
}

/// Invariant: hierarchy edges that the plan cannot express — a foreign parent, a
/// missing parent — are refused with the offending local.
#[test]
fn export_refuses_unrepresentable_hierarchy() {
    // Foreign parent: the child points at an entity outside the instance.
    let mut world = World::new();
    let registry = materializers(&mut world);
    world.register_child_of();
    let scene =
        materialize_plan(&mut world, &structural_plan(2, &[(1, 0)]), &registry).expect("scene");
    let child = scene.spawn.resolve(LocalEntityId::new(1)).expect("child");
    let outside = world.spawn(());
    world.add_relation::<ChildOf>(child, outside);
    let tree = SceneTreeSpawn {
        root: scene.spawn,
        children: Vec::new(),
    };
    assert_eq!(
        export_scene_template(&world, &tree, &request(11), &encoders()),
        Err(ExportError::ForeignParent {
            local: LocalEntityId::new(1),
            parent: outside.to_bits(),
        })
    );

    // Missing parent: a non-root entity whose parent edge was removed at runtime.
    let mut world = World::new();
    let registry = materializers(&mut world);
    world.register_child_of();
    let scene =
        materialize_plan(&mut world, &structural_plan(2, &[(1, 0)]), &registry).expect("scene");
    let parent = scene.root.expect("root");
    let child = scene.spawn.resolve(LocalEntityId::new(1)).expect("child");
    world.remove_relation::<ChildOf>(child, parent);
    let tree = SceneTreeSpawn {
        root: scene.spawn,
        children: Vec::new(),
    };
    assert_eq!(
        export_scene_template(&world, &tree, &request(12), &encoders()),
        Err(ExportError::MissingParent {
            local: LocalEntityId::new(1),
        })
    );
}

/// Invariant: a mapped local whose entity is gone is refused, while a local that
/// the override replay explicitly tombstoned is compacted out of the export.
#[test]
fn export_refuses_stale_locals_and_compacts_tombstones() {
    let mut world = World::new();
    let registry = materializers(&mut world);
    let scene = materialize_plan(&mut world, &sample_plan(), &registry).expect("scene");
    let doomed = scene.spawn.resolve(LocalEntityId::new(2)).expect("local 2");
    world.despawn_recursive(doomed);
    let tree = SceneTreeSpawn {
        root: scene.spawn,
        children: Vec::new(),
    };
    assert_eq!(
        export_scene_template(&world, &tree, &request(13), &encoders()),
        Err(ExportError::StaleEntity {
            local: LocalEntityId::new(2),
        })
    );

    let mut world = World::new();
    let registry = materializers(&mut world);
    let mut scene = materialize_plan(&mut world, &sample_plan(), &registry).expect("scene");
    let doomed = scene.spawn.resolve(LocalEntityId::new(2)).expect("local 2");
    world.despawn_recursive(doomed);
    assert!(scene.spawn.mark_removed(LocalEntityId::new(2)));
    let tree = SceneTreeSpawn {
        root: scene.spawn,
        children: Vec::new(),
    };
    let export = export_scene_template(&world, &tree, &request(13), &encoders()).expect("export");
    assert_eq!(export.entity_count(), 2);
    // Renumbering compacts the hole: the surviving child keeps a parent edge.
    assert_eq!(export.template().plan.hierarchy.len(), 1);
}

/// Invariant: encoder contract violations surface as structured errors naming
/// the component, never as a silently short or garbage column.
#[test]
fn export_refuses_encoder_contract_violations() {
    let (world, tree) = sample_world();

    let mut short = TemplateEncoderRegistry::new();
    short
        .register(
            hp(),
            ComponentEncoder::without_entity_fields::<Hp>(RowLayout::new(4, 4), |_, _| Ok(2)),
        )
        .expect("registers");
    short
        .register(
            link(),
            ComponentEncoder::new::<Link>(
                RowLayout::new(8, 8),
                |_, row| {
                    row[..8].copy_from_slice(&[0; 8]);
                    Ok(8)
                },
                [EntityField::new(0)],
            ),
        )
        .expect("registers");
    assert!(matches!(
        export_scene_template(&world, &tree, &request(14), &short),
        Err(ExportError::RowWidthMismatch {
            expected: 4,
            found: 2,
            ..
        })
    ));

    // A rejecting encoder is exercised on a scene where it is the only
    // component, so the refusal cannot be masked by another group's error.
    let (hp_only, hp_tree) = hp_only_world();
    let mut rejecting = TemplateEncoderRegistry::new();
    rejecting
        .register(
            hp(),
            ComponentEncoder::without_entity_fields::<Hp>(RowLayout::new(4, 4), |_, _| {
                Err(ExportFailure(7))
            }),
        )
        .expect("registers");
    assert_eq!(
        export_scene_template(&hp_only, &hp_tree, &request(14), &rejecting),
        Err(ExportError::Encode {
            local: LocalEntityId::new(0),
            component: hp(),
            code: 7,
        })
    );
}

/// Invariant: the registry refuses registrations that could not produce a valid
/// column, so a layout bug is caught at setup instead of at export.
#[test]
fn encoder_registry_refuses_unusable_registrations() {
    let mut registry = TemplateEncoderRegistry::new();
    let encoder = ComponentEncoder::without_entity_fields::<Hp>(RowLayout::new(4, 4), |_, _| Ok(4));
    registry.register(hp(), encoder).expect("first registers");
    let duplicate =
        ComponentEncoder::without_entity_fields::<Hp>(RowLayout::new(4, 4), |_, _| Ok(4));
    assert_eq!(
        registry.register(hp(), duplicate),
        Err(EncoderRegistrationError::DuplicateEncoder { component: hp() })
    );
    let zero = ComponentEncoder::without_entity_fields::<Hp>(RowLayout::new(0, 1), |_, _| Ok(0));
    assert_eq!(
        registry.register(link(), zero),
        Err(EncoderRegistrationError::InvalidRowLayout { component: link() })
    );
    let misaligned =
        ComponentEncoder::new::<Link>(RowLayout::new(8, 8), |_, _| Ok(8), [EntityField::new(2)]);
    assert_eq!(
        registry.register(link(), misaligned),
        Err(EncoderRegistrationError::InvalidEntityField {
            component: link(),
            byte_offset: 2,
            row_size: 8,
        })
    );
    let out_of_bounds =
        ComponentEncoder::new::<Link>(RowLayout::new(8, 8), |_, _| Ok(8), [EntityField::new(4)]);
    assert_eq!(
        registry.register(link(), out_of_bounds),
        Err(EncoderRegistrationError::InvalidEntityField {
            component: link(),
            byte_offset: 4,
            row_size: 8,
        })
    );
    let unordered = ComponentEncoder::new::<Link>(
        RowLayout::new(16, 8),
        |_, _| Ok(16),
        [EntityField::new(8), EntityField::new(0)],
    );
    assert_eq!(
        registry.register(link(), unordered),
        Err(EncoderRegistrationError::EntityFieldOrder {
            component: link(),
            previous: 8,
            current: 0,
        })
    );
    assert_eq!(registry.len(), 1);
}

/// Invariant: names and residency annotations are translated into the exported
/// numbering, and a target that is not exported is refused.
#[test]
fn export_translates_names_and_tiers_and_refuses_unknown_targets() {
    let (world, tree) = sample_world();
    let mut names = NameTable::new();
    names.insert("root", LocalEntityId::new(0));
    names.insert("child", LocalEntityId::new(2));
    let mut tiers = crate::residency::ResidencyPlan::new();
    tiers.set(LocalEntityId::new(1), ResidencyTier::Streamed);
    let req = request(15).with_names(names).with_tiers(tiers);
    let export = export_scene_template(&world, &tree, &req, &encoders()).expect("export");
    assert_eq!(
        export.template().names.get("root"),
        Some(LocalEntityId::new(0))
    );
    assert_eq!(
        export.template().names.get("child"),
        Some(LocalEntityId::new(2))
    );
    assert_eq!(
        export.template().tiers.tier_of(LocalEntityId::new(1)),
        ResidencyTier::Streamed
    );

    let mut missing = NameTable::new();
    missing.insert("ghost", LocalEntityId::new(9));
    let req = request(15).with_names(missing);
    assert_eq!(
        export_scene_template(&world, &tree, &req, &encoders()),
        Err(ExportError::UnknownNameTarget {
            local: LocalEntityId::new(9),
        })
    );

    let mut tiers = crate::residency::ResidencyPlan::new();
    tiers.set(LocalEntityId::new(9), ResidencyTier::Proxy);
    let req = request(15).with_tiers(tiers);
    assert_eq!(
        export_scene_template(&world, &tree, &req, &encoders()),
        Err(ExportError::UnknownTierTarget {
            local: LocalEntityId::new(9),
        })
    );
}

/// Invariant: request-level validation and nested-slot validation refuse before
/// any world state is inspected.
#[test]
fn export_validates_the_request_and_nested_slots() {
    let (world, tree) = sample_world();
    let nil = ExportRequest::new(StableGuid::NIL);
    assert_eq!(
        export_scene_template(&world, &tree, &nil, &encoders()),
        Err(ExportError::NilGuid)
    );
    let zero_schema = request(16).with_schema(0);
    assert_eq!(
        export_scene_template(&world, &tree, &zero_schema, &encoders()),
        Err(ExportError::InvalidSchema { schema: 0 })
    );
    let no_instances = request(16).with_limits(ExportLimits {
        max_instances: 0,
        ..ExportLimits::default()
    });
    assert_eq!(
        export_scene_template(&world, &tree, &no_instances, &encoders()),
        Err(ExportError::InstanceLimit { limit: 0, found: 0 })
    );
    let no_depth = request(16).with_limits(ExportLimits {
        max_depth: usize::MAX,
        ..ExportLimits::default()
    });
    assert!(export_scene_template(&world, &tree, &no_depth, &encoders()).is_ok());

    // Slot roots must name a live local of the parent template.
    let mut nested = tree;
    nested.children = vec![SceneTreeChild {
        slot_root: LocalEntityId::new(7),
        template: guid(0x33),
        tree: SceneTreeSpawn {
            root: crate::instantiate::spawn_typed_plan(
                &mut World::new(),
                &structural_plan(1, &[]),
                typed_stream(1),
            )
            .expect("child"),
            children: Vec::new(),
        },
    }];
    assert_eq!(
        export_scene_template(&world, &nested, &request(16), &encoders()),
        Err(ExportError::UnknownSlotRoot {
            root: LocalEntityId::new(7),
        })
    );
    // A nil child identity is refused before recursing.
    nested.children[0].slot_root = LocalEntityId::new(1);
    nested.children[0].template = StableGuid::NIL;
    assert_eq!(
        export_scene_template(&world, &nested, &request(16), &encoders()),
        Err(ExportError::NilNestedTemplate {
            root: LocalEntityId::new(1),
        })
    );
    // So is a self reference.
    nested.children[0].template = guid(16);
    assert_eq!(
        export_scene_template(&world, &nested, &request(16), &encoders()),
        Err(ExportError::SelfNestedTemplate {
            root: LocalEntityId::new(1),
        })
    );
}

/// Invariant: the empty scene exports to a valid template that decodes and
/// re-instantiates as empty instead of producing an unloadable artifact.
#[test]
fn export_handles_an_empty_scene() {
    let mut world = World::new();
    let registry = materializers(&mut world);
    let scene = materialize_plan(
        &mut world,
        &InstantiationPlan {
            entity_count: 0,
            groups: Box::new([]),
            entity_valued_fields: Box::new([]),
            hierarchy: Box::new([]),
            reserved_local_base: LocalEntityId::RESERVED_BASE,
        },
        &registry,
    )
    .expect("empty scene");
    let tree = SceneTreeSpawn {
        root: scene.spawn,
        children: Vec::new(),
    };
    let export = export_scene_template(&world, &tree, &request(17), &encoders()).expect("export");
    assert_eq!(export.entity_count(), 0);
    let decoded = decode_template(export.bytes(), TemplateDecodeLimits::default()).expect("decode");
    assert_eq!(decoded.entity_count(), 0);
    let stats = export.stats();
    assert_eq!(stats.entities, 0);
    assert_eq!(stats.column_bytes, 0);
    assert_eq!(stats.groups, 0);
    assert_eq!(stats.instances, 1);
}

/// Invariant: `register_reflect_binary` is a usable encoder for a binary-encoded
/// component, and it refuses payloads whose width disagrees with the layout.
#[test]
fn reflect_binary_encoder_round_trips_through_the_row_abi() {
    let probe = prism_reflect::to_binary(&Hp { value: 1 }).expect("binary");
    let width = probe.len();
    let mut registry = TemplateEncoderRegistry::new();
    registry
        .register_reflect_binary::<Hp>(hp(), RowLayout::new(width, 1))
        .expect("registers");
    assert_eq!(registry.len(), 1);
    assert_eq!(registry.widest_row(), width);

    let (world, tree) = sample_world();
    let export = export_scene_template(&world, &tree, &request(18), &registry);
    // `Link` has no binary encoder here, so the export must refuse it rather than
    // emit a partial column.
    assert!(matches!(
        export,
        Err(ExportError::UnregisteredComponent { .. })
    ));

    // With the matching width, a single-component scene encodes cleanly.
    let mut world2 = World::new();
    world2.register_reflect_component::<Hp>();
    let scene = crate::instantiate::spawn_typed_plan(
        &mut world2,
        &structural_plan(1, &[]),
        typed_stream(1),
    )
    .expect("scene");
    world2.insert::<Hp>(scene.root.expect("root"), Hp { value: 3 });
    let tree2 = SceneTreeSpawn {
        root: scene,
        children: Vec::new(),
    };
    let export = export_scene_template(&world2, &tree2, &request(18), &registry).expect("export");
    let blob = export.template().plan.groups[0].columns[0].blob.as_ref();
    let expected = prism_reflect::to_binary(&Hp { value: 3 }).expect("binary");
    assert_eq!(blob.len(), width);
    assert_eq!(blob, expected.as_slice());

    // A layout wider than the payload cannot represent the column either: the
    // writer reports what it wrote, so the mismatch is caught, not zero-padded.
    let wide = (width + 4).next_multiple_of(4);
    let mut coarse = TemplateEncoderRegistry::new();
    coarse
        .register_reflect_binary::<Hp>(hp(), RowLayout::new(wide, 4))
        .expect("registers");
    assert!(matches!(
        export_scene_template(&world2, &tree2, &request(18), &coarse),
        Err(ExportError::RowWidthMismatch { expected, found, .. })
            if expected == wide && found == width
    ));
}

/// Invariant: `MaterializeFailure` stays the opaque read-side code, so an
/// application cannot confuse a decode failure for a write failure.
#[test]
fn materialize_failure_codes_are_distinct_from_export_failures() {
    let _: MaterializeFailure = MaterializeFailure(1);
    let _: ExportFailure = ExportFailure(1);
}
