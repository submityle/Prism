//! Zero-copy PRST template view tests (design §22.1).
//!
//! These tests pin the two properties the borrowed decoder exists for:
//!
//! 1. **Equivalence** — a view accepts exactly the bytes the owned decoder
//!    accepts, rejects exactly the same bytes with the same error, and
//!    materializes to the same descriptor.
//! 2. **Borrowing** — every column payload a view exposes is a sub-slice of the
//!    caller's buffer, so decoding adds no per-column copy.
//!
//! They also cover the transactional spawn path that consumes a view directly.

#![cfg(feature = "std")]

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use prism_asset::StableGuid;
use prism_ecs::hierarchy::ChildOf;
use prism_ecs::world::World;

use crate::identity::LocalEntityId;
use crate::instantiate::{despawn_instance, spawn_from_view, spawn_plan, InstantiateError};
use crate::overrides::{ArchetypeSignature, ComponentTypeId};
use crate::plan::{ArchetypeGroup, Column, InstantiationPlan, PlanError};
use crate::plan_codec::PlanCodecError;
use crate::residency::ResidencyTier;
use crate::template::{NestedSlot, SceneTemplate, TemplateError};
use crate::template_codec::{
    decode_template, decode_template_view, encode_template, TemplateCodecError,
    TemplateDecodeLimits,
};

fn guid(seed: u128) -> StableGuid {
    StableGuid::from_u128(seed)
}

/// Component id used by the payload-carrying group.
const PAYLOAD: u64 = 7;

/// A four-entity plan with one opaque column, split across two archetypes.
fn rich_plan(column_bytes: usize) -> InstantiationPlan {
    let payload: Vec<u8> = (0..column_bytes).map(|index| (index % 251) as u8).collect();
    InstantiationPlan {
        entity_count: 4,
        groups: Box::new([
            ArchetypeGroup::new(
                ArchetypeSignature::default(),
                Box::new([LocalEntityId::new(0)]),
                Box::new([]),
            ),
            ArchetypeGroup::new(
                ArchetypeSignature::new(vec![ComponentTypeId::from_raw(PAYLOAD)]),
                Box::new([
                    LocalEntityId::new(1),
                    LocalEntityId::new(2),
                    LocalEntityId::new(3),
                ]),
                Box::new([Column::new(ComponentTypeId::from_raw(PAYLOAD), payload)]),
            ),
        ]),
        entity_valued_fields: Box::new([]),
        hierarchy: Box::new([
            (LocalEntityId::new(1), LocalEntityId::new(0)),
            (LocalEntityId::new(2), LocalEntityId::new(1)),
            (LocalEntityId::new(3), LocalEntityId::new(0)),
        ]),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

/// A structural plan with no column payloads, spawnable through either path.
fn structural_plan() -> InstantiationPlan {
    InstantiationPlan {
        entity_count: 4,
        groups: Box::new([ArchetypeGroup::new(
            ArchetypeSignature::default(),
            Box::new([
                LocalEntityId::new(0),
                LocalEntityId::new(1),
                LocalEntityId::new(2),
                LocalEntityId::new(3),
            ]),
            Box::new([]),
        )]),
        entity_valued_fields: Box::new([]),
        hierarchy: Box::new([
            (LocalEntityId::new(1), LocalEntityId::new(0)),
            (LocalEntityId::new(2), LocalEntityId::new(1)),
            (LocalEntityId::new(3), LocalEntityId::new(0)),
        ]),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

/// A fully populated template: names, a nested slot, tiers and dependencies.
fn rich_template(column_bytes: usize) -> SceneTemplate {
    let mut template = SceneTemplate::new(guid(0x11), rich_plan(column_bytes));
    template.names.insert("root", LocalEntityId::new(0));
    template.names.insert("wheel", LocalEntityId::new(2));
    template.nested = Box::new([NestedSlot::new(LocalEntityId::new(1), guid(0x22))]);
    template
        .tiers
        .set(LocalEntityId::new(0), ResidencyTier::Interactive);
    template
        .tiers
        .set(LocalEntityId::new(3), ResidencyTier::Proxy);
    template.deps = Box::new([guid(0x22)]);
    template
}

fn limits() -> TemplateDecodeLimits {
    TemplateDecodeLimits::default()
}

/// Whether `inner` points inside `outer`'s allocation.
fn within(outer: &[u8], inner: &[u8]) -> bool {
    let outer_start = outer.as_ptr() as usize;
    let outer_end = outer_start + outer.len();
    let inner_start = inner.as_ptr() as usize;
    let inner_end = inner_start + inner.len();
    inner.is_empty() || (inner_start >= outer_start && inner_end <= outer_end)
}

// ---------------------------------------------------------------------------
// Raw wire builders
//
// Corruption tests need wires the encoder refuses to produce, so they are built
// byte by byte here instead of patching an encoded buffer at fragile offsets.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct RawGroup<'a> {
    signature: &'a [u64],
    locals: &'a [u32],
    /// `(component, declared byte length, actual bytes)`.
    columns: &'a [(u64, u32, &'a [u8])],
}

#[derive(Default)]
struct RawPlan<'a> {
    entity_count: u32,
    groups: &'a [RawGroup<'a>],
    slots: &'a [(u32, u32, u32, u32)],
    hierarchy: &'a [(u32, u32)],
    trailing: &'a [u8],
}

fn raw_plan_wire(plan: &RawPlan<'_>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"PRSP");
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&plan.entity_count.to_le_bytes());
    out.extend_from_slice(&LocalEntityId::RESERVED_BASE.to_le_bytes());
    out.extend_from_slice(&(plan.groups.len() as u32).to_le_bytes());
    for group in plan.groups {
        out.extend_from_slice(&(group.signature.len() as u32).to_le_bytes());
        for component in group.signature {
            out.extend_from_slice(&component.to_le_bytes());
        }
        out.extend_from_slice(&(group.locals.len() as u32).to_le_bytes());
        for local in group.locals {
            out.extend_from_slice(&local.to_le_bytes());
        }
        out.extend_from_slice(&(group.columns.len() as u32).to_le_bytes());
        for (component, declared, bytes) in group.columns {
            out.extend_from_slice(&component.to_le_bytes());
            out.extend_from_slice(&declared.to_le_bytes());
            out.extend_from_slice(bytes);
        }
    }
    out.extend_from_slice(&(plan.slots.len() as u32).to_le_bytes());
    for &(local, group, column, byte_offset) in plan.slots {
        for value in [local, group, column, byte_offset] {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    out.extend_from_slice(&(plan.hierarchy.len() as u32).to_le_bytes());
    for (child, parent) in plan.hierarchy {
        out.extend_from_slice(&child.to_le_bytes());
        out.extend_from_slice(&parent.to_le_bytes());
    }
    out.extend_from_slice(plan.trailing);
    out
}

struct RawTemplate<'a> {
    version: u16,
    guid: StableGuid,
    schema: u32,
    plan_bytes: &'a [u8],
    plan_len_override: Option<u32>,
    /// `(name bytes, local)` — raw bytes so invalid UTF-8 stays expressible.
    names: &'a [(&'a [u8], u32)],
    name_count_override: Option<u32>,
    nested: &'a [(u32, StableGuid)],
    tiers: &'a [(u32, u8)],
    tier_count_override: Option<u32>,
    deps: &'a [StableGuid],
    trailing: &'a [u8],
}

impl Default for RawTemplate<'_> {
    fn default() -> Self {
        Self {
            version: 2,
            guid: guid(0x11),
            schema: 3,
            plan_bytes: &[],
            plan_len_override: None,
            names: &[],
            name_count_override: None,
            nested: &[],
            tiers: &[],
            tier_count_override: None,
            deps: &[],
            trailing: &[],
        }
    }
}

fn raw_template_wire(template: &RawTemplate<'_>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"PRST");
    out.extend_from_slice(&template.version.to_le_bytes());
    out.extend_from_slice(&template.guid.to_u128().to_le_bytes());
    if template.version >= 2 {
        out.extend_from_slice(&template.schema.to_le_bytes());
    }
    let plan_len = template
        .plan_len_override
        .unwrap_or(template.plan_bytes.len() as u32);
    out.extend_from_slice(&plan_len.to_le_bytes());
    out.extend_from_slice(template.plan_bytes);
    let name_count = template
        .name_count_override
        .unwrap_or(template.names.len() as u32);
    out.extend_from_slice(&name_count.to_le_bytes());
    for (name, local) in template.names {
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(&local.to_le_bytes());
    }
    out.extend_from_slice(&(template.nested.len() as u32).to_le_bytes());
    for (root, nested) in template.nested {
        out.extend_from_slice(&root.to_le_bytes());
        out.extend_from_slice(&nested.to_u128().to_le_bytes());
    }
    let tier_count = template
        .tier_count_override
        .unwrap_or(template.tiers.len() as u32);
    out.extend_from_slice(&tier_count.to_le_bytes());
    for (local, tier) in template.tiers {
        out.extend_from_slice(&local.to_le_bytes());
        out.push(*tier);
    }
    out.extend_from_slice(&(template.deps.len() as u32).to_le_bytes());
    for dependency in template.deps {
        out.extend_from_slice(&dependency.to_u128().to_le_bytes());
    }
    out.extend_from_slice(template.trailing);
    out
}

/// Decodes through both entry points and asserts they fail identically.
fn assert_both_reject(wire: &[u8], expected: TemplateCodecError) {
    let view_error = decode_template_view(wire, limits()).expect_err("view accepted bad wire");
    let owned_error = decode_template(wire, limits()).expect_err("owned decode accepted bad wire");
    assert_eq!(view_error, expected);
    assert_eq!(owned_error, expected);
    assert_eq!(view_error, owned_error);
}

// ---------------------------------------------------------------------------
// Equivalence with the owned decoder
// ---------------------------------------------------------------------------

#[test]
fn view_decode_matches_owned_decode() {
    let template = rich_template(3 * 1024);
    let encoded = encode_template(&template).expect("encode");

    let view = decode_template_view(&encoded, limits()).expect("view decode");
    assert_eq!(view.wire_version, 2);
    assert_eq!(view.guid, template.guid);
    assert_eq!(view.schema, template.schema);
    assert_eq!(view.entity_count(), 4);
    assert_eq!(view.nested_count(), 1);
    assert_eq!(view.dependency_count(), 1);
    assert_eq!(view.resolve_name("wheel"), Some(LocalEntityId::new(2)));
    assert_eq!(view.resolve_name("missing"), None);

    // Owned materialization equals the originally encoded descriptor.
    assert_eq!(view.to_template().expect("materialize"), template);
    assert_eq!(view.plan.to_plan(), template.plan);
    // ... and equals what the owned entry point produces.
    assert_eq!(
        decode_template(&encoded, limits()).expect("owned decode"),
        template
    );
}

#[test]
fn view_columns_are_borrowed_from_the_input_buffer() {
    let column_bytes = 64 * 1024;
    let template = rich_template(column_bytes);
    let encoded = encode_template(&template).expect("encode");
    let view = decode_template_view(&encoded, limits()).expect("view decode");

    let mut total = 0usize;
    let mut columns = 0usize;
    for group in view.plan.groups.iter() {
        for column in group.columns.iter() {
            columns += 1;
            total += column.byte_len();
            assert!(
                within(&encoded, column.bytes),
                "column payload escaped the wire buffer: no zero-copy borrow"
            );
        }
    }
    assert_eq!(columns, 1);
    assert_eq!(total, column_bytes);
    assert_eq!(view.column_byte_len(), column_bytes);

    // The owned decoder, by contrast, allocates so its payload is elsewhere.
    let owned = decode_template(&encoded, limits()).expect("owned decode");
    let blob: &[u8] = &owned.plan.groups[1].columns[0].blob;
    assert_eq!(blob.len(), column_bytes);
    assert!(
        !within(&encoded, blob),
        "owned decode should own its column bytes, not borrow them"
    );
}

#[test]
fn view_decodes_legacy_wire_v1_as_schema_one() {
    let current = encode_template(&rich_template(64)).expect("encode");
    let mut legacy = current[..22].to_vec();
    legacy[4..6].copy_from_slice(&1u16.to_le_bytes());
    legacy.extend_from_slice(&current[26..]);

    let view = decode_template_view(&legacy, limits()).expect("v1 view decode");
    assert_eq!(view.wire_version, 1);
    assert_eq!(view.schema, 1);
    let owned = decode_template(&legacy, limits()).expect("v1 owned decode");
    assert_eq!(owned.schema, 1);
    assert_eq!(view.to_template().expect("materialize"), owned);

    // The rebuilt v1 wire must agree with the raw builder's v1 layout.
    let plan = rich_plan(64);
    let plan_bytes = crate::plan_codec::encode_plan(&plan).expect("encode plan");
    let built = raw_template_wire(&RawTemplate {
        version: 1,
        plan_bytes: &plan_bytes,
        names: &[(b"root", 0), (b"wheel", 2)],
        nested: &[(1, guid(0x22))],
        tiers: &[(0, 0), (3, 2)],
        deps: &[guid(0x22)],
        ..RawTemplate::default()
    });
    let rebuilt = decode_template_view(&built, limits()).expect("built v1 view decode");
    assert_eq!(rebuilt.wire_version, 1);
    assert_eq!(rebuilt.to_template().expect("materialize"), owned);
}

// ---------------------------------------------------------------------------
// Fail-closed wire handling
// ---------------------------------------------------------------------------

#[test]
fn every_truncated_prefix_fails_closed() {
    let encoded = encode_template(&rich_template(1024)).expect("encode");
    for cut in 0..encoded.len() {
        let prefix = &encoded[..cut];
        assert!(
            decode_template_view(prefix, limits()).is_err(),
            "prefix of {cut} bytes decoded successfully"
        );
    }
    assert!(decode_template_view(&encoded, limits()).is_ok());

    // A truncated prefix must not leave a partially built view behind either.
    let error = decode_template_view(&encoded[..encoded.len() - 1], limits())
        .expect_err("last byte removed");
    assert_eq!(error, TemplateCodecError::Truncated);
}

#[test]
fn wire_header_damage_fails_closed() {
    let encoded = encode_template(&rich_template(32)).expect("encode");

    let mut bad_magic = encoded.clone();
    bad_magic[0] = b'X';
    assert_both_reject(&bad_magic, TemplateCodecError::BadMagic);

    let mut bad_version = encoded.clone();
    bad_version[4..6].copy_from_slice(&3u16.to_le_bytes());
    assert_both_reject(&bad_version, TemplateCodecError::UnsupportedVersion(3));

    let mut zero_version = encoded;
    zero_version[4..6].copy_from_slice(&0u16.to_le_bytes());
    assert_both_reject(&zero_version, TemplateCodecError::UnsupportedVersion(0));
}

#[test]
fn wire_section_damage_fails_closed() {
    let plan = rich_plan(16);
    let plan_bytes = crate::plan_codec::encode_plan(&plan).expect("encode plan");
    let valid = raw_template_wire(&RawTemplate {
        plan_bytes: &plan_bytes,
        names: &[(b"root", 0)],
        ..RawTemplate::default()
    });
    assert!(decode_template_view(&valid, limits()).is_ok());

    // Plan length claims more bytes than the plan budget allows.
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &plan_bytes,
            plan_len_override: Some(u32::MAX),
            ..RawTemplate::default()
        }),
        TemplateCodecError::ResourceLimit("plan bytes"),
    );

    // Plan length is within budget but past the end of the buffer.
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &plan_bytes,
            plan_len_override: Some(plan_bytes.len() as u32 + 1_000),
            ..RawTemplate::default()
        }),
        TemplateCodecError::Truncated,
    );

    // Plan length one byte too long: the plan owns bytes that follow it.
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &plan_bytes,
            plan_len_override: Some(plan_bytes.len() as u32 + 1),
            names: &[(b"root", 0)],
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidPlan(PlanCodecError::TrailingBytes),
    );

    // Trailing bytes after a complete descriptor.
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &plan_bytes,
            names: &[(b"root", 0)],
            trailing: &[0],
            ..RawTemplate::default()
        }),
        TemplateCodecError::TrailingBytes,
    );

    // A name count beyond the configured budget.
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &plan_bytes,
            name_count_override: Some(u32::MAX),
            ..RawTemplate::default()
        }),
        TemplateCodecError::ResourceLimit("names"),
    );

    // A tier count beyond the configured budget.
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &plan_bytes,
            tier_count_override: Some(u32::MAX),
            ..RawTemplate::default()
        }),
        TemplateCodecError::ResourceLimit("tiers"),
    );

    // An out-of-vocabulary residency tier byte.
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &plan_bytes,
            tiers: &[(0, 9)],
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidValue("residency tier"),
    );

    // A name that is not UTF-8.
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &plan_bytes,
            names: &[(&[0xff, b'x'], 0)],
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidValue("name utf8"),
    );

    // The same name twice.
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &plan_bytes,
            names: &[(b"root", 0), (b"root", 1)],
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidValue("duplicate name"),
    );

    // The same local annotated twice.
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &plan_bytes,
            tiers: &[(0, 0), (0, 1)],
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidValue("duplicate tier"),
    );

    // Semantic damage: a name target outside the base segment.
    let mut wire = raw_template_wire(&RawTemplate {
        plan_bytes: &plan_bytes,
        names: &[(b"root", 9)],
        ..RawTemplate::default()
    });
    let offset = wire
        .windows(4)
        .position(|window| window == b"root")
        .expect("name bytes present");
    wire[offset + 4..offset + 8].copy_from_slice(&9u32.to_le_bytes());
    assert_both_reject(
        &wire,
        TemplateCodecError::InvalidTemplate(TemplateError::InvalidNameTarget(LocalEntityId::new(
            9,
        ))),
    );

    // Semantic damage: a dependency the nested slot needs is missing.
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &plan_bytes,
            nested: &[(0, guid(0x22))],
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidTemplate(TemplateError::MissingNestedDependency(guid(0x22))),
    );
}

#[test]
fn invalid_plan_bytes_are_rejected_by_both_decoders() {
    // A column whose component is absent from the group signature.
    let mismatch = raw_plan_wire(&RawPlan {
        entity_count: 1,
        groups: &[RawGroup {
            signature: &[9],
            locals: &[0],
            columns: &[(PAYLOAD, 4, &[0, 0, 0, 0])],
        }],
        ..RawPlan::default()
    });
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &mismatch,
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidPlan(PlanCodecError::InvalidPlan(
            PlanError::ColumnNotInSignature {
                group: 0,
                component: ComponentTypeId::from_raw(PAYLOAD),
            },
        )),
    );

    // The same local twice.
    let duplicate = raw_plan_wire(&RawPlan {
        entity_count: 1,
        groups: &[RawGroup {
            locals: &[0, 0],
            ..RawGroup::default()
        }],
        ..RawPlan::default()
    });
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &duplicate,
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidPlan(PlanCodecError::InvalidPlan(PlanError::DuplicateLocal {
            local: LocalEntityId::new(0),
        })),
    );

    // Fewer locals than the declared entity count.
    let short = raw_plan_wire(&RawPlan {
        entity_count: 2,
        groups: &[RawGroup {
            locals: &[0],
            ..RawGroup::default()
        }],
        ..RawPlan::default()
    });
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &short,
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidPlan(PlanCodecError::InvalidPlan(
            PlanError::LocalCountMismatch {
                expected: 2,
                found: 1,
            },
        )),
    );

    // The root is given a parent.
    let root_parent = raw_plan_wire(&RawPlan {
        entity_count: 2,
        groups: &[RawGroup {
            locals: &[0, 1],
            ..RawGroup::default()
        }],
        hierarchy: &[(0, 1)],
        ..RawPlan::default()
    });
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &root_parent,
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidPlan(PlanCodecError::InvalidPlan(PlanError::RootHasParent)),
    );

    // A hierarchy cycle.
    let cycle = raw_plan_wire(&RawPlan {
        entity_count: 3,
        groups: &[RawGroup {
            locals: &[0, 1, 2],
            ..RawGroup::default()
        }],
        hierarchy: &[(1, 2), (2, 1)],
        ..RawPlan::default()
    });
    assert!(matches!(
        decode_template_view(
            &raw_template_wire(&RawTemplate {
                plan_bytes: &cycle,
                ..RawTemplate::default()
            }),
            limits()
        ),
        Err(TemplateCodecError::InvalidPlan(
            PlanCodecError::InvalidPlan(PlanError::HierarchyCycle { .. })
        ))
    ));

    // Bytes left over inside the embedded plan.
    let mut trailing_plan = crate::plan_codec::encode_plan(&rich_plan(0)).expect("encode plan");
    trailing_plan.push(0);
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &trailing_plan,
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidPlan(PlanCodecError::TrailingBytes),
    );

    // A column length that runs past the plan buffer.
    let overflow = raw_plan_wire(&RawPlan {
        entity_count: 1,
        groups: &[RawGroup {
            signature: &[PAYLOAD],
            locals: &[0],
            columns: &[(PAYLOAD, 64, &[])],
        }],
        ..RawPlan::default()
    });
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &overflow,
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidPlan(PlanCodecError::Truncated),
    );

    // A column length beyond the per-column budget is refused before any read.
    let over_budget = raw_plan_wire(&RawPlan {
        entity_count: 1,
        groups: &[RawGroup {
            signature: &[PAYLOAD],
            locals: &[0],
            columns: &[(PAYLOAD, u32::MAX, &[])],
        }],
        ..RawPlan::default()
    });
    assert_both_reject(
        &raw_template_wire(&RawTemplate {
            plan_bytes: &over_budget,
            ..RawTemplate::default()
        }),
        TemplateCodecError::InvalidPlan(PlanCodecError::ResourceLimit("column bytes")),
    );
}

// ---------------------------------------------------------------------------
// Spawning straight from a view
// ---------------------------------------------------------------------------

#[test]
fn spawn_from_view_matches_spawn_plan() {
    let template = SceneTemplate::new(guid(0x33), structural_plan());
    let encoded = encode_template(&template).expect("encode");
    let view = decode_template_view(&encoded, limits()).expect("view decode");

    let mut world = World::new();
    let from_plan = spawn_plan(&mut world, &template.plan).expect("spawn plan");
    let from_view = spawn_from_view(&mut world, &view).expect("spawn view");

    assert_eq!(world.entities().len(), 8);
    assert!(from_plan.root.is_some());
    assert!(from_view.root.is_some());
    assert_ne!(from_plan.root, from_view.root);

    // Both instances map every local onto a distinct live entity.
    let mut seen: Vec<prism_ecs::entity::Entity> = Vec::new();
    for local in 0..4 {
        let local = LocalEntityId::new(local);
        let a = from_plan.resolve(local).expect("plan local");
        let b = from_view.resolve(local).expect("view local");
        assert_ne!(a, b);
        assert!(world.contains(a) && world.contains(b));
        for entity in [a, b] {
            assert!(!seen.contains(&entity));
            seen.push(entity);
        }
    }

    // The remapped hierarchy is identical, edge for edge.
    for &(child, parent) in template.plan.hierarchy.iter() {
        let plan_child = from_plan.resolve(child).expect("plan child");
        let plan_parent = from_plan.resolve(parent).expect("plan parent");
        assert_eq!(
            world.relation_targets::<ChildOf>(plan_child),
            &[plan_parent]
        );

        let view_child = from_view.resolve(child).expect("view child");
        let view_parent = from_view.resolve(parent).expect("view parent");
        assert_eq!(
            world.relation_targets::<ChildOf>(view_child),
            &[view_parent]
        );
    }

    // Despawning is independent per instance.
    assert_eq!(despawn_instance(&mut world, &from_plan), 4);
    assert_eq!(world.entities().len(), 4);
    assert_eq!(despawn_instance(&mut world, &from_view), 4);
    assert_eq!(world.entities().len(), 0);
}

#[test]
fn empty_view_spawns_nothing() {
    let template = SceneTemplate::new(
        guid(0x44),
        InstantiationPlan {
            entity_count: 0,
            groups: Box::new([]),
            entity_valued_fields: Box::new([]),
            hierarchy: Box::new([]),
            reserved_local_base: LocalEntityId::RESERVED_BASE,
        },
    );
    let encoded = encode_template(&template).expect("encode");
    let view = decode_template_view(&encoded, limits()).expect("view decode");

    let mut world = World::new();
    let from_plan = spawn_plan(&mut world, &template.plan).expect("spawn plan");
    let from_view = spawn_from_view(&mut world, &view).expect("spawn view");
    assert_eq!(from_plan.root, None);
    assert_eq!(from_view.root, None);
    assert_eq!(world.entities().len(), 0);
    assert_eq!(despawn_instance(&mut world, &from_view), 0);
}

#[test]
fn spawn_from_view_rejects_opaque_payloads_transactionally() {
    let template = rich_template(256);
    let encoded = encode_template(&template).expect("encode");
    let view = decode_template_view(&encoded, limits()).expect("view decode");

    let mut world = World::new();
    assert_eq!(
        spawn_from_view(&mut world, &view),
        Err(InstantiateError::TypedSpawnRequired {
            component: ComponentTypeId::from_raw(PAYLOAD),
        })
    );
    assert_eq!(world.entities().len(), 0);

    // The owned path refuses the very same plan for the same reason.
    assert!(matches!(
        spawn_plan(&mut world, &template.plan),
        Err(InstantiateError::TypedSpawnRequired { .. })
    ));
    assert_eq!(world.entities().len(), 0);
}

#[test]
fn spawn_from_view_rejects_invalid_view_without_touching_world() {
    let template = SceneTemplate::new(guid(0x55), structural_plan());
    let encoded = encode_template(&template).expect("encode");
    let mut view = decode_template_view(&encoded, limits()).expect("view decode");

    // A hand-edited view: a name pointing past the base segment.
    view.names = Box::new([("ghost", LocalEntityId::new(99))]);
    let mut world = World::new();
    assert_eq!(
        spawn_from_view(&mut world, &view),
        Err(InstantiateError::InvalidTemplate(
            TemplateError::InvalidNameTarget(LocalEntityId::new(99))
        ))
    );
    assert_eq!(world.entities().len(), 0);

    // A reserved id is never part of the base segment.
    view.names = Box::new([("kept", LocalEntityId::new(0))]);
    assert!(view.contains_local(LocalEntityId::new(3)));
    assert!(!view.contains_local(LocalEntityId::new(4)));
    assert!(!view.contains_local(LocalEntityId::reserved(0)));
    assert_eq!(view.validate(), Ok(()));
}
