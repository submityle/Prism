#![cfg(feature = "std")]
//! Unit tests for the `row_diff` module.
//!
//! Every test builds its two revisions from *opaque* column bytes, exactly the
//! shape a decoded PRST plan has: rows are only ever sliced and hashed, never
//! decoded. The last two tests drive the real write path
//! ([`crate::entity_update::update_scene_tree`]) from the row-level metadata and
//! compare the resulting world against a whole-group rebuild, which is what makes
//! "unchanged rows were not rewritten" observable instead of asserted by
//! construction.
use crate::entity_update::{
    live_layout, update_scene_tree, TypedUpdate, UpdateCandidate, UpdateClass, UpdateRequest,
};
use crate::identity::LocalEntityId;
use crate::instance::SceneInstance;
use crate::instantiate::{SceneSpawn, TypedSpawnPlan};
use crate::materialize::{
    materialize_plan, ComponentMaterializer, MaterializerRegistry, RowLayout,
};
use crate::nested_runtime::{
    NestedProviderError, NestedSceneProvider, NestedSpawnLimits, SceneTreeSpawn,
};
use crate::overrides::{ArchetypeSignature, ComponentTypeId};
use crate::plan::{ArchetypeGroup, Column, InstantiationPlan};
use crate::plan_codec::{ArchetypeGroupView, ColumnView, PlanView};
use crate::residency::ResidencyTier;
use crate::row_diff::*;
use crate::template::SceneTemplate;
use crate::template_hot_reload::{plan_hot_reload, ReloadRejectReason, ReloadRequest};
use crate::template_view::TemplateView;
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::world::World;
use prism_reflect::Reflect;

/// A row component shaped like a baked payload: two `u32` fields, eight bytes.
#[derive(Reflect, Clone, Debug, PartialEq, Eq)]
struct Payload {
    value: u32,
    target_bits: u64,
}
impl Component for Payload {}

/// A second component, so a group can have more than one column.
#[derive(Reflect, Clone, Debug, PartialEq, Eq)]
struct Tag {
    level: u32,
}
impl Component for Tag {}

fn payload_type() -> ComponentTypeId {
    ComponentTypeId::of::<Payload>()
}

fn tag_type() -> ComponentTypeId {
    ComponentTypeId::of::<Tag>()
}

fn payload(value: u32, target: u32) -> [u8; 8] {
    let mut bytes = [0; 8];
    bytes[..4].copy_from_slice(&value.to_le_bytes());
    bytes[4..].copy_from_slice(&target.to_le_bytes());
    bytes
}

fn tag(level: u32) -> [u8; 4] {
    level.to_le_bytes()
}

fn payloads(values: &[u32]) -> Vec<u8> {
    payload_rows(values, |value| payload(value, 0))
}

fn payload_rows(values: &[u32], encode: impl Fn(u32) -> [u8; 8]) -> Vec<u8> {
    let mut blob = Vec::with_capacity(values.len() * 8);
    for value in values {
        blob.extend_from_slice(&encode(*value));
    }
    blob
}

fn tags(values: &[u32]) -> Vec<u8> {
    let mut blob = Vec::with_capacity(values.len() * 4);
    for value in values {
        blob.extend_from_slice(&tag(*value));
    }
    blob
}

/// The row ABI the materializer is registered with, plus `Tag`.
fn widths() -> RowWidths {
    RowWidths::new()
        .with(payload_type(), RowLayout::new(8, 4))
        .with(tag_type(), RowLayout::new(4, 4))
}

fn locals(start: u32, count: u32) -> Vec<LocalEntityId> {
    (start..start + count).map(LocalEntityId::new).collect()
}

/// One group whose columns follow its sorted signature.
fn plain_group<'a>(
    rows: Vec<LocalEntityId>,
    items: Vec<(ComponentTypeId, &'a [u8])>,
) -> ArchetypeGroupView<'a> {
    let signature =
        ArchetypeSignature::new(items.iter().map(|(component, _)| *component).collect());
    let mut columns: Vec<ColumnView<'a>> = Vec::with_capacity(signature.len());
    for component in signature.components() {
        let bytes = items
            .iter()
            .find(|(candidate, _)| candidate == component)
            .map_or(&[][..], |(_, bytes)| *bytes);
        columns.push(ColumnView {
            component: *component,
            bytes,
        });
    }
    ArchetypeGroupView {
        signature,
        locals: rows.into_boxed_slice(),
        columns: columns.into_boxed_slice(),
    }
}

fn payload_group<'a>(rows: Vec<LocalEntityId>, blob: &'a [u8]) -> ArchetypeGroupView<'a> {
    plain_group(rows, vec![(payload_type(), blob)])
}

fn view<'a>(entity_count: u32, groups: Vec<ArchetypeGroupView<'a>>) -> PlanView<'a> {
    PlanView {
        entity_count,
        groups: groups.into_boxed_slice(),
        entity_valued_fields: Box::new([]),
        hierarchy: (1..entity_count)
            .map(|local| (LocalEntityId::new(local), LocalEntityId::new(0)))
            .collect(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

fn template_view<'a>(guid: u128, blob: &'a [u8], count: u32) -> TemplateView<'a> {
    TemplateView {
        wire_version: 1,
        guid: StableGuid::from_u128(guid),
        schema: 1,
        plan: view(count, vec![payload_group(locals(0, count), blob)]),
        names: Box::new([]),
        nested: Box::new([]),
        tiers: Box::new([]),
        deps: Box::new([]),
    }
}

fn instantiation_plan(blob: &[u8], count: u32) -> InstantiationPlan {
    InstantiationPlan {
        entity_count: count,
        groups: Box::new([ArchetypeGroup::new(
            ArchetypeSignature::new(vec![payload_type()]),
            locals(0, count).into(),
            Box::new([Column::new(payload_type(), Arc::<[u8]>::from(blob))]),
        )]),
        entity_valued_fields: Box::new([]),
        hierarchy: (1..count)
            .map(|index| (LocalEntityId::new(index), LocalEntityId::new(0)))
            .collect(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

fn registry(world: &mut World) -> MaterializerRegistry {
    world.register_reflect_component::<Payload>();
    let mut registry = MaterializerRegistry::new();
    registry
        .register(
            payload_type(),
            ComponentMaterializer::new(
                RowLayout::new(8, 4),
                |bytes| {
                    let value = u32::from_le_bytes(bytes[..4].try_into().unwrap());
                    Ok(Payload {
                        value,
                        target_bits: 0,
                    })
                },
                |_, _| Ok(()),
            ),
        )
        .unwrap();
    registry
}

/// A provider with no nested templates: these fixtures are flat.
struct NoNesting;

impl NestedSceneProvider for NoNesting {
    fn template(&self, _guid: StableGuid) -> Option<&SceneTemplate> {
        None
    }

    fn typed_plan(&self, _guid: StableGuid) -> Result<TypedSpawnPlan, NestedProviderError> {
        Ok(TypedSpawnPlan::new())
    }

    fn replay_instance_overrides(
        &self,
        _world: &mut World,
        _template: StableGuid,
        _previous: &SceneInstance,
        _replacement: &SceneSpawn,
    ) -> Result<(), NestedProviderError> {
        Ok(())
    }
}

/// A budget with exactly one scope lowered to `limit`.
fn budget_with(scope: RowDiffScope, limit: usize) -> RowDiffBudget {
    let mut budget = RowDiffBudget::default();
    match scope {
        RowDiffScope::Rows => budget.max_rows = limit,
        RowDiffScope::DigestBytes => budget.max_digest_bytes = limit,
        RowDiffScope::Work => budget.max_work = limit,
        RowDiffScope::Entries => budget.max_entries = limit,
    }
    budget
}

#[test]
fn a_single_changed_row_is_the_only_row_marked_dirty() {
    let previous_blob = payloads(&[10, 20, 30, 40]);
    let next_blob = payloads(&[10, 22, 30, 40]);
    let previous = view(4, vec![payload_group(locals(0, 4), &previous_blob)]);
    let next = view(4, vec![payload_group(locals(0, 4), &next_blob)]);

    let diff = diff_rows(&previous, &next, &widths(), RowDiffBudget::default()).unwrap();

    assert_eq!(diff.len(), 1);
    let group = &diff.groups()[0];
    assert!(!group.is_fallback());
    assert_eq!(
        group.unchanged(),
        &[
            LocalEntityId::new(0),
            LocalEntityId::new(2),
            LocalEntityId::new(3)
        ]
    );
    assert_eq!(group.changed(), &[LocalEntityId::new(1)]);
    assert!(group.added().is_empty());
    assert!(group.removed().is_empty());
    assert_eq!(
        diff.counts(),
        RowCounts {
            unchanged: 3,
            changed: 1,
            added: 0,
            removed: 0
        }
    );

    // The "must not rewrite" query: only the three equal rows answer true.
    assert!(diff.is_unchanged(LocalEntityId::new(2)));
    assert!(!diff.is_unchanged(LocalEntityId::new(1)));
    assert_eq!(diff.dirty_rows(), vec![LocalEntityId::new(1)]);

    // Conservativeness: the row-level verdict is a subset of the whole-group
    // verdict, which marks every row of the group.
    let whole_group: Vec<LocalEntityId> = locals(0, 4);
    assert!(diff
        .dirty_rows()
        .iter()
        .all(|local| whole_group.contains(local)));
    assert!(diff.dirty_rows().len() < whole_group.len());
    assert!(group.needs_rewrite());
}

#[test]
fn sparse_changes_across_several_groups_are_exact() {
    let previous_payload = payloads(&[1, 2, 3, 4]);
    let next_payload = payloads(&[1, 9, 3, 4]);
    let previous_tags = tags(&[1, 2, 3]);
    let next_tags = tags(&[1, 2, 4]);
    let previous_multi = payloads(&[5, 6, 7]);
    let next_multi = payloads(&[5, 6, 8]);

    let previous = view(
        7,
        vec![
            payload_group(locals(0, 4), &previous_payload),
            plain_group(
                locals(4, 3),
                vec![
                    (payload_type(), &previous_multi[..]),
                    (tag_type(), &previous_tags[..]),
                ],
            ),
        ],
    );
    let next = view(
        7,
        vec![
            payload_group(locals(0, 4), &next_payload),
            plain_group(
                locals(4, 3),
                vec![
                    (payload_type(), &next_multi[..]),
                    (tag_type(), &next_tags[..]),
                ],
            ),
        ],
    );

    let diff = diff_rows(&previous, &next, &widths(), RowDiffBudget::default()).unwrap();

    assert_eq!(diff.len(), 2);
    assert_eq!(diff.fallback_total(), 0);
    let single = diff
        .groups()
        .iter()
        .find(|group| group.signature().len() == 1)
        .unwrap();
    let multi = diff
        .groups()
        .iter()
        .find(|group| group.signature().len() == 2)
        .unwrap();
    assert_eq!(single.changed(), &[LocalEntityId::new(1)]);
    assert_eq!(single.unchanged().len(), 3);
    // The tag column change is what makes row 6 differ, not the payload column.
    assert_eq!(multi.changed(), &[LocalEntityId::new(6)]);
    assert_eq!(multi.unchanged().len(), 2);
    assert_eq!(
        diff.dirty_rows(),
        vec![LocalEntityId::new(1), LocalEntityId::new(6)]
    );
    assert_eq!(diff.counts().unchanged, 5);
    assert_eq!(diff.counts().removed, 0);
    assert_eq!(diff.counts().added, 0);
}

#[test]
fn a_row_count_change_falls_back_to_the_whole_group() {
    let previous_blob = payloads(&[1, 2, 3]);
    let next_blob = payloads(&[1, 2, 3, 4]);
    let previous = view(3, vec![payload_group(locals(0, 3), &previous_blob)]);
    let next = view(4, vec![payload_group(locals(0, 4), &next_blob)]);

    let diff = diff_rows(&previous, &next, &widths(), RowDiffBudget::default()).unwrap();

    let group = &diff.groups()[0];
    assert_eq!(
        group.fallback(),
        Some(RowFallback::new(RowFallbackKind::RowCountChanged))
    );
    assert_eq!(diff.fallback_count_of(RowFallbackKind::RowCountChanged), 1);
    assert_eq!(diff.fallback_total(), 1);
    // The whole group is dirty, which is exactly the coarse answer.
    assert!(group.unchanged().is_empty());
    assert_eq!(group.next_locals(), &locals(0, 4)[..]);
    let dirty = group.changed().len() + group.added().len();
    assert_eq!(dirty, group.next_locals().len());
    assert_eq!(group.changed(), &locals(0, 3)[..]);
    assert_eq!(group.added(), &[LocalEntityId::new(3)]);
    assert_eq!(diff.counts().unchanged, 0);
}

#[test]
fn a_group_only_the_previous_revision_has_is_reported_as_removed() {
    let previous_blob = payloads(&[1, 2]);
    let single_blob = payloads(&[7]);
    let next_blob = payloads(&[3]);
    let previous = view(
        3,
        vec![
            payload_group(locals(0, 1), &single_blob),
            payload_group(locals(1, 2), &previous_blob),
        ],
    );
    let next = view(1, vec![payload_group(locals(0, 1), &next_blob)]);

    let diff = diff_rows(&previous, &next, &widths(), RowDiffBudget::default()).unwrap();

    assert_eq!(diff.len(), 2);
    let removed = diff
        .groups()
        .iter()
        .find(|group| !group.removed().is_empty())
        .unwrap();
    // A group the next revision dropped needs no write, but its rows are named.
    assert_eq!(removed.removed(), &locals(1, 2)[..]);
    assert!(removed.unchanged().is_empty());
    assert!(removed.changed().is_empty());
    assert!(!removed.needs_rewrite());
    assert_eq!(removed.fallback(), None);
    assert_eq!(
        diff.removed_rows(),
        vec![LocalEntityId::new(1), LocalEntityId::new(2)]
    );
}

#[test]
fn missing_or_unusable_row_width_falls_back_and_counts() {
    let previous_blob = payloads(&[1, 2]);
    let tags_blob = tags(&[1, 2]);
    let previous = view(
        2,
        vec![plain_group(
            locals(0, 2),
            vec![
                (payload_type(), &previous_blob[..]),
                (tag_type(), &tags_blob[..]),
            ],
        )],
    );
    let next = view(
        2,
        vec![plain_group(
            locals(0, 2),
            vec![
                (payload_type(), &previous_blob[..]),
                (tag_type(), &tags_blob[..]),
            ],
        )],
    );

    // Only Payload is declared: the Tag column has no row width.
    let partial = RowWidths::new().with(payload_type(), RowLayout::new(8, 4));
    let diff = diff_rows(&previous, &next, &partial, RowDiffBudget::default()).unwrap();
    assert_eq!(
        diff.groups()[0].fallback(),
        Some(RowFallback::of(
            RowFallbackKind::MissingRowWidth,
            tag_type()
        ))
    );
    assert_eq!(diff.fallback_count_of(RowFallbackKind::MissingRowWidth), 1);
    assert_eq!(diff.counts().unchanged, 0);

    // A declared-but-unusable width is a different, counted reason.
    let broken = RowWidths::new()
        .with(payload_type(), RowLayout::new(8, 4))
        .with(tag_type(), RowLayout::new(0, 4));
    let diff = diff_rows(&previous, &next, &broken, RowDiffBudget::default()).unwrap();
    assert_eq!(
        diff.groups()[0].fallback(),
        Some(RowFallback::of(
            RowFallbackKind::InvalidRowWidth,
            tag_type()
        ))
    );
    assert_eq!(diff.fallback_count_of(RowFallbackKind::InvalidRowWidth), 1);

    // A width that is not a multiple of its own alignment cannot describe a row.
    let misaligned = RowWidths::new().with(payload_type(), RowLayout::new(6, 4));
    let diff = diff_rows(&previous, &next, &misaligned, RowDiffBudget::default()).unwrap();
    assert_eq!(
        diff.groups()[0].fallback(),
        Some(RowFallback::of(
            RowFallbackKind::InvalidRowWidth,
            payload_type()
        ))
    );

    // An empty table falls back for the first column it meets.
    let empty = RowWidths::new();
    let diff = diff_rows(&previous, &next, &empty, RowDiffBudget::default()).unwrap();
    assert_eq!(diff.fallback_count_of(RowFallbackKind::MissingRowWidth), 1);
}

#[test]
fn irregular_columns_and_row_sets_fall_back_and_counts_add_up() {
    let payload_blob = payloads(&[1, 2]);
    let empty: &[u8] = &[];

    // A column directory with more columns than the signature declares.
    let extra_columns = ArchetypeGroupView {
        signature: ArchetypeSignature::new(vec![payload_type()]),
        locals: locals(0, 2).into_boxed_slice(),
        columns: Box::new([
            ColumnView {
                component: payload_type(),
                bytes: &payload_blob[..],
            },
            ColumnView {
                component: tag_type(),
                bytes: empty,
            },
        ]),
    };
    let previous = view(2, vec![extra_columns.clone()]);
    let next = view(2, vec![extra_columns]);
    let diff = diff_rows(&previous, &next, &widths(), RowDiffBudget::default()).unwrap();
    assert_eq!(
        diff.groups()[0].fallback(),
        Some(RowFallback::new(RowFallbackKind::IrregularGroup))
    );

    // A payload that is not a whole number of rows.
    let ragged = view(2, vec![payload_group(locals(0, 2), &payload_blob[..7])]);
    let clean = view(2, vec![payload_group(locals(0, 2), &payload_blob)]);
    let diff = diff_rows(&ragged, &clean, &widths(), RowDiffBudget::default()).unwrap();
    assert_eq!(
        diff.groups()[0].fallback(),
        Some(RowFallback::of(
            RowFallbackKind::IrregularColumn,
            payload_type()
        ))
    );

    // Same row count, different row identities.
    let shifted = view(4, vec![payload_group(locals(0, 2), &payload_blob)]);
    let unshifted = view(
        4,
        vec![payload_group(
            vec![LocalEntityId::new(2), LocalEntityId::new(3)],
            &payload_blob,
        )],
    );
    let diff = diff_rows(&shifted, &unshifted, &widths(), RowDiffBudget::default()).unwrap();
    assert_eq!(
        diff.groups()[0].fallback(),
        Some(RowFallback::new(RowFallbackKind::LocalSetChanged))
    );

    // Two groups of one revision sharing `(signature, sorted locals)` cannot be
    // paired, so both fall back — and both are counted.
    let ambiguous = view(
        2,
        vec![
            payload_group(locals(0, 2), &payload_blob),
            payload_group(locals(0, 2), &payload_blob),
        ],
    );
    let diff = diff_rows(&ambiguous, &ambiguous, &widths(), RowDiffBudget::default()).unwrap();
    assert_eq!(diff.fallback_count_of(RowFallbackKind::IrregularGroup), 2);
    assert_eq!(diff.fallback_total(), 2);
    assert_eq!(diff.counts().unchanged, 0);
}

#[test]
fn the_row_digest_separates_distinct_rows_and_a_bad_digest_is_caught() {
    // Content, position and length all reach the digest.
    assert_ne!(row_digest(&payload(1, 0)), row_digest(&payload(2, 0)));
    assert_ne!(row_digest(&payload(1, 0)), row_digest(&payload(1, 1)));
    assert_ne!(row_digest(&tag(0)), row_digest(&tag(1)));
    assert_ne!(row_digest(&[0, 0, 0, 0]), row_digest(&[0, 0, 0, 0, 0]));
    // Both lanes take part: a single byte moving between halves is visible.
    assert_ne!(row_digest(&[1, 0]), row_digest(&[0, 1]));

    let previous_blob = payloads(&[10, 20]);
    let next_blob = payloads(&[11, 20]);
    let previous = view(2, vec![payload_group(locals(0, 2), &previous_blob)]);
    let next = view(2, vec![payload_group(locals(0, 2), &next_blob)]);

    let honest = diff_rows(&previous, &next, &widths(), RowDiffBudget::default()).unwrap();
    assert_eq!(honest.changed_rows(), vec![LocalEntityId::new(0)]);

    // Counterexample: a digest that maps every row to the same value cannot
    // separate the changed row, so the row is reported unchanged. This is what
    // the honest digest must never do, and the assertion above proves the test
    // detects it.
    let collided = diff_rows_with(
        &previous,
        &next,
        &widths(),
        RowDiffBudget::default(),
        &|_bytes| 0,
    )
    .unwrap();
    assert_eq!(collided.changed_rows(), Vec::new());
    assert!(collided.is_unchanged(LocalEntityId::new(0)));
    assert_eq!(collided.counts().unchanged, 2);
}

#[test]
fn every_budget_scope_rejects_one_unit_short_without_a_partial_result() {
    let previous_blob = payloads(&[1, 2, 3, 4]);
    let next_blob = payloads(&[1, 9, 3, 4]);
    let previous = view(4, vec![payload_group(locals(0, 4), &previous_blob)]);
    let next = view(4, vec![payload_group(locals(0, 4), &next_blob)]);
    let widths = widths();

    let spent = diff_rows(&previous, &next, &widths, RowDiffBudget::default())
        .unwrap()
        .cost();
    assert_eq!(
        spent,
        RowDiffCost {
            rows: 8,
            digest_bytes: 64,
            work: 11,
            entries: 5,
        }
    );

    for scope in RowDiffScope::ALL {
        let used = scope.used(spent);
        assert!(used > 0, "{scope:?} must be priced");

        // One unit short is refused, and the refusal names the scope.
        let short = diff_rows(&previous, &next, &widths, budget_with(scope, used - 1));
        assert!(
            short.is_err(),
            "{scope:?} should have been refused one unit short"
        );
        let reject = short.err().unwrap();
        assert_eq!(reject.scope, scope);
        assert_eq!(reject.limit, used - 1);
        assert_eq!(reject.required, used);

        // Exactly the measured cost is accepted, so the bound is inclusive.
        assert!(diff_rows(&previous, &next, &widths, budget_with(scope, used)).is_ok());
    }
}

#[test]
fn a_rejected_diff_prices_the_same_with_and_without_a_budget() {
    let previous_blob = payloads(&[1, 2, 3, 4]);
    let next_blob = payloads(&[1, 9, 3, 4]);
    let previous = view(4, vec![payload_group(locals(0, 4), &previous_blob)]);
    let next = view(4, vec![payload_group(locals(0, 4), &next_blob)]);
    let widths = widths();

    // A refusal is decided from metadata only, so the price it reports is the
    // price the successful diff would have charged — there is no partial pass to
    // observe because no row was hashed.
    let spent = diff_rows(&previous, &next, &widths, RowDiffBudget::default())
        .unwrap()
        .cost();
    let tight = RowDiffBudget {
        max_rows: spent.rows,
        max_digest_bytes: spent.digest_bytes - 1,
        max_work: spent.work,
        max_entries: spent.entries,
    };
    let refused = diff_rows(&previous, &next, &widths, tight);
    assert!(
        refused.is_err(),
        "the digest budget should have been refused"
    );
    let reject = refused.err().unwrap();
    assert_eq!(reject.scope, RowDiffScope::DigestBytes);
    assert_eq!(reject.required, spent.digest_bytes);
    // The same fixture is fine once the bound is restored.
    assert!(diff_rows(&previous, &next, &widths, RowDiffBudget::default()).is_ok());
}

#[test]
fn the_diff_is_bit_identical_across_runs_and_input_orders() {
    let previous_payload = payloads(&[1, 2, 3, 4]);
    let next_payload = payloads(&[1, 9, 3, 4]);
    let tags_blob = tags(&[1, 2, 3]);
    let previous_multi = payloads(&[5, 6, 7]);
    let next_multi = payloads(&[5, 6, 8]);

    let ordered_previous = view(
        7,
        vec![
            payload_group(locals(0, 4), &previous_payload),
            plain_group(
                locals(4, 3),
                vec![
                    (payload_type(), &previous_multi[..]),
                    (tag_type(), &tags_blob[..]),
                ],
            ),
        ],
    );
    let ordered_next = view(
        7,
        vec![
            payload_group(locals(0, 4), &next_payload),
            plain_group(
                locals(4, 3),
                vec![
                    (payload_type(), &next_multi[..]),
                    (tag_type(), &tags_blob[..]),
                ],
            ),
        ],
    );

    let first = diff_rows(
        &ordered_previous,
        &ordered_next,
        &widths(),
        RowDiffBudget::default(),
    )
    .unwrap();
    let second = diff_rows(
        &ordered_previous,
        &ordered_next,
        &widths(),
        RowDiffBudget::default(),
    )
    .unwrap();
    assert_eq!(first, second);
    assert_eq!(first.cost(), second.cost());

    // Reversing the group order changes nothing: pairing is canonical.
    let reversed_previous = view(
        7,
        vec![
            plain_group(
                locals(4, 3),
                vec![
                    (payload_type(), &previous_multi[..]),
                    (tag_type(), &tags_blob[..]),
                ],
            ),
            payload_group(locals(0, 4), &previous_payload),
        ],
    );
    let reversed_next = view(
        7,
        vec![
            plain_group(
                locals(4, 3),
                vec![
                    (payload_type(), &next_multi[..]),
                    (tag_type(), &tags_blob[..]),
                ],
            ),
            payload_group(locals(0, 4), &next_payload),
        ],
    );
    let third = diff_rows(
        &reversed_previous,
        &reversed_next,
        &widths(),
        RowDiffBudget::default(),
    )
    .unwrap();
    assert_eq!(first, third);

    // Reversing the row declaration order inside a group changes nothing either:
    // rows are matched by `LocalEntityId`, never by position.
    let forward_blob = payloads(&[1, 2, 3]);
    let backward_blob = payloads(&[3, 2, 1]);
    let forward = view(3, vec![payload_group(locals(0, 3), &forward_blob)]);
    let backward = view(
        3,
        vec![payload_group(
            vec![
                LocalEntityId::new(2),
                LocalEntityId::new(1),
                LocalEntityId::new(0),
            ],
            &backward_blob,
        )],
    );
    let ascending = diff_rows(&forward, &forward, &widths(), RowDiffBudget::default()).unwrap();
    let descending = diff_rows(&backward, &backward, &widths(), RowDiffBudget::default()).unwrap();
    assert_eq!(ascending, descending);
    assert_eq!(descending.counts().unchanged, 3);
}

/// The observable world state of a flat fixture: per local, the entity bits and
/// every field of its row.
///
/// Entity bits are part of the snapshot on purpose: an in-place rewrite must keep
/// the same `Entity`, and the freshly materialized revision allocates the same
/// ones from an empty world.
fn snapshot(world: &World, tree: &SceneTreeSpawn, rows: u32) -> Vec<(u32, u64, u32, u64)> {
    let mut state = Vec::with_capacity(rows as usize);
    for index in 0..rows {
        let local = LocalEntityId::new(index);
        let entity = tree.root.resolve(local).unwrap();
        let payload = world.get::<Payload>(entity).unwrap();
        state.push((index, entity.to_bits(), payload.value, payload.target_bits));
    }
    state
}

/// A copy of a tree whose root remap is the same.
fn tree_again(tree: &SceneTreeSpawn) -> SceneTreeSpawn {
    SceneTreeSpawn {
        root: tree.root.clone(),
        children: Vec::new(),
    }
}

/// Spawns `blob` into a fresh world and returns the world with its tree.
fn spawn_scene(blob: &[u8], rows: u32, guid: u128) -> (World, SceneTreeSpawn) {
    let mut world = World::new();
    let registry = registry(&mut world);
    let scene = materialize_plan(&mut world, &instantiation_plan(blob, rows), &registry).unwrap();
    scene
        .attach_instance(
            &mut world,
            StableGuid::from_u128(guid),
            ResidencyTier::Interactive,
        )
        .unwrap();
    let tree = SceneTreeSpawn {
        root: scene.spawn.clone(),
        children: Vec::new(),
    };
    (world, tree)
}

/// Rewrites the rows of `next_blob` named by `rows`, leaving every other row
/// untouched, and returns the updated world and tree.
///
/// A candidate addresses a tree node, so a flat instance is one node at the
/// empty path; the rows to write are the node's slots. The returned count is how
/// many slots the write path actually rewrote.
fn write_rows(
    (mut world, tree): (World, SceneTreeSpawn),
    next_blob: &[u8],
    rows: &[LocalEntityId],
) -> (World, SceneTreeSpawn, usize) {
    let mut update = TypedUpdate::new();
    for local in rows {
        let layout = live_layout(&world, &tree.root, *local).unwrap();
        let start = local.index() as usize * 8;
        let value = u32::from_le_bytes(next_blob[start..start + 4].try_into().unwrap());
        update = update.with_replace::<Payload>(layout, move |_, _| {
            Ok(Payload {
                value,
                target_bits: 0,
            })
        });
    }
    let request = UpdateRequest::new().with(UpdateCandidate::update(
        Vec::<LocalEntityId>::new(),
        update,
        Vec::<LocalEntityId>::new(),
    ));
    let (tree, report) = update_scene_tree(
        &mut world,
        tree,
        request,
        &NoNesting,
        NestedSpawnLimits::default(),
    )
    .unwrap();
    (world, tree, report.total_slots())
}

#[test]
fn row_level_writes_reach_the_same_world_as_a_whole_group_rebuild() {
    let guid = 0x501u128;
    let previous_blob = payloads(&[10, 20, 30, 40]);
    let next_blob = payloads(&[10, 22, 30, 40]);

    let (world, tree) = spawn_scene(&previous_blob, 4, guid);
    let previous_view = template_view(guid, &previous_blob, 4);
    let next_view = template_view(guid, &next_blob, 4);
    let widths = widths();
    let request = ReloadRequest::new(&previous_view, &next_view).with_row_widths(&widths);
    let plan = plan_hot_reload(&world, &[tree_again(&tree)], &request).unwrap();

    // The reload itself stays an in-place update; only the row metadata narrows.
    assert_eq!(plan.instances()[0].class, UpdateClass::InPlace);
    let row_diff = plan.row_diff().unwrap();
    assert_eq!(row_diff.changed_rows(), vec![LocalEntityId::new(1)]);
    assert_eq!(row_diff.counts().unchanged, 3);

    // Row-level: exactly one row is written.
    let (narrow_world, narrow_tree, narrow_slots) =
        write_rows((world, tree), &next_blob, &row_diff.dirty_rows());
    assert_eq!(narrow_slots, 1);

    // Whole group: every row is written, exactly as the coarse strategy does.
    let (whole_world, whole_tree) = spawn_scene(&previous_blob, 4, guid);
    let all_rows = locals(0, 4);
    let (whole_world, whole_tree, whole_slots) =
        write_rows((whole_world, whole_tree), &next_blob, &all_rows);
    assert_eq!(whole_slots, 4);

    // A revision materialized from scratch is the ground truth.
    let (next_world, next_tree) = spawn_scene(&next_blob, 4, guid);

    let reference = snapshot(&next_world, &next_tree, 4);
    assert_eq!(snapshot(&narrow_world, &narrow_tree, 4), reference);
    assert_eq!(snapshot(&whole_world, &whole_tree, 4), reference);
}

#[test]
fn a_plan_without_a_row_abi_keeps_the_coarse_answer_and_a_tight_budget_refuses() {
    let guid = 0x502u128;
    let previous_blob = payloads(&[10, 20, 30, 40]);
    let next_blob = payloads(&[10, 22, 30, 40]);

    let (world, tree) = spawn_scene(&previous_blob, 4, guid);
    let previous_view = template_view(guid, &previous_blob, 4);
    let next_view = template_view(guid, &next_blob, 4);
    let widths = widths();

    // No row ABI: the plan carries no row metadata at all.
    let coarse = plan_hot_reload(
        &world,
        &[tree_again(&tree)],
        &ReloadRequest::new(&previous_view, &next_view),
    )
    .unwrap();
    assert!(coarse.row_diff().is_none());
    assert_eq!(coarse.instances()[0].class, UpdateClass::InPlace);

    // A budget that cannot afford the plan-global row scan refuses the plan
    // instead of returning partial metadata.
    let spent = plan_hot_reload(
        &world,
        &[tree_again(&tree)],
        &ReloadRequest::new(&previous_view, &next_view).with_row_widths(&widths),
    )
    .unwrap()
    .row_diff()
    .unwrap()
    .cost();
    let refused = plan_hot_reload(
        &world,
        &[tree_again(&tree)],
        &ReloadRequest::new(&previous_view, &next_view)
            .with_row_widths(&widths)
            .with_row_budget(budget_with(RowDiffScope::Rows, spent.rows - 1)),
    );
    assert!(
        refused.is_err(),
        "the plan should have been refused by the row budget"
    );
    let reject = refused.err().unwrap();
    assert_eq!(reject.instance, 0);
    let inner = match reject.reason {
        ReloadRejectReason::RowBudget { reject } => Some(reject),
        _ => None,
    }
    .unwrap();
    assert_eq!(inner.scope, RowDiffScope::Rows);
    assert_eq!(inner.required, spent.rows);
}
