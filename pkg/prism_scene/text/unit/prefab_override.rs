//! Unit tests for the `prefab_override` module (layered per-field overrides).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`, so these live here and are
//! registered from `lib.rs` as `mod prefab_override_tests`. Every test names the
//! invariant it pins: priority, determinism, conflict rejection, budget
//! fail-closed, encoding stability, and per-field retention across a rebuild.
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::identity::LocalEntityId;
use crate::overrides::{
    ArchetypeSignature, ComponentTypeId, OverrideSet, OverrideValue, PropertyOverride, StructuralOp,
};
use crate::path::FieldPath;
use crate::plan::{ArchetypeGroup, Column, InstantiationPlan};
use crate::prefab_override::{
    merge_override_layers, retain_across_plans, retain_override_set, retain_override_set_with,
    ComponentLayout, DeclaredField, DropReason, FieldKind, FieldMetadata, LayerEntry, LayerRank,
    MergedFieldOverride, MergedOverrides, OverrideBudgets, OverrideLayer, OverridePlan,
    OverrideReport, OverrideRetention, OverrideSource, PrefabOverrideError, RetainedEntryKind,
    RetentionScope, DEFAULT_GENERATION, OVERRIDE_FORMAT_VERSION, OVERRIDE_MAGIC,
};

/// Component id used for the row that most tests override.
const TRANSFORM: u64 = 0x11;
/// Second component id, used for ordering and multi-component tests.
const MATERIAL: u64 = 0x22;
/// Row width of [`TRANSFORM`] in the default test layout.
const TRANSFORM_ROW: u32 = 16;
/// Row width of [`MATERIAL`] in the default test layout.
const MATERIAL_ROW: u32 = 8;

fn component(raw: u64) -> ComponentTypeId {
    ComponentTypeId::from_raw(raw)
}

fn local(index: u32) -> LocalEntityId {
    LocalEntityId::new(index)
}

/// The default two-entity plan with two aligned component layouts.
fn plan() -> OverridePlan {
    let mut plan = OverridePlan::new(2);
    plan.add_layout(ComponentLayout::new(component(TRANSFORM), TRANSFORM_ROW, 4))
        .unwrap();
    plan.add_layout(ComponentLayout::new(component(MATERIAL), MATERIAL_ROW, 4))
        .unwrap();
    plan
}

fn entry(target: u32, raw_component: u64, start: u32, payload: &[u8]) -> LayerEntry {
    LayerEntry::new(
        local(target),
        component(raw_component),
        start,
        payload.to_vec(),
    )
    .unwrap()
}

fn layer(source: OverrideSource, rank: u32, entries: Vec<LayerEntry>) -> OverrideLayer {
    OverrideLayer::new(source, LayerRank::new(rank), entries)
}

/// The three-rung ladder every priority test uses.
fn ladder() -> (OverrideLayer, OverrideLayer, OverrideLayer) {
    (
        layer(
            OverrideSource::TemplateDefault,
            0,
            vec![entry(0, TRANSFORM, 0, &[1, 2, 3, 4])],
        ),
        layer(
            OverrideSource::Prefab,
            1,
            vec![entry(0, TRANSFORM, 0, &[5, 6, 7, 8])],
        ),
        layer(
            OverrideSource::Instance,
            2,
            vec![entry(0, TRANSFORM, 0, &[9, 10, 11, 12])],
        ),
    )
}

/// Every field is accounted exactly once: hit + trimmed + shadowed + skipped.
fn assert_partition(report: &OverrideReport) {
    assert_eq!(
        report.declared_entries(),
        report.hit_entries()
            + report.trimmed_entries()
            + report.shadowed_entries()
            + report.skipped_entries(),
        "report must partition every declared field: {report:?}"
    );
}

#[test]
fn higher_rank_layer_wins_the_exact_bytes() {
    let plan = plan();
    let (defaults, prefab, instance) = ladder();
    let merged = merge_override_layers(
        &plan,
        &[defaults, prefab, instance],
        OverrideBudgets::default(),
    )
    .unwrap();

    assert_eq!(merged.entry_count(), 1);
    let winner = &merged.entries()[0];
    assert_eq!(winner.payload(), &[9, 10, 11, 12]);
    assert_eq!(winner.layer(), LayerRank::new(2));
    assert_eq!(winner.source(), OverrideSource::Instance);
    assert_eq!(winner.start(), 0);
    assert_eq!(winner.len(), 4);

    let report = merged.report();
    assert_eq!(report.hit_entries(), 1);
    assert_eq!(report.shadowed_entries(), 2);
    assert_eq!(report.trimmed_entries(), 0);
    assert_partition(report);
    // Per-layer detail: the two lower layers are shadowed, the top one hits.
    assert_eq!(report.layers().len(), 3);
    assert_eq!(report.layers()[0].hit(), 0);
    assert_eq!(report.layers()[0].shadowed(), 1);
    assert_eq!(report.layers()[2].hit(), 1);
    assert_eq!(report.layers()[2].hit_bytes(), 4);
}

#[test]
fn layer_slice_order_does_not_change_the_merged_result() {
    let plan = plan();
    let (defaults, prefab, instance) = ladder();
    let forward = merge_override_layers(
        &plan,
        &[defaults.clone(), prefab.clone(), instance.clone()],
        OverrideBudgets::default(),
    )
    .unwrap();
    let reversed = merge_override_layers(
        &plan,
        &[instance, prefab, defaults],
        OverrideBudgets::default(),
    )
    .unwrap();
    assert_eq!(forward, reversed);
}

#[test]
fn undeclared_bytes_keep_the_lower_layer_value() {
    let plan = plan();
    // The default layer declares one eight-byte span; the instance layer only
    // rewrites its second half, so the first half survives bit for bit.
    let defaults = layer(
        OverrideSource::TemplateDefault,
        0,
        vec![entry(0, TRANSFORM, 0, &[1, 1, 1, 1, 2, 2, 2, 2])],
    );
    let instance = layer(
        OverrideSource::Instance,
        2,
        vec![entry(0, TRANSFORM, 4, &[9, 9, 9, 9])],
    );
    let merged =
        merge_override_layers(&plan, &[defaults, instance], OverrideBudgets::default()).unwrap();

    assert_eq!(merged.entry_count(), 2);
    // Lower layer keeps the first half, bit for bit.
    assert_eq!(merged.entries()[0].start(), 0);
    assert_eq!(merged.entries()[0].payload(), &[1, 1, 1, 1]);
    assert_eq!(
        merged.entries()[0].source(),
        OverrideSource::TemplateDefault
    );
    // Upper layer owns the second half.
    assert_eq!(merged.entries()[1].start(), 4);
    assert_eq!(merged.entries()[1].payload(), &[9, 9, 9, 9]);
    assert_eq!(merged.entries()[1].source(), OverrideSource::Instance);

    let report = merged.report();
    assert_eq!(report.trimmed_entries(), 1);
    assert_eq!(report.hit_entries(), 1);
    // The default layer supplied exactly the four bytes nobody overwrote.
    assert_eq!(report.layers()[0].hit(), 0);
    assert_eq!(report.layers()[0].trimmed(), 1);
    assert_eq!(report.layers()[0].hit_bytes(), 4);
    assert_partition(report);
}

#[test]
fn merged_spans_are_disjoint_and_canonical() {
    let plan = plan();
    let defaults = layer(
        OverrideSource::TemplateDefault,
        0,
        vec![
            entry(0, TRANSFORM, 0, &[1, 1, 1, 1]),
            entry(0, TRANSFORM, 8, &[2, 2, 2, 2]),
            entry(0, MATERIAL, 0, &[3, 3, 3, 3]),
        ],
    );
    let instance = layer(
        OverrideSource::Instance,
        2,
        vec![entry(0, TRANSFORM, 4, &[9, 9, 9, 9])],
    );
    let merged =
        merge_override_layers(&plan, &[defaults, instance], OverrideBudgets::default()).unwrap();

    let keys: Vec<(u32, u64, u32)> = merged
        .entries()
        .iter()
        .map(|item| (item.target().0, item.component().raw(), item.start()))
        .collect();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    assert_eq!(keys, sorted, "merged order must be canonical");

    // Disjointness inside each (target, component).
    for pair in merged.entries().windows(2) {
        if pair[0].target() == pair[1].target() && pair[0].component() == pair[1].component() {
            assert!(
                pair[0].end() <= u64::from(pair[1].start()),
                "spans must not overlap: {:?} / {:?}",
                pair[0],
                pair[1]
            );
        }
    }
    assert_eq!(merged.report().hit_bytes(), 16);
    assert_eq!(merged.entries_for(local(0)).count(), 4);
}

#[test]
fn same_layer_duplicate_is_an_error_not_last_write_wins() {
    let plan = plan();
    let duplicated = layer(
        OverrideSource::Instance,
        2,
        vec![
            entry(0, TRANSFORM, 0, &[1, 1, 1, 1]),
            entry(0, TRANSFORM, 0, &[2, 2, 2, 2]),
        ],
    );
    let error =
        merge_override_layers(&plan, &[duplicated], OverrideBudgets::default()).unwrap_err();
    assert_eq!(
        error,
        PrefabOverrideError::DuplicateField {
            layer: LayerRank::new(2),
            target: local(0),
            component: component(TRANSFORM),
            start: 0,
            len: 4,
        }
    );
    assert_eq!(error.code(), "override/duplicate_field");
}

#[test]
fn same_layer_overlap_and_unordered_entries_are_errors() {
    let plan = plan();
    let overlapping = layer(
        OverrideSource::Instance,
        2,
        vec![
            entry(0, TRANSFORM, 0, &[1, 1, 1, 1, 1, 1, 1, 1]),
            entry(0, TRANSFORM, 4, &[2, 2, 2, 2]),
        ],
    );
    let error =
        merge_override_layers(&plan, &[overlapping], OverrideBudgets::default()).unwrap_err();
    assert!(matches!(
        error,
        PrefabOverrideError::OverlappingField { start: 4, .. }
    ));

    let unordered = layer(
        OverrideSource::Instance,
        2,
        vec![
            entry(0, MATERIAL, 0, &[2, 2, 2, 2]),
            entry(0, TRANSFORM, 0, &[1, 1, 1, 1]),
        ],
    );
    let error = merge_override_layers(&plan, &[unordered], OverrideBudgets::default()).unwrap_err();
    assert!(matches!(
        error,
        PrefabOverrideError::UnorderedField { start: 0, .. }
    ));
}

#[test]
fn spans_are_checked_against_the_row_abi() {
    let plan = plan();
    // Five bytes starting at 12 run past the 16-byte row.
    let out_of_bounds = layer(
        OverrideSource::Instance,
        2,
        vec![entry(0, TRANSFORM, 12, &[0; 5])],
    );
    let error =
        merge_override_layers(&plan, &[out_of_bounds], OverrideBudgets::default()).unwrap_err();
    assert_eq!(
        error,
        PrefabOverrideError::FieldOutOfBounds {
            layer: LayerRank::new(2),
            target: local(0),
            component: component(TRANSFORM),
            start: 12,
            len: 5,
            row_width: TRANSFORM_ROW,
        }
    );

    // The layout aligns fields to four bytes, so offset 2 is rejected.
    let unaligned = layer(
        OverrideSource::Instance,
        2,
        vec![entry(0, TRANSFORM, 2, &[0, 0])],
    );
    let error = merge_override_layers(&plan, &[unaligned], OverrideBudgets::default()).unwrap_err();
    assert_eq!(
        error,
        PrefabOverrideError::UnalignedField {
            layer: LayerRank::new(2),
            target: local(0),
            component: component(TRANSFORM),
            start: 2,
            alignment: 4,
        }
    );

    // A zero-width write is not an override at all.
    let empty = LayerEntry::new(local(0), component(TRANSFORM), 0, Vec::new());
    assert_eq!(
        empty.unwrap_err(),
        PrefabOverrideError::EmptyFieldSpan {
            target: local(0),
            component: component(TRANSFORM),
            start: 0,
        }
    );
}

#[test]
fn component_layout_declaration_is_checked() {
    let mut plan = OverridePlan::new(1);
    plan.add_layout(ComponentLayout::new(component(TRANSFORM), 0, 4))
        .unwrap_err();
    plan.add_layout(ComponentLayout::new(component(TRANSFORM), 16, 0))
        .unwrap_err();
    plan.add_layout(ComponentLayout::new(component(TRANSFORM), 16, 4))
        .unwrap();
    let duplicate = plan.add_layout(ComponentLayout::new(component(TRANSFORM), 16, 4));
    assert_eq!(
        duplicate.unwrap_err(),
        PrefabOverrideError::DuplicateComponentLayout {
            component: component(TRANSFORM),
        }
    );
    assert_eq!(plan.layout_count(), 1);
}

fn reject_marker_first_byte(bytes: &[u8]) -> Result<(), u32> {
    match bytes.first() {
        Some(5) => Err(7001),
        _ => Ok(()),
    }
}

#[test]
fn row_validator_hook_rejects_and_reports_its_code() {
    let mut plan = OverridePlan::new(2);
    plan.add_layout(ComponentLayout::new(component(TRANSFORM), TRANSFORM_ROW, 4))
        .unwrap();
    let strict = ComponentLayout::new(component(MATERIAL), MATERIAL_ROW, 4)
        .with_row_validator(reject_marker_first_byte);
    plan.add_layout(strict).unwrap();

    let rejected = layer(
        OverrideSource::Instance,
        2,
        vec![entry(0, MATERIAL, 0, &[5, 0, 0, 0])],
    );
    let error = merge_override_layers(&plan, &[rejected], OverrideBudgets::default()).unwrap_err();
    assert_eq!(
        error,
        PrefabOverrideError::ValidatorRejected {
            layer: LayerRank::new(2),
            target: local(0),
            component: component(MATERIAL),
            start: 0,
            len: 4,
            code: 7001,
        }
    );

    // The very same bytes are accepted for the component without a hook.
    let accepted = layer(
        OverrideSource::Instance,
        2,
        vec![entry(0, TRANSFORM, 0, &[5, 0, 0, 0])],
    );
    let merged = merge_override_layers(&plan, &[accepted], OverrideBudgets::default()).unwrap();
    assert_eq!(merged.entry_count(), 1);
}

#[test]
fn unknown_target_and_component_are_dropped_not_merged() {
    let plan = plan();
    let stack = layer(
        OverrideSource::Instance,
        2,
        vec![
            entry(0, 0x99, 0, &[2, 2, 2, 2]),
            entry(7, TRANSFORM, 0, &[1, 1, 1, 1]),
        ],
    );
    let merged = merge_override_layers(&plan, &[stack], OverrideBudgets::default()).unwrap();
    assert!(merged.is_empty());
    let report = merged.report();
    assert_eq!(report.dropped().len(), 2);
    assert_eq!(report.dropped()[0].reason(), DropReason::UnknownComponent);
    assert_eq!(report.dropped()[0].target(), local(0));
    assert_eq!(report.dropped()[1].reason(), DropReason::UnknownTarget);
    assert_eq!(report.dropped()[1].target(), local(7));
    assert_eq!(report.layers()[0].skipped(), 2);
    assert_eq!(report.skipped_entries(), 2);
    assert_partition(report);
}

#[test]
fn declared_local_set_narrows_the_valid_targets() {
    let mut plan = plan();
    plan.declare_local(local(0));
    let stack = layer(
        OverrideSource::Instance,
        2,
        vec![entry(1, TRANSFORM, 0, &[1, 1, 1, 1])],
    );
    let merged = merge_override_layers(&plan, &[stack], OverrideBudgets::default()).unwrap();
    assert_eq!(
        merged.report().dropped()[0].reason(),
        DropReason::UnknownTarget
    );
}

#[test]
fn stale_generation_layers_are_skipped_wholesale() {
    let plan = plan();
    let current = layer(
        OverrideSource::Prefab,
        1,
        vec![entry(0, TRANSFORM, 0, &[1, 1, 1, 1])],
    );
    let stale = layer(
        OverrideSource::Instance,
        2,
        vec![entry(0, TRANSFORM, 4, &[2, 2, 2, 2])],
    )
    .with_generation(plan.generation() + 1);
    let merged =
        merge_override_layers(&plan, &[current, stale], OverrideBudgets::default()).unwrap();

    assert_eq!(merged.entry_count(), 1);
    assert_eq!(merged.entries()[0].payload(), &[1, 1, 1, 1]);
    let report = merged.report();
    assert_eq!(report.obsolete_layers(), &[LayerRank::new(2)]);
    assert_eq!(report.obsolete_layer_count(), 1);
    assert!(report.layers()[1].is_obsolete());
    assert_eq!(report.layers()[1].skipped(), 1);
    assert_eq!(report.layers()[1].hit_bytes(), 0);
    assert_partition(report);
}

#[test]
fn duplicate_rank_is_rejected() {
    let plan = plan();
    let first = layer(
        OverrideSource::Prefab,
        1,
        vec![entry(0, TRANSFORM, 0, &[1, 1, 1, 1])],
    );
    let second = layer(
        OverrideSource::Instance,
        1,
        vec![entry(0, TRANSFORM, 4, &[2, 2, 2, 2])],
    );
    let error =
        merge_override_layers(&plan, &[first, second], OverrideBudgets::default()).unwrap_err();
    assert_eq!(
        error,
        PrefabOverrideError::DuplicateLayerRank {
            rank: LayerRank::new(1)
        }
    );
}

#[test]
fn source_ladder_cannot_be_inverted() {
    let plan = plan();
    let instance = layer(
        OverrideSource::Instance,
        0,
        vec![entry(0, TRANSFORM, 0, &[1, 1, 1, 1])],
    );
    let prefab = layer(
        OverrideSource::Prefab,
        1,
        vec![entry(0, TRANSFORM, 4, &[2, 2, 2, 2])],
    );
    let error =
        merge_override_layers(&plan, &[instance, prefab], OverrideBudgets::default()).unwrap_err();
    assert_eq!(
        error,
        PrefabOverrideError::SourcePriorityViolation {
            rank: LayerRank::new(1),
            source: OverrideSource::Prefab,
            previous_rank: LayerRank::new(0),
            previous_source: OverrideSource::Instance,
        }
    );
}

#[test]
fn all_four_budgets_fail_closed_before_any_output() {
    let plan = plan();
    let one = || {
        layer(
            OverrideSource::Instance,
            2,
            vec![entry(0, TRANSFORM, 0, &[1, 1, 1, 1])],
        )
    };
    let two = || {
        layer(
            OverrideSource::Prefab,
            1,
            vec![entry(0, TRANSFORM, 4, &[2, 2, 2, 2])],
        )
    };

    let layers = OverrideBudgets::new(1, 1024, 4096, 4096);
    let error = merge_override_layers(&plan, &[one(), two()], layers).unwrap_err();
    assert_eq!(
        error,
        PrefabOverrideError::LayerBudgetExceeded {
            layers: 2,
            limit: 1
        }
    );

    let entries = OverrideBudgets::new(16, 1, 4096, 4096);
    let error = merge_override_layers(&plan, &[one(), two()], entries).unwrap_err();
    assert_eq!(
        error,
        PrefabOverrideError::EntryBudgetExceeded {
            entries: 2,
            limit: 1
        }
    );

    let bytes = OverrideBudgets::new(16, 1024, 8, 4096);
    let error = merge_override_layers(&plan, &[one()], bytes).unwrap_err();
    assert!(matches!(
        error,
        PrefabOverrideError::ByteBudgetExceeded { limit: 8, .. }
    ));

    let work = OverrideBudgets::new(16, 1024, 4096, 0);
    let error = merge_override_layers(&plan, &[one(), two()], work).unwrap_err();
    assert!(matches!(
        error,
        PrefabOverrideError::WorkBudgetExceeded { .. }
    ));

    // Every rejection is a plain `Err`, so no partially merged set can escape.
    let rejected = merge_override_layers(&plan, &[one()], OverrideBudgets::new(0, 0, 0, 0));
    assert!(rejected.is_err());
}

#[test]
fn encoding_round_trips_and_is_stable() {
    let plan = plan();
    let (defaults, prefab, instance) = ladder();
    let stack = vec![defaults, prefab, instance];
    let bytes = crate::prefab_override::encode_override_layers(&plan, &stack).unwrap();
    // 32-byte header + three 40-byte layers (16-byte layer header + one 20+4 entry).
    assert_eq!(bytes.len(), 152);
    assert_eq!(
        bytes.len() as u64,
        crate::prefab_override::override_layers_encoded_size(&stack)
    );
    assert_eq!(&bytes[0..4], &OVERRIDE_MAGIC);

    let decoded =
        crate::prefab_override::decode_override_layers(&bytes, &plan, OverrideBudgets::default())
            .unwrap();
    assert!(decoded.matches_plan(&plan));
    decoded.require_plan(&plan).unwrap();
    assert_eq!(decoded.entity_count(), 2);
    assert_eq!(decoded.generation(), DEFAULT_GENERATION);
    assert_eq!(decoded.layers().len(), 3);
    // Encoded order is ascending rank, independent of the input slice order.
    assert_eq!(decoded.layers()[0].rank(), LayerRank::new(0));
    assert_eq!(decoded.layers()[2].rank(), LayerRank::new(2));

    // Re-encoding the decoded value reproduces the same bytes.
    let again = crate::prefab_override::encode_override_layers(&plan, decoded.layers()).unwrap();
    assert_eq!(again, bytes);

    // Encoding is order independent at the stack level too.
    let shuffled = crate::prefab_override::encode_override_layers(
        &plan,
        &[
            decoded.layers()[2].clone(),
            decoded.layers()[0].clone(),
            decoded.layers()[1].clone(),
        ],
    )
    .unwrap();
    assert_eq!(shuffled, bytes);
}

#[test]
fn decode_rejects_corrupt_payloads() {
    let plan = plan();
    let stack = vec![layer(
        OverrideSource::Instance,
        2,
        vec![entry(0, TRANSFORM, 0, &[1, 2, 3, 4])],
    )];
    let bytes = crate::prefab_override::encode_override_layers(&plan, &stack).unwrap();

    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        crate::prefab_override::decode_override_layers(
            &bad_magic,
            &plan,
            OverrideBudgets::default()
        )
        .unwrap_err(),
        PrefabOverrideError::BadMagic { .. }
    ));

    let mut bad_version = bytes.clone();
    bad_version[4..6].copy_from_slice(&(OVERRIDE_FORMAT_VERSION + 1).to_le_bytes());
    assert!(matches!(
        crate::prefab_override::decode_override_layers(
            &bad_version,
            &plan,
            OverrideBudgets::default()
        )
        .unwrap_err(),
        PrefabOverrideError::UnsupportedFormatVersion { .. }
    ));

    let mut bad_reserved = bytes.clone();
    bad_reserved[6] = 1;
    assert_eq!(
        crate::prefab_override::decode_override_layers(
            &bad_reserved,
            &plan,
            OverrideBudgets::default()
        )
        .unwrap_err(),
        PrefabOverrideError::NonZeroReserved { offset: 6 }
    );

    let mut bad_source = bytes.clone();
    bad_source[32] = 9;
    assert_eq!(
        crate::prefab_override::decode_override_layers(
            &bad_source,
            &plan,
            OverrideBudgets::default()
        )
        .unwrap_err(),
        PrefabOverrideError::BadSourceTag { tag: 9 }
    );

    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_eq!(
        crate::prefab_override::decode_override_layers(
            &trailing,
            &plan,
            OverrideBudgets::default()
        )
        .unwrap_err(),
        PrefabOverrideError::TrailingBytes { bytes: 1 }
    );

    assert!(matches!(
        crate::prefab_override::decode_override_layers(
            &bytes[..bytes.len() - 2],
            &plan,
            OverrideBudgets::default()
        )
        .unwrap_err(),
        PrefabOverrideError::DecodeEof { .. }
    ));

    let tiny = OverrideBudgets::new(16, 16, 8, 16);
    assert!(matches!(
        crate::prefab_override::decode_override_layers(&bytes, &plan, tiny).unwrap_err(),
        PrefabOverrideError::ByteBudgetExceeded { .. }
    ));
}

#[test]
fn decode_rejects_a_stack_that_breaks_canonical_entry_order() {
    let plan = plan();
    // Two entries in different components keep the swap unambiguous: swapping
    // them breaks the component order without also creating an overlap.
    let stack = vec![layer(
        OverrideSource::Instance,
        2,
        vec![
            entry(0, TRANSFORM, 0, &[1, 1, 1, 1]),
            entry(0, MATERIAL, 0, &[2, 2, 2, 2]),
        ],
    )];
    let bytes = crate::prefab_override::encode_override_layers(&plan, &stack).unwrap();
    let block = 20 + 4;
    let first = 32 + 16;
    let mut swapped = bytes.clone();
    let (left, right) = swapped.split_at_mut(first + block);
    left[first..].copy_from_slice(&right[..block]);
    right[..block].copy_from_slice(&bytes[first..first + block]);
    let error =
        crate::prefab_override::decode_override_layers(&swapped, &plan, OverrideBudgets::default())
            .unwrap_err();
    assert!(matches!(error, PrefabOverrideError::UnorderedField { .. }));
}

#[test]
fn stored_fingerprint_must_match_the_target_layout() {
    let plan = plan();
    let stack = vec![layer(
        OverrideSource::Instance,
        2,
        vec![entry(0, TRANSFORM, 0, &[1, 2, 3, 4])],
    )];
    let bytes = crate::prefab_override::encode_override_layers(&plan, &stack).unwrap();
    let decoded =
        crate::prefab_override::decode_override_layers(&bytes, &plan, OverrideBudgets::default())
            .unwrap();

    let other = OverridePlan::new_with_generation(2, 3);
    assert!(!decoded.matches_plan(&other));
    assert_eq!(
        decoded.require_plan(&other).unwrap_err(),
        PrefabOverrideError::FingerprintMismatch {
            plan: other.fingerprint(),
            stored: plan.fingerprint(),
        }
    );

    // The fingerprint covers the layout shape only: narrowing the declared local
    // set does not change it, a different generation does.
    let mut twin = plan.clone();
    twin.declare_local(local(0));
    assert_eq!(twin.fingerprint(), plan.fingerprint());
    assert_ne!(plan.fingerprint(), other.fingerprint());
}

#[test]
fn retention_keeps_unchanged_layouts_bit_for_bit() {
    let plan = plan();
    let stack = vec![layer(
        OverrideSource::Instance,
        2,
        vec![
            entry(0, TRANSFORM, 0, &[9, 8, 7, 6]),
            entry(0, TRANSFORM, 8, &[5, 4, 3, 2]),
        ],
    )];
    let merged = merge_override_layers(&plan, &stack, OverrideBudgets::default()).unwrap();
    let retained = merged.retain(&plan);
    assert_eq!(retained.dropped_count(), 0);
    assert_eq!(retained.entries(), merged.entries());
    assert_eq!(retained.entries()[0].payload(), &[9, 8, 7, 6]);
    assert_eq!(retained.entries()[1].payload(), &[5, 4, 3, 2]);
}

#[test]
fn retention_drops_only_the_fields_that_no_longer_map() {
    let plan = plan();
    let stack = vec![layer(
        OverrideSource::Instance,
        2,
        vec![
            entry(0, TRANSFORM, 0, &[9, 8, 7, 6]),
            entry(0, TRANSFORM, 12, &[5, 4, 3, 2]),
        ],
    )];
    let merged = merge_override_layers(&plan, &stack, OverrideBudgets::default()).unwrap();

    // Row shrinks from 16 to 12 bytes: the field at 12 no longer fits.
    let mut narrower = OverridePlan::new(2);
    narrower
        .add_layout(ComponentLayout::new(component(TRANSFORM), 12, 4))
        .unwrap();
    narrower
        .add_layout(ComponentLayout::new(component(MATERIAL), MATERIAL_ROW, 4))
        .unwrap();
    let retained = retain_across_plans(merged.entries(), &narrower);
    assert_eq!(retained.retained_count(), 1);
    assert_eq!(retained.entries()[0].start(), 0);
    assert_eq!(retained.entries()[0].payload(), &[9, 8, 7, 6]);
    assert_eq!(retained.dropped_count(), 1);
    assert_eq!(
        retained.dropped()[0].reason(),
        DropReason::FieldOutOfBounds { row_width: 12 }
    );
    assert_eq!(retained.dropped()[0].target(), local(0));

    // Alignment tightens from 4 to 8: offset 12 is now misaligned.
    let mut strict = OverridePlan::new(2);
    strict
        .add_layout(ComponentLayout::new(component(TRANSFORM), 16, 8))
        .unwrap();
    strict
        .add_layout(ComponentLayout::new(component(MATERIAL), MATERIAL_ROW, 4))
        .unwrap();
    let retained = retain_across_plans(merged.entries(), &strict);
    assert_eq!(retained.retained_count(), 1);
    assert_eq!(
        retained.dropped()[0].reason(),
        DropReason::UnalignedField { alignment: 8 }
    );
}

#[test]
fn retention_drops_fields_whose_component_or_entity_disappeared() {
    let plan = plan();
    let stack = vec![layer(
        OverrideSource::Instance,
        2,
        vec![
            entry(0, TRANSFORM, 0, &[1, 1, 1, 1]),
            entry(1, MATERIAL, 0, &[2, 2, 2, 2]),
        ],
    )];
    let merged = merge_override_layers(&plan, &stack, OverrideBudgets::default()).unwrap();

    let mut without_material = OverridePlan::new(2);
    without_material
        .add_layout(ComponentLayout::new(component(TRANSFORM), TRANSFORM_ROW, 4))
        .unwrap();
    let retained = retain_across_plans(merged.entries(), &without_material);
    assert_eq!(retained.retained_count(), 1);
    assert_eq!(retained.dropped()[0].reason(), DropReason::UnknownComponent);

    let mut only_first = OverridePlan::new(2);
    only_first.declare_local(local(0));
    only_first
        .add_layout(ComponentLayout::new(component(TRANSFORM), TRANSFORM_ROW, 4))
        .unwrap();
    only_first
        .add_layout(ComponentLayout::new(component(MATERIAL), MATERIAL_ROW, 4))
        .unwrap();
    let retained = retain_across_plans(merged.entries(), &only_first);
    assert_eq!(retained.retained_count(), 1);
    assert_eq!(retained.dropped()[0].reason(), DropReason::UnknownTarget);
    assert_eq!(retained.dropped()[0].target(), local(1));
}

fn metadata() -> FieldMetadata {
    let mut metadata = FieldMetadata::new();
    metadata
        .add(DeclaredField::new(
            component(TRANSFORM),
            0,
            4,
            FieldPath::parse("scale.x").unwrap(),
            FieldKind::F32,
        ))
        .unwrap();
    metadata
        .add(DeclaredField::new(
            component(TRANSFORM),
            4,
            4,
            FieldPath::parse("scale.y").unwrap(),
            FieldKind::F32,
        ))
        .unwrap();
    metadata
        .add(DeclaredField::new(
            component(TRANSFORM),
            8,
            4,
            FieldPath::parse("flags.count").unwrap(),
            FieldKind::U64,
        ))
        .unwrap_err();
    metadata
        .add(DeclaredField::new(
            component(TRANSFORM),
            8,
            8,
            FieldPath::parse("flags.count").unwrap(),
            FieldKind::U64,
        ))
        .unwrap();
    metadata
}

#[test]
fn metadata_rejects_duplicate_and_mismatched_declarations() {
    let mut metadata = FieldMetadata::new();
    metadata
        .add(DeclaredField::new(
            component(MATERIAL),
            0,
            4,
            FieldPath::parse("albedo.r").unwrap(),
            FieldKind::F32,
        ))
        .unwrap();
    // Same path, same component.
    let duplicate_path = metadata.add(DeclaredField::new(
        component(MATERIAL),
        4,
        4,
        FieldPath::parse("albedo.r").unwrap(),
        FieldKind::F32,
    ));
    assert_eq!(
        duplicate_path.unwrap_err().code(),
        "override/duplicate_declared"
    );
    // Same span, different path.
    let duplicate_span = metadata.add(DeclaredField::new(
        component(MATERIAL),
        0,
        4,
        FieldPath::parse("albedo.g").unwrap(),
        FieldKind::F32,
    ));
    assert_eq!(
        duplicate_span.unwrap_err().code(),
        "override/duplicate_span"
    );
    // A fixed-width kind must match its declared span.
    let width = metadata.add(DeclaredField::new(
        component(MATERIAL),
        0,
        4,
        FieldPath::parse("albedo.b").unwrap(),
        FieldKind::U64,
    ));
    assert_eq!(width.unwrap_err().code(), "override/width_mismatch");
    assert_eq!(metadata.len(), 1);
    assert!(!metadata.is_empty());
}

#[test]
fn typed_overrides_round_trip_through_byte_spans() {
    let metadata = metadata();
    let plan = plan();
    let stack = vec![layer(
        OverrideSource::Instance,
        2,
        vec![
            entry(0, TRANSFORM, 0, &1.5f32.to_le_bytes()),
            entry(0, TRANSFORM, 4, &(-2.25f32).to_le_bytes()),
            entry(0, TRANSFORM, 8, &7u64.to_le_bytes()),
        ],
    )];
    let merged = merge_override_layers(&plan, &stack, OverrideBudgets::default()).unwrap();
    let set = merged.to_override_set(&metadata).unwrap();
    assert_eq!(set.property_count(), 3);
    assert_eq!(
        set.property(
            local(0),
            component(TRANSFORM),
            &FieldPath::parse("scale.x").unwrap()
        )
        .unwrap()
        .value,
        OverrideValue::F32(1.5)
    );
    assert_eq!(
        set.property(
            local(0),
            component(TRANSFORM),
            &FieldPath::parse("flags.count").unwrap()
        )
        .unwrap()
        .value,
        OverrideValue::U64(7)
    );

    // And back: an old-style OverrideSet becomes spans and survives a rebuild.
    let restored = metadata.from_override_set(&set).unwrap();
    assert_eq!(restored.len(), 3);
    assert_eq!(restored[0].layer(), LayerRank::new(u32::MAX));
    let retained = retain_across_plans(&restored, &plan);
    assert_eq!(retained.retained_count(), 3);
    assert_eq!(retained.to_override_set(&metadata).unwrap(), set);
}

#[test]
fn missing_metadata_is_an_error_not_a_silent_drop() {
    let metadata = FieldMetadata::new();
    let plan = plan();
    let stack = vec![layer(
        OverrideSource::Instance,
        2,
        vec![entry(0, TRANSFORM, 0, &[1, 2, 3, 4])],
    )];
    let merged = merge_override_layers(&plan, &stack, OverrideBudgets::default()).unwrap();
    assert_eq!(
        merged.to_override_set(&metadata).unwrap_err().code(),
        "override/missing_metadata"
    );
}

#[test]
fn string_and_bytes_fields_round_trip() {
    let mut metadata = FieldMetadata::new();
    metadata
        .add(DeclaredField::new(
            component(MATERIAL),
            0,
            6,
            FieldPath::parse("name").unwrap(),
            FieldKind::Str,
        ))
        .unwrap();
    metadata
        .add(DeclaredField::new(
            component(MATERIAL),
            6,
            2,
            FieldPath::parse("blob").unwrap(),
            FieldKind::Bytes,
        ))
        .unwrap();
    let mut set = OverrideSet::new();
    set.set_property(PropertyOverride::new(
        local(0),
        component(MATERIAL),
        FieldPath::parse("name").unwrap(),
        OverrideValue::Str(String::from("engine")),
    ));
    set.set_property(PropertyOverride::new(
        local(0),
        component(MATERIAL),
        FieldPath::parse("blob").unwrap(),
        OverrideValue::Bytes(vec![0xde, 0xad]),
    ));
    let spans = metadata.from_override_set(&set).unwrap();
    assert_eq!(spans[0].payload(), b"engine".as_slice());
    assert_eq!(spans[1].payload(), &[0xde, 0xad]);
    assert_eq!(metadata.to_override_set(&spans).unwrap(), set);
}

#[test]
fn malformed_scalar_payload_is_rejected() {
    let mut metadata = FieldMetadata::new();
    metadata
        .add(DeclaredField::new(
            component(TRANSFORM),
            0,
            1,
            FieldPath::parse("visible").unwrap(),
            FieldKind::Bool,
        ))
        .unwrap();
    let spans = vec![MergedFieldOverride::new(
        local(0),
        component(TRANSFORM),
        0,
        vec![2],
        LayerRank::new(0),
        OverrideSource::Instance,
    )];
    assert_eq!(
        metadata.to_override_set(&spans).unwrap_err().code(),
        "override/invalid_scalar"
    );
}

fn instantiation_plan(transform_row: usize) -> InstantiationPlan {
    let locals: Box<[LocalEntityId]> = vec![local(0), local(1)].into_boxed_slice();
    let group = ArchetypeGroup::new(
        ArchetypeSignature::new(vec![component(TRANSFORM)]),
        locals,
        vec![Column::new(
            component(TRANSFORM),
            vec![0u8; transform_row * 2],
        )]
        .into_boxed_slice(),
    );
    InstantiationPlan {
        entity_count: 2,
        groups: vec![group].into_boxed_slice(),
        entity_valued_fields: Box::new([]),
        // Every base entity must chain to local zero, so 1 is a child of 0.
        hierarchy: vec![(local(1), local(0))].into_boxed_slice(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

#[test]
fn verify_plan_cross_checks_the_derived_row_width() {
    let baked = instantiation_plan(16);
    baked.validate().unwrap();

    let plan = plan();
    plan.verify_plan(&baked).unwrap();

    let mut wrong_width = OverridePlan::new(2);
    wrong_width
        .add_layout(ComponentLayout::new(component(TRANSFORM), 20, 4))
        .unwrap();
    assert_eq!(
        wrong_width.verify_plan(&baked).unwrap_err(),
        PrefabOverrideError::PlanRowWidthMismatch {
            component: component(TRANSFORM),
            row_width: 20,
            derived: 16,
        }
    );

    let remainder = instantiation_plan(16);
    let mut odd_blob = remainder.clone();
    let mut group = odd_blob.groups[0].clone();
    group.columns[0] = Column::new(component(TRANSFORM), vec![0u8; 33]);
    odd_blob.groups[0] = group;
    assert_eq!(
        plan.verify_plan(&odd_blob).unwrap_err(),
        PrefabOverrideError::ColumnRemainder {
            component: component(TRANSFORM),
            bytes: 33,
            locals: 2,
        }
    );

    let mut other_count = OverridePlan::new(3);
    other_count
        .add_layout(ComponentLayout::new(component(TRANSFORM), TRANSFORM_ROW, 4))
        .unwrap();
    assert_eq!(
        other_count.verify_plan(&baked).unwrap_err(),
        PrefabOverrideError::EntityCountMismatch {
            declared: 3,
            plan: 2,
        }
    );
}

#[test]
fn plan_from_instantiation_plan_declares_the_group_locals() {
    let baked = instantiation_plan(16);
    let mut plan = OverridePlan::from_plan(&baked);
    assert_eq!(plan.entity_count(), 2);
    assert_eq!(plan.generation(), DEFAULT_GENERATION);
    plan.add_layout(ComponentLayout::new(component(TRANSFORM), 16, 4))
        .unwrap();
    assert!(plan.contains_local(local(0)));
    assert!(plan.contains_local(local(1)));
    assert!(!plan.contains_local(local(2)));
    plan.verify_plan(&baked).unwrap();
}

#[test]
fn merged_overrides_can_be_adapted_from_an_existing_override_set() {
    let metadata = metadata();
    let mut old = OverrideSet::new();
    old.set_property(PropertyOverride::new(
        local(0),
        component(TRANSFORM),
        FieldPath::parse("scale.x").unwrap(),
        OverrideValue::F32(4.0),
    ));
    let spans = metadata.from_override_set(&old).unwrap();
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].start(), 0);
    assert_eq!(spans[0].payload(), &4.0f32.to_le_bytes());
    let merged: MergedOverrides = MergedOverrides::default();
    assert!(merged.is_empty());
    assert!(merged.report().layers().is_empty());
}

#[test]
fn empty_stacks_merge_and_encode_cleanly() {
    let plan = plan();
    let merged = merge_override_layers(&plan, &[], OverrideBudgets::default()).unwrap();
    assert!(merged.is_empty());
    assert_partition(merged.report());
    assert_eq!(merged.report().layout_fingerprint(), plan.fingerprint());

    let bytes = crate::prefab_override::encode_override_layers(&plan, &[]).unwrap();
    // An empty stack is the bare 32-byte header.
    assert_eq!(bytes.len(), 32);
    assert_eq!(
        bytes.len() as u64,
        crate::prefab_override::override_layers_encoded_size(&[])
    );
    let decoded =
        crate::prefab_override::decode_override_layers(&bytes, &plan, OverrideBudgets::default())
            .unwrap();
    assert!(decoded.layers().is_empty());
    decoded.require_plan(&plan).unwrap();
}

#[test]
fn canonicalize_sorts_entries_without_merging_them() {
    let mut unordered = layer(
        OverrideSource::Instance,
        2,
        vec![
            entry(0, TRANSFORM, 4, &[2, 2, 2, 2]),
            entry(0, TRANSFORM, 0, &[1, 1, 1, 1]),
        ],
    );
    unordered.canonicalize();
    let starts: Vec<u32> = unordered.entries().iter().map(LayerEntry::start).collect();
    assert_eq!(starts, vec![0, 4]);
    assert_eq!(unordered.entry_count(), 2);
    assert_eq!(unordered.generation(), DEFAULT_GENERATION);
}

#[test]
fn authored_set_retention_is_exact_when_the_layout_is_unchanged() {
    let plan = plan();
    let mut set = OverrideSet::new();
    set.set_property(PropertyOverride::new(
        local(0),
        component(TRANSFORM),
        FieldPath::parse("scale.x").unwrap(),
        OverrideValue::F32(1.5),
    ));
    set.set_property(PropertyOverride::new(
        local(1),
        component(MATERIAL),
        FieldPath::parse("albedo.r").unwrap(),
        OverrideValue::F64(0.25),
    ));
    set.push_structural(StructuralOp::RemoveComponent {
        target: local(1),
        component: component(MATERIAL),
    });

    let retained = retain_override_set(&set, &plan);
    assert!(retained.is_fully_preserved());
    assert_eq!(retained.dropped_count(), 0);
    assert_eq!(retained.retained_properties(), 2);
    assert_eq!(retained.retained_structural(), 1);
    // The rewritten set is the same value entry for entry, value bits included.
    assert_eq!(retained.set(), &set);
}

#[test]
fn authored_set_retention_mirrors_the_cascade_shape_change() {
    // Reproduce the rebuild shape change at the API level: the plan keeps one
    // local, so the property authored on local 1 loses its target while the one
    // on local 0 survives.
    let mut shrunken = OverridePlan::new(1);
    shrunken
        .add_layout(ComponentLayout::new(component(TRANSFORM), TRANSFORM_ROW, 4))
        .unwrap();
    shrunken
        .add_layout(ComponentLayout::new(component(MATERIAL), MATERIAL_ROW, 4))
        .unwrap();

    let mut set = OverrideSet::new();
    set.set_property(PropertyOverride::new(
        local(0),
        component(TRANSFORM),
        FieldPath::parse("scale.x").unwrap(),
        OverrideValue::F32(1.5),
    ));
    set.set_property(PropertyOverride::new(
        local(1),
        component(TRANSFORM),
        FieldPath::parse("scale.y").unwrap(),
        OverrideValue::I64(7),
    ));

    let retained = retain_override_set(&set, &shrunken);
    assert_eq!(retained.retained_properties(), 1);
    assert_eq!(retained.set().property_count(), 1);
    assert_eq!(
        retained.set().properties()[0].value,
        OverrideValue::F32(1.5)
    );
    assert_eq!(retained.dropped_count(), 1);
    let dropped = &retained.dropped()[0];
    assert_eq!(dropped.kind(), RetainedEntryKind::Property);
    assert_eq!(dropped.target(), local(1));
    assert_eq!(dropped.reason(), DropReason::UnknownTarget);
    assert_eq!(dropped.path(), Some(&FieldPath::parse("scale.y").unwrap()));
    assert!(!retained.is_empty());
}

#[test]
fn authored_set_retention_keeps_reserved_entity_additions() {
    let plan = plan();
    let added = local(LocalEntityId::RESERVED_BASE);
    let mut set = OverrideSet::new();
    set.push_structural(StructuralOp::AddEntity {
        local: added,
        parent: local(0),
        archetype: ArchetypeSignature::new(vec![component(TRANSFORM)]),
        data: vec![0u8; 16],
    });
    set.push_structural(StructuralOp::AddComponent {
        target: added,
        component: component(MATERIAL),
        data: vec![0u8; 8],
    });
    set.push_structural(StructuralOp::RemoveEntity { local: local(1) });

    let retained = retain_override_set(&set, &plan);
    assert!(retained.is_fully_preserved());
    assert_eq!(retained.retained_structural(), 3);
    assert_eq!(retained.set(), &set);
}

#[test]
fn authored_set_retention_drops_components_the_layout_lost() {
    let plan = plan();
    let mut without_material = OverridePlan::new(2);
    without_material
        .add_layout(ComponentLayout::new(component(TRANSFORM), TRANSFORM_ROW, 4))
        .unwrap();
    let mut set = OverrideSet::new();
    set.set_property(PropertyOverride::new(
        local(0),
        component(MATERIAL),
        FieldPath::parse("albedo.r").unwrap(),
        OverrideValue::U64(3),
    ));
    set.push_structural(StructuralOp::RemoveComponent {
        target: local(0),
        component: component(MATERIAL),
    });

    let retained = retain_override_set(&set, &without_material);
    assert!(retained.is_empty());
    assert_eq!(retained.dropped_count(), 2);
    assert_eq!(retained.dropped()[0].reason(), DropReason::UnknownComponent);
    assert_eq!(retained.dropped()[0].component(), Some(component(MATERIAL)));
    assert_eq!(retained.dropped()[1].kind(), RetainedEntryKind::Structural);
    assert_eq!(retained.dropped()[1].reason(), DropReason::UnknownComponent);
    assert!(plan.layout(component(MATERIAL)).is_some());
}

/// Total retained entries of an [`OverrideRetention`].
fn retained_total(retention: &OverrideRetention) -> usize {
    retention.retained_properties() + retention.retained_structural()
}

/// The default two-component layout with a caller-chosen row width and
/// alignment for [`TRANSFORM`].
fn layout_plan(row_width: u32, alignment: u32) -> OverridePlan {
    let mut plan = OverridePlan::new(2);
    plan.add_layout(ComponentLayout::new(
        component(TRANSFORM),
        row_width,
        alignment,
    ))
    .unwrap();
    plan.add_layout(ComponentLayout::new(component(MATERIAL), MATERIAL_ROW, 4))
        .unwrap();
    plan
}

#[test]
fn target_only_scope_keeps_entries_a_layoutless_plan_lists() {
    let mut set = OverrideSet::default();
    let Some(path) = FieldPath::parse("value") else {
        return;
    };
    set.set_property(PropertyOverride::new(
        local(0),
        component(TRANSFORM),
        path.clone(),
        OverrideValue::I64(7),
    ));
    set.set_property(PropertyOverride::new(
        local(1),
        component(MATERIAL),
        path,
        OverrideValue::I64(9),
    ));
    let candidates = set.property_count() + set.structural_count();

    // The strict scope needs a row ABI per component; a plan that only declares
    // the entity set cannot provide one, so every entry is dropped.
    let layoutless = OverridePlan::new(2);
    let strict = retain_override_set(&set, &layoutless);
    assert_eq!(retained_total(&strict), 0);
    assert_eq!(strict.dropped_count(), 2);
    assert_eq!(strict.dropped()[0].reason(), DropReason::UnknownComponent);
    assert_eq!(retained_total(&strict) + strict.dropped_count(), candidates);

    // The address scope checks only what the plan can actually prove.
    let address_only = retain_override_set_with(&set, &layoutless, RetentionScope::TargetOnly);
    assert_eq!(retained_total(&address_only), 2);
    assert_eq!(address_only.dropped_count(), 0);
    assert_eq!(address_only.set(), &set);
    assert_eq!(
        retained_total(&address_only) + address_only.dropped_count(),
        candidates
    );

    // A missing target is still a real, provable drop in the address scope.
    let mut shrunk = OverridePlan::new(1);
    shrunk.declare_local(local(0));
    let address_only = retain_override_set_with(&set, &shrunk, RetentionScope::TargetOnly);
    assert_eq!(retained_total(&address_only), 1);
    assert_eq!(address_only.dropped_count(), 1);
    assert_eq!(
        address_only.dropped()[0].reason(),
        DropReason::UnknownTarget
    );
    assert_eq!(address_only.dropped()[0].target(), local(1));
    assert_eq!(
        retained_total(&address_only) + address_only.dropped_count(),
        candidates
    );
}

#[test]
fn retention_partition_conserves_entry_count_across_layout_changes() {
    let plan = layout_plan(TRANSFORM_ROW, 4);
    let stack = vec![layer(
        OverrideSource::Instance,
        2,
        vec![
            entry(0, TRANSFORM, 0, &[9, 8, 7, 6]),
            entry(0, TRANSFORM, 12, &[5, 4, 3, 2]),
        ],
    )];
    let merged = merge_override_layers(&plan, &stack, OverrideBudgets::default()).unwrap();
    let candidates = merged.entries().len();
    assert_eq!(candidates, 2);

    let unchanged = retain_across_plans(merged.entries(), &layout_plan(TRANSFORM_ROW, 4));
    assert_eq!(
        (unchanged.retained_count(), unchanged.dropped_count()),
        (2, 0)
    );

    // Row shrinks from 16 to 12 bytes: the field at 12 no longer fits.
    let narrower = retain_across_plans(merged.entries(), &layout_plan(12, 4));
    assert_eq!(
        (narrower.retained_count(), narrower.dropped_count()),
        (1, 1)
    );
    assert_eq!(
        narrower.dropped()[0].reason(),
        DropReason::FieldOutOfBounds { row_width: 12 }
    );

    // Alignment tightens from 4 to 8: offset 12 is now misaligned.
    let strict = retain_across_plans(merged.entries(), &layout_plan(TRANSFORM_ROW, 8));
    assert_eq!((strict.retained_count(), strict.dropped_count()), (1, 1));
    assert_eq!(
        strict.dropped()[0].reason(),
        DropReason::UnalignedField { alignment: 8 }
    );

    // Whatever the layout does, retained + dropped is the candidate count.
    for retention in [&unchanged, &narrower, &strict] {
        assert_eq!(
            retention.retained_count() + retention.dropped_count(),
            candidates
        );
    }
}

#[test]
fn drop_reason_indices_are_distinct_and_below_the_count() {
    let reasons = [
        DropReason::UnknownTarget,
        DropReason::UnknownComponent,
        DropReason::FieldOutOfBounds { row_width: 4 },
        DropReason::UnalignedField { alignment: 8 },
        DropReason::ValidatorRejected { code: 7 },
    ];
    let mut seen = [false; DropReason::COUNT];
    for reason in reasons {
        let index = reason.index();
        assert!(index < DropReason::COUNT);
        assert!(!seen[index], "two reasons share the index {index}");
        seen[index] = true;
    }
    assert!(seen.iter().all(|slot| *slot));
}
