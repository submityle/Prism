//! Executable evidence for replaying recorded edits into a real [`World`].
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`, so these live here and are
//! registered from `lib.rs` as `mod edit_log_world_replay_tests`. Every test names
//! the invariant it pins:
//!
//! 1. **A world and a state are the same information** — encoding a world yields
//!    the slots a record would carry, and replaying a record into a world lands
//!    on a world that re-encodes to the expected state, byte for byte. This is the
//!    claim the record layer alone could not make.
//! 2. **The plan is a difference** — slots the state holds are installed, slots it
//!    drops are removed, slots that already agree are left alone. Preparing the
//!    same state twice yields an empty plan.
//! 3. **Failures are total** — a non-canonical payload, an unbound instance, a
//!    dead entity, an unknown component or an exhausted budget is refused before a
//!    single component is written, so the world is untouched down to
//!    `World::entity_count()` and its component values.
//! 4. **Reports are deterministic** — differences come out in
//!    `(instance, component)` order with the offset of the first differing byte,
//!    so two runs produce the same report.
//! 5. **Only component payloads move** — override sets, instance deltas and variant
//!    anchors are counted as skipped, never silently applied or silently dropped.

use alloc::vec;
use alloc::vec::Vec;

use prism_ecs::component::Component;
use prism_ecs::world::World;
use prism_reflect::{to_binary, to_canonical_binary, CanonicalLimits, Reflect};

use crate::edit_log::{
    EditLogBudget, EditLogBudgetKind, EditLogError, EditOp, RecordedUnit, SceneEditState,
};
use crate::edit_log_world_replay::{
    diff_state_against_world, diff_states, prepare_state_apply, replay_units_into_world,
    state_from_world, world_matches_state, ApplyReport, DiffKind, WorldBindings, WorldReplayError,
};

/// A component with one plain integer field.
#[derive(Reflect, Clone, Copy, Debug, PartialEq)]
struct Health(i32);

impl Component for Health {}

/// A second component, so a slot can be present on one side and absent on the
/// other.
#[derive(Reflect, Clone, Copy, Debug, PartialEq)]
struct Mana(u32);

impl Component for Mana {}

/// A component with a float field, so payloads can be made non-canonical.
#[derive(Reflect, Clone, Copy, Debug, PartialEq)]
struct Speed(f32);

impl Component for Speed {}

/// The default budget, used where the test is not about budgets.
fn budget() -> EditLogBudget {
    EditLogBudget::DEFAULT
}

/// The dense component id `T` was registered under.
fn component_of<T: Component>(world: &World) -> u64 {
    let id = world
        .components()
        .id_of::<T>()
        .expect("the test registers this component first");
    u64::from(id.index())
}

/// The canonical payload of `value`.
fn canonical<T: Reflect>(value: &T) -> Vec<u8> {
    to_canonical_binary(value as &dyn Reflect, CanonicalLimits::default())
        .expect("the value has a canonical spelling")
}

/// A world that registers [`Health`], and its id.
fn health_world() -> (World, u64) {
    let mut world = World::new();
    world.register_reflect_component::<Health>();
    let component = component_of::<Health>(&world);
    (world, component)
}

/// A state holding exactly `slots`, in the order given.
fn state_with(slots: &[(u64, u64, Vec<u8>)]) -> SceneEditState {
    let mut state = SceneEditState::new();
    for (instance, component, bytes) in slots {
        state.apply(&EditOp::Value {
            instance: *instance,
            component: *component,
            forward: Some(bytes.clone()),
            inverse: None,
        });
    }
    state
}

/// A value edit that installs `forward`, with no inverse.
fn value(instance: u64, component: u64, forward: Vec<u8>) -> EditOp {
    EditOp::Value {
        instance,
        component,
        forward: Some(forward),
        inverse: None,
    }
}

#[test]
fn state_from_world_encodes_every_bound_slot() {
    let (mut world, health) = health_world();
    let first = world.spawn((Health(7),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, first);

    let state = state_from_world(&world, &bindings, budget()).expect("the world encodes");

    assert_eq!(state.value_count(), 1);
    assert_eq!(
        state.value(0, health),
        Some(canonical(&Health(7)).as_slice())
    );
}

#[test]
fn component_payload_matches_the_template_column_spelling() {
    // Template columns store `prism_reflect::to_binary`. A component with no
    // unordered container has the same bytes under the canonical writer, which is
    // why a record payload and a template row are one format, not two.
    let (mut world, health) = health_world();
    let entity = world.spawn((Health(-3),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);

    let state = state_from_world(&world, &bindings, budget()).expect("the world encodes");
    let stored = state.value(0, health).expect("the slot is present");
    let row_spelling = to_binary(&Health(-3)).expect("the value serializes");
    assert_eq!(stored, row_spelling.as_slice());
    assert_eq!(stored, canonical(&Health(-3)).as_slice());
}

#[test]
fn state_from_world_refuses_values_without_a_canonical_spelling() {
    let mut world = World::new();
    world.register_reflect_component::<Speed>();
    let entity = world.spawn((Speed(f32::NAN),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);

    let error = state_from_world(&world, &bindings, budget()).expect_err("NaN is not encodable");
    assert_eq!(
        error,
        WorldReplayError::NotEncodable {
            instance: 0,
            component: component_of::<Speed>(&world),
        }
    );
    assert_eq!(world.entity_count(), 1);
}

#[test]
fn replay_into_world_matches_the_source_world_byte_for_byte() {
    let (mut source, health) = health_world();
    let source_seven = source.spawn((Health(7),));
    let source_eight = source.spawn((Health(8),));
    let mut source_bindings = WorldBindings::new();
    source_bindings.insert(7, source_seven);
    source_bindings.insert(8, source_eight);
    let expected = state_from_world(&source, &source_bindings, budget()).expect("source encodes");

    // The replayed world starts behind, holding stale values for the same ids.
    let (mut target, _) = health_world();
    let target_seven = target.spawn((Health(1),));
    let target_eight = target.spawn((Health(2),));
    let mut bindings = WorldBindings::new();
    bindings.insert(7, target_seven);
    bindings.insert(8, target_eight);
    let baseline = state_from_world(&target, &bindings, budget()).expect("baseline encodes");

    // The record describes the transition from the target's state to the source's,
    // slot by slot, with the recorded inverses taken from the baseline.
    let mut ops = Vec::new();
    for (instance, component, bytes) in expected.values() {
        ops.push(EditOp::Value {
            instance,
            component,
            forward: Some(bytes.to_vec()),
            inverse: baseline.value(instance, component).map(<[u8]>::to_vec),
        });
    }
    let unit = RecordedUnit::new(1, ops).expect("the record is valid");

    let (report, replayed) =
        replay_units_into_world(&mut target, &bindings, &baseline, &[unit], budget())
            .expect("the replay applies");

    assert_eq!(
        report,
        ApplyReport {
            written: 2,
            removed: 0,
            absent: 0,
            failed: 0,
            bytes: expected
                .values()
                .map(|(_, _, bytes)| bytes.len() as u64)
                .sum(),
            skipped_entries: 0,
        }
    );
    assert!(report.is_clean());
    assert_eq!(replayed.value(7, health), expected.value(7, health));
    assert_eq!(target.get::<Health>(target_seven), Some(&Health(7)));
    assert_eq!(target.get::<Health>(target_eight), Some(&Health(8)));

    let diff = diff_state_against_world(&expected, &target, &bindings, budget())
        .expect("the target encodes");
    assert!(diff.is_empty(), "unexpected differences: {diff}");
    assert!(world_matches_state(&expected, &target, &bindings, budget()).expect("encodes"));
    assert_eq!(target.entity_count(), 2);
}

#[test]
fn replay_into_world_removes_slots_the_record_drops() {
    let mut world = World::new();
    world.register_reflect_component::<Health>();
    world.register_reflect_component::<Mana>();
    let health = component_of::<Health>(&world);
    let entity = world.spawn((Health(5), Mana(3)));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);

    // The record keeps Health and drops Mana.
    let state = state_with(&[(0, health, canonical(&Health(5)))]);
    let prepared = prepare_state_apply(&state, &world, &bindings, budget()).expect("plan builds");
    assert_eq!(prepared.len(), 1, "only the dropped slot needs a write");

    let report = prepared.apply(&mut world);
    assert_eq!(report.removed, 1);
    assert_eq!(report.written, 0);
    assert_eq!(world.get::<Mana>(entity), None);
    assert_eq!(world.get::<Health>(entity), Some(&Health(5)));
    assert!(world_matches_state(&state, &world, &bindings, budget()).expect("encodes"));
}

#[test]
fn applying_the_same_state_twice_writes_nothing_the_second_time() {
    let (mut world, health) = health_world();
    let entity = world.spawn((Health(1),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);

    let state = state_with(&[(0, health, canonical(&Health(4)))]);
    let first = prepare_state_apply(&state, &world, &bindings, budget())
        .expect("plan builds")
        .apply(&mut world);
    assert_eq!(first.written, 1);
    assert!(first.is_clean());
    let second = prepare_state_apply(&state, &world, &bindings, budget()).expect("plan builds");
    assert!(second.is_empty());
    assert_eq!(second.bytes(), 0);
    assert_eq!(second.apply(&mut world), ApplyReport::default());
}

#[test]
fn diff_reports_byte_offset_missing_and_unexpected() {
    let (_, health) = health_world();
    let expected = state_with(&[
        (1, health, vec![1, 2, 3]),
        (1, 9, vec![0xAA]),
        (2, health, vec![7]),
    ]);
    let actual = state_with(&[(1, health, vec![1, 2, 4]), (3, health, vec![7])]);

    let diff = diff_states(&expected, &actual);

    assert_eq!(diff.len(), 4);
    let entries = diff.entries();
    assert_eq!(entries[0].instance, 1);
    assert_eq!(entries[0].component, health);
    assert_eq!(entries[0].kind, DiffKind::Bytes);
    assert_eq!(entries[0].offset, 2);
    assert_eq!(entries[1].component, 9);
    assert_eq!(entries[1].kind, DiffKind::Missing);
    assert_eq!(entries[2].instance, 2);
    assert_eq!(entries[2].kind, DiffKind::Missing);
    assert_eq!(entries[3].instance, 3);
    assert_eq!(entries[3].kind, DiffKind::Unexpected);
    assert_eq!(entries[3].actual_len, 1);
    assert_eq!(entries[3].expected_len, 0);
    let text = diff.to_string();
    assert!(text.contains("4 differing component slot(s)"));
    assert!(text.contains("bytes at byte 2"));
}

#[test]
fn diff_reports_the_edited_instance_and_component() {
    let (mut world, health) = health_world();
    let entity = world.spawn((Health(1),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);
    let expected = state_from_world(&world, &bindings, budget()).expect("encodes");

    // Change the world behind the record's back.
    let edited = state_with(&[(0, health, canonical(&Health(2)))]);
    let applied = prepare_state_apply(&edited, &world, &bindings, budget())
        .expect("plan builds")
        .apply(&mut world);
    assert_eq!(applied.written, 1);

    let diff = diff_state_against_world(&expected, &world, &bindings, budget()).expect("encodes");
    assert_eq!(diff.len(), 1);
    let entry = diff.entries()[0];
    assert_eq!(entry.instance, 0);
    assert_eq!(entry.component, health);
    assert_eq!(entry.kind, DiffKind::Bytes);
    // The offset is the first differing byte of the two payloads, which for an
    // integer field is inside the little-endian body rather than its last byte.
    assert_eq!(
        entry.offset,
        prism_ecs::component_codec::first_difference(
            &canonical(&Health(1)),
            &canonical(&Health(2)),
        )
    );
    assert!(!world_matches_state(&expected, &world, &bindings, budget()).expect("encodes"));
}

#[test]
fn noncanonical_payload_is_refused_at_its_first_differing_byte() {
    let (mut world, health) = health_world();
    let entity = world.spawn((Health(1),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);

    let mut padded = canonical(&Health(4));
    padded.push(0);
    let state = state_with(&[(0, health, padded)]);

    // A trailing byte is not a non-canonical spelling of the value, it is not a
    // spelling at all: the frame layer rejects it before canonicality is checked,
    // and the report says so rather than guessing at an offset.
    let error =
        prepare_state_apply(&state, &world, &bindings, budget()).expect_err("padded is refused");
    assert_eq!(
        error,
        WorldReplayError::Malformed {
            instance: 0,
            component: health,
        }
    );
    assert_eq!(world.entity_count(), 1);
    assert_eq!(world.get::<Health>(entity), Some(&Health(1)));
}

#[test]
fn negative_zero_from_the_row_writer_is_refused() {
    let mut world = World::new();
    world.register_reflect_component::<Speed>();
    let entity = world.spawn((Speed(1.0),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);

    // `to_binary` spells negative zero as-is; the canonical writer normalizes it.
    let row_spelling = to_binary(&Speed(-0.0)).expect("negative zero serializes");
    assert_ne!(row_spelling, canonical(&Speed(-0.0)));
    let state = state_with(&[(0, component_of::<Speed>(&world), row_spelling.clone())]);

    let error =
        prepare_state_apply(&state, &world, &bindings, budget()).expect_err("non-canonical");
    assert_eq!(
        error,
        WorldReplayError::NonCanonical {
            instance: 0,
            component: component_of::<Speed>(&world),
            offset: row_spelling.len() - 1,
        }
    );
    assert_eq!(world.get::<Speed>(entity), Some(&Speed(1.0)));
}

#[test]
fn unbound_instance_is_refused_before_any_write() {
    let (mut world, health) = health_world();
    world.spawn((Health(1),));
    let state = state_with(&[(42, health, canonical(&Health(1)))]);
    let bindings = WorldBindings::new();

    let error = prepare_state_apply(&state, &world, &bindings, budget())
        .expect_err("an unbound instance cannot be written");
    assert_eq!(error, WorldReplayError::UnboundInstance { instance: 42 });
    assert_eq!(world.entity_count(), 1);
}

#[test]
fn dead_entity_is_refused() {
    let (mut world, health) = health_world();
    let entity = world.spawn((Health(1),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);
    assert!(world.despawn(entity));

    let state = state_with(&[(0, health, canonical(&Health(1)))]);
    let error = prepare_state_apply(&state, &world, &bindings, budget())
        .expect_err("a dead binding cannot be written");
    assert_eq!(
        error,
        WorldReplayError::DeadEntity {
            instance: 0,
            entity,
        }
    );
    assert_eq!(world.entity_count(), 0);
}

#[test]
fn unknown_component_is_refused() {
    let (mut world, health) = health_world();
    let entity = world.spawn((Health(1),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);

    let state = state_with(&[(0, health, canonical(&Health(1))), (0, 4096, vec![1])]);
    let error = prepare_state_apply(&state, &world, &bindings, budget())
        .expect_err("an unregistered component has no payload format");
    assert_eq!(
        error,
        WorldReplayError::UnknownComponent { component: 4096 }
    );
    assert_eq!(world.get::<Health>(entity), Some(&Health(1)));
}

#[test]
fn budget_refusal_leaves_the_world_untouched() {
    let (mut world, health) = health_world();
    let entity = world.spawn((Health(1),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);
    let state = state_with(&[(0, health, canonical(&Health(4)))]);

    let tight = EditLogBudget::new(1, budget().max_bytes, budget().max_work);
    // Encoding the world alone costs one unit per codec, so a single unit cannot
    // cover both the survey and the write.
    let error = prepare_state_apply(&state, &world, &bindings, tight)
        .expect_err("a one-unit budget cannot plan a write");
    assert_eq!(
        error,
        WorldReplayError::Budget {
            kind: EditLogBudgetKind::Units,
            limit: 1,
            requested: 2,
        }
    );
    assert_eq!(world.get::<Health>(entity), Some(&Health(1)));

    let no_work = EditLogBudget::new(budget().max_units, budget().max_bytes, 0);
    let error = prepare_state_apply(&state, &world, &bindings, no_work)
        .expect_err("a zero-work budget cannot even survey");
    assert_eq!(
        error,
        WorldReplayError::Budget {
            kind: EditLogBudgetKind::Work,
            limit: 0,
            requested: 1,
        }
    );
    assert_eq!(world.entity_count(), 1);
}

#[test]
fn a_rejected_record_leaves_the_world_untouched() {
    let (mut world, health) = health_world();
    let entity = world.spawn((Health(1),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);
    let baseline = state_from_world(&world, &bindings, budget()).expect("encodes");

    // Duplicate targets make the record itself invalid.
    let ops = vec![
        value(0, health, canonical(&Health(2))),
        value(0, health, canonical(&Health(3))),
    ];
    assert!(RecordedUnit::new(1, ops).is_err());

    // A structurally valid record whose second unit repeats the first id breaks
    // the strictly increasing unit order.
    let first = RecordedUnit::new(1, vec![value(0, health, canonical(&Health(2)))]).expect("valid");
    let second =
        RecordedUnit::new(1, vec![value(0, health, canonical(&Health(3)))]).expect("valid");
    let error =
        replay_units_into_world(&mut world, &bindings, &baseline, &[first, second], budget())
            .expect_err("unit ids must increase");
    match error {
        WorldReplayError::Record(EditLogError::UnitOrder { unit }) => assert_eq!(unit, 1),
        other => assert_eq!(format!("{other}"), "unexpected error"),
    }
    assert_eq!(world.get::<Health>(entity), Some(&Health(1)));
    assert_eq!(world.entity_count(), 1);
}

#[test]
fn non_component_entries_are_counted_as_skipped() {
    let (mut world, health) = health_world();
    let entity = world.spawn((Health(1),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);

    let mut state = state_with(&[(0, health, canonical(&Health(1)))]);
    state.apply(&EditOp::Overrides {
        instance: 0,
        forward: Some(vec![1, 2, 3]),
        inverse: None,
    });

    let prepared = prepare_state_apply(&state, &world, &bindings, budget()).expect("plan builds");
    assert!(prepared.is_empty(), "the component slot already agrees");
    assert_eq!(prepared.skipped_entries(), 1);
    let report = prepared.apply(&mut world);
    assert_eq!(report.skipped_entries, 1);
    assert_eq!(report.removed, 0);
}

#[test]
fn the_report_is_stable_across_runs() {
    let (mut world, health) = health_world();
    let entity = world.spawn((Health(1),));
    let mut bindings = WorldBindings::new();
    bindings.insert(0, entity);
    let expected = state_with(&[(0, health, canonical(&Health(9)))]);

    let once = diff_state_against_world(&expected, &world, &bindings, budget()).expect("encodes");
    let twice = diff_state_against_world(&expected, &world, &bindings, budget()).expect("encodes");
    assert_eq!(once, twice);
    assert_eq!(once.to_string(), twice.to_string());
}
