//! Unit tests for the merged frame draw plan: layout, shared input, classes,
//! empty sets, budgets, determinism and the golden twin.
//!
//! Invariants under test:
//!
//! * the two classes share one record buffer and their segments are contiguous
//!   and disjoint, in words and in bytes,
//! * the frustum, the pyramid, the policy and the frame serial appear exactly
//!   once in the uniform block, so the frame uploads them once,
//! * a class that is not dispatched leaves zeros, never the previous frame's
//!   records,
//! * an empty class still yields a legal, fully zeroed segment,
//! * all four budgets fail closed one unit past the limit and admit exactly at
//!   it, before any device resource exists,
//! * the record set is independent of input order, and two runs are byte
//!   identical,
//! * the golden twin in `text/reference/` reproduces every device buffer of the
//!   merged layout byte for byte.
//!
//! The device itself is exercised by `text/integration/frame_draw_plan_gpu.rs`;
//! nothing here needs an adapter.

#[path = "../reference/frame_draw_plan.rs"]
mod reference;

use super::{
    frame_draw_instance_rejects, frame_draw_plan, frame_draw_plan_from_packed,
    frame_draw_plan_from_packed_classes, frame_draw_plan_pack, frame_draw_tile_rejects,
    FrameDrawClasses, FrameDrawLayout, FrameDrawPlan, FrameDrawPlanBudget, FrameDrawPlanError,
    FrameDrawPlanPacked, FrameDrawRecord, FrameDrawUniform, FrameView,
    FRAME_DRAW_PLAN_CANDIDATE_WORDS, FRAME_DRAW_PLAN_COUNT_WORDS, FRAME_DRAW_PLAN_GROUP_BYTES,
    FRAME_DRAW_PLAN_INDIRECT_BYTES, FRAME_DRAW_PLAN_RECORD_WORDS, FRAME_DRAW_PLAN_SLOT_PLANES,
    FRAME_DRAW_PLAN_UNIFORM_BYTES, FRAME_DRAW_PLAN_UNIFORM_ROWS,
};
use crate::scatter_cull::{ScatterBounds, ScatterCullGroup, ScatterCullInstance};
use crate::terrain_cull::{TerrainCullCandidate, TerrainCullRect};
use crate::FrustumPlane;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Telemetry frames run in the low `u32` half, so an echo is easy to spot.
const FRAME: u64 = 0x0000_0007_0000_0011;

/// A box frustum: `x, y` inside `[-100, 100]`, `z` inside `(-100, 200]`.
fn frustum() -> [FrustumPlane; 6] {
    [
        FrustumPlane::new([1.0, 0.0, 0.0], 100.0),
        FrustumPlane::new([-1.0, 0.0, 0.0], 100.0),
        FrustumPlane::new([0.0, 1.0, 0.0], 100.0),
        FrustumPlane::new([0.0, -1.0, 0.0], 100.0),
        FrustumPlane::new([0.0, 0.0, 1.0], 100.0),
        FrustumPlane::new([0.0, 0.0, -1.0], 200.0),
    ]
}

/// A view with a `4 x 4` pyramid and the occlusion rule switched on.
fn view() -> FrameView {
    FrameView::new(FRAME, [0.0; 3], frustum(), [4, 4]).with_policy(7, 4.0, true)
}

/// A pyramid whose every cell holds a distinct depth, the nearest at the origin.
fn occluders() -> Vec<u32> {
    (0..16).map(|cell| 100 + cell * 3).collect()
}

fn tile(index: u32, center: [f32; 3], radius: f32) -> TerrainCullCandidate {
    TerrainCullCandidate {
        index_count: 64 + index,
        first_index: index * 64,
        base_vertex: index as i32,
        ..TerrainCullCandidate::unbounded(center, radius)
    }
}

/// Six tiles: four inside the frustum, one behind it, one carrying an occluder
/// rectangle that the pyramid fully covers.
fn tiles() -> Vec<TerrainCullCandidate> {
    vec![
        tile(0, [0.0, 0.0, 10.0], 2.0),
        tile(1, [40.0, 0.0, 20.0], 3.0),
        tile(2, [0.0, 40.0, 30.0], 4.0),
        tile(3, [-40.0, -40.0, 40.0], 5.0),
        tile(4, [0.0, 0.0, -400.0], 1.0),
        tile(5, [10.0, 10.0, 50.0], 2.0).with_occluder_rect(TerrainCullRect::new(
            [0, 0],
            [1, 1],
            900,
        )),
    ]
}

fn group(index_count: u32, first_index: u32) -> ScatterCullGroup {
    ScatterCullGroup::new(index_count, first_index, 0)
}

fn instance(group: u32, center: [f32; 3], radius: f32) -> ScatterCullInstance {
    ScatterCullInstance::new(group, ScatterBounds::sphere(center, radius))
}

/// Eight instances over three groups: six survive, two are culled (one outside
/// the frustum, one behind the camera).
fn instances() -> Vec<ScatterCullInstance> {
    vec![
        instance(0, [0.0, 0.0, 5.0], 1.0),
        instance(0, [10.0, 0.0, 6.0], 1.0),
        instance(1, [20.0, 0.0, 7.0], 1.0),
        instance(1, [30.0, 0.0, 8.0], 1.0),
        instance(2, [0.0, 20.0, 9.0], 1.0),
        instance(2, [0.0, 30.0, 10.0], 1.0),
        instance(0, [400.0, 0.0, 10.0], 1.0),
        instance(1, [0.0, 0.0, -400.0], 1.0),
    ]
}

fn groups() -> Vec<ScatterCullGroup> {
    vec![group(10, 0), group(20, 10), group(30, 30)]
}

/// The layout the fixture frame needs, with no slack.
fn layout() -> FrameDrawLayout {
    FrameDrawLayout::for_frame(6, 3, 8)
}

/// The fixture frame, packed once.
///
/// `expect` is used the way every other `text/` file in this package uses it: a
/// failing fixture is a broken test, and it has to say so.
fn packed() -> FrameDrawPlanPacked {
    frame_draw_plan_pack(
        &view(),
        &tiles(),
        &instances(),
        &groups(),
        &occluders(),
        layout(),
    )
    .expect("the fixture frame packs")
}

/// The packed words, flattened for the golden twin.
struct TwinWords {
    rows: Vec<i32>,
    tiles: Vec<i32>,
    instances: Vec<i32>,
    groups: Vec<u32>,
    occluders: Vec<u32>,
}

impl TwinWords {
    fn of(packed: &FrameDrawPlanPacked) -> Self {
        Self {
            rows: packed
                .uniform
                .rows
                .iter()
                .flat_map(|row| row.words())
                .collect(),
            tiles: flat_candidates(packed, true),
            instances: flat_candidates(packed, false),
            groups: packed
                .groups()
                .iter()
                .flat_map(|entry| entry.words())
                .collect(),
            occluders: packed.occluders().to_vec(),
        }
    }

    fn input(&self) -> reference::TwinInput<'_> {
        reference::TwinInput {
            rows: &self.rows,
            tiles: &self.tiles,
            instances: &self.instances,
            groups: &self.groups,
            occluders: &self.occluders,
        }
    }
}

fn flat_candidates(packed: &FrameDrawPlanPacked, tiles: bool) -> Vec<i32> {
    // The two candidate containers are distinct types that happen to share a row
    // type, so they flatten through separate paths.
    if tiles {
        packed
            .tile_candidates()
            .iter()
            .flat_map(|candidate| candidate.rows.iter().flat_map(|row| row.words()))
            .collect()
    } else {
        packed
            .scatter_candidates()
            .iter()
            .flat_map(|candidate| candidate.rows.iter().flat_map(|row| row.words()))
            .collect()
    }
}

/// The draw identity of every drawn record, sorted, so two orders compare equal.
fn identities(plan: &FrameDrawPlan) -> Vec<(u32, u32, u32, i32)> {
    let mut ids: Vec<(u32, u32, u32, i32)> = plan
        .tile_records()
        .iter()
        .map(FrameDrawRecord::draw_identity)
        .collect();
    ids.sort_unstable();
    ids
}

/// Centre of the source instance behind one slot of the compacted run, which is
/// the instance's identity: slot indices move when the input order moves.
fn slot_centre(twin: &reference::TwinInput<'_>, slot: u32) -> [i32; 3] {
    [
        twin.instance_word(slot, 4),
        twin.instance_word(slot, 5),
        twin.instance_word(slot, 6),
    ]
}

/// The centre of every surviving instance, grouped and sorted.
fn surviving_centres(plan: &FrameDrawPlan, twin: &reference::TwinInput<'_>) -> Vec<Vec<[i32; 3]>> {
    let mut grouped = Vec::new();
    for (index, record) in plan.scatter_draw_records().iter().enumerate() {
        let mut centres = Vec::new();
        for k in 0..record.instance_count {
            if let Some(slot) = plan.instance_at(index, k) {
                centres.push(slot_centre(twin, slot));
            }
        }
        centres.sort_unstable();
        grouped.push(centres);
    }
    grouped
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/// The two segments are contiguous, disjoint and measured in the record stride.
#[test]
fn layout_segments_share_one_buffer_without_overlap() {
    let layout = FrameDrawLayout::new(7, 3, 5);
    assert_eq!(layout.tile_record_offset_words(), 0);
    assert_eq!(
        layout.scatter_record_offset_words(),
        7 * FRAME_DRAW_PLAN_RECORD_WORDS
    );
    assert_eq!(
        layout.total_record_words(),
        (7 + 3) * FRAME_DRAW_PLAN_RECORD_WORDS
    );
    assert_eq!(layout.total_capacity(), 10);
    assert_eq!(
        layout.total_record_bytes(),
        u64::from((7 + 3) * FRAME_DRAW_PLAN_RECORD_WORDS) * 4
    );
    assert_eq!(layout.slot_words(), 5 * FRAME_DRAW_PLAN_SLOT_PLANES);
    assert_eq!(
        layout.group_state_bytes(),
        3_u64 * FRAME_DRAW_PLAN_GROUP_BYTES
    );
    // The record buffer is scored by the indirect stride, not by the union of
    // both layouts: one record is one draw either way.
    assert_eq!(FRAME_DRAW_PLAN_INDIRECT_BYTES, 20);
    assert!(layout.holds(7, 3, 5));
    assert!(!layout.holds(8, 3, 5));
    assert!(!layout.holds(7, 4, 5));
    assert!(!layout.holds(7, 3, 6));
}

// ---------------------------------------------------------------------------
// Shared input
// ---------------------------------------------------------------------------

/// The frame uploads the view and the pyramid once, not once per class.
#[test]
fn uniform_carries_the_shared_view_once() {
    let packed = packed();
    assert_eq!(
        core::mem::size_of::<FrameDrawUniform>(),
        FRAME_DRAW_PLAN_UNIFORM_BYTES as usize
    );
    assert_eq!(
        packed.uniform.rows.len(),
        FRAME_DRAW_PLAN_UNIFORM_ROWS as usize
    );

    // Plane 0 is `+x` with distance 100, so its q16 form is exact and the sign
    // of the encoding is observable.
    assert_eq!(packed.uniform.word(0, 0), Some(65_536));
    assert_eq!(packed.uniform.word(0, 3), Some(100 * 65_536));
    assert_eq!(packed.uniform.word(1, 0), Some(-65_536));
    assert_eq!(packed.uniform.word(5, 3), Some(200 * 65_536));
    assert_eq!(packed.uniform.planes().len(), 6);

    // One policy row, one pyramid-dimension row, one frame row.
    assert_eq!(packed.uniform.word(6, 3), Some(1));
    assert_eq!(packed.uniform.word(7, 0), Some(4));
    assert_eq!(packed.uniform.word(7, 1), Some(4));
    assert_eq!(packed.uniform.frame_index(), FRAME);

    // Exactly one occluder pyramid, sized from the view.
    assert_eq!(packed.occluders().len(), view().occluder_cells() as usize);
}

// ---------------------------------------------------------------------------
// The twin
// ---------------------------------------------------------------------------

/// The golden twin reproduces every device buffer, and both classes agree with
/// the in-crate host twin.
#[test]
fn twin_reproduces_every_buffer() {
    let packed = packed();
    let words = TwinWords::of(&packed);
    let input = words.input();
    let twin = reference::twin_state(&input);
    let plan = frame_draw_plan_from_packed(&packed);
    assert_eq!(twin.bytes(), plan.state_bytes());

    // Per-candidate verdicts agree too, so a byte match is not hiding two
    // cancelling mistakes.
    for index in 0..packed.tile_count() {
        assert_eq!(
            frame_draw_tile_rejects(&packed, index),
            reference::twin_tile_rejects(&input, index),
            "tile verdict {index}"
        );
    }
    for index in 0..packed.instance_count() {
        assert_eq!(
            frame_draw_instance_rejects(&packed, index),
            reference::twin_instance_rejects(&input, index),
            "instance verdict {index}"
        );
    }

    // The fixture is meant to cull something on both sides.
    assert!(plan.tile_draw_count < packed.tile_count());
    assert!(plan.visible_instances < packed.instance_count());
    assert!(plan.visible_instances > 0);
}

// ---------------------------------------------------------------------------
// Classes
// ---------------------------------------------------------------------------

/// Running one class alone leaves the other class's segment and scratch zeroed.
#[test]
fn each_class_runs_alone() {
    let packed = packed();
    let both = frame_draw_plan_from_packed_classes(&packed, FrameDrawClasses::BOTH);
    let tiles_only = frame_draw_plan_from_packed_classes(&packed, FrameDrawClasses::TILES_ONLY);
    let instances_only =
        frame_draw_plan_from_packed_classes(&packed, FrameDrawClasses::INSTANCES_ONLY);
    let none = frame_draw_plan_from_packed_classes(&packed, FrameDrawClasses::NONE);

    // Tiles only: identical tile segment, everything scatter is zero.
    assert_eq!(tiles_only.tiles, both.tiles);
    assert_eq!(tiles_only.tile_draw_count, both.tile_draw_count);
    assert_eq!(tiles_only.scatter_record_count, 0);
    assert_eq!(tiles_only.visible_instances, 0);
    assert!(tiles_only
        .scatter_records
        .iter()
        .all(|record| !record.is_draw()));
    assert!(tiles_only.instances.iter().all(|slot| *slot == 0));
    assert!(tiles_only.verdicts.iter().all(|slot| *slot == 0));

    // Instances only: identical scatter segment, everything tile is zero.
    assert_eq!(instances_only.scatter_records, both.scatter_records);
    assert_eq!(instances_only.visible_instances, both.visible_instances);
    assert_eq!(instances_only.tile_draw_count, 0);
    assert!(instances_only.tiles.iter().all(|record| !record.is_draw()));
    assert_eq!(
        instances_only.tile_records().len(),
        0,
        "a class that did not run publishes no tile draws"
    );

    // Neither: a legal, fully zero frame that still echoes its serial.
    assert!(none.is_empty());
    assert_eq!(none.indirect_bytes(), 0);
    assert_eq!(none.count_words()[3], FRAME as u32);
    assert_eq!(none.count_words()[4], (FRAME >> 32) as u32);
    assert_eq!(none.drawn_record_count(), 0);

    // Both classes say the same thing about the serial, because it is one word.
    assert_eq!(both.count_words()[3..], none.count_words()[3..]);
}

// ---------------------------------------------------------------------------
// Empty sets
// ---------------------------------------------------------------------------

/// An empty class still produces a legal, zeroed segment: no panic, no stale
/// records from an earlier frame.
#[test]
fn empty_sets_still_produce_a_valid_frame() {
    // No tiles at all, three groups: every scatter record is a legal no-draw.
    let layout = FrameDrawLayout::for_frame(0, 3, 0);
    let packed = frame_draw_plan_pack(&view(), &[], &[], &groups(), &occluders(), layout)
        .expect("a tile-free frame packs");
    let plan = frame_draw_plan_from_packed(&packed);
    assert_eq!(plan.tile_draw_count, 0);
    assert!(plan.tiles.is_empty());
    assert_eq!(plan.scatter_record_count, 3);
    assert_eq!(plan.visible_instances, 0);
    assert_eq!(plan.drawn_record_count(), 0);
    assert!(plan.is_empty());
    for record in &plan.scatter_records {
        // A group with no surviving instance still owes the frame a record, and
        // that record draws nothing.
        assert_eq!(record.instance_count, 0);
        assert_eq!(record.first_instance, 0);
        assert!(!record.is_draw());
    }
    assert_eq!(plan.indirect_bytes(), 0);
    assert_eq!(
        plan.record_bytes().len(),
        layout.total_record_bytes() as usize
    );

    // No instance work at all, but the segment is reserved: the scatter records
    // stay zero while the tile class still draws.
    let layout = FrameDrawLayout::new(6, 4, 2);
    let packed = frame_draw_plan_pack(&view(), &tiles(), &[], &[], &occluders(), layout)
        .expect("an instance-free frame packs");
    let plan = frame_draw_plan_from_packed(&packed);
    assert_eq!(plan.scatter_record_count, 0);
    assert_eq!(plan.scatter_records.len(), 4);
    assert!(plan.scatter_records.iter().all(|record| !record.is_draw()));
    assert!(plan.instances.iter().all(|slot| *slot == 0));
    // Four of the six tiles survive: one is behind the camera, one is fully
    // occluded by the pyramid.
    assert_eq!(plan.tile_draw_count, 4, "the tile class still runs");
    assert_eq!(plan.record_bytes().len(), (6 + 4) * 20);
}

// ---------------------------------------------------------------------------
// Budgets
// ---------------------------------------------------------------------------

/// Every budget fails closed one unit past the limit and admits exactly at it,
/// before a device resource exists.
#[test]
fn budgets_fail_closed_one_unit_earlier() {
    let tiles = tiles();
    let instances = instances();
    let groups = groups();
    let occluders = occluders();
    let layout = FrameDrawLayout::new(6, 3, 8);
    let cells = u64::from(view().occluder_cells[0]) * u64::from(view().occluder_cells[1]);

    let exact = FrameDrawPlanBudget::for_frame_and_occluders(6, 8, 3, cells);
    assert!(frame_draw_plan_pack(&view(), &tiles, &instances, &groups, &occluders, layout).is_ok());
    assert!(exact.admit(6, 8, 3, cells).is_ok());

    // Tiles: one fewer rejected.
    let budget = FrameDrawPlanBudget::for_frame_and_occluders(5, 8, 3, cells);
    assert!(matches!(
        budget.admit(6, 8, 3, cells),
        Err(FrameDrawPlanError::TileCountExceedsBudget {
            required: 6,
            limit: 5
        })
    ));

    // Instances: one fewer rejected.
    let budget = FrameDrawPlanBudget::for_frame_and_occluders(6, 7, 3, cells);
    assert!(matches!(
        budget.admit(6, 8, 3, cells),
        Err(FrameDrawPlanError::CapacityExceeded { .. })
            | Err(FrameDrawPlanError::InstanceCountExceedsBudget {
                required: 8,
                limit: 7
            })
    ));

    // Records: one fewer rejected.
    let budget = FrameDrawPlanBudget::for_frame_and_occluders(6, 8, 2, cells);
    assert!(matches!(
        budget.admit(6, 8, 3, cells),
        Err(FrameDrawPlanError::RecordCountExceedsBudget {
            required: 9,
            limit: 8
        })
    ));

    // Bytes: one byte under the exact footprint rejected.
    let exact_bytes = FrameDrawPlanBudget::bytes_for(6, 8, 3, cells)
        .expect("the fixture footprint is representable")
        .total_bytes;
    let budget = FrameDrawPlanBudget {
        max_tiles: 6,
        max_instances: 8,
        max_records: 9,
        max_bytes: exact_bytes.saturating_sub(1),
    };
    assert!(matches!(
        budget.admit(6, 8, 3, cells),
        Err(FrameDrawPlanError::BufferBudgetExceeded { .. })
    ));
    let budget = FrameDrawPlanBudget {
        max_bytes: exact_bytes,
        ..budget
    };
    assert!(budget.admit(6, 8, 3, cells).is_ok());
}

/// A layout smaller than the frame is refused rather than silently truncated.
#[test]
fn layout_too_small_is_refused() {
    let tight = FrameDrawLayout::for_frame(5, 3, 8);
    assert!(matches!(
        frame_draw_plan_pack(
            &view(),
            &tiles(),
            &instances(),
            &groups(),
            &occluders(),
            tight
        ),
        Err(FrameDrawPlanError::CapacityExceeded {
            required: 6,
            capacity: 5
        })
    ));
    let tight = FrameDrawLayout::for_frame(6, 2, 8);
    assert!(matches!(
        frame_draw_plan_pack(
            &view(),
            &tiles(),
            &instances(),
            &groups(),
            &occluders(),
            tight
        ),
        Err(FrameDrawPlanError::CapacityExceeded {
            required: 3,
            capacity: 2
        })
    ));
}

// ---------------------------------------------------------------------------
// Determinism and order independence
// ---------------------------------------------------------------------------

/// Two runs over the same input are byte identical, and so is the twin.
#[test]
fn packing_is_deterministic() {
    let first = packed();
    let second = packed();
    let first_plan = frame_draw_plan_from_packed(&first);
    let second_plan = frame_draw_plan_from_packed(&second);
    assert_eq!(first_plan.state_bytes(), second_plan.state_bytes());

    let words = TwinWords::of(&first);
    let twin_once = reference::twin_state(&words.input());
    let twin_twice = reference::twin_state(&words.input());
    assert_eq!(twin_once.bytes(), twin_twice.bytes());
    assert_eq!(twin_once.bytes(), first_plan.state_bytes());

    // The merged uniform itself is stable, so a re-upload would be a no-op.
    assert_eq!(first.uniform, second.uniform);
}

/// Reversing both input lists yields the same record set: the drawing
/// instructions are order independent even though `first_instance` moves.
#[test]
fn reversed_input_produces_the_same_records() {
    let forward_tiles = tiles();
    let forward_instances = instances();
    let layout = layout();

    let forward = frame_draw_plan_pack(
        &view(),
        &forward_tiles,
        &forward_instances,
        &groups(),
        &occluders(),
        layout,
    )
    .expect("the forward frame packs");

    let mut reversed_tiles = forward_tiles.clone();
    reversed_tiles.reverse();
    let mut reversed_instances = forward_instances.clone();
    reversed_instances.reverse();

    let reversed = frame_draw_plan_pack(
        &view(),
        &reversed_tiles,
        &reversed_instances,
        &groups(),
        &occluders(),
        layout,
    )
    .expect("the reversed frame packs");

    let forward_plan = frame_draw_plan_from_packed(&forward);
    let reversed_plan = frame_draw_plan_from_packed(&reversed);

    // Same tile draws, up to the order the compaction happens to keep.
    assert_eq!(forward_plan.tile_draw_count, reversed_plan.tile_draw_count);
    assert_eq!(identities(&forward_plan), identities(&reversed_plan));

    // Same scatter work: same records, same per-group survivor counts, and the
    // same set of surviving instances identified by their centres.
    assert_eq!(
        forward_plan.scatter_record_count,
        reversed_plan.scatter_record_count
    );
    assert_eq!(
        forward_plan.visible_instances,
        reversed_plan.visible_instances
    );
    for (left, right) in forward_plan
        .scatter_draw_records()
        .iter()
        .zip(reversed_plan.scatter_draw_records())
    {
        assert_eq!(left.instance_count, right.instance_count);
        assert_eq!(left.index_count, right.index_count);
        assert_eq!(left.first_index, right.first_index);
    }

    let forward_words = TwinWords::of(&forward);
    let reversed_words = TwinWords::of(&reversed);
    let forward_input = forward_words.input();
    let reversed_input = reversed_words.input();
    assert_eq!(
        surviving_centres(&forward_plan, &forward_input),
        surviving_centres(&reversed_plan, &reversed_input)
    );

    // The twin agrees with the host plan on both orders.
    assert_eq!(
        reference::twin_state(&forward_input).bytes(),
        forward_plan.state_bytes()
    );
    assert_eq!(
        reference::twin_state(&reversed_input).bytes(),
        reversed_plan.state_bytes()
    );

    // Both orders count the same total, which is what the draw list consumes.
    assert_eq!(
        forward_plan.drawn_record_count(),
        reversed_plan.drawn_record_count()
    );
}

/// The public host entry point and the per-class one agree with the plan the
/// packer implies, so a caller cannot get a different answer by taking a
/// different door.
#[test]
fn host_entry_points_agree() {
    let direct = frame_draw_plan(
        &view(),
        &tiles(),
        &instances(),
        &groups(),
        &occluders(),
        layout(),
    )
    .expect("the fixture frame plans");
    let packed = packed();
    let via_packed = frame_draw_plan_from_packed(&packed);
    let via_classes = frame_draw_plan_from_packed_classes(&packed, FrameDrawClasses::BOTH);
    assert_eq!(direct.state_bytes(), via_packed.state_bytes());
    assert_eq!(via_classes.state_bytes(), via_packed.state_bytes());
    assert_eq!(
        direct.count_words().len(),
        FRAME_DRAW_PLAN_COUNT_WORDS as usize
    );

    // And the candidate stride the twin assumes is the stride the packer wrote.
    assert_eq!(
        frame_draw_plan_pack(
            &view(),
            &tiles(),
            &instances(),
            &groups(),
            &occluders(),
            layout()
        )
        .map(|packed| packed.tile_candidates().len() * FRAME_DRAW_PLAN_CANDIDATE_WORDS as usize)
        .unwrap_or_default(),
        tiles().len() * 16
    );
}
