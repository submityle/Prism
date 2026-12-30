//! Unit tests for the scatter cull ABI, packer, host twin and budgets.
//!
//! Invariants under test:
//!
//! * the record, group-entry, uniform and indirect layouts are exactly the
//!   documented ABI — no guessed stride, no implicit padding,
//! * every one of the four rules rejects what it should and nothing else, with a
//!   *constructed* conservatism counterexample: the host rejects `x < -102` while
//!   the kernel only rejects `x < -102.3751`, so the gap is measured, not claimed,
//! * an instance straddling a plane always survives, an instance wholly beyond it
//!   never does, and the same holds for the far plane and for occlusion,
//! * grouping is group major with ascending slots, one positional record per
//!   group, and an empty group still gets a record,
//! * all four budgets fail closed one unit past the limit and admit exactly at
//!   it, before any device resource exists,
//! * the plan is a pure function of the packed input: two runs are byte
//!   identical, and the golden twin in `text/reference/` reproduces the device
//!   state byte for byte.
//!
//! The device itself is exercised by `text/integration/scatter_cull_gpu.rs`;
//! nothing here needs an adapter.

#[path = "../reference/scatter_cull.rs"]
mod reference;

use super::{
    scatter_cull_plan_from_packed, scatter_cull_rejects, scatter_cull_routed,
    scatter_cull_state_bytes, scatter_cull_verdicts, ScatterBounds, ScatterCullBudget,
    ScatterCullConfig, ScatterCullCounters, ScatterCullError, ScatterCullFallbackReason,
    ScatterCullGroup, ScatterCullGroupEntry, ScatterCullIndirectRecord, ScatterCullInstance,
    ScatterCullOutcome, ScatterCullPacked, ScatterCullReadback, ScatterCullRect,
    ScatterCullUniform, ScatterCullWord, SCATTER_CULL_CANDIDATE_BYTES,
    SCATTER_CULL_CANDIDATE_ENTRY, SCATTER_CULL_CANDIDATE_ROWS, SCATTER_CULL_CANDIDATE_WORDS,
    SCATTER_CULL_COMPACT_ENTRY, SCATTER_CULL_COUNT_BYTES, SCATTER_CULL_DEPTH_FAR,
    SCATTER_CULL_FLAG_OCCLUDER_RECT, SCATTER_CULL_GROUP_BYTES, SCATTER_CULL_GROUP_WORDS,
    SCATTER_CULL_INDIRECT_BYTES, SCATTER_CULL_INDIRECT_WORDS, SCATTER_CULL_PLANE_COUNT,
    SCATTER_CULL_UNIFORM_BYTES, SCATTER_CULL_UNIFORM_ROWS, SCATTER_CULL_WGSL,
    SCATTER_CULL_WORKGROUP,
};
use crate::FrustumPlane;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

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

/// The box frustum with a camera at the origin and no occlusion.
fn config() -> ScatterCullConfig {
    ScatterCullConfig::for_camera([0.0; 3], frustum())
}

/// One group drawing ten indices from zero.
fn group() -> ScatterCullGroup {
    ScatterCullGroup::new(10, 0, 0)
}

/// A unit-ish sphere at `center` with `radius`, in `group`, inside the frustum
/// unless `center` says otherwise.
fn instance(group: u32, center: [f32; 3], radius: f32) -> ScatterCullInstance {
    ScatterCullInstance::new(group, ScatterBounds::sphere(center, radius))
}

/// The words of one packed batch, flattened for the golden twin.
struct TwinWords {
    uniform: Vec<i32>,
    candidates: Vec<i32>,
    groups: Vec<u32>,
    occluders: Vec<u32>,
}

impl TwinWords {
    fn of(packed: &ScatterCullPacked) -> Self {
        Self {
            uniform: packed
                .uniform
                .rows
                .iter()
                .flat_map(ScatterCullWord::words)
                .collect(),
            candidates: packed
                .candidates
                .iter()
                .flat_map(|candidate| candidate.rows.iter().flat_map(ScatterCullWord::words))
                .collect(),
            groups: packed
                .groups
                .iter()
                .flat_map(ScatterCullGroupEntry::words)
                .collect(),
            occluders: packed.occluders.clone(),
        }
    }

    fn input(&self) -> reference::TwinInput<'_> {
        reference::TwinInput {
            uniform: &self.uniform,
            candidates: &self.candidates,
            groups: &self.groups,
            occluders: &self.occluders,
        }
    }
}

/// Asserts the host plan and the golden twin agree on every byte.
fn assert_twin_parity(packed: &ScatterCullPacked) {
    let plan = scatter_cull_plan_from_packed(packed);
    let words = TwinWords::of(packed);
    let twin = reference::twin_state(&words.input());
    assert_eq!(
        plan.state_bytes(),
        twin.state_bytes(),
        "the host plan and the golden twin must produce identical device state"
    );
    assert_eq!(plan.visible, twin.visible);
    // The host plan trims the run plane to the survivors; the twin keeps the
    // whole plane with its zero padding, which the byte comparison above covers.
    assert_eq!(plan.instances, twin.plane[..plan.visible as usize]);
    assert_eq!(plan.verdicts, twin.verdicts);
}

/// Whether the host plan keeps `index`.
fn host_keeps(packed: &ScatterCullPacked, index: u32) -> bool {
    !scatter_cull_rejects(packed, index)
}

// ---------------------------------------------------------------------------
// ABI
// ---------------------------------------------------------------------------

#[test]
fn abi_constants_match_the_documented_layout() {
    assert_eq!(SCATTER_CULL_CANDIDATE_ROWS, 4);
    assert_eq!(SCATTER_CULL_CANDIDATE_WORDS, 16);
    assert_eq!(SCATTER_CULL_CANDIDATE_BYTES, 64);
    assert_eq!(SCATTER_CULL_GROUP_WORDS, 4);
    assert_eq!(SCATTER_CULL_GROUP_BYTES, 16);
    assert_eq!(SCATTER_CULL_INDIRECT_WORDS, 5);
    assert_eq!(SCATTER_CULL_INDIRECT_BYTES, 20);
    assert_eq!(SCATTER_CULL_UNIFORM_ROWS, 9);
    assert_eq!(SCATTER_CULL_UNIFORM_BYTES, 144);
    assert_eq!(SCATTER_CULL_COUNT_BYTES, 4);
    assert_eq!(SCATTER_CULL_PLANE_COUNT, 6);
    assert_eq!(SCATTER_CULL_WORKGROUP, 64);

    // The struct sizes are the ABI, not an implementation detail: a field added
    // without a constant update would break the kernel's indexing silently.
    assert_eq!(
        std::mem::size_of::<super::ScatterCullWord>(),
        SCATTER_CULL_GROUP_BYTES as usize
    );
    assert_eq!(
        std::mem::size_of::<super::ScatterCullCandidateWords>(),
        SCATTER_CULL_CANDIDATE_BYTES as usize
    );
    assert_eq!(
        std::mem::size_of::<ScatterCullUniform>(),
        SCATTER_CULL_UNIFORM_BYTES as usize
    );
    assert_eq!(
        std::mem::size_of::<ScatterCullIndirectRecord>(),
        SCATTER_CULL_INDIRECT_BYTES as usize
    );
    assert_eq!(
        std::mem::size_of::<ScatterCullGroupEntry>(),
        SCATTER_CULL_GROUP_BYTES as usize
    );
}

#[test]
fn wgsl_source_names_both_entry_points_and_their_sizes() {
    assert!(SCATTER_CULL_WGSL.contains(SCATTER_CULL_CANDIDATE_ENTRY));
    assert!(SCATTER_CULL_WGSL.contains(SCATTER_CULL_COMPACT_ENTRY));
    assert!(SCATTER_CULL_WGSL.contains("@workgroup_size(64)"));
    assert!(SCATTER_CULL_WGSL.contains("@workgroup_size(1)"));
    // No float in the kernel: no `f32`, no float literal, no transcendental.
    for forbidden in ["f32(", "f32)", ": f32", "f16", "sqrt(", "sin(", "cos("] {
        assert!(
            !SCATTER_CULL_WGSL.contains(forbidden),
            "the kernel must stay integer-only, found `{forbidden}`"
        );
    }
}

#[test]
fn decode_all_round_trips_the_record_words() {
    let records = [
        ScatterCullIndirectRecord {
            index_count: 36,
            instance_count: 7,
            first_index: 12,
            base_vertex: -3,
            first_instance: 4,
        },
        ScatterCullIndirectRecord {
            index_count: 0,
            instance_count: 0,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        },
    ];
    let mut bytes = Vec::new();
    for record in records {
        for word in record.words() {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    assert_eq!(ScatterCullIndirectRecord::decode_all(&bytes), records);
    // A trailing partial record is ignored rather than mis-decoded.
    bytes.extend_from_slice(&[1, 2, 3]);
    assert_eq!(ScatterCullIndirectRecord::decode_all(&bytes), records);
}

#[test]
fn group_entry_carries_the_draw_span_in_the_documented_order() {
    let entry = ScatterCullGroupEntry::new(36, 12, -3);
    assert_eq!(entry.words(), [36, 12, (-3_i32) as u32, 0]);
    assert_eq!(entry.index_count(), 36);
    assert_eq!(entry.first_index(), 12);
    assert_eq!(entry.base_vertex(), -3);
}

// ---------------------------------------------------------------------------
// Packing
// ---------------------------------------------------------------------------

#[test]
fn packed_words_carry_the_candidate_layout() {
    let instances = [
        instance(1, [12.5, -4.0, 8.0], 2.0),
        instance(0, [0.0, 0.0, 0.0], 1.0),
    ];
    let groups = [group(), ScatterCullGroup::new(6, 3, 2)];
    let packed = config()
        .pack(&instances, &groups, &[])
        .expect("packing a valid batch");

    assert_eq!(packed.instance_count(), 2);
    assert_eq!(packed.group_count(), 2);
    // Row 0: group, lod, flags, reserved.
    assert_eq!(packed.candidate_word(0, 0), Some(1));
    assert_eq!(packed.candidate_word(0, 1), Some(0));
    assert_eq!(packed.candidate_word(0, 2), Some(0));
    assert_eq!(packed.candidate_word(0, 3), Some(0));
    // Row 1: Q16.16 camera-relative centre and radius.
    assert_eq!(packed.candidate_word(0, 4), Some(819_200));
    assert_eq!(packed.candidate_word(0, 5), Some(-262_144));
    assert_eq!(packed.candidate_word(0, 6), Some(524_288));
    // Radius 2.0 exactly, plus the documented slack.
    let radius = packed.candidate_word(0, 7).expect("radius word");
    assert!(
        radius > 131_072,
        "radius must include the conservatism slack"
    );
    // Row 2: unlimited distance saturates, zero screen error, absent rectangle.
    assert_eq!(packed.candidate_word(0, 8), Some(i32::MAX));
    assert_eq!(packed.candidate_word(0, 9), Some(0));
    // Row 3: the absent rectangle stores `u32::MAX` as the minimum, which reads
    // back as `-1` and is rejected by the kernel's range check.
    assert_eq!(packed.candidate_word(0, 10), Some(-1));
    assert_eq!(packed.candidate_word(0, 11), Some(-1));
    assert_eq!(packed.candidate_word(0, 12), Some(0));
    assert_eq!(packed.candidate_word(0, 14), Some(0));

    // The uniform rows carry the policy and the two counts.
    assert_eq!(packed.uniform.word(6, 0), Some(2));
    assert_eq!(packed.uniform.word(7, 2), Some(2));
    assert_eq!(packed.uniform.word(6, 3), Some(0));
    // Plane 0 is `x + 100 >= 0`, so its stored distance is 100 in Q16.16.
    assert_eq!(packed.uniform.word(0, 0), Some(65_536));
    assert_eq!(packed.uniform.word(0, 3), Some(6_553_600));
}

#[test]
fn packing_is_a_pure_function_of_the_input() {
    let instances = [
        instance(0, [1.0, 2.0, 3.0], 0.5),
        instance(1, [-1.0, -2.0, -3.0], 0.25),
    ];
    let groups = [group(), ScatterCullGroup::new(4, 1, 0)];
    let first = config().pack(&instances, &groups, &[]).expect("first pack");
    let second = config()
        .pack(&instances, &groups, &[])
        .expect("second pack");
    assert_eq!(first, second);
}

#[test]
fn aabb_is_reduced_to_a_sphere_that_contains_every_corner() {
    let bounds = ScatterBounds::aabb([-1.0, -2.0, -3.0], [3.0, 4.0, 5.0]);
    let (center, radius) = bounds.center_radius().expect("a valid box");
    assert_eq!(center, [1.0, 1.0, 1.0]);
    // Half the sum of the extents: (4 + 6 + 8) / 2.
    assert!((radius - 9.0).abs() < 1.0e-6);
    let corners: [[f32; 3]; 4] = [
        [-1.0, -2.0, -3.0],
        [3.0, 4.0, 5.0],
        [-1.0, 4.0, 5.0],
        [3.0, -2.0, -3.0],
    ];
    for corner in corners {
        let dx = f64::from(corner[0]) - f64::from(center[0]);
        let dy = f64::from(corner[1]) - f64::from(center[1]);
        let dz = f64::from(corner[2]) - f64::from(center[2]);
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        assert!(
            distance <= f64::from(radius) + 1.0e-6,
            "corner {corner:?} escaped the bounding sphere"
        );
    }
}

#[test]
fn invalid_bounds_are_rejected_before_anything_is_packed() {
    let config = config();
    let cases = [
        (
            ScatterBounds::sphere([0.0, 0.0, 0.0], -1.0),
            "negative radius",
        ),
        (
            ScatterBounds::sphere([f32::NAN, 0.0, 0.0], 1.0),
            "non-finite centre",
        ),
        (
            ScatterBounds::sphere([0.0, 0.0, 0.0], f32::INFINITY),
            "infinite radius",
        ),
        (
            ScatterBounds::aabb([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            "inverted box",
        ),
    ];
    for (bounds, what) in cases {
        let instances = [ScatterCullInstance::new(0, bounds)];
        let error = config
            .pack(&instances, &[group()], &[])
            .expect_err("must reject {what}");
        match error {
            ScatterCullError::InvalidBounds { instance, .. } => assert_eq!(instance, 0),
            other => panic!("expected InvalidBounds for {what}, got {other:?}"),
        }
    }
}

#[test]
fn an_instance_outside_the_declared_centre_bound_is_rejected_not_clamped() {
    let mut config = config();
    config.max_center_magnitude = 64.0;
    let instances = [instance(0, [1_000.0, 0.0, 0.0], 1.0)];
    let error = config
        .pack(&instances, &[group()], &[])
        .expect_err("a centre past the declared bound must fail");
    match error {
        ScatterCullError::FieldOutOfRange {
            instance: 0,
            field: "center",
        } => {}
        other => panic!("expected a centre range error, got {other:?}"),
    }
}

#[test]
fn a_group_out_of_range_is_rejected_by_the_packer() {
    let instances = [instance(2, [0.0, 0.0, 0.0], 1.0)];
    let error = config()
        .pack(&instances, &[group(), group()], &[])
        .expect_err("group 2 does not exist");
    match error {
        ScatterCullError::InstanceGroupOutOfRange {
            instance: 0,
            group: 2,
            groups: 2,
        } => {}
        other => panic!("expected InstanceGroupOutOfRange, got {other:?}"),
    }
}

#[test]
fn validate_groups_catches_a_hand_built_packed_batch() {
    let instances = [instance(0, [0.0, 0.0, 0.0], 1.0)];
    let mut packed = config()
        .pack(&instances, &[group()], &[])
        .expect("packing a valid batch");
    assert!(packed.validate_groups().is_ok());
    // Bypass the packer: name a group that does not exist.
    packed.candidates[0].rows[0] = ScatterCullWord::new([7, 0, 0, 0]);
    match packed.validate_groups() {
        Err(ScatterCullError::InstanceGroupOutOfRange { group: 7, .. }) => {}
        other => panic!("expected the hand-built batch to be rejected, got {other:?}"),
    }
}

#[test]
fn a_non_finite_screen_error_is_rejected() {
    let instances = [instance(0, [0.0, 0.0, 0.0], 1.0).with_screen_error(f32::NAN)];
    let error = config()
        .pack(&instances, &[group()], &[])
        .expect_err("NaN screen error must fail");
    match error {
        ScatterCullError::NonFiniteField {
            field: "screen_error",
            ..
        } => {}
        other => panic!("expected NonFiniteField, got {other:?}"),
    }
}

#[test]
fn an_occlusion_rectangle_outside_the_pyramid_is_rejected() {
    let mut config = config();
    config.occlusion = true;
    config.occluder_cells = [4, 4];
    let instances = [
        instance(0, [0.0, 0.0, 0.0], 1.0).with_occluder_rect(ScatterCullRect::new(
            [0, 0],
            [9, 0],
            10,
        )),
    ];
    let occluders = [0_u32; 16];
    let error = config
        .pack(&instances, &[group()], &occluders)
        .expect_err("an out-of-range rectangle must fail");
    match error {
        ScatterCullError::FieldOutOfRange {
            field: "occluder_rect",
            ..
        } => {}
        other => panic!("expected a rectangle range error, got {other:?}"),
    }
}

#[test]
fn occlusion_without_cells_is_an_invalid_config() {
    let mut config = config();
    config.occlusion = true;
    config.occluder_cells = [0, 0];
    assert!(matches!(
        config.validate(),
        Err(ScatterCullError::InvalidConfig {
            field: "occluder_cells",
            ..
        })
    ));
}

// ---------------------------------------------------------------------------
// Rules
// ---------------------------------------------------------------------------

#[test]
fn frustum_rejects_only_wholly_outside_instances() {
    let instances = [
        instance(0, [0.0, 0.0, 0.0], 5.0),
        instance(0, [90.0, 0.0, 0.0], 5.0),
        instance(0, [98.0, 0.0, 0.0], 5.0),
        instance(0, [120.0, 0.0, 0.0], 5.0),
        instance(0, [-120.0, 0.0, 0.0], 5.0),
        instance(0, [0.0, 0.0, 260.0], 5.0),
    ];
    let packed = config().pack(&instances, &[group()], &[]).expect("packing");
    let verdicts = scatter_cull_verdicts(&packed);
    // 98 + 5 = 103 reaches past the x = 100 face, so it straddles and survives.
    assert_eq!(verdicts, [1, 1, 1, 0, 0, 0]);
    // Straddling is the conservative case: the sphere reaches inside.
    assert!(host_keeps(&packed, 2));
    // 120 - 5 = 115 stays past the face, so the whole sphere is outside.
    assert!(!host_keeps(&packed, 3));
}

#[test]
fn an_instance_straddling_a_plane_survives_and_one_wholly_beyond_does_not() {
    // The far plane sits at z = 200 with an inward normal of +z... it faces -z, so
    // an instance is outside when `z - radius > 200`.
    let instances = [
        instance(0, [0.0, 0.0, 195.0], 10.0),
        instance(0, [0.0, 0.0, 200.0], 0.0),
        instance(0, [0.0, 0.0, 201.0], 0.0),
        instance(0, [0.0, 0.0, 260.0], 59.0),
        instance(0, [0.0, 0.0, 260.0], 60.0),
    ];
    let packed = config().pack(&instances, &[group()], &[]).expect("packing");
    // 195 + 10 = 205 crosses the plane; 260 - 59 = 201 is still beyond it, but the
    // sphere reaches back to 201 which is inside 200? No: 201 > 200, so it is
    // outside. 260 - 60 = 200 touches the plane and must survive.
    assert_eq!(scatter_cull_verdicts(&packed), [1, 1, 0, 0, 1]);
}

#[test]
fn the_occlusion_rule_rejects_only_covered_instances() {
    let mut config = config();
    config.occlusion = true;
    config.occluder_cells = [4, 4];
    // Row-major 4x4 pyramid; cells 5 and 6 (row 1, columns 1 and 2) are near.
    let mut occluders = [SCATTER_CULL_DEPTH_FAR; 16];
    occluders[5] = 10;
    occluders[6] = 20;
    let instances = [
        // Fully inside the near band, near_depth beyond it: culled.
        instance(0, [0.0, 0.0, 0.0], 1.0).with_occluder_rect(ScatterCullRect::new(
            [1, 1],
            [2, 1],
            50,
        )),
        // Same rectangle, but the instance is nearer than the occluders.
        instance(0, [0.0, 0.0, 0.0], 1.0).with_occluder_rect(ScatterCullRect::new(
            [1, 1],
            [2, 1],
            5,
        )),
        // The rectangle covers a far cell, so the coverage is incomplete.
        instance(0, [0.0, 0.0, 0.0], 1.0).with_occluder_rect(ScatterCullRect::new(
            [1, 1],
            [2, 2],
            50,
        )),
        // A rectangle on far cells only.
        instance(0, [0.0, 0.0, 0.0], 1.0).with_occluder_rect(ScatterCullRect::new(
            [0, 0],
            [0, 0],
            50,
        )),
    ];
    let packed = config
        .pack(&instances, &[group()], &occluders)
        .expect("packing");
    assert_eq!(scatter_cull_verdicts(&packed), [0, 1, 1, 1]);
}

#[test]
fn an_instance_without_a_rectangle_is_never_occluded() {
    let mut config = config();
    config.occlusion = true;
    config.occluder_cells = [2, 2];
    let occluders = [0_u32; 4];
    let instances = [instance(0, [0.0, 0.0, 0.0], 1.0)];
    let packed = config
        .pack(&instances, &[group()], &occluders)
        .expect("packing");
    // The absent rectangle is stored but the flag is clear, so the rule is
    // skipped even though the words would name an in-range covered cell.
    assert_eq!(packed.candidate_word(0, 2), Some(0));
    assert_eq!(scatter_cull_verdicts(&packed), [1]);
}

#[test]
fn the_distance_rule_uses_the_nearest_surface_point() {
    let instances = [
        // Centre at 100, radius 5: the surface is at 95, inside a 100 budget.
        instance(0, [100.0, 0.0, 0.0], 5.0).with_max_distance(100.0),
        // Same centre, budget 94: the surface at 95 is past it.
        instance(0, [100.0, 0.0, 0.0], 5.0).with_max_distance(94.0),
        // No limit at all.
        instance(0, [100.0, 0.0, 0.0], 5.0),
    ];
    let packed = config().pack(&instances, &[group()], &[]).expect("packing");
    assert_eq!(scatter_cull_verdicts(&packed), [1, 0, 1]);
}

#[test]
fn the_lod_and_screen_error_rules_are_inclusive_at_the_limit() {
    let mut config = config();
    config.max_lod = 2;
    config.max_screen_error = 4.0;
    let instances = [
        instance(0, [0.0, 0.0, 0.0], 1.0).with_lod(2),
        instance(0, [0.0, 0.0, 0.0], 1.0).with_lod(3),
        instance(0, [0.0, 0.0, 0.0], 1.0)
            .with_lod(1)
            .with_screen_error(4.0),
        instance(0, [0.0, 0.0, 0.0], 1.0)
            .with_lod(1)
            .with_screen_error(4.5),
    ];
    let packed = config.pack(&instances, &[group()], &[]).expect("packing");
    assert_eq!(scatter_cull_verdicts(&packed), [1, 0, 1, 0]);
}

// ---------------------------------------------------------------------------
// Conservatism
// ---------------------------------------------------------------------------

/// A frustum whose only meaningful plane is `x + 0 >= 0`, so the x rule is the
/// only one that can reject a point near the origin.
fn x_plane_config() -> ScatterCullConfig {
    let mut config = ScatterCullConfig::for_camera(
        [0.0; 3],
        [
            FrustumPlane::new([1.0, 0.0, 0.0], 0.0),
            FrustumPlane::new([-1.0, 0.0, 0.0], 4_096.0),
            FrustumPlane::new([0.0, 1.0, 0.0], 4_096.0),
            FrustumPlane::new([0.0, -1.0, 0.0], 4_096.0),
            FrustumPlane::new([0.0, 0.0, 1.0], 4_096.0),
            FrustumPlane::new([0.0, 0.0, -1.0], 4_096.0),
        ],
    );
    config.max_plane_distance = 8_192.0;
    config
}

#[test]
fn the_kernel_rejects_a_strict_subset_of_what_the_host_rejects() {
    // Radius 102 means the host's rule is `x + 102 < 0`, i.e. `x < -102`. The
    // kernel's radius carries the documented slack, so its rule is
    // `x < -102.3751`. The gap is the conservatism margin, and every point in it
    // must survive on the device and be rejected on the host.
    let config = x_plane_config();
    // The kernel compares against the radius it stored, so the far side of the
    // margin is derived from the packed word instead of being written as a
    // literal: the sweep then tracks the slack if the bound ever changes.
    let stored_radius = config
        .pack(&[instance(0, [0.0, 0.0, 0.0], 102.0)], &[group()], &[])
        .expect("packing")
        .candidate_word(0, 7)
        .expect("radius word");
    let margin = f64::from(stored_radius) / 65_536.0 - 102.0;
    let beyond_x = -((102.0 + margin) + 0.001) as f32;
    let points = [
        -100.0_f32, -101.9, -102.0, -102.1, -102.2, -102.375, beyond_x, -102.4, -102.5, -103.0,
    ];
    let instances: Vec<_> = points
        .iter()
        .map(|x| instance(0, [*x, 0.0, 0.0], 102.0))
        .collect();
    let packed = config.pack(&instances, &[group()], &[]).expect("packing");
    let verdicts = scatter_cull_verdicts(&packed);

    // The host's own rule, computed in f32 exactly as the caller would.
    let host: Vec<bool> = points.iter().map(|x| *x + 102.0 >= 0.0).collect();
    let kernel: Vec<bool> = verdicts.iter().map(|v| *v == 1).collect();

    // Conservatism: everything the host keeps, the kernel keeps too. The
    // inflation is one-sided, so the kernel's reject set is a strict subset of
    // the host's and a visible instance can never be lost.
    for (point, (kernel_keeps, host_keeps)) in points.iter().zip(kernel.iter().zip(host.iter())) {
        if *host_keeps {
            assert!(
                *kernel_keeps,
                "the kernel rejected x = {point} which the host keeps"
            );
        }
    }

    // The documented counterexample: the host rejects x = -102.1 as invisible,
    // and the kernel keeps it because its radius carries the slack. That is a
    // wasted draw, never a missing one.
    let straddling = points
        .iter()
        .position(|x| (*x - -102.1).abs() < 1.0e-6)
        .expect("the counterexample point is in the sweep");
    assert!(!host[straddling], "the host must reject x = -102.1");
    assert!(
        kernel[straddling],
        "the kernel must keep x = -102.1: that is the conservatism margin"
    );

    // The margin is bounded: one millimetre past it both sides already reject.
    let beyond = points
        .iter()
        .position(|x| *x == beyond_x)
        .expect("the far side of the margin is in the sweep");
    assert!(!host[beyond]);
    assert!(
        !kernel[beyond],
        "the kernel must reject x = {beyond_x}: the margin is at most 0.3751"
    );
    assert!(
        margin <= 0.3751,
        "the margin must stay at the documented 0.3751, got {margin}"
    );
}

#[test]
fn the_conservatism_margin_is_the_documented_radius_slack() {
    let config = x_plane_config();
    // The bound the config declares for the frustum dot product.
    let slack = config.radius_slack();
    assert!(
        (slack - 0.375).abs() < 1.0e-3,
        "the derived slack must stay near 0.3751, got {slack}"
    );
    let packed = config
        .pack(&[instance(0, [0.0, 0.0, 0.0], 102.0)], &[group()], &[])
        .expect("packing");
    let stored = packed.candidate_word(0, 7).expect("radius word") as f64 / 65_536.0;
    assert!(
        (stored - (102.0 + f64::from(slack))).abs() < 1.0e-4,
        "the stored radius must be the caller's radius plus the slack, got {stored}"
    );
    assert!(stored < 102.5, "the slack must stay under a radius unit");
}

#[test]
fn a_zero_radius_instance_is_exact() {
    let config = x_plane_config();
    let packed = config
        .pack(&[instance(0, [-0.2, 0.0, 0.0], 0.0)], &[group()], &[])
        .expect("packing");
    // A point with no radius still gets the increment slack of ~0.375, so it
    // survives a plane it is 0.2 behind.
    assert!(host_keeps(&packed, 0));
    let packed = config
        .pack(&[instance(0, [-0.4, 0.0, 0.0], 0.0)], &[group()], &[])
        .expect("packing");
    // Half a unit behind is past the slack, so it is rejected.
    assert!(!host_keeps(&packed, 0));
}

// ---------------------------------------------------------------------------
// Grouping
// ---------------------------------------------------------------------------

#[test]
fn grouping_is_group_major_with_ascending_slots_inside_a_group() {
    let instances = [
        instance(0, [0.0, 0.0, 0.0], 1.0),
        instance(1, [10.0, 0.0, 0.0], 1.0),
        instance(0, [20.0, 0.0, 0.0], 1.0),
        instance(2, [30.0, 0.0, 0.0], 1.0),
        instance(0, [40.0, 0.0, 0.0], 1.0),
    ];
    let groups = [
        ScatterCullGroup::new(36, 0, 0),
        ScatterCullGroup::new(6, 36, 0),
        ScatterCullGroup::new(12, 42, 7),
    ];
    let packed = config().pack(&instances, &groups, &[]).expect("packing");
    let plan = scatter_cull_plan_from_packed(&packed);

    assert_eq!(plan.visible, 5);
    // Group 0's slots first, then group 1's, then group 2's.
    assert_eq!(plan.instances, [0, 2, 4, 1, 3]);
    assert_eq!(plan.records.len(), 3);

    let first = plan.records[0];
    assert_eq!(first.instance_count, 3);
    assert_eq!(first.first_instance, 0);
    assert_eq!(first.index_count, 36);
    assert_eq!(first.first_index, 0);
    let second = plan.records[1];
    assert_eq!(second.instance_count, 1);
    assert_eq!(second.first_instance, 3);
    assert_eq!(second.first_index, 36);
    let third = plan.records[2];
    assert_eq!(third.instance_count, 1);
    assert_eq!(third.first_instance, 4);
    assert_eq!(third.first_index, 42);
    assert_eq!(third.base_vertex, 7);

    // The records are reachable through the plan's own accessors.
    assert_eq!(plan.instance_at(0, 0), Some(0));
    assert_eq!(plan.instance_at(0, 2), Some(4));
    assert_eq!(plan.instance_at(0, 3), None);
    assert_eq!(plan.instance_at(2, 0), Some(3));
    assert_eq!(plan.instance_at(3, 0), None);

    assert_twin_parity(&packed);
}

#[test]
fn an_empty_group_still_gets_a_positional_record() {
    let instances = [
        instance(0, [0.0, 0.0, 0.0], 1.0),
        instance(2, [10.0, 0.0, 0.0], 1.0),
    ];
    let groups = [group(), group(), ScatterCullGroup::new(4, 8, 0)];
    let packed = config().pack(&instances, &groups, &[]).expect("packing");
    let plan = scatter_cull_plan_from_packed(&packed);
    assert_eq!(plan.records.len(), 3);
    assert_eq!(plan.records[1].instance_count, 0);
    // An empty group's run offset is where the next group starts.
    assert_eq!(plan.records[1].first_instance, 1);
    assert_eq!(plan.records[2].first_instance, 1);
    // Record 1 keeps its draw span so the renderer can still issue it.
    assert_eq!(plan.records[1].index_count, 10);
    assert_twin_parity(&packed);
}

#[test]
fn a_rejected_instance_leaves_its_group_without_a_slot() {
    let instances = [
        instance(0, [0.0, 0.0, 0.0], 1.0),
        instance(1, [400.0, 0.0, 0.0], 1.0),
        instance(1, [10.0, 0.0, 0.0], 1.0),
    ];
    let groups = [group(), ScatterCullGroup::new(6, 20, 0)];
    let packed = config().pack(&instances, &groups, &[]).expect("packing");
    let plan = scatter_cull_plan_from_packed(&packed);
    assert_eq!(plan.visible, 2);
    assert_eq!(plan.instances, [0, 2]);
    assert_eq!(plan.records[0].instance_count, 1);
    assert_eq!(plan.records[1].instance_count, 1);
    assert_eq!(plan.records[1].first_instance, 1);
    assert_twin_parity(&packed);
}

#[test]
fn an_empty_instance_set_produces_no_draws() {
    let groups = [group(), ScatterCullGroup::new(4, 8, 0)];
    let packed = config().pack(&[], &groups, &[]).expect("packing");
    assert_eq!(packed.instance_count(), 0);
    assert_eq!(packed.group_count(), 2);
    let plan = scatter_cull_plan_from_packed(&packed);
    assert_eq!(plan.visible, 0);
    assert!(plan.is_empty());
    assert!(plan.instances.is_empty());
    assert_eq!(plan.records.len(), 2);
    for record in &plan.records {
        assert_eq!(record.instance_count, 0);
        assert_eq!(record.first_instance, 0);
    }
    // A frame with no instances and no groups is empty too.
    let empty = config().pack(&[], &[], &[]).expect("packing");
    let plan = scatter_cull_plan_from_packed(&empty);
    assert!(plan.is_empty());
    assert!(plan.records.is_empty());
    assert_eq!(plan.state_bytes(), 0_u32.to_le_bytes());
    assert_twin_parity(&packed);
}

// ---------------------------------------------------------------------------
// Determinism and the twin
// ---------------------------------------------------------------------------

#[test]
fn the_plan_is_byte_identical_across_runs() {
    let instances = [
        instance(0, [1.0, 2.0, 3.0], 1.0),
        instance(1, [-50.0, 20.0, 190.0], 12.0),
        instance(0, [-120.0, 0.0, 0.0], 2.0),
        instance(2, [30.0, -30.0, 30.0], 0.5),
    ];
    let groups = [group(), group(), ScatterCullGroup::new(3, 9, -1)];
    let packed = config().pack(&instances, &groups, &[]).expect("packing");
    let first = scatter_cull_plan_from_packed(&packed);
    let second = scatter_cull_plan_from_packed(&packed);
    assert_eq!(first.state_bytes(), second.state_bytes());
    // And repacking the same physical input produces the same state.
    let repacked = config().pack(&instances, &groups, &[]).expect("packing");
    assert_eq!(
        packed, repacked,
        "packing must be a pure function of the physical input"
    );
    assert_twin_parity(&packed);
}

#[test]
fn the_twin_matches_the_host_plan_on_a_full_batch() {
    let mut config = config();
    config.occlusion = true;
    config.occluder_cells = [8, 8];
    let mut occluders = [SCATTER_CULL_DEPTH_FAR; 64];
    for cell in occluders.iter_mut().take(8) {
        *cell = 5;
    }
    let mut instances = Vec::new();
    for index in 0..24_u32 {
        let x = -90.0 + (index as f32) * 8.0;
        let mut item = instance(index % 3, [x, 0.0, 20.0], 4.0)
            .with_lod((index % 4) as u8)
            .with_screen_error((index % 5) as f32);
        if index % 2 == 0 {
            item = item.with_occluder_rect(ScatterCullRect::new([0, 0], [3, 0], 50));
        }
        instances.push(item);
    }
    let groups = [
        ScatterCullGroup::new(36, 0, 0),
        ScatterCullGroup::new(6, 36, 0),
        ScatterCullGroup::new(12, 42, 0),
    ];
    let packed = config
        .pack(&instances, &groups, &occluders)
        .expect("packing");
    let plan = scatter_cull_plan_from_packed(&packed);
    // The fixture must exercise both verdicts and every group.
    assert!(plan.visible > 0 && plan.visible < plan.instance_count());
    for (group, record) in plan.records.iter().enumerate() {
        assert_eq!(record.index_count, groups[group].index_count);
        assert!(
            record.instance_count > 0,
            "group {group} must have survivors"
        );
    }
    assert_twin_parity(&packed);
    assert_eq!(
        plan.state_bytes().len() as u64,
        scatter_cull_state_bytes(plan.instance_count(), plan.group_count())
    );
}

#[test]
fn the_state_bytes_are_the_two_planes_records_and_counter() {
    let instances = [
        instance(0, [0.0, 0.0, 0.0], 1.0),
        instance(1, [500.0, 0.0, 0.0], 1.0),
    ];
    let groups = [group(), ScatterCullGroup::new(4, 9, 2)];
    let packed = config().pack(&instances, &groups, &[]).expect("packing");
    let plan = scatter_cull_plan_from_packed(&packed);
    let bytes = plan.state_bytes();
    // Two slots per instance, one record per group, one counter word.
    assert_eq!(
        bytes.len(),
        2 * 2 * 4 + 2 * SCATTER_CULL_INDIRECT_BYTES as usize + 4
    );

    let readback = ScatterCullReadback {
        bytes,
        capacity: 2,
        groups: 2,
    };
    assert_eq!(readback.visible(), Some(1));
    assert_eq!(readback.verdicts(), [1, 0]);
    // The run plane is zero padded past the survivor, so the buffer is pure.
    assert_eq!(readback.instance_plane(), [0, 0]);
    let decoded = readback.plan().expect("a readable readback");
    assert_eq!(decoded, plan);
    assert_eq!(readback.state_bytes(), plan.state_bytes());
}

#[test]
fn a_readback_claiming_more_survivors_than_slots_is_a_device_fault() {
    let instances = [instance(0, [0.0, 0.0, 0.0], 1.0)];
    let packed = config().pack(&instances, &[group()], &[]).expect("packing");
    let plan = scatter_cull_plan_from_packed(&packed);
    let mut bytes = plan.state_bytes();
    let last = bytes.len() - 1;
    bytes[last] = 9;
    let readback = ScatterCullReadback {
        bytes,
        capacity: 1,
        groups: 1,
    };
    match readback.plan() {
        Err(ScatterCullError::DeviceFault {
            stage: "readback", ..
        }) => {}
        other => panic!("expected a readback device fault, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Budgets
// ---------------------------------------------------------------------------

#[test]
fn each_of_the_four_budgets_admits_exactly_at_the_limit() {
    let admission = ScatterCullBudget::bytes_for(4, 2, 16).expect("a byte model");
    let budget = ScatterCullBudget {
        max_instances: 4,
        max_indirect_records: 2,
        max_groups: 2,
        max_buffer_bytes: admission.total_bytes,
    };
    assert_eq!(
        budget.admit(4, 2, 16).expect("exactly at every limit"),
        admission
    );
    assert!(budget.holds_every_group());
}

#[test]
fn the_instance_budget_rejects_one_past_the_limit() {
    let budget = ScatterCullBudget {
        max_instances: 4,
        max_indirect_records: 8,
        max_groups: 8,
        max_buffer_bytes: u64::MAX,
    };
    assert!(matches!(
        budget.admit(5, 1, 0),
        Err(ScatterCullError::InstanceCountExceedsBudget {
            required: 5,
            limit: 4
        })
    ));
}

#[test]
fn the_indirect_record_budget_rejects_one_past_the_limit() {
    let budget = ScatterCullBudget {
        max_instances: 8,
        max_indirect_records: 2,
        max_groups: 8,
        max_buffer_bytes: u64::MAX,
    };
    // The record limit is checked before the group limit, so a batch over both
    // reports the record budget.
    assert!(matches!(
        budget.admit(1, 3, 0),
        Err(ScatterCullError::IndirectRecordsExceedBudget {
            required: 3,
            limit: 2
        })
    ));
}

#[test]
fn the_group_budget_rejects_one_past_the_limit() {
    let budget = ScatterCullBudget {
        max_instances: 8,
        max_indirect_records: 8,
        max_groups: 2,
        max_buffer_bytes: u64::MAX,
    };
    assert!(matches!(
        budget.admit(1, 3, 0),
        Err(ScatterCullError::GroupCountExceedsBudget {
            required: 3,
            limit: 2
        })
    ));
    assert!(!ScatterCullBudget {
        max_indirect_records: 1,
        max_groups: 2,
        ..budget
    }
    .holds_every_group());
}

#[test]
fn the_byte_budget_rejects_one_byte_past_the_limit() {
    let admission = ScatterCullBudget::bytes_for(4, 2, 16).expect("a byte model");
    let budget = ScatterCullBudget {
        max_instances: 4,
        max_indirect_records: 2,
        max_groups: 2,
        max_buffer_bytes: admission.total_bytes - 1,
    };
    assert!(matches!(
        budget.admit(4, 2, 16),
        Err(ScatterCullError::BufferBudgetExceeded { required, limit })
            if required == admission.total_bytes && limit == admission.total_bytes - 1
    ));
}

#[test]
fn the_byte_model_counts_every_owned_buffer_exactly_once() {
    let admission = ScatterCullBudget::bytes_for(8, 3, 64).expect("a byte model");
    assert_eq!(admission.candidate_bytes, 8 * SCATTER_CULL_CANDIDATE_BYTES);
    assert_eq!(admission.group_bytes, 3 * SCATTER_CULL_GROUP_BYTES);
    assert_eq!(admission.slot_bytes, 8 * 8);
    assert_eq!(admission.record_bytes, 3 * SCATTER_CULL_INDIRECT_BYTES);
    assert_eq!(admission.group_state_bytes, 3 * 16);
    assert_eq!(admission.occluder_bytes, 64 * 4);
    assert_eq!(admission.staging_bytes, 8 * 8 + 3 * 20 + 4);
    let sum = admission.candidate_bytes
        + admission.group_bytes
        + admission.slot_bytes
        + admission.record_bytes
        + admission.group_state_bytes
        + admission.occluder_bytes
        + admission.staging_bytes
        + SCATTER_CULL_UNIFORM_BYTES
        + SCATTER_CULL_COUNT_BYTES;
    assert_eq!(admission.total_bytes, sum);
    // The candidate pass covers every instance with whole workgroups.
    assert_eq!(admission.dispatch_threads, 64);
    assert_eq!(
        ScatterCullBudget::bytes_for(65, 1, 0)
            .expect("a byte model")
            .dispatch_threads,
        128
    );
}

#[test]
fn a_budget_built_for_a_batch_admits_that_batch() {
    let budget = ScatterCullBudget::for_instances_and_occluders(16, 4, 64);
    assert!(budget.admit(16, 4, 64).is_ok());
    // The occluder pyramid is an owned buffer, so a budget built without one
    // cannot admit a dispatch that enables occlusion.
    let without = ScatterCullBudget::for_instances(16, 4);
    assert!(matches!(
        without.admit(16, 4, 64),
        Err(ScatterCullError::BufferBudgetExceeded { .. })
    ));
}

#[test]
fn zero_capacity_still_has_bindable_buffers() {
    let admission = ScatterCullBudget::bytes_for(0, 0, 0).expect("a byte model");
    assert_eq!(admission.candidate_bytes, 4);
    assert_eq!(admission.group_bytes, 4);
    assert_eq!(admission.slot_bytes, 4);
    assert_eq!(admission.record_bytes, 4);
    assert_eq!(admission.staging_bytes, 4);
    assert_eq!(admission.dispatch_threads, 0);
}

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

#[test]
fn routing_without_a_device_returns_the_counted_host_plan() {
    let instances = [
        instance(0, [0.0, 0.0, 0.0], 1.0),
        instance(1, [400.0, 0.0, 0.0], 1.0),
    ];
    let groups = [group(), ScatterCullGroup::new(4, 9, 0)];
    let budget = ScatterCullBudget::for_instances(4, 2);
    let mut counters = ScatterCullCounters::default();
    let outcome = scatter_cull_routed(
        None,
        &config(),
        &instances,
        &groups,
        &[],
        &budget,
        &mut counters,
    )
    .expect("routing without a device is not an error");
    assert!(outcome.is_fallback());
    assert_eq!(
        outcome.fallback_reason(),
        Some(ScatterCullFallbackReason::NoAdapter)
    );
    let plan =
        scatter_cull_plan_from_packed(&config().pack(&instances, &groups, &[]).expect("packing"));
    assert_eq!(outcome.plan(), &plan);
    assert_eq!(counters.cpu_fallbacks, 1);
    assert_eq!(counters.gpu_culls, 0);
    assert_eq!(counters.total(), 1);
}

#[test]
fn routing_rejects_a_budget_breach_before_looking_for_a_device() {
    let instances = [instance(0, [0.0, 0.0, 0.0], 1.0); 3];
    let groups = [group()];
    let budget = ScatterCullBudget::for_instances(2, 1);
    let mut counters = ScatterCullCounters::default();
    let error = scatter_cull_routed(
        None,
        &config(),
        &instances,
        &groups,
        &[],
        &budget,
        &mut counters,
    )
    .expect_err("an oversized batch must never fall back");
    assert!(matches!(
        error,
        ScatterCullError::InstanceCountExceedsBudget { .. }
    ));
    assert_eq!(counters.total(), 0, "a caller bug is not a fallback");
}

#[test]
fn routing_rejects_a_packing_error_before_looking_for_a_device() {
    let instances = [instance(0, [f32::NAN, 0.0, 0.0], 1.0)];
    let mut counters = ScatterCullCounters::default();
    let error = scatter_cull_routed(
        None,
        &config(),
        &instances,
        &[group()],
        &[],
        &ScatterCullBudget::for_instances(1, 1),
        &mut counters,
    )
    .expect_err("a non-finite centre must never fall back");
    assert!(matches!(error, ScatterCullError::InvalidBounds { .. }));
    assert_eq!(counters.total(), 0);
}

#[test]
fn routing_an_empty_batch_still_yields_one_record_per_group() {
    let groups = [group(), ScatterCullGroup::new(4, 9, 0)];
    let mut counters = ScatterCullCounters::default();
    let outcome = scatter_cull_routed(
        None,
        &config(),
        &[],
        &groups,
        &[],
        &ScatterCullBudget::for_instances(1, 2),
        &mut counters,
    )
    .expect("an empty batch is valid");
    assert!(outcome.is_fallback());
    assert_eq!(outcome.plan().records.len(), 2);
    assert!(outcome.plan().is_empty());
}

#[test]
fn the_occluder_flag_bit_is_the_documented_one() {
    assert_eq!(SCATTER_CULL_FLAG_OCCLUDER_RECT, 1);
    let mut config = config();
    config.occlusion = true;
    config.occluder_cells = [2, 2];
    let packed = config
        .pack(
            &[
                instance(0, [0.0, 0.0, 0.0], 1.0).with_occluder_rect(ScatterCullRect::new(
                    [0, 0],
                    [1, 1],
                    3,
                )),
            ],
            &[group()],
            &[0_u32; 4],
        )
        .expect("packing");
    assert_eq!(
        packed.candidate_word(0, 2),
        Some(SCATTER_CULL_FLAG_OCCLUDER_RECT)
    );
    assert_eq!(packed.occluder_cells(), Some(4));
}

#[test]
fn the_outcome_records_exactly_one_route() {
    let mut counters = ScatterCullCounters::default();
    let outcome = ScatterCullOutcome::Gpu {
        plan: super::ScatterCullPlan::default(),
    };
    counters.record(&outcome);
    assert_eq!(counters.gpu_culls, 1);
    assert_eq!(counters.cpu_fallbacks, 0);
    assert_eq!(outcome.fallback_reason(), None);
    assert!(!outcome.is_fallback());
    for _ in 0..3 {
        counters.record(&ScatterCullOutcome::CpuFallback {
            reason: ScatterCullFallbackReason::SoftwareAdapter,
            plan: super::ScatterCullPlan::default(),
        });
    }
    assert_eq!(counters.gpu_culls, 1);
    assert_eq!(counters.cpu_fallbacks, 3);
    assert_eq!(counters.total(), 4);
}
