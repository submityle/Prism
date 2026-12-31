//! Device-free tests for the terrain batch plan: strides, the byte budget, and
//! every fail-closed rejection.
//!
//! Nothing here touches a `wgpu` device. The point is that a caller can learn
//! everything about a batch's cost and validity from [`TerrainContactRequest::plan`]
//! and [`TerrainContactPlan::check_limits`] alone, so a mis-sized or malformed
//! batch is rejected before a single byte is allocated on either backend. The
//! limit tests deliberately probe the boundary from both sides: exactly the
//! limit is accepted, one byte more is rejected.

use prism_physics_gpu::{
    quantise_q16, quantise_um, um_to_m, TerrainBackendPolicy, TerrainBox, TerrainContactClass,
    TerrainContactConfig, TerrainContactError, TerrainContactPlan, TerrainContactRequest,
    TerrainContactRuntime, TerrainFallbackReason, TerrainPair, TerrainRoute, TerrainTriangle,
    TERRAIN_MAX_POINTS, TERRAIN_ONE_Q16, TERRAIN_ORDINAL_BASE,
};
use wgpu::Limits;

/// One in `Q16.16`.
const ONE: i32 = TERRAIN_ONE_Q16;

/// Builds a request over one plane-level triangle and one overlapping box.
fn scene<'a>(
    boxes: &'a [TerrainBox],
    triangles: &'a [TerrainTriangle],
    pairs: &'a [TerrainPair],
) -> TerrainContactRequest<'a> {
    TerrainContactRequest::new(boxes, triangles, pairs)
}

/// The canonical plane triangle: `z = 0`, normal `+z`, one metre legs.
fn plane_triangle() -> TerrainTriangle {
    TerrainTriangle::new(
        [[0, 0, 0], [1_000_000, 0, 0], [0, 1_000_000, 0]],
        [0, 0, ONE],
    )
}

/// A box straddling `z = 0` from below: centre `-1 mm`, half extents
/// `100 mm x 100 mm x 5 mm`.
fn overlapping_box() -> TerrainBox {
    TerrainBox::axis_aligned([0, 0, -1000], [100_000, 100_000, 5_000])
}

#[test]
fn plan_strides_match_the_kernel_structs() {
    // These constants are the contract with the WGSL structs; a change here
    // without a matching shader change is what the parity test catches.
    assert_eq!(TerrainContactPlan::BOX_BYTES, 96);
    assert_eq!(TerrainContactPlan::TRIANGLE_BYTES, 88);
    assert_eq!(TerrainContactPlan::PAIR_BYTES, 8);
    assert_eq!(TerrainContactPlan::SLOT_BYTES, 64);
    assert_eq!(TerrainContactPlan::PARAMS_BYTES, 32);
    assert_eq!(TerrainContactPlan::WORKGROUP, 64);
}

#[test]
fn plan_reports_every_buffer_from_the_counts() {
    let boxes = [overlapping_box(), overlapping_box()];
    let triangles = [plane_triangle()];
    let pairs = [TerrainPair::new(0, 0), TerrainPair::new(1, 0)];
    let plan = scene(&boxes, &triangles, &pairs)
        .plan()
        .expect("a two-pair batch over one triangle is valid");
    assert_eq!(plan.pairs(), 2);
    assert_eq!(plan.points_per_pair(), TERRAIN_MAX_POINTS);
    assert_eq!(plan.groups(), 1);
    // params, boxes, triangles, pairs, contacts, staging.
    assert_eq!(
        plan.buffers(),
        [
            ("params", 32),
            ("boxes", 2 * 96),
            ("triangles", 88),
            ("pairs", 2 * 8),
            ("contacts", 2 * 4 * 64),
            ("staging", 2 * 4 * 64),
        ]
    );
    assert_eq!(
        plan.total_bytes(),
        32 + 2 * 96 + 88 + 2 * 8 + 2 * 4 * 64 + 2 * 4 * 64
    );
}

#[test]
fn plan_rounds_groups_up_from_the_workgroup_size() {
    let boxes = [overlapping_box()];
    let triangles = [plane_triangle()];
    // One pair is one workgroup; 65 pairs must be two.
    let single = [TerrainPair::new(0, 0)];
    assert_eq!(
        scene(&boxes, &triangles, &single)
            .plan()
            .expect("one pair plans")
            .groups(),
        1
    );
    let triangles_many: Vec<TerrainTriangle> = (0..65).map(|_| plane_triangle()).collect();
    let mut pairs_many = Vec::new();
    for index in 0..65_u32 {
        pairs_many.push(TerrainPair::new(0, index));
    }
    assert_eq!(
        scene(&boxes, &triangles_many, &pairs_many)
            .plan()
            .expect("65 pairs plan")
            .groups(),
        2
    );
}

#[test]
fn empty_pair_table_plans_a_zero_work_dispatch() {
    let boxes = [overlapping_box()];
    let triangles = [plane_triangle()];
    let plan = scene(&boxes, &triangles, &[])
        .plan()
        .expect("an empty batch is valid");
    assert_eq!(plan.pairs(), 0);
    assert_eq!(plan.groups(), 0);
    assert_eq!(plan.buffers()[4], ("contacts", 0));
    assert_eq!(plan.buffers()[5], ("staging", 0));
}

#[test]
fn budget_accepts_exactly_the_limit_and_rejects_one_byte_more() {
    let boxes = [overlapping_box(), overlapping_box()];
    let triangles = [plane_triangle()];
    let pairs = [TerrainPair::new(0, 0), TerrainPair::new(1, 0)];
    let plan = scene(&boxes, &triangles, &pairs)
        .plan()
        .expect("a two-pair batch is valid");
    let largest = plan
        .buffers()
        .iter()
        .map(|(_, bytes)| *bytes)
        .max()
        .expect("the buffer list is never empty");
    assert_eq!(largest, 2 * 4 * 64, "the dense output dominates");

    let exactly = Limits {
        max_buffer_size: largest,
        max_storage_buffer_binding_size: largest,
        ..Limits::default()
    };
    plan.check_limits(&exactly)
        .expect("a request of exactly the limit must be accepted");

    let one_less = Limits {
        max_buffer_size: largest - 1,
        max_storage_buffer_binding_size: largest - 1,
        ..Limits::default()
    };
    match plan.check_limits(&one_less) {
        Err(TerrainContactError::BudgetExceeded {
            requested, limit, ..
        }) => {
            assert_eq!(requested, largest);
            assert_eq!(limit, largest - 1);
        }
        other => panic!("expected BudgetExceeded, got {other:?}"),
    }

    // The effective limit is the smaller of the two device fields, so a binding
    // limit one byte short must reject even when `max_buffer_size` would not.
    let binding_short = Limits {
        max_buffer_size: largest,
        max_storage_buffer_binding_size: largest - 1,
        ..Limits::default()
    };
    assert!(matches!(
        plan.check_limits(&binding_short),
        Err(TerrainContactError::BudgetExceeded { limit, .. }) if limit == largest - 1
    ));
}

#[test]
fn dispatch_limit_rejects_a_zero_workgroup_ceiling() {
    let boxes = [overlapping_box()];
    let triangles = [plane_triangle()];
    let pairs = [TerrainPair::new(0, 0)];
    let plan = scene(&boxes, &triangles, &pairs)
        .plan()
        .expect("one pair plans");
    let no_groups = Limits {
        max_compute_workgroups_per_dimension: 0,
        ..Limits::default()
    };
    match plan.check_limits(&no_groups) {
        Err(TerrainContactError::DispatchLimitExceeded { groups, limit }) => {
            assert_eq!(groups, 1);
            assert_eq!(limit, 0);
        }
        other => panic!("expected DispatchLimitExceeded, got {other:?}"),
    }
}

#[test]
fn unsorted_and_duplicate_pairs_are_rejected() {
    let boxes = [overlapping_box()];
    let triangles = [plane_triangle(), plane_triangle()];
    let descending = [TerrainPair::new(0, 1), TerrainPair::new(0, 0)];
    match scene(&boxes, &triangles, &descending).plan() {
        Err(TerrainContactError::UnsortedPairs { at }) => assert_eq!(at, 1),
        other => panic!("expected UnsortedPairs, got {other:?}"),
    }
    let repeated = [TerrainPair::new(0, 0), TerrainPair::new(0, 0)];
    match scene(&boxes, &triangles, &repeated).plan() {
        Err(TerrainContactError::DuplicatePair { at }) => assert_eq!(at, 1),
        other => panic!("expected DuplicatePair, got {other:?}"),
    }
}

#[test]
fn out_of_range_pair_indices_name_the_table() {
    let boxes = [overlapping_box()];
    let triangles = [plane_triangle()];
    let bad_box = [TerrainPair::new(3, 0)];
    match scene(&boxes, &triangles, &bad_box).plan() {
        Err(TerrainContactError::IndexOutOfRange {
            buffer,
            at,
            index,
            len,
        }) => {
            assert_eq!(buffer, "boxes");
            assert_eq!(at, 0);
            assert_eq!(index, 3);
            assert_eq!(len, 1);
        }
        other => panic!("expected IndexOutOfRange, got {other:?}"),
    }
    let bad_triangle = [TerrainPair::new(0, 7)];
    match scene(&boxes, &triangles, &bad_triangle).plan() {
        Err(TerrainContactError::IndexOutOfRange { buffer, index, .. }) => {
            assert_eq!(buffer, "triangles");
            assert_eq!(index, 7);
        }
        other => panic!("expected IndexOutOfRange, got {other:?}"),
    }
}

#[test]
fn shape_fields_outside_their_bound_are_rejected() {
    let triangles = [plane_triangle()];
    let pairs = [TerrainPair::new(0, 0)];

    // A centre past the 2^40 um bound.
    let far = [TerrainBox::axis_aligned(
        [0, 0, (1_i64 << 40) + 1],
        [1000, 1000, 1000],
    )];
    assert!(matches!(
        scene(&far, &triangles, &pairs).plan(),
        Err(TerrainContactError::CoordinateOutOfRange {
            buffer: "boxes",
            ..
        })
    ));

    // A negative half extent is a length violation, not a wrap-around.
    let negative = [TerrainBox::axis_aligned([0, 0, 0], [-1, 1000, 1000])];
    assert!(matches!(
        scene(&negative, &triangles, &pairs).plan(),
        Err(TerrainContactError::CoordinateOutOfRange {
            buffer: "boxes",
            ..
        })
    ));

    // A basis component beyond one.
    let mut skewed = overlapping_box();
    skewed.basis_q16[0][0] = ONE + 1;
    assert!(matches!(
        scene(&[skewed], &triangles, &pairs).plan(),
        Err(TerrainContactError::ComponentOutOfRange {
            buffer: "boxes",
            ..
        })
    ));

    // A normal component beyond one.
    let mut fat = plane_triangle();
    fat.normal_q16 = [0, 0, ONE + 1];
    assert!(matches!(
        scene(&[overlapping_box()], &[fat], &pairs).plan(),
        Err(TerrainContactError::ComponentOutOfRange {
            buffer: "triangles",
            ..
        })
    ));

    // A zero normal would make every point look like it is on the plane.
    let mut flat = plane_triangle();
    flat.normal_q16 = [0, 0, 0];
    assert!(matches!(
        scene(&[overlapping_box()], &[flat], &pairs).plan(),
        Err(TerrainContactError::ComponentOutOfRange {
            buffer: "triangles",
            component: 0,
            ..
        })
    ));
}

#[test]
fn reach_beyond_the_kernel_bound_is_rejected() {
    let box_shape = overlapping_box();
    let mut triangle = plane_triangle();
    triangle.corners_um[1] = [(1 << 20) + 1, 0, 0];
    match scene(&[box_shape], &[triangle], &[TerrainPair::new(0, 0)]).plan() {
        Err(TerrainContactError::ReachExceeded {
            at,
            axis,
            distance,
            limit,
        }) => {
            assert_eq!(at, 0);
            assert_eq!(axis, 0);
            assert_eq!(distance, (1 << 20) + 1);
            assert_eq!(limit, 1 << 20);
        }
        other => panic!("expected ReachExceeded, got {other:?}"),
    }
}

#[test]
fn config_caps_are_enforced_one_before_the_first_side_effect() {
    let boxes = [overlapping_box(), overlapping_box()];
    let triangles = [plane_triangle()];
    let pairs = [TerrainPair::new(0, 0), TerrainPair::new(1, 0)];

    let pair_cap = TerrainContactConfig::new(1, TERRAIN_MAX_POINTS, 1 << 16);
    match TerrainContactRequest::with_config(&boxes, &triangles, &pairs, pair_cap).plan() {
        Err(TerrainContactError::PairCountExceeded { requested, limit }) => {
            assert_eq!(requested, 2);
            assert_eq!(limit, 1);
        }
        other => panic!("expected PairCountExceeded, got {other:?}"),
    }

    let contact_cap = TerrainContactConfig::new(1 << 16, TERRAIN_MAX_POINTS, 4);
    match TerrainContactRequest::with_config(&boxes, &triangles, &pairs, contact_cap).plan() {
        Err(TerrainContactError::ContactCountExceeded { requested, limit }) => {
            assert_eq!(requested, 8);
            assert_eq!(limit, 4);
        }
        other => panic!("expected ContactCountExceeded, got {other:?}"),
    }

    for points in [0, TERRAIN_MAX_POINTS + 1] {
        let points_cap = TerrainContactConfig::new(1 << 16, points, 1 << 16);
        match TerrainContactRequest::with_config(&boxes, &triangles, &pairs, points_cap).plan() {
            Err(TerrainContactError::PointsPerPairOutOfRange { requested, limit }) => {
                assert_eq!(requested, points);
                assert_eq!(limit, TERRAIN_MAX_POINTS);
            }
            other => panic!("expected PointsPerPairOutOfRange, got {other:?}"),
        }
    }

    // The default caps are the bridge's.
    let config = TerrainContactConfig::default();
    assert_eq!(config.max_pairs, 1 << 16);
    assert_eq!(config.max_points_per_pair, TERRAIN_MAX_POINTS);
    assert_eq!(config.max_contacts, 1 << 16);
}

#[test]
fn class_codes_round_trip() {
    for class in [
        TerrainContactClass::BoxCornerOnFace,
        TerrainContactClass::TriangleCornerInBox,
    ] {
        assert_eq!(TerrainContactClass::from_code(class.code()), Some(class));
    }
    assert_eq!(TerrainContactClass::from_code(0), None);
    assert_eq!(TerrainContactClass::from_code(3), None);
    assert_eq!(TerrainContactClass::BoxCornerOnFace.code(), 1);
    assert_eq!(TerrainContactClass::TriangleCornerInBox.code(), 2);
}

#[test]
fn cpu_policy_runs_the_twin_and_counts_the_fallback() {
    let boxes = [overlapping_box()];
    let triangles = [plane_triangle()];
    let pairs = [TerrainPair::new(0, 0)];
    let request = scene(&boxes, &triangles, &pairs);
    let mut runtime = TerrainContactRuntime::new(TerrainBackendPolicy::Cpu);
    let mut contacts = Vec::new();
    let report = runtime
        .generate(None, &request, &mut contacts)
        .expect("the twin never fails a valid batch");
    assert_eq!(report.route, TerrainRoute::Cpu);
    assert_eq!(report.fallback, Some(TerrainFallbackReason::CpuPolicy));
    assert!(report.fell_back());
    assert_eq!(report.pairs, 1);
    assert_eq!(report.contacts, contacts.len());
    assert_eq!(report.work, 1);
    assert_eq!(report.fallbacks_total, 1);
    // A fallback never drops the batch: the twin's contacts are published.
    assert!(
        !contacts.is_empty(),
        "the overlapping box must produce points"
    );
    assert_eq!(contacts[0].ordinal, TERRAIN_ORDINAL_BASE + 0);
    assert!(!runtime.has_pipeline());
    assert_eq!(runtime.fallbacks(), 1);
    assert_eq!(runtime.policy(), TerrainBackendPolicy::Cpu);
}

#[test]
fn prefer_gpu_without_a_context_falls_back_and_accumulates() {
    let boxes = [overlapping_box()];
    let triangles = [plane_triangle()];
    let pairs = [TerrainPair::new(0, 0)];
    let request = scene(&boxes, &triangles, &pairs);
    let per_batch = prism_physics_gpu::cpu_terrain_triangle_contacts(&request)
        .expect("the twin never fails a valid batch")
        .len();
    assert!(per_batch > 0, "the overlapping box must produce points");
    let mut runtime = TerrainContactRuntime::default();
    let mut contacts = Vec::new();
    for round in 1..=2_u64 {
        let report = runtime
            .generate(None, &request, &mut contacts)
            .expect("a prefer-GPU batch without a context falls back");
        assert_eq!(report.route, TerrainRoute::Cpu);
        assert_eq!(
            report.fallback,
            Some(TerrainFallbackReason::GpuUnavailable),
            "no context means no adapter"
        );
        assert_eq!(report.fallbacks_total, round);
        assert_eq!(report.contacts, per_batch);
    }
    assert_eq!(runtime.fallbacks(), 2);
    assert_eq!(contacts.len(), 2 * per_batch);
}

#[test]
fn require_gpu_without_a_context_is_an_error_not_a_fallback() {
    let boxes = [overlapping_box()];
    let triangles = [plane_triangle()];
    let pairs = [TerrainPair::new(0, 0)];
    let request = scene(&boxes, &triangles, &pairs);
    let mut runtime = TerrainContactRuntime::new(TerrainBackendPolicy::RequireGpu);
    let mut contacts = Vec::new();
    match runtime.generate(None, &request, &mut contacts) {
        Err(TerrainContactError::RequireGpuUnavailable {
            reason: TerrainFallbackReason::GpuUnavailable,
        }) => {}
        other => panic!("expected RequireGpuUnavailable, got {other:?}"),
    }
    // Fail-closed: the caller's output was not touched and no fallback counted.
    assert!(contacts.is_empty());
    assert_eq!(runtime.fallbacks(), 0);
}

#[test]
fn quantisation_rounds_halves_away_from_zero() {
    assert_eq!(quantise_um(1.0), 1_000_000);
    assert_eq!(quantise_um(-1.0), -1_000_000);
    assert_eq!(quantise_um(0.5e-6), 1);
    assert_eq!(quantise_um(-0.5e-6), -1);
    assert_eq!(quantise_um(0.4e-6), 0);
    assert_eq!(quantise_q16(0.5), 32_768);
    assert_eq!(quantise_q16(-0.5), -32_768);
    assert_eq!(quantise_q16(1.0), ONE);
    assert_eq!(um_to_m([1_000_000, -500_000, 0]), [1.0, -0.5, 0.0]);
}
