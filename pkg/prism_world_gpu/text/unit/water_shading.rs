//! Unit coverage for the water-surface shading contract.
//!
//! The contract has four independent parts and each is asserted on the CPU side
//! here, before the device is involved at all:
//!
//! * the lattice normal is unit length inside the declared quantisation bound, and
//!   a flat surface is *bit-exactly* `(0, 1, 0)` behind every presence mask;
//! * the one-sided rule at a rim cell is the doubled difference, and an absent side
//!   is reported by [`WaterShadingCellRecord::edge_mask`] instead of being read as
//!   a zero-height neighbour;
//! * the cosine refuses a zero view direction and a zero normal instead of
//!   dividing, and the Schlick term hits both endpoints and stays monotone;
//! * the budget refuses each dimension one unit short, and a field over it is
//!   refused before anything is allocated.
//!
//! Everything here is deterministic integer arithmetic, so every assertion is an
//! equality or a bound on an exact integer difference, never an epsilon compare on
//! a float except where the analytic reference *is* the float.

use prism_world_gpu::{
    cos_theta_q16, schlick_fresnel_q16, unit_normal_q16, WaterCellCoord, WaterCellSample,
    WaterShadingAttributes, WaterShadingBudget, WaterShadingCellRecord, WaterShadingError,
    WaterShadingField, WaterShadingPlan, WaterShadingRecord, WaterShadingView, WaterSurfaceBudget,
    WaterSurfaceMesh, WaterSurfaceProfile, WaterSurfaceWorld, WATER_SHADING_CELL_RECORD_BYTES,
    WATER_SHADING_COS_ERROR_Q16, WATER_SHADING_DEFAULT_F0_Q16, WATER_SHADING_FRESNEL_ERROR_Q16,
    WATER_SHADING_MAX_NEIGHBOUR_DELTA_MM, WATER_SHADING_NORMAL_COMPONENT_ERROR_Q16,
    WATER_SHADING_NORMAL_LENGTH_ERROR_Q16, WATER_SHADING_Q16_ONE, WATER_SHADING_RECORD_BYTES,
    WATER_SHADING_RECORD_FLAGS, WATER_SHADING_SIDES, WATER_SHADING_SIDE_X_MINUS,
    WATER_SHADING_SIDE_X_PLUS, WATER_SHADING_SIDE_Z_MINUS, WATER_SHADING_SIDE_Z_PLUS,
    WATER_SHADING_VERTICES_PER_CELL, WATER_SHADING_WORK_PER_CELL,
};

/// The fixture cell edge, in millimetres.
const CELL_MM: i32 = 1_000;

/// The fixture view direction: the eye is above the water, so the unit vector from
/// the surface towards the eye points straight up, in Q1.15.
///
/// The cosine is the plain dot product of the normal with this vector, so an
/// upward vector is what puts a flat pond at `cos = 1` (`F = f0`). The opposite
/// sign would describe a camera *below* the surface, where Schlick saturates to
/// `F = 1`.
fn up() -> WaterShadingView {
    WaterShadingView::UP
}

/// `1.0` as a Q1.15 view component: the largest magnitude the view scale can store,
/// one ulp short of `1 << 15`.
const VIEW_ONE: i32 = prism_world_gpu::WATER_SHADING_Q15_ONE;

/// Unwraps the error of `result`, panicking with `context` for an `Ok`.
fn expect_err<T>(result: Result<T, WaterShadingError>, context: &str) -> WaterShadingError {
    match result {
        Ok(_) => panic!("{context}: expected a refusal"),
        Err(error) => error,
    }
}

/// A record whose present neighbours all sit at `centre_mm`, so the surface is flat.
fn flat_record(centre_mm: i32, presence: u32) -> WaterShadingCellRecord {
    let neighbours = [0, 1, 2, 3].map(|index| {
        if presence & (1 << index) != 0 {
            Some(centre_mm)
        } else {
            None
        }
    });
    WaterShadingCellRecord::from_levels(0, 0, centre_mm, neighbours)
        .expect("a flat surface is inside every admitted domain")
}

/// The attributes of `cell` under the fixture view and base reflectance.
fn attributes(cell: &WaterShadingCellRecord) -> WaterShadingAttributes {
    WaterShadingAttributes::compute(cell, CELL_MM, up(), WATER_SHADING_DEFAULT_F0_Q16)
        .expect("the fixture is inside every admitted domain")
}

/// Magnitude of a fixed-point vector, in units of its own least significant bit.
fn length(values: [i32; 3]) -> f64 {
    values
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt()
}

// ---------------------------------------------------------------------------
// Normal: flat water, unit length, analytic slope, rim cells.
// ---------------------------------------------------------------------------

#[test]
fn a_flat_surface_is_vertically_normal_behind_every_presence_mask() {
    for mask in 0..=WATER_SHADING_SIDES {
        let cell = flat_record(2_500, mask);
        let attributes = attributes(&cell);
        assert_eq!(
            attributes.normal_q16,
            [0, WATER_SHADING_Q16_ONE, 0],
            "mask {mask:#06b}: a flat surface has the vertical normal bit for bit"
        );
        assert_eq!(
            attributes.normal_q16[1], WATER_SHADING_Q16_ONE,
            "the vertical component is exactly 1.0 rather than one ulp short"
        );
        // The cosine of the vertical normal with the Q1.15 unit view saturates at
        // `(65536 * 32767) >> 15 = 65534`: `1.0` is not representable in Q1.15, and
        // the two-ulp deficit is inside `WATER_SHADING_COS_ERROR_Q16`.
        assert_eq!(
            attributes.cos_theta_q16,
            WATER_SHADING_Q16_ONE - 2,
            "mask {mask:#06b}: the Q1.15 view cannot reach 1.0 exactly"
        );
        assert_eq!(attributes.fresnel_q16, WATER_SHADING_DEFAULT_F0_Q16);
        assert_eq!(attributes.edge_mask, !mask & WATER_SHADING_SIDES);
    }
}

#[test]
fn the_normal_is_unit_length_inside_the_declared_bound() {
    let gradients = [-8_192, -4_096, -1_000, -1, 0, 1, 999, 4_096, 8_192];
    let mut worst_length: f64 = 0.0;
    let mut worst_component: f64 = 0.0;
    let mut checked = 0_usize;
    for gradient_x in gradients {
        for gradient_z in gradients {
            for cell_mm in [16, 128, CELL_MM, 4_096] {
                let lattice = [gradient_x, 2 * cell_mm, gradient_z];
                let normal = unit_normal_q16(lattice).expect("inside the admitted domain");
                let exact = length(lattice);
                let deviation = (length(normal) - f64::from(WATER_SHADING_Q16_ONE)).abs();
                worst_length = worst_length.max(deviation);
                for (component, lattice_component) in normal.iter().zip(lattice) {
                    let ideal =
                        f64::from(lattice_component) / exact * f64::from(WATER_SHADING_Q16_ONE);
                    worst_component = worst_component.max((f64::from(*component) - ideal).abs());
                }
                checked += 1;
            }
        }
    }
    assert!(checked >= 324, "swept {checked} lattice normals");
    assert!(
        worst_component <= f64::from(WATER_SHADING_NORMAL_COMPONENT_ERROR_Q16),
        "worst component error {worst_component} ulp"
    );
    assert!(
        worst_length <= f64::from(WATER_SHADING_NORMAL_LENGTH_ERROR_Q16),
        "worst length error {worst_length} ulp"
    );
}

#[test]
fn a_plane_slope_matches_the_analytic_normal() {
    // Levels rising 500 mm per 1000 mm cell: the lattice normal is (-1000, 2000, 0)
    // over two cells of run, and the analytic unit normal follows from that.
    let cell =
        WaterShadingCellRecord::from_levels(0, 0, 2_500, [Some(2_000), Some(3_000), None, None])
            .expect("the slope is inside the admitted domain");
    assert_eq!(cell.gradient_x().expect("gradient"), 1_000);
    assert_eq!(cell.gradient_z().expect("gradient"), 0);
    let attributes = attributes(&cell);
    let lattice = [-1_000_i32, 2_000, 0];
    let exact = length(lattice);
    for (component, lattice_component) in attributes.normal_q16.iter().zip(lattice) {
        let ideal = f64::from(lattice_component) / exact * f64::from(WATER_SHADING_Q16_ONE);
        assert!(
            (f64::from(*component) - ideal).abs()
                <= f64::from(WATER_SHADING_NORMAL_COMPONENT_ERROR_Q16),
            "component {component} against analytic {ideal}"
        );
    }
    // The slope is 26.57 degrees, so the vertical component is 0.8944 in Q16.16.
    assert!((attributes.normal_q16[1] - 58_617).abs() <= 4);
    assert!(attributes.normal_q16[1] < WATER_SHADING_Q16_ONE);
}

#[test]
fn a_rim_cell_doubles_the_one_sided_difference() {
    let rising = WaterShadingCellRecord::from_levels(0, 0, 1_000, [None, Some(1_500), None, None])
        .expect("one present side");
    assert_eq!(
        rising.gradient_x().expect("gradient"),
        1_000,
        "one-sided difference is doubled, so the same 2*cell denominator applies"
    );
    assert_eq!(
        rising.edge_mask(),
        WATER_SHADING_SIDE_X_MINUS | WATER_SHADING_SIDE_Z_MINUS | WATER_SHADING_SIDE_Z_PLUS
    );
    // The central rule sees the same slope: (1500 - 500) over the same run.
    let central =
        WaterShadingCellRecord::from_levels(0, 0, 1_000, [Some(500), Some(1_500), None, None])
            .expect("two present sides");
    assert_eq!(central.gradient_x().expect("gradient"), 1_000);
    assert_eq!(
        attributes(&rising).normal_q16,
        attributes(&central).normal_q16,
        "the one-sided rim rule must agree with the central rule on the same slope"
    );
}

#[test]
fn an_isolated_cell_flags_every_side_and_stays_vertical() {
    let cell = flat_record(1_000, 0);
    assert_eq!(cell.edge_mask(), WATER_SHADING_SIDES);
    assert_eq!(cell.gradient_x().expect("gradient"), 0);
    assert_eq!(cell.gradient_z().expect("gradient"), 0);
    let attributes = attributes(&cell);
    assert_eq!(attributes.normal_q16, [0, WATER_SHADING_Q16_ONE, 0]);
    assert_eq!(attributes.edge_mask, WATER_SHADING_SIDES);
}

// ---------------------------------------------------------------------------
// Degenerate inputs.
// ---------------------------------------------------------------------------

#[test]
fn a_zero_view_direction_is_refused_instead_of_dividing() {
    assert_eq!(
        expect_err(WaterShadingView::ZERO.validate(), "zero view"),
        WaterShadingError::ZeroViewDirection
    );
    let normal = [0, WATER_SHADING_Q16_ONE, 0];
    assert_eq!(
        expect_err(
            cos_theta_q16(normal, WaterShadingView::ZERO),
            "zero view cosine"
        ),
        WaterShadingError::ZeroViewDirection
    );
    let cell = flat_record(1_000, WATER_SHADING_SIDES);
    assert_eq!(
        expect_err(
            WaterShadingAttributes::compute(&cell, CELL_MM, WaterShadingView::ZERO, 1_311),
            "zero view attributes"
        ),
        WaterShadingError::ZeroViewDirection
    );
    assert_eq!(
        expect_err(WaterShadingView::from_mm([0, 0, 0]), "zero millimetre view"),
        WaterShadingError::ZeroViewDirection
    );
}

#[test]
fn a_zero_normal_is_refused_instead_of_dividing() {
    assert_eq!(
        expect_err(unit_normal_q16([0, 0, 0]), "zero normal"),
        WaterShadingError::ZeroNormal
    );
    assert_eq!(
        expect_err(cos_theta_q16([0, 0, 0], up()), "zero normal cosine"),
        WaterShadingError::ZeroNormal
    );
}

#[test]
fn an_absent_side_must_store_a_zero_level() {
    let stale = WaterShadingCellRecord {
        x_minus_mm: 7,
        ..WaterShadingCellRecord::default()
    };
    assert_eq!(
        expect_err(stale.validate(), "stale absent level"),
        WaterShadingError::AbsentNeighbourLevelNotZero {
            side: WATER_SHADING_SIDE_X_MINUS,
            level_mm: 7,
        }
    );
    let overflowing_mask = WaterShadingCellRecord {
        presence: 0x10,
        ..WaterShadingCellRecord::default()
    };
    assert_eq!(
        expect_err(overflowing_mask.validate(), "mask out of range"),
        WaterShadingError::SideMaskOutOfRange { mask: 0x10 }
    );
}

#[test]
fn a_neighbour_beyond_the_delta_domain_is_refused() {
    let steep = WATER_SHADING_MAX_NEIGHBOUR_DELTA_MM + 1;
    assert_eq!(
        expect_err(
            WaterShadingCellRecord::from_levels(0, 0, 0, [None, Some(steep), None, None]),
            "steep neighbour"
        ),
        WaterShadingError::NeighbourDeltaOutOfDomain {
            side: WATER_SHADING_SIDE_X_PLUS,
            delta_mm: steep,
        }
    );
    // The other side of the domain is admitted.
    WaterShadingCellRecord::from_levels(
        0,
        0,
        0,
        [None, Some(WATER_SHADING_MAX_NEIGHBOUR_DELTA_MM), None, None],
    )
    .expect("the boundary delta is admitted");

    // The field over a mesh inherits the same domain and refuses instead of
    // clamping, which is the seam that matters: a 8000 mm step (16 elevation units
    // of the baseline profile) builds, a 8500 mm step does not.
    let stepped = |elevation: i32| {
        mesh_of(
            &WaterSurfaceWorld::new()
                .with_reach(vec![WaterCellCoord::new(0, 0), WaterCellCoord::new(1, 0)])
                .with_sample(sample(0, 0, 0))
                .with_sample(sample(1, 0, elevation)),
        )
    };
    let build = |elevation: i32| {
        WaterShadingField::build(
            &stepped(elevation),
            WATER_SURFACE_CELL_EDGE_MM,
            up(),
            WATER_SHADING_DEFAULT_F0_Q16,
            &WaterShadingBudget::unlimited(),
        )
    };
    build(16).expect("a 8000 mm step is inside the neighbour delta domain");
    assert_eq!(
        expect_err(build(17), "a 8500 mm step"),
        WaterShadingError::NeighbourDeltaOutOfDomain {
            side: WATER_SHADING_SIDE_X_PLUS,
            delta_mm: 8_500,
        }
    );
}

// ---------------------------------------------------------------------------
// Cosine and Fresnel.
// ---------------------------------------------------------------------------

#[test]
fn the_cosine_hits_its_fixed_point_endpoints() {
    // The top endpoint is `(65536 * 32767) >> 15 = 65534`, not 65536: `1.0` is not
    // representable in Q1.15, and the deficit is inside
    // `WATER_SHADING_COS_ERROR_Q16`. The kernel and the twin accumulate the same
    // plain dot product, so this is the *exact* reachable maximum, not a bound.
    assert_eq!(
        cos_theta_q16([0, WATER_SHADING_Q16_ONE, 0], up()).expect("vertical against up"),
        WATER_SHADING_Q16_ONE - 2
    );
    // A horizontal view has to be a Q1.15 component; `1 << 16` is outside the view
    // domain and `WaterShadingView::validate` refuses it.
    let horizontal = WaterShadingView::new(VIEW_ONE, 0, 0);
    horizontal.validate().expect("a Q1.15 view is in domain");
    assert_eq!(
        cos_theta_q16([0, WATER_SHADING_Q16_ONE, 0], horizontal).expect("vertical against side"),
        0
    );
    // A view tilted 60 degrees off the normal: cos = 0.5 within the declared bound.
    let tilted = WaterShadingView::from_mm([1_000, 577, 0]).expect("a valid tilted view");
    let cosine = cos_theta_q16([0, WATER_SHADING_Q16_ONE, 0], tilted).expect("tilted cosine");
    assert!((cosine - 32_768).abs() <= WATER_SHADING_COS_ERROR_Q16);
}

#[test]
fn the_fresnel_term_hits_both_endpoints_and_clamps_below_the_horizon() {
    let f0 = WATER_SHADING_DEFAULT_F0_Q16;
    assert_eq!(schlick_fresnel_q16(WATER_SHADING_Q16_ONE, f0), f0);
    assert_eq!(schlick_fresnel_q16(0, f0), WATER_SHADING_Q16_ONE as u32);
    assert_eq!(
        schlick_fresnel_q16(-WATER_SHADING_Q16_ONE, f0),
        WATER_SHADING_Q16_ONE as u32,
        "a view below the water plane takes the grazing limit"
    );
    assert_eq!(schlick_fresnel_q16(0, 0), WATER_SHADING_Q16_ONE as u32);
    assert_eq!(schlick_fresnel_q16(WATER_SHADING_Q16_ONE, 0), 0);
}

#[test]
fn the_fresnel_term_is_monotone_and_inside_its_bound() {
    let f0 = WATER_SHADING_DEFAULT_F0_Q16;
    let base = f64::from(f0) / 65_536.0;
    // The sweep starts at grazing incidence, where Schlick is already at its
    // maximum `1.0`; seeding with that maximum keeps the first step comparable.
    let mut previous = WATER_SHADING_Q16_ONE as u32;
    let mut worst: f64 = 0.0;
    // Every representable cosine, not a stride sample: the truncating chain's
    // worst case sits where the fifth power still has amplitude, and a stride of
    // 256 stepped straight over it (`cos = 361` is the real maximum).
    for cosine in 0..=WATER_SHADING_Q16_ONE {
        let fresnel = schlick_fresnel_q16(cosine, f0);
        // Schlick is `f0 + (1 - f0)(1 - cos)^5`, monotonically *decreasing* in the
        // cosine: the surface is a mirror at grazing incidence and mostly
        // transparent straight on. The sweep therefore runs downhill, and comparing
        // it the other way round would have asserted the opposite of the model the
        // same test evaluates against its analytic reference a few lines below.
        assert!(
            fresnel <= previous,
            "fresnel increased at cosine {cosine}: {fresnel} after {previous}"
        );
        previous = fresnel;
        let ratio = f64::from(cosine) / 65_536.0;
        let grazing = 1.0 - ratio;
        let exact = base + (1.0 - base) * grazing.powi(5);
        worst = worst.max((f64::from(fresnel) / 65_536.0 - exact).abs());
    }
    assert!(
        worst * 65_536.0 <= f64::from(WATER_SHADING_FRESNEL_ERROR_Q16),
        "worst fresnel error {} ulp",
        worst * 65_536.0
    );
}

// ---------------------------------------------------------------------------
// Records: wire form, ABI, reserved words.
// ---------------------------------------------------------------------------

#[test]
fn every_shading_record_round_trips_through_its_wire_form() {
    let cell =
        WaterShadingCellRecord::from_levels(3, -4, 1_500, [Some(1_400), None, None, Some(1_600)])
            .expect("a tilted cell");
    let attributes = attributes(&cell);
    let record = WaterShadingRecord::new(attributes);
    record.validate().expect("a computed record is valid");
    assert_eq!(record.normal_q16(), attributes.normal_q16);
    let words = record.words();
    assert_eq!(words.len(), 8);
    assert_eq!(
        words[WATER_SHADING_RECORD_BYTES / 4 - 1],
        prism_world_gpu::WATER_SHADING_ABI_VERSION
    );
    assert_eq!(
        WaterShadingRecord::decode(&record.to_bytes()).expect("round trip"),
        record
    );
    assert_eq!(record.to_bytes().len(), WATER_SHADING_RECORD_BYTES);

    let mut foreign = record.to_bytes();
    foreign[WATER_SHADING_RECORD_BYTES - 1] = 9;
    assert_eq!(
        expect_err(WaterShadingRecord::decode(&foreign), "foreign abi"),
        WaterShadingError::AbiMismatch {
            expected: prism_world_gpu::WATER_SHADING_ABI_VERSION,
            // Word 7 occupies bytes 28..32, so the reported word is the foreign
            // high byte plus the *lowest* byte of that word (byte 28), not byte 30.
            found: (9 << 24) | (foreign[WATER_SHADING_RECORD_BYTES - 4] as u32),
        }
    );
    let short = &record.to_bytes()[..WATER_SHADING_RECORD_BYTES - 1];
    assert!(matches!(
        expect_err(WaterShadingRecord::decode(short), "short slice"),
        WaterShadingError::ShortSlice { .. }
    ));
}

#[test]
fn a_record_with_a_reserved_or_out_of_range_word_is_refused() {
    let cell = flat_record(1_000, WATER_SHADING_SIDES);
    let record = WaterShadingRecord::new(attributes(&cell));
    let mut dirty = record;
    dirty.reserved_1 = 1;
    assert_eq!(
        expect_err(dirty.validate(), "reserved word"),
        WaterShadingError::ReservedWordNotZero { word: 1 }
    );
    // Word 5 (`flags`) is the record's own edge mask, not a reserved word: a bit
    // outside `WATER_SHADING_RECORD_FLAGS` is a mask error, and `validate` checks
    // masks before it checks the reserved word in word 6.
    let mut flagged = record;
    flagged.flags = WATER_SHADING_RECORD_FLAGS + 1;
    assert_eq!(
        expect_err(flagged.validate(), "flags out of range"),
        WaterShadingError::SideMaskOutOfRange {
            mask: WATER_SHADING_RECORD_FLAGS + 1,
        }
    );
    let mut wild = record;
    wild.normal_y_q16 = WATER_SHADING_Q16_ONE + 1;
    assert_eq!(
        expect_err(wild.validate(), "a normal component above 1.0"),
        WaterShadingError::DirectionOutOfDomain {
            component: WATER_SHADING_Q16_ONE + 1,
        }
    );
    assert_eq!(WATER_SHADING_CELL_RECORD_BYTES, 40);
}

// ---------------------------------------------------------------------------
// Budget and field construction.
// ---------------------------------------------------------------------------

#[test]
fn the_plan_prices_four_vertices_seventy_two_bytes_and_thirty_three_work() {
    let plan = WaterShadingPlan::count(5).expect("a small plan");
    assert_eq!(plan.cells, 5);
    assert_eq!(plan.vertices, 5 * WATER_SHADING_VERTICES_PER_CELL);
    assert_eq!(plan.vertices, 20);
    assert_eq!(plan.bytes, 360, "five cells of 40 + 32 bytes");
    assert_eq!(plan.work, 5 * WATER_SHADING_WORK_PER_CELL);
}

#[test]
fn each_budget_dimension_refuses_one_unit_short() {
    let plan = WaterShadingPlan::count(5).expect("a small plan");
    let exact = WaterShadingBudget::try_new(plan.cells, plan.vertices, plan.bytes, plan.work)
        .expect("all dimensions positive");
    exact.admit(&plan).expect("the exact plan is admitted");
    let dimensions = [
        ("max_cells", plan.cells),
        ("max_vertices", plan.vertices),
        ("max_bytes", plan.bytes),
        ("max_work", plan.work),
    ];
    for (index, (dimension, required)) in dimensions.into_iter().enumerate() {
        let mut fields = [plan.cells, plan.vertices, plan.bytes, plan.work];
        fields[index] = required - 1;
        let budget = WaterShadingBudget::try_new(fields[0], fields[1], fields[2], fields[3])
            .expect("one unit less is still positive");
        assert_eq!(
            expect_err(budget.admit(&plan), dimension),
            WaterShadingError::BudgetExceeded {
                dimension,
                required,
                limit: required - 1,
            }
        );
    }
}

#[test]
fn a_zero_budget_dimension_is_degenerate() {
    let dimensions = ["max_cells", "max_vertices", "max_bytes", "max_work"];
    for (index, dimension) in dimensions.into_iter().enumerate() {
        let mut fields = [4_u64; 4];
        fields[index] = 0;
        assert_eq!(
            expect_err(
                WaterShadingBudget::try_new(fields[0], fields[1], fields[2], fields[3]),
                dimension
            ),
            WaterShadingError::DegenerateBudget { dimension }
        );
    }
    WaterShadingBudget::unlimited()
        .admit(&WaterShadingPlan::count(1 << 12).expect("a large plan"))
        .expect("the unlimited budget admits everything");
}

/// A wet sample at `(x, z)` with an explicit elevation.
fn sample(x: i32, z: i32, elevation: i32) -> WaterCellSample {
    WaterCellSample::new(WaterCellCoord::new(x, z), elevation, 500, 0, 1_000, 0)
}

/// Two reaches of two cells plus one isolated pond: 5 cells.
///
/// The elevations are small on purpose: [`WaterSurfaceProfile::baseline`] renders
/// one elevation unit as 500 mm, and the shading domain admits at most
/// [`WATER_SHADING_MAX_NEIGHBOUR_DELTA_MM`] (8192 mm, i.e. 16 units) per side, so a
/// fixture in the tens of units would be refused before it tested anything about
/// neighbour presence. The levels here are 0 / 500 / 500 / 1000 mm.
fn world() -> WaterSurfaceWorld {
    WaterSurfaceWorld::new()
        .with_reach(vec![WaterCellCoord::new(0, 0), WaterCellCoord::new(1, 0)])
        .with_reach(vec![WaterCellCoord::new(0, 1), WaterCellCoord::new(1, 1)])
        .with_pond(WaterCellCoord::new(4, 4))
        .with_sample(sample(0, 0, 0))
        .with_sample(sample(1, 0, 1))
        .with_sample(sample(0, 1, 1))
        .with_sample(sample(1, 1, 2))
        .with_sample(sample(4, 4, 0))
}

/// The fixture mesh over `world`.
fn mesh_of(world: &WaterSurfaceWorld) -> WaterSurfaceMesh {
    WaterSurfaceMesh::build(
        world,
        &WaterSurfaceProfile::baseline(),
        &WaterSurfaceBudget::unlimited(),
    )
    .expect("the fixture is inside every admitted domain")
}

/// The fixture mesh over [`world`].
fn mesh() -> WaterSurfaceMesh {
    mesh_of(&world())
}

#[test]
fn the_field_follows_the_mesh_order_and_reports_neighbour_presence() {
    let mesh = mesh();
    let field = WaterShadingField::build(
        &mesh,
        WATER_SURFACE_CELL_EDGE_MM,
        up(),
        WATER_SHADING_DEFAULT_F0_Q16,
        &WaterShadingBudget::unlimited(),
    )
    .expect("the fixture is inside every admitted domain");
    assert_eq!(field.cells().len(), mesh.records().len());
    assert_eq!(
        field.plan(),
        WaterShadingPlan::count(mesh.records().len()).expect("a small plan")
    );
    for ((cell, record), attributes) in field
        .cells()
        .iter()
        .zip(mesh.records())
        .zip(field.attributes())
    {
        assert_eq!(cell.x, record.x);
        assert_eq!(cell.z, record.z);
        assert_eq!(cell.centre_mm, record.level_mm);
        assert_eq!(attributes.flags, cell.edge_mask());
    }
    // The concrete fixture: (0,0) has +x and +z wet, (1,1) has -x and -z wet, and
    // the pond at (4,4) is isolated on all four sides.
    let presence: Vec<u32> = field.cells().iter().map(|cell| cell.presence).collect();
    assert_eq!(
        presence,
        vec![
            WATER_SHADING_SIDE_X_PLUS | WATER_SHADING_SIDE_Z_PLUS,
            WATER_SHADING_SIDE_X_MINUS | WATER_SHADING_SIDE_Z_PLUS,
            WATER_SHADING_SIDE_X_PLUS | WATER_SHADING_SIDE_Z_MINUS,
            WATER_SHADING_SIDE_X_MINUS | WATER_SHADING_SIDE_Z_MINUS,
            0,
        ],
        "the fixture's neighbour mask follows the lattice, not the record order"
    );
    assert_eq!(
        field.cells_bytes().len(),
        mesh.records().len() * WATER_SHADING_CELL_RECORD_BYTES
    );
    assert_eq!(
        field.attributes_bytes().len(),
        mesh.records().len() * WATER_SHADING_RECORD_BYTES
    );
}

#[test]
fn two_fields_of_one_mesh_are_byte_identical() {
    let mesh = mesh();
    let first = WaterShadingField::build(
        &mesh,
        WATER_SURFACE_CELL_EDGE_MM,
        up(),
        WATER_SHADING_DEFAULT_F0_Q16,
        &WaterShadingBudget::unlimited(),
    )
    .expect("first build");
    let second = WaterShadingField::build(
        &mesh,
        WATER_SURFACE_CELL_EDGE_MM,
        up(),
        WATER_SHADING_DEFAULT_F0_Q16,
        &WaterShadingBudget::unlimited(),
    )
    .expect("second build");
    assert_eq!(first, second);
    assert_eq!(first.cells_bytes(), second.cells_bytes());
    assert_eq!(first.attributes_bytes(), second.attributes_bytes());
}

#[test]
fn a_field_over_budget_is_refused_before_it_allocates() {
    let mesh = mesh();
    let plan = WaterShadingPlan::count(mesh.records().len()).expect("a small plan");
    for (index, dimension) in ["max_cells", "max_vertices", "max_bytes", "max_work"]
        .into_iter()
        .enumerate()
    {
        let mut fields = [plan.cells, plan.vertices, plan.bytes, plan.work];
        fields[index] -= 1;
        let budget = WaterShadingBudget::try_new(fields[0], fields[1], fields[2], fields[3])
            .expect("one unit less is still positive");
        assert_eq!(
            expect_err(
                WaterShadingField::build(
                    &mesh,
                    WATER_SURFACE_CELL_EDGE_MM,
                    up(),
                    WATER_SHADING_DEFAULT_F0_Q16,
                    &budget,
                ),
                dimension
            ) as WaterShadingError,
            WaterShadingError::BudgetExceeded {
                dimension,
                required: [plan.cells, plan.vertices, plan.bytes, plan.work][index],
                limit: [plan.cells, plan.vertices, plan.bytes, plan.work][index] - 1,
            }
        );
    }
}

#[test]
fn a_field_refuses_an_out_of_domain_edge_view_or_reflectance() {
    let mesh = mesh();
    let budget = WaterShadingBudget::unlimited();
    assert_eq!(
        expect_err(
            WaterShadingField::build(&mesh, 1_001, up(), 1_311, &budget),
            "odd cell edge"
        ),
        WaterShadingError::CellMmOutOfDomain { cell_mm: 1_001 }
    );
    assert_eq!(
        expect_err(
            WaterShadingField::build(
                &mesh,
                WATER_SURFACE_CELL_EDGE_MM,
                WaterShadingView::ZERO,
                1_311,
                &budget
            ),
            "zero view"
        ),
        WaterShadingError::ZeroViewDirection
    );
    assert_eq!(
        expect_err(
            WaterShadingField::build(
                &mesh,
                WATER_SURFACE_CELL_EDGE_MM,
                up(),
                WATER_SHADING_Q16_ONE as u32 + 1,
                &budget
            ),
            "f0 above 1.0"
        ),
        WaterShadingError::F0OutOfDomain {
            f0_q16: WATER_SHADING_Q16_ONE as u32 + 1
        }
    );
}

/// The fixture cell edge as a plain `i32`, mirroring the surface profile.
const WATER_SURFACE_CELL_EDGE_MM: i32 = 1_000;
