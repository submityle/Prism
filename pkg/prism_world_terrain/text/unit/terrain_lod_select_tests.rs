//! Unit tests for the terrain tile LOD selection and streaming planner.
//!
//! Every test defends one clause of the contract: the screen-error derivation,
//! the hysteresis band, the 2:1 ladder, the conservativeness of the culling
//! masks, the no-hole invariant, the four budgets, determinism, and the
//! degenerate inputs that must be refused instead of clamped.
//!
//! The assertions are calibrated against the plan itself rather than against
//! memorised levels: a fixture that drifts (a changed conversion constant, a
//! different cell count) still has to satisfy the property, and the printed
//! measurements show what the frame actually cost.

use super::*;
extern crate std;

// --------------------------------------------------------------- fixtures

/// Earth radius in signed millimetres.
const EARTH_RADIUS_MM: i64 = 6_371_000_000;

/// Cells per cube edge used by every fixture.
const CELLS_PER_EDGE: u32 = 8;

/// 1024 pixels per radian in Q16.16.
const PIXELS_PER_RADIAN_Q16: i64 = 65_536 * 1024;

/// 100 pixels of budgeted screen error.
const MAX_SCREEN_ERROR_MP: i64 = 100_000;

/// LOD ceiling of every fixture.
const MAX_LOD: u8 = 6;

/// 400 km above the surface: a shallow view that does not hit the ceiling.
const ALTITUDE_MM: i64 = 400_000_000;

/// 60 degrees of vertical field of view.
const FOV_Y_RAD: f64 = 1.047_197_551_196_597_7;

/// 170 degrees of vertical field of view: the far side of the planet is inside
/// the frustum, so only the horizon mask can remove it.
const WIDE_FOV_Y_RAD: f64 = 2.967_059_796_157_193;

/// A test hook that never runs: every fixture here is built from literals, so a
/// construction failure means the test itself is wrong.
fn unreachable_fixture() -> ! {
    panic!("fixture could not be built");
}

fn config_with(max_error_mp: i64) -> TerrainLodSelectConfig {
    match TerrainLodSelectConfig::new(
        EARTH_RADIUS_MM,
        LOD_SELECT_FACE_COUNT,
        CELLS_PER_EDGE,
        max_error_mp,
        PIXELS_PER_RADIAN_Q16,
        MAX_LOD,
    ) {
        Ok(config) => config,
        Err(_) => unreachable_fixture(),
    }
}

fn budget() -> LodSelectBudget {
    LodSelectBudget::new(4_096, 8_192, 4_096, 80_000_000)
}

fn camera_at(altitude_mm: i64, fov_y_rad: f64) -> LodSelectCamera {
    let eye: [i64; 3] = [0, 0, EARTH_RADIUS_MM + altitude_mm];
    let frustum = match LodSelectFrustum::from_perspective(
        eye,
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
        fov_y_rad,
        16.0 / 9.0,
        1_000_000,
        40_000_000_000,
    ) {
        Ok(frustum) => frustum,
        Err(_) => unreachable_fixture(),
    };
    match LodSelectCamera::new(eye, frustum) {
        Ok(camera) => camera,
        Err(_) => unreachable_fixture(),
    }
}

fn request_at(altitude_mm: i64, fov_y_rad: f64, max_error_mp: i64) -> LodSelectRequest {
    LodSelectRequest::new(
        config_with(max_error_mp),
        camera_at(altitude_mm, fov_y_rad),
        budget(),
    )
}

fn base_request() -> LodSelectRequest {
    request_at(ALTITUDE_MM, FOV_Y_RAD, MAX_SCREEN_ERROR_MP)
}

fn plan_of(request: &LodSelectRequest, ledger: &TerrainLodLedger) -> TerrainLodPlan {
    match select_terrain_lod(request, ledger) {
        Ok(plan) => plan,
        Err(_) => unreachable_fixture(),
    }
}

fn refused(request: &LodSelectRequest, ledger: &TerrainLodLedger) -> LodSelectError {
    match select_terrain_lod(request, ledger) {
        Err(error) => error,
        Ok(_) => unreachable_fixture(),
    }
}

/// Drives the planner and its ledger to a fixed point, the way a streaming
/// runtime would: plan, apply the accepted transfer, plan again.
fn settle(
    request: &LodSelectRequest,
    ledger: TerrainLodLedger,
) -> (TerrainLodPlan, TerrainLodLedger) {
    let mut ledger = ledger;
    let mut plan = plan_of(request, &ledger);
    for _ in 0..24 {
        // Every accepted plan is applied, including one that transfers nothing:
        // a frame whose rails are already resident still changes what is drawn.
        match ledger.apply(&plan, request) {
            Ok(_) => {}
            Err(_) => unreachable_fixture(),
        }
        let next = plan_of(request, &ledger);
        if next.loads().is_empty()
            && next.target_tiles() == plan.target_tiles()
            && next.frame_tiles() == plan.frame_tiles()
        {
            return (next, ledger);
        }
        plan = next;
    }
    unreachable_fixture()
}

/// A signed-millimetre point on a face patch, used as "the surface the camera is
/// looking at".
fn point_on_face(face: CubeFace, u: f32, v: f32, radius_mm: i64) -> [i64; 3] {
    let face_uv = match FaceUv::new(face, u, v) {
        Ok(value) => value,
        Err(_) => unreachable_fixture(),
    };
    let components = face_uv_to_direction(face_uv).components();
    let radius = radius_mm as f64;
    [
        (f64::from(components[0]) * radius) as i64,
        (f64::from(components[1]) * radius) as i64,
        (f64::from(components[2]) * radius) as i64,
    ]
}

/// The single frame tile whose conservative box contains `point`.
fn contains_point(tile: TileKey, point: [i64; 3]) -> bool {
    let bounds = tile_bounds_mm(tile, EARTH_RADIUS_MM);
    let low = bounds.min();
    let high = bounds.max();
    (0..3).all(|axis| point[axis] >= low[axis] && point[axis] <= high[axis])
}

fn tile_at(plan: &TerrainLodPlan, point: [i64; 3]) -> Option<PlannedTerrainTile> {
    let mut found: Option<PlannedTerrainTile> = None;
    for planned in plan.frame_tiles() {
        if !contains_point(planned.tile(), point) {
            continue;
        }
        assert!(
            found.is_none(),
            "two frame tiles claim the same point: {:?} and {:?}",
            found.map(|planned| planned.tile()),
            planned.tile()
        );
        found = Some(*planned);
    }
    found
}

fn sub_camera_point() -> [i64; 3] {
    // Off the face centre on purpose: `u = 0` and `v = 0` are tile corners for
    // every level above zero, which would make "the tile under the camera"
    // ambiguous.
    point_on_face(CubeFace::PositiveZ, 0.05, 0.05, EARTH_RADIUS_MM)
}

// ------------------------------------------------------ error model (1)

#[test]
fn geometric_error_halves_with_every_level() {
    let config = config_with(MAX_SCREEN_ERROR_MP);
    let mut previous: Option<i64> = None;
    for level in 0..=MAX_LOD {
        let error = match config.geometric_error_um(level) {
            Ok(error) => error,
            Err(_) => unreachable_fixture(),
        };
        assert!(error > 0, "level {level} has no geometric error");
        if let Some(coarser) = previous {
            // The quotient is an integer ceiling, so the halving is exact up to
            // the discarded remainder: never more than one micrometre away.
            assert!(
                coarser >= 2 * error - 1 && coarser <= 2 * error,
                "level {} is not the halving of level {}: {} vs {}",
                level - 1,
                level,
                coarser,
                error
            );
        }
        previous = Some(error);
    }
    std::println!(
        "geometric error: level 0 = {} um, level {} = {} um",
        config
            .geometric_error_um(0)
            .unwrap_or_else(|_| unreachable_fixture()),
        MAX_LOD,
        config
            .geometric_error_um(MAX_LOD)
            .unwrap_or_else(|_| unreachable_fixture())
    );
}

#[test]
fn screen_error_rounds_up_and_never_hides_a_pixel() {
    let error_of = |geometric_error_um: i64, distance_um: i64| match screen_error_milli_pixels_ceil(
        geometric_error_um,
        LOD_SELECT_PIXELS_PER_RADIAN_Q16,
        distance_um,
    ) {
        Ok(value) => value,
        Err(_) => unreachable_fixture(),
    };
    // 1 mm of geometry, one pixel per radian, seen from 1 m: one milli-pixel.
    assert_eq!(error_of(1_000, 1_000_000), 1);
    // Half a milli-pixel still reports one: the ceiling never rounds an error
    // down, because an underestimated error is a seam that is never requested.
    assert_eq!(error_of(1_000, 2_000_000), 1);
    assert_eq!(error_of(1_000, 3_000_000), 1);
    // Twice the geometry is twice the error, four times is four.
    assert_eq!(error_of(2_000, 1_000_000), 2);
    assert_eq!(error_of(4_000, 1_000_000), 4);
    // An exact zero is not reachable: any positive error at any distance reports
    // at least one milli-pixel.
    assert_eq!(error_of(1, 1_000_000_000_000), 1);
    // Debris in the inputs is refused instead of folded into a zero.
    for (geometric_error_um, distance_um) in [(0_i64, 1_000_000_i64), (1, 0), (-1, 1_000_000)] {
        match screen_error_milli_pixels_ceil(
            geometric_error_um,
            LOD_SELECT_PIXELS_PER_RADIAN_Q16,
            distance_um,
        ) {
            Err(LodSelectError::NonFinite) => {}
            _ => unreachable_fixture(),
        }
    }
}

#[test]
fn the_level_under_the_camera_sits_on_the_threshold() {
    let request = base_request();
    let (plan, _) = settle(&request, TerrainLodLedger::with_displayed_roots());
    let config = request.config();
    let planned = match tile_at(&plan, sub_camera_point()) {
        Some(planned) => planned,
        None => unreachable_fixture(),
    };
    let level = planned.tile().level();
    assert!(level > 0, "the fixture must refine at least once");
    assert!(
        level < MAX_LOD,
        "the fixture must not be pinned at the ceiling"
    );
    let error = planned.screen_error_milli_px();
    assert!(
        error <= config.max_screen_error_milli_px(),
        "level {level} reports {error} over the {} budget",
        config.max_screen_error_milli_px()
    );
    // Coarsening by one level doubles the error, and the planner stops as soon
    // as the error fits, so the accepted level keeps more than half the budget.
    assert!(
        error * 2 > config.max_screen_error_milli_px(),
        "level {level} could have been coarser: {error} milli-pixels is not tight"
    );
    std::println!(
        "sub-camera tile {:?} at level {} reports {} of {} budgeted milli-pixels",
        planned.tile(),
        level,
        error,
        config.max_screen_error_milli_px()
    );
}

#[test]
fn one_milli_pixel_over_the_threshold_asks_for_one_level_finer() {
    let request = base_request();
    let (plan, ledger) = settle(&request, TerrainLodLedger::with_displayed_roots());
    let planned = match tile_at(&plan, sub_camera_point()) {
        Some(planned) => planned,
        None => unreachable_fixture(),
    };
    let level = planned.tile().level();
    let error = planned.screen_error_milli_px();
    assert!(error >= 2);
    // Exactly at the threshold is accepted (asserted above); one milli-pixel
    // less is not, and the very next level is what the model asks for.
    let tighter = request_at(ALTITUDE_MM, FOV_Y_RAD, error - 1);
    let refined = plan_of(&tighter, &ledger);
    let held = match tile_at(&refined, sub_camera_point()) {
        Some(held) => held,
        None => unreachable_fixture(),
    };
    assert_eq!(
        held.tile(),
        planned.tile(),
        "still drawing the resident level"
    );
    assert_eq!(held.display_level(), Some(level));
    assert_eq!(held.candidate_level(), level + 1);
    assert_eq!(held.disposition(), TileDisposition::HeldCoarser);
    // Only the quadrant that crosses the threshold is refined, so the request to
    // look for is the target tile at the next level that covers the camera, not
    // all four children.
    let finer = match refined
        .target_tiles()
        .iter()
        .find(|tile| tile.level() == level + 1 && contains_point(**tile, sub_camera_point()))
    {
        Some(tile) => *tile,
        None => unreachable_fixture(),
    };
    assert!(
        refined.loads().contains(&finer),
        "the tile {:?} that makes level {} drawable is not requested",
        finer,
        level + 1
    );
}

// -------------------------------------------------------- hysteresis (2)

#[test]
fn hysteresis_holds_the_display_across_nine_reversals() {
    let request = base_request();
    let (settled, mut ledger) = settle(&request, TerrainLodLedger::with_displayed_roots());
    let point = sub_camera_point();
    let settled_level = match tile_at(&settled, point) {
        Some(planned) => planned.tile().level(),
        None => unreachable_fixture(),
    };
    // Inward by 5 percent: the error grows by 5.3 percent, well inside the
    // 12.5 percent band, so no level may move in either direction.
    let inward = ALTITUDE_MM - 20_000_000;
    let mut switches = 0_u32;
    for step in 0..18 {
        let altitude = if step % 2 == 0 { inward } else { ALTITUDE_MM };
        let request = request_at(altitude, FOV_Y_RAD, MAX_SCREEN_ERROR_MP);
        let plan = plan_of(&request, &ledger);
        switches += plan.stats().transitions();
        let planned = match tile_at(&plan, point) {
            Some(planned) => planned,
            None => unreachable_fixture(),
        };
        assert_eq!(
            planned.tile().level(),
            settled_level,
            "the level moved at step {step}"
        );
        assert_eq!(planned.disposition(), TileDisposition::Displayed);
        match ledger.apply(&plan, &request) {
            Ok(_) => {}
            Err(_) => unreachable_fixture(),
        }
    }
    std::println!("9 reversals of 20 km: {switches} level switches");
    assert_eq!(switches, 0, "the band has to absorb the jitter");
}

#[test]
fn a_pull_in_outside_the_band_reaches_the_target_level() {
    // Settle from 1600 km, where the model wants about level 3, then dive to
    // 400 km, which wants two levels finer: far enough outside the band that the
    // display has to move, close enough that the target stays under `max_lod`.
    let far = request_at(1_600_000_000, FOV_Y_RAD, MAX_SCREEN_ERROR_MP);
    let (settled, mut ledger) = settle(&far, TerrainLodLedger::with_displayed_roots());
    let point = sub_camera_point();
    let settled_level = match tile_at(&settled, point) {
        Some(planned) => planned.tile().level(),
        None => unreachable_fixture(),
    };
    let close = request_at(ALTITUDE_MM, FOV_Y_RAD, MAX_SCREEN_ERROR_MP);
    let target_level = settled_level + 2;
    assert!(target_level <= MAX_LOD);

    let mut plan = plan_of(&close, &ledger);
    let mut planned = match tile_at(&plan, point) {
        Some(planned) => planned,
        None => unreachable_fixture(),
    };
    assert_eq!(
        planned.tile().level(),
        settled_level,
        "no level is resident yet"
    );
    assert_eq!(planned.candidate_level(), target_level);
    assert_eq!(planned.disposition(), TileDisposition::HeldCoarser);
    // The climb needs the next rung: a tile one level finer inside the drawn
    // tile has to be in flight, and the target that pulls the level up with it.
    assert!(
        plan.loads()
            .iter()
            .any(|load| load.level() == planned.tile().level() + 1
                && tile_contains(planned.tile(), *load)),
        "no ladder rung inside {:?} is requested",
        planned.tile()
    );
    assert!(
        plan.loads()
            .iter()
            .any(|load| load.level() == target_level && contains_point(*load, point)),
        "the target tile that ends the climb is not requested"
    );

    // The drawn level follows residency, not the planner's wish: it may only
    // reach the target once the rail that carries it is resident, and it never
    // overshoots the level the error model allows.
    let mut plans = 0_u8;
    let mut drawn = settled_level;
    for _ in 0..4 {
        match ledger.apply(&plan, &close) {
            Ok(_) => {}
            Err(_) => unreachable_fixture(),
        }
        plan = plan_of(&close, &ledger);
        planned = match tile_at(&plan, point) {
            Some(planned) => planned,
            None => unreachable_fixture(),
        };
        assert_eq!(planned.candidate_level(), target_level);
        plans += 1;
        assert!(
            planned.tile().level() >= drawn,
            "the drawn level fell back from {drawn} to {} during a pull in",
            planned.tile().level()
        );
        assert!(
            planned.tile().level() <= target_level,
            "the frame drew finer than the error model allows"
        );
        if planned.tile().level() < target_level {
            assert_eq!(planned.disposition(), TileDisposition::HeldCoarser);
        }
        drawn = planned.tile().level();
        if drawn == target_level {
            break;
        }
    }
    assert_eq!(planned.tile().level(), target_level);
    std::println!("climb: level {settled_level} -> {target_level} in {plans} plans");
}

// --------------------------------------------------- 2:1 ladder (3)

#[test]
fn the_frame_keeps_the_two_to_one_ladder_with_a_bounded_pass_count() {
    let request = base_request();
    let (plan, ledger) = settle(&request, TerrainLodLedger::with_displayed_roots());
    assert!(verify_two_to_one(plan.target_tiles()).is_ok());
    assert!(
        verify_two_to_one(&plan.displayed_tiles()).is_ok(),
        "a settled frame draws the target, so it inherits the ladder"
    );
    let passes = plan.stats().constraint_passes();
    assert!(
        passes <= u32::from(MAX_LOD) + 1,
        "the refinement loop reported {passes} passes"
    );
    match plan.verify(&request, &ledger) {
        Ok(()) => {}
        Err(_) => unreachable_fixture(),
    }
    std::println!(
        "settled frame: {} targets, {} drawn, {} refinement passes, {} splits",
        plan.target_tiles().len(),
        plan.frame_tiles().len(),
        passes,
        plan.stats().constraint_splits()
    );
}

#[test]
fn the_minimal_two_to_one_counterexample_is_refused() {
    // Level 1 tile (0, 1) is 16 cells wide, so its east neighbour is (1, 1) and a
    // level 3 tile (4, 4) touches that same edge from one level further out.
    let coarse = match TileKey::new(CubeFace::PositiveZ, 1, 0, 1) {
        Ok(tile) => tile,
        Err(_) => unreachable_fixture(),
    };
    let neighbour = match TileKey::new(CubeFace::PositiveZ, 1, 1, 1) {
        Ok(tile) => tile,
        Err(_) => unreachable_fixture(),
    };
    let fine = match TileKey::new(CubeFace::PositiveZ, 3, 4, 4) {
        Ok(tile) => tile,
        Err(_) => unreachable_fixture(),
    };
    assert_eq!(tiles_adjacent(coarse, neighbour), Some(TileEdge::East));
    assert_eq!(tiles_adjacent(coarse, fine), Some(TileEdge::East));
    assert!(verify_two_to_one(&[coarse, neighbour]).is_ok());
    match verify_two_to_one(&[coarse, fine]) {
        Err(LodSelectError::ConstraintViolation {
            coarse: reported_coarse,
            fine: reported_fine,
        }) => {
            assert_eq!(reported_coarse, coarse);
            assert_eq!(reported_fine, fine);
        }
        _ => unreachable_fixture(),
    }
    // The same pair one level apart is legal: that is the ladder rail itself.
    let legal = match TileKey::new(CubeFace::PositiveZ, 2, 2, 2) {
        Ok(tile) => tile,
        Err(_) => unreachable_fixture(),
    };
    assert_eq!(tiles_adjacent(coarse, legal), Some(TileEdge::East));
    assert!(verify_two_to_one(&[coarse, legal]).is_ok());
}

#[test]
fn adjacency_refuses_containment_and_corner_contact() {
    let parent = TileKey::root(CubeFace::NegativeX);
    let child = match TileKey::new(CubeFace::NegativeX, 1, 0, 0) {
        Ok(tile) => tile,
        Err(_) => unreachable_fixture(),
    };
    assert!(tile_contains(parent, child));
    assert_eq!(
        tiles_adjacent(parent, child),
        None,
        "containment is not a seam"
    );
    assert_eq!(tiles_adjacent(child, child), None);
    // Corner contact stitches no row, so it is not a seam either.
    let corner = match TileKey::new(CubeFace::NegativeX, 1, 1, 1) {
        Ok(tile) => tile,
        Err(_) => unreachable_fixture(),
    };
    assert_eq!(tiles_adjacent(child, corner), None);
    let east = child.neighbor(TileEdge::East);
    assert_eq!(tiles_adjacent(child, east), Some(TileEdge::East));
    assert_eq!(tiles_adjacent(east, child), Some(TileEdge::West));
}

// --------------------------------------------------------- culling (4)

#[test]
fn the_frustum_keeps_every_box_that_still_touches_its_inside() {
    // Five planes that pass everything, and one plane at x = 1000 mm.
    let mut planes = [[0.0_f64; 4]; 6];
    for plane in planes.iter_mut().take(5) {
        *plane = [0.0, 0.0, 1.0, 1_000_000_000.0];
    }
    planes[5] = [1.0, 0.0, 0.0, -1_000.0];
    let frustum = match LodSelectFrustum::from_half_spaces(planes) {
        Ok(frustum) => frustum,
        Err(_) => unreachable_fixture(),
    };
    // Straddling the plane: the near half is inside, so it is kept.
    assert!(!frustum.culls(&TileBoundsMm::new([900, 0, 0], [1_100, 0, 0]), 0.0));
    // Entirely outside: culled.
    assert!(frustum.culls(&TileBoundsMm::new([-5_000, 0, 0], [-2_000, 0, 0]), 0.0));
    // Touching the plane from the inside: kept, with no slack at all.
    assert!(!frustum.culls(&TileBoundsMm::new([1_000, 0, 0], [2_000, 0, 0]), 0.0));
    // One millimetre short of the plane: culled without slack, kept with it.
    let short = TileBoundsMm::new([-1_000, 0, 0], [999, 0, 0]);
    assert!(frustum.culls(&short, 0.0));
    assert!(!frustum.culls(&short, 2.0));
}

#[test]
fn culling_never_drops_a_tile_the_camera_is_looking_at() {
    let request = base_request();
    let plan = plan_of(&request, &TerrainLodLedger::with_displayed_roots());
    // The sub-camera patch is visible, so something has to cover it.
    assert!(tile_at(&plan, sub_camera_point()).is_some());
    // The four side faces are more than 30 degrees off the view axis, so the
    // 60 degree frustum cannot contain them; the far face is culled by the
    // horizon instead, which the wide-view test covers.
    for face in [
        CubeFace::PositiveX,
        CubeFace::NegativeX,
        CubeFace::PositiveY,
        CubeFace::NegativeY,
    ] {
        let root = TileKey::root(face);
        assert!(
            !plan
                .frame_tiles()
                .iter()
                .any(|planned| planned.tile() == root),
            "the {face:?} root is 90 degrees off axis and must not be drawn"
        );
    }
    assert!(plan.stats().culled_frustum() > 0);
    std::println!(
        "narrow view: {} of {} visited tiles culled by the frustum, {} by the horizon",
        plan.stats().culled_frustum(),
        plan.stats().visited_tiles(),
        plan.stats().culled_horizon()
    );
}

#[test]
fn the_horizon_mask_removes_the_far_side_and_keeps_the_near_one() {
    let (settled, ledger) = settle(&base_request(), TerrainLodLedger::with_displayed_roots());
    assert!(!settled.target_tiles().is_empty());
    // A 170 degree view puts the antipode inside the frustum, so only the
    // horizon mask can remove it.
    let wide = request_at(ALTITUDE_MM, WIDE_FOV_Y_RAD, MAX_SCREEN_ERROR_MP);
    let plan = plan_of(&wide, &ledger);
    assert!(
        plan.stats().culled_horizon() > 0,
        "the far side is below the horizon"
    );
    // Nothing behind the horizon is refined: the far face is kept only as its
    // coarsest cover, which is exactly the "draw more rather than less" answer.
    for tile in plan.target_tiles() {
        if tile.face() == CubeFace::NegativeZ {
            assert_eq!(tile.level(), 0, "a tile below the horizon was refined");
        }
    }
    assert!(
        plan.target_tiles()
            .iter()
            .filter(|tile| tile.face() == CubeFace::PositiveZ)
            .any(|tile| tile.level() > 0),
        "the near side is still refined"
    );
    assert!(tile_at(&plan, sub_camera_point()).is_some());
}

#[test]
fn a_broken_rail_is_refused_instead_of_drawn_as_a_seam() {
    let (settled, mut ledger) = settle(&base_request(), TerrainLodLedger::with_displayed_roots());
    assert!(
        settled.pending_seams().is_empty(),
        "a settled frame stitches cleanly"
    );
    // A frame may only carry a two level boundary while the rung between the two
    // levels is still in flight. Pull that rung out of the ledger and nothing can
    // explain the gap any more, so the plan is refused while the last good frame
    // stays on screen: `dc_lod_transition.rs` never sees an unsupported pair.
    let victim = match settled
        .target_tiles()
        .iter()
        .find(|tile| tile.level() == 5 && contains_point(**tile, sub_camera_point()))
    {
        Some(tile) => *tile,
        None => unreachable_fixture(),
    };
    let parent = match victim.parent() {
        Some(parent) => parent,
        None => unreachable_fixture(),
    };
    ledger.set_displayed(victim, false);
    assert!(ledger.remove(victim), "the fine tile is resident");
    assert!(ledger.remove(parent), "the ladder rung is resident");
    let request = base_request();
    match select_terrain_lod(&request, &ledger) {
        Ok(plan) => {
            // Acceptable only if the frame really is stitched: a reported seam
            // has to be explained by a request that is in flight.
            for seam in plan.pending_seams() {
                assert!(seam.delta() > u8::from(LOD_SELECT_MAX_NEIGHBOR_DELTA));
                assert!(tiles_adjacent(seam.coarse(), seam.fine()).is_some());
                assert!(
                    plan.loads()
                        .iter()
                        .any(|load| tile_contains(seam.coarse(), *load) || *load == seam.coarse()),
                    "an unexplained seam was drawn"
                );
            }
        }
        Err(LodSelectError::ConstraintViolation { coarse, fine }) => {
            let (coarse, fine) = if coarse.level() <= fine.level() {
                (coarse, fine)
            } else {
                (fine, coarse)
            };
            assert_eq!(
                fine.level() - coarse.level(),
                2,
                "the refused pair is a two level step"
            );
            assert!(
                tile_contains(coarse, victim),
                "the gap is above the evicted tile"
            );
            assert!(tiles_adjacent(coarse, fine).is_some());
        }
        Err(_) => unreachable_fixture(),
    }
}

#[test]
fn the_frame_is_a_partition_of_the_target_without_holes() {
    let request = base_request();
    let (plan, _) = settle(&request, TerrainLodLedger::with_displayed_roots());
    let frame = plan.frame_tiles();
    for (index, left) in frame.iter().enumerate() {
        for right in &frame[index + 1..] {
            assert!(
                !tile_contains(left.tile(), right.tile())
                    && !tile_contains(right.tile(), left.tile()),
                "{:?} and {:?} overlap",
                left.tile(),
                right.tile()
            );
        }
    }
    for target in plan.target_tiles() {
        let covering = frame
            .iter()
            .filter(|planned| tile_contains(planned.tile(), *target))
            .count();
        assert_eq!(covering, 1, "target {target:?} is covered {covering} times");
    }
    // Every displayed tile is resident, and every target is either drawn or
    // requested: no region is left neither drawn nor asked for.
    let displayed = plan.displayed_tiles();
    for target in plan.target_tiles() {
        let drawn = displayed.iter().any(|tile| tile_contains(*tile, *target));
        let requested = plan
            .loads()
            .iter()
            .any(|load| tile_contains(*load, *target));
        assert!(
            drawn || requested,
            "target {target:?} is neither drawn nor requested"
        );
    }
}

#[test]
fn a_cold_start_draws_the_coarsest_cover_and_requests_the_chain() {
    let request = base_request();
    let ledger = TerrainLodLedger::with_displayed_roots();
    let plan = plan_of(&request, &ledger);
    assert!(!plan.loads().is_empty());
    assert!(
        plan.unloads().is_empty(),
        "nothing is resident that the frame rejects"
    );
    assert!(plan.stats().coverage_merges() > 0);
    for planned in plan.frame_tiles() {
        assert_eq!(
            planned.display_level(),
            Some(0),
            "only the roots are resident"
        );
        assert!(planned.tile().level() == 0, "nothing finer is resident yet");
        assert!(ledger.is_resident(planned.tile()));
    }
    // The face under the camera wants a finer level than its root, so at least
    // one drawn tile is held coarser than its candidate.
    assert!(
        plan.frame_tiles()
            .iter()
            .any(|planned| planned.disposition() == TileDisposition::HeldCoarser),
        "the face under the camera must ask for detail"
    );
    assert!(
        plan.displayed_tiles()
            .iter()
            .any(|tile| tile.face() == CubeFace::PositiveZ),
        "the face under the camera must be drawn"
    );
    std::println!(
        "cold start: {} drawn, {} resident after, {} loads, {} work units",
        plan.frame_tiles().len(),
        ledger.len(),
        plan.loads().len(),
        plan.stats().work_units()
    );
}

#[test]
fn requests_are_sorted_unique_and_land_on_the_correct_side() {
    let request = base_request();
    let ledger = TerrainLodLedger::with_displayed_roots();
    let plan = plan_of(&request, &ledger);
    assert!(plan.loads().windows(2).all(|pair| pair[0] < pair[1]));
    assert!(plan.unloads().windows(2).all(|pair| pair[0] < pair[1]));
    let displayed = plan.displayed_tiles();
    for load in plan.loads() {
        assert!(
            !ledger.is_resident(*load),
            "a load must not be resident already"
        );
        assert!(!plan.unloads().contains(load));
    }
    for unload in plan.unloads() {
        assert!(ledger.is_resident(*unload), "an unload must be resident");
        assert!(!displayed.contains(unload), "an unload must not be drawn");
        assert!(!plan.loads().contains(unload));
        assert!(
            !plan
                .target_tiles()
                .iter()
                .any(|target| tile_contains(*target, *unload)),
            "an unload must not sit inside a wanted region"
        );
    }
}

#[test]
fn applying_every_request_converges_to_the_target() {
    let request = base_request();
    let (plan, ledger) = settle(&request, TerrainLodLedger::with_displayed_roots());
    assert!(plan.loads().is_empty());
    assert!(plan.unloads().is_empty());
    assert_eq!(plan.stats().transitions(), 0);
    assert_eq!(plan.displayed_tiles().as_slice(), plan.target_tiles());
    assert!(plan.pending_seams().is_empty());
    // And the fixed point is a fixed point: planning again changes nothing.
    let again = plan_of(&request, &ledger);
    assert_eq!(again.fingerprint(), plan.fingerprint());
    std::println!(
        "settled: {} tiles at level {}-{}, {} work units, ledger {:016x}",
        plan.target_tiles().len(),
        plan.target_tiles().first().map_or(0, |tile| tile.level()),
        plan.target_tiles().last().map_or(0, |tile| tile.level()),
        plan.stats().work_units(),
        ledger.fingerprint()
    );
}

// -------------------------------------------------------- budgets (6)

#[test]
fn the_tile_budget_refuses_instead_of_trimming_the_frame() {
    let request = base_request();
    let ledger = TerrainLodLedger::with_displayed_roots();
    let plan = plan_of(&request, &ledger);
    let drawn = plan.frame_tiles().len() as u32;
    assert!(drawn > 1);
    let tight = LodSelectRequest::new(
        request.config(),
        request.camera(),
        budget().with_max_tiles(drawn - 1),
    );
    let before = ledger.fingerprint();
    match refused(&tight, &ledger) {
        LodSelectError::BudgetExceeded {
            dimension,
            required,
            limit,
        } => {
            assert_eq!(dimension, BudgetDimension::Tiles);
            assert_eq!(limit, u64::from(drawn - 1));
            assert!(required > limit);
        }
        _ => unreachable_fixture(),
    }
    assert_eq!(
        ledger.fingerprint(),
        before,
        "a refusal must not touch the ledger"
    );
}

#[test]
fn the_request_budget_refuses_instead_of_dropping_a_transfer() {
    let request = base_request();
    let ledger = TerrainLodLedger::with_displayed_roots();
    let plan = plan_of(&request, &ledger);
    let transfers = (plan.loads().len() + plan.unloads().len()) as u32;
    assert!(transfers > 1);
    let tight = LodSelectRequest::new(
        request.config(),
        request.camera(),
        budget().with_max_requests(transfers - 1),
    );
    let before = ledger.fingerprint();
    match refused(&tight, &ledger) {
        LodSelectError::BudgetExceeded {
            dimension, limit, ..
        } => {
            assert_eq!(dimension, BudgetDimension::Requests);
            assert_eq!(limit, u64::from(transfers - 1));
        }
        _ => unreachable_fixture(),
    }
    assert_eq!(ledger.fingerprint(), before);
}

#[test]
fn the_transition_budget_refuses_instead_of_hiding_a_promotion() {
    // Settle close in, where the fine tiles are resident, then pull back out: the
    // demotion is a transition, and a budget of one less must refuse it instead of
    // freezing the display at the fine level.
    let close = request_at(ALTITUDE_MM / 2, FOV_Y_RAD, MAX_SCREEN_ERROR_MP);
    let (settled, ledger) = settle(&close, TerrainLodLedger::with_displayed_roots());
    assert_eq!(settled.stats().transitions(), 0);
    let out = request_at(ALTITUDE_MM, FOV_Y_RAD, MAX_SCREEN_ERROR_MP);
    let plan = plan_of(&out, &ledger);
    let switches = plan.stats().transitions();
    assert!(switches >= 1, "the pull-out must demote something");
    let tight = LodSelectRequest::new(
        out.config(),
        out.camera(),
        budget().with_max_transitions(switches - 1),
    );
    let before = ledger.fingerprint();
    match refused(&tight, &ledger) {
        LodSelectError::BudgetExceeded {
            dimension, limit, ..
        } => {
            assert_eq!(dimension, BudgetDimension::Transitions);
            assert_eq!(limit, u64::from(switches - 1));
        }
        _ => unreachable_fixture(),
    }
    assert_eq!(ledger.fingerprint(), before);
    std::println!("pull-out demotes {switches} regions in one plan");
}

#[test]
fn the_work_budget_refuses_instead_of_finishing_the_frame() {
    let request = base_request();
    let ledger = TerrainLodLedger::with_displayed_roots();
    let plan = plan_of(&request, &ledger);
    let work = plan.stats().work_units();
    assert!(work > 1);
    let tight = LodSelectRequest::new(
        request.config(),
        request.camera(),
        budget().with_max_work(work - 1),
    );
    let before = ledger.fingerprint();
    match refused(&tight, &ledger) {
        LodSelectError::BudgetExceeded {
            dimension, limit, ..
        } => {
            assert_eq!(dimension, BudgetDimension::Work);
            assert_eq!(limit, work - 1);
        }
        _ => unreachable_fixture(),
    }
    assert_eq!(ledger.fingerprint(), before);
    std::println!("cold frame costs {work} work units");
}

// ------------------------------------------------------ determinism (7)

#[test]
fn two_runs_produce_identical_plans_and_fingerprints() {
    let request = base_request();
    let ledger = TerrainLodLedger::with_displayed_roots();
    let first = plan_of(&request, &ledger);
    let second = plan_of(&request, &ledger);
    assert_eq!(first.fingerprint(), second.fingerprint());
    assert_eq!(first.target_tiles(), second.target_tiles());
    assert_eq!(first.frame_tiles(), second.frame_tiles());
    assert_eq!(first.loads(), second.loads());
    assert_eq!(first.unloads(), second.unloads());
    assert_eq!(first.stats(), second.stats());
    assert_eq!(first.ledger_fingerprint(), ledger.fingerprint());
    assert_eq!(first.config_fingerprint(), request.config().fingerprint());
    // The fingerprint is not degenerate: another camera is another plan.
    let other = plan_of(
        &request_at(ALTITUDE_MM / 2, FOV_Y_RAD, MAX_SCREEN_ERROR_MP),
        &ledger,
    );
    assert_ne!(first.fingerprint(), other.fingerprint());
    std::println!(
        "frame fingerprint {:016x} for {} tiles",
        first.fingerprint(),
        first.frame_tiles().len()
    );
}

// -------------------------------------------- degenerate inputs, caps (3)

#[test]
fn degenerate_configurations_are_refused_not_clamped() {
    let cases: [(i64, u8, u32, i64, i64, u8, LodSelectError); 6] = [
        (
            0,
            LOD_SELECT_FACE_COUNT,
            CELLS_PER_EDGE,
            MAX_SCREEN_ERROR_MP,
            PIXELS_PER_RADIAN_Q16,
            MAX_LOD,
            LodSelectError::RadiusOutOfRange { radius_mm: 0 },
        ),
        (
            EARTH_RADIUS_MM,
            5,
            CELLS_PER_EDGE,
            MAX_SCREEN_ERROR_MP,
            PIXELS_PER_RADIAN_Q16,
            MAX_LOD,
            LodSelectError::UnsupportedFaceCount { faces: 5 },
        ),
        (
            EARTH_RADIUS_MM,
            LOD_SELECT_FACE_COUNT,
            0,
            MAX_SCREEN_ERROR_MP,
            PIXELS_PER_RADIAN_Q16,
            MAX_LOD,
            LodSelectError::CellsPerEdgeOutOfRange { cells: 0 },
        ),
        (
            EARTH_RADIUS_MM,
            LOD_SELECT_FACE_COUNT,
            CELLS_PER_EDGE,
            0,
            PIXELS_PER_RADIAN_Q16,
            MAX_LOD,
            LodSelectError::MaxScreenErrorOutOfRange { milli_px: 0 },
        ),
        (
            EARTH_RADIUS_MM,
            LOD_SELECT_FACE_COUNT,
            CELLS_PER_EDGE,
            MAX_SCREEN_ERROR_MP,
            0,
            MAX_LOD,
            LodSelectError::PixelsPerRadianOutOfRange { q16: 0 },
        ),
        (
            EARTH_RADIUS_MM,
            LOD_SELECT_FACE_COUNT,
            CELLS_PER_EDGE,
            MAX_SCREEN_ERROR_MP,
            PIXELS_PER_RADIAN_Q16,
            MAX_TILE_LEVEL + 1,
            LodSelectError::MaxLodOutOfRange {
                max_lod: MAX_TILE_LEVEL + 1,
            },
        ),
    ];
    for (radius, faces, cells, error, pixels, max_lod, want) in cases {
        match TerrainLodSelectConfig::new(radius, faces, cells, error, pixels, max_lod) {
            Err(error) => assert_eq!(error, want),
            Ok(_) => unreachable_fixture(),
        }
    }
    // A NaN field of view has no pixels-per-radian.
    match TerrainLodSelectConfig::pixels_per_radian_q16_from_fov(1_080, f64::NAN) {
        Err(LodSelectError::NonFinite) => {}
        _ => unreachable_fixture(),
    }
    // A camera with a degenerate axis or an empty field of view is refused.
    let eye: [i64; 3] = [0, 0, EARTH_RADIUS_MM + ALTITUDE_MM];
    for (forward, fov) in [
        ([0.0, 0.0, 0.0], FOV_Y_RAD),
        ([f64::NAN, 0.0, -1.0], FOV_Y_RAD),
        ([0.0, 0.0, -1.0], 0.0),
    ] {
        match LodSelectFrustum::from_perspective(
            eye,
            forward,
            [0.0, 1.0, 0.0],
            fov,
            16.0 / 9.0,
            1_000_000,
            40_000_000_000,
        ) {
            Err(LodSelectError::NonFinite) => {}
            _ => unreachable_fixture(),
        }
    }
}

#[test]
fn a_camera_inside_the_planet_is_refused() {
    let request = request_at(-(EARTH_RADIUS_MM / 2), FOV_Y_RAD, MAX_SCREEN_ERROR_MP);
    let ledger = TerrainLodLedger::with_displayed_roots();
    match refused(&request, &ledger) {
        LodSelectError::CameraInsidePlanet => {}
        _ => unreachable_fixture(),
    }
    assert_eq!(ledger.len(), LOD_SELECT_FACE_COUNT as usize);
}

#[test]
fn a_level_cap_limits_the_target_level() {
    let mut ledger = TerrainLodLedger::with_displayed_roots();
    for face in CubeFace::ALL {
        ledger.set_level_cap(TileKey::root(face), 2);
    }
    let request = base_request();
    let (plan, _) = settle(&request, ledger);
    assert!(!plan.target_tiles().is_empty());
    for target in plan.target_tiles() {
        assert!(target.level() <= 2, "{target:?} ignores the level cap of 2");
    }
    assert!(
        plan.target_tiles().iter().any(|target| target.level() == 2),
        "the cap must be reached, not just obeyed"
    );
    assert!(verify_two_to_one(plan.target_tiles()).is_ok());
    std::println!(
        "capped frame: {} tiles, deepest level {}",
        plan.target_tiles().len(),
        plan.target_tiles()
            .iter()
            .map(|tile| tile.level())
            .max()
            .unwrap_or(0)
    );
}

#[test]
fn a_cap_that_cannot_afford_a_ladder_step_is_refused() {
    let mut ledger = TerrainLodLedger::with_displayed_roots();
    // Capping one face only: its neighbours are five levels deeper, and the
    // ladder may only be closed by refining the capped tile, which the cap
    // forbids. Refusing is the only honest answer.
    let capped = match TileKey::new(CubeFace::PositiveZ, 1, 1, 1) {
        Ok(tile) => tile,
        Err(_) => unreachable_fixture(),
    };
    ledger.set_level_cap(capped, 1);
    match refused(&base_request(), &ledger) {
        LodSelectError::ConstraintViolation { coarse, fine } => {
            assert_eq!(coarse.face(), CubeFace::PositiveZ);
            assert!(
                tile_contains(capped, coarse),
                "the capped subtree is the one refusing"
            );
            assert!(fine.level() > coarse.level() + u8::from(LOD_SELECT_MAX_NEIGHBOR_DELTA));
        }
        _ => unreachable_fixture(),
    }
    // The same cap on every face is satisfiable: the whole ring moves together.
    let mut uniform = TerrainLodLedger::with_displayed_roots();
    for face in CubeFace::ALL {
        uniform.set_level_cap(TileKey::root(face), 1);
    }
    let (plan, _) = settle(&base_request(), uniform);
    assert!(plan.target_tiles().iter().all(|tile| tile.level() <= 1));
}

#[test]
fn measured_reference_frame() {
    // The numbers quoted in `docs/terrain_lod_selection_design_zh.md` come from
    // this frame: earth, 400 km, 60 degree vertical field of view, 1024 pixels
    // per radian, a 100 milli-pixel screen error budget and `max_lod` 6.
    let request = LodSelectRequest::new(
        config_with(MAX_SCREEN_ERROR_MP),
        camera_at(ALTITUDE_MM, FOV_Y_RAD),
        LodSelectBudget::new(100_000, 100_000, 100_000, u64::MAX),
    );
    let ledger = TerrainLodLedger::with_displayed_roots();
    let plan = plan_of(&request, &ledger);
    let stats = plan.stats();
    std::println!(
        "reference: targets {} frame {} loads {} unloads {} seams {} passes {} splits {} frame_splits {} candidates {}",
        plan.target_tiles().len(),
        plan.frame_tiles().len(),
        plan.loads().len(),
        plan.unloads().len(),
        plan.pending_seams().len(),
        stats.constraint_passes(),
        stats.splits(),
        stats.frame_splits(),
        plan.frame_tiles()
            .iter()
            .filter(|planned| planned.disposition() == TileDisposition::HeldCoarser)
            .count()
    );
    std::println!(
        "reference: visited {} culled_frustum {} culled_horizon {} merges {} band_holds {} transitions {} work {}",
        stats.visited_tiles(),
        stats.culled_frustum(),
        stats.culled_horizon(),
        stats.coverage_merges(),
        stats.band_holds(),
        stats.transitions(),
        stats.work_units()
    );
    let receipt = match ledger.clone().apply(&plan, &request) {
        Ok(receipt) => receipt,
        Err(_) => unreachable_fixture(),
    };
    std::println!(
        "reference: apply inserted {} removed {} displayed {} resident {}",
        receipt.inserted(),
        receipt.removed(),
        receipt.displayed(),
        receipt.resident_after()
    );
    assert_eq!(plan.fingerprint(), plan_of(&request, &ledger).fingerprint());
}
