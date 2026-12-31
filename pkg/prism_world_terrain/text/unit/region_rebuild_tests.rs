//! Executable evidence for the region rebuild pipeline of
//! [`rebuild_regions`](crate::rebuild_regions).
//!
//! Every test pins one clause of the orchestrator's contract with a count instead
//! of a claim: an empty invalidation that rebuilds nothing (and is admitted even by
//! all-zero budgets), each of the five lists driving the shipped builder it names,
//! the stage order that refuses to weld pre-edit vertices, the seam deferrals a
//! single-face store legitimately owes, the second run of the same list that finds
//! nothing to do, the six budgets that refuse one short without moving a byte, and
//! a stage failure that reports what is resident and resumes from there.
//!
//! The fixtures are integer for the same reason the edit fixtures are: spacing is
//! one thousand millimetres, the quantization step is ten, and the base field is
//! `100 * (global_x + 2 * global_z)`, so every count below is arithmetic a reader
//! can redo by hand. The main grid is a 2x2 block at level 3 (`9` samples per edge,
//! `8` tiles per face edge); the cross-face weld uses a second tile on a
//! neighbouring cube face, because no single-face store can name one.
//!
//! The stroke is a 1.2 m by 2.2 m rectangle at `[7000, 3000]..[8200, 5200]`, which
//! reaches the shared boundary of `(0,0)` and `(1,0)` at global sample `8`: two
//! tiles, eight bricks (four per tile, the one-brick-layer closure of the layout),
//! and two *interior* seams, one per side of that boundary. Interior seams are the
//! honest outcome for a planar store: the two tiles share the lattice samples, so
//! there is nothing to weld and the seam stage counts them as deferrals rather than
//! pretending to work.
//!
//! The one branch this file cannot reach is the seam stage's cross-face call: a
//! single-face [`HeightfieldEditStore`] can never list a cross-face seam, and
//! [`HeightEditInvalidation`] has no public constructor, so the cross-face branch is
//! covered through its callee `weld_seam_pair`, which is the whole of that branch.

use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::{
    admit_rebuild, face_seam_neighbor, rebuild_regions, BakeLimits, CollisionExportLimits,
    CubeFace, FaceEdge, FaceSeamRow, FaceSeamVertex, HeightEditBrickId, HeightEditBrickLayout,
    HeightEditBrush, HeightEditInvalidation, HeightEditLattice, HeightEditLimits, HeightEditOp,
    HeightEditShape, HeightfieldEditStore, HeightfieldSpec, HeightfieldTile, RebuildDimension,
    RebuildLimits, RebuildStage, RegionRebuildError, RegionRebuildState, StageError, TileEdge,
    TileKey, HEIGHT_EDIT_BRICK_SAMPLES, REGION_REBUILD_STAGES,
};

const FACE: CubeFace = CubeFace::PositiveX;
const LEVEL: u8 = 3;
const SPACING_MM: u32 = 1000;
const SCALE_MM: i64 = 10;
const SPE: u32 = 9;
const SIDE: u32 = 8;

/// The 2x2 block the editing fixture loads.
const LOADED: [(u32, u32); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];

fn lattice() -> HeightEditLattice {
    HeightEditLattice::new(FACE, LEVEL, SPACING_MM, [0, 0], [-1_000_000, 1_000_000])
        .expect("the fixture lattice is valid")
}

fn roomy() -> HeightEditLimits {
    HeightEditLimits::new(1 << 16, 1 << 16, 1 << 24, 1 << 30)
}

fn bake_limits() -> BakeLimits {
    BakeLimits {
        max_samples: 1 << 16,
        max_bytes: 1 << 24,
    }
}

fn spec() -> HeightfieldSpec {
    HeightfieldSpec::new(SPE, SCALE_MM).expect("the fixture spec is valid")
}

/// The integer base field, in millimetres, at a global sample coordinate.
fn base_height(gx: u32, gz: u32) -> i64 {
    100 * (i64::from(gx) + 2 * i64::from(gz))
}

fn tile(tx: u32, ty: u32) -> TileKey {
    TileKey::new(FACE, LEVEL, tx, ty).expect("the fixture coordinates are in range")
}

fn heights_for(tx: u32, ty: u32) -> Vec<i64> {
    // A tile spans `SIDE` cells per edge and therefore `SPE == SIDE + 1` samples.
    let mut heights = Vec::with_capacity((SPE * SPE) as usize);
    for z in 0..SPE {
        for x in 0..SPE {
            heights.push(base_height(tx * SIDE + x, ty * SIDE + z));
        }
    }
    heights
}

fn encoded(heights: &[i64]) -> Vec<i16> {
    heights.iter().map(|mm| (mm / SCALE_MM) as i16).collect()
}

/// A store with the 2x2 block loaded at its base field.
fn loaded_store() -> HeightfieldEditStore {
    let mut store = HeightfieldEditStore::new(lattice(), SCALE_MM).expect("the fixture store");
    for (tx, ty) in LOADED {
        store
            .insert_heights(tile(tx, ty), &heights_for(tx, ty))
            .expect("the fixture heights are valid");
    }
    store
}

/// A state holding the store's snapshots as they were *before* the stroke.
///
/// Installing the pre-edit snapshots first is what makes the "only the listed
/// tiles get rebuilt" assertion meaningful: every tile is resident, so a tile the
/// invalidation does not name can only stay put if the stage really filters.
fn state_for(store: &HeightfieldEditStore) -> RegionRebuildState {
    let mut state = RegionRebuildState::new(lattice(), bake_limits()).expect("the fixture state");
    for (tx, ty) in LOADED {
        let snapshot = store.snapshot(tile(tx, ty)).expect("a loaded tile");
        state
            .install_tile(Arc::clone(snapshot))
            .expect("the snapshot matches the state's lattice");
    }
    state
}

fn stroke_brush() -> HeightEditBrush {
    HeightEditBrush::new(
        HeightEditShape::Rect {
            min_mm: [7000, 3000],
            max_mm: [8200, 5200],
        },
        HeightEditOp::Raise { delta_mm: 500 },
    )
    .expect("the fixture stroke is valid")
}

/// Applies the fixture stroke and returns the state and the invalidation.
///
/// The owner publishes the post-edit snapshots before rebuilding, exactly as the
/// edit module's own documentation requires, so the state the orchestrator sees is
/// the "geometry already moved, nothing rebuilt yet" state.
fn edited_state() -> (RegionRebuildState, HeightEditInvalidation) {
    let mut store = loaded_store();
    let mut state = state_for(&store);
    let plan = store
        .prepare(&stroke_brush(), roomy())
        .expect("the fixture stroke prepares");
    let commit = store.apply(plan).expect("the fixture stroke commits");
    let invalidation = commit.invalidation().clone();
    for snapshot in commit.snapshots() {
        state
            .install_tile(Arc::clone(snapshot))
            .expect("post-edit snapshots share the state's lattice");
    }
    (state, invalidation)
}

fn seam_row(edge: FaceEdge) -> FaceSeamRow {
    let mut vertices = Vec::with_capacity(5);
    for index in 0..5u32 {
        vertices.push(FaceSeamVertex {
            position: [index as f32, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        });
    }
    FaceSeamRow::new(edge, 2, vertices).expect("the fixture row covers its edge")
}

fn positive_x_east() -> FaceEdge {
    FaceEdge::new(FACE, TileEdge::East)
}

fn listed_tile() -> TileKey {
    tile(0, 0)
}

fn neighbor_tile() -> TileKey {
    TileKey::new(CubeFace::NegativeZ, LEVEL, 0, 0).expect("the neighbour tile")
}

/// Installs a pristine neighbour face tile, so a cross-face pair has both ends.
fn install_neighbor(state: &mut RegionRebuildState) {
    let heights = heights_for(0, 0);
    let snapshot = HeightfieldTile::from_encoded_samples(
        neighbor_tile(),
        spec(),
        0,
        encoded(&heights),
        bake_limits(),
    )
    .expect("the neighbour snapshot is valid");
    state
        .install_tile(Arc::new(snapshot))
        .expect("a foreign face is a legal neighbour");
}

fn install_pair_rows(state: &mut RegionRebuildState) -> (FaceEdge, FaceEdge) {
    let source = positive_x_east();
    let neighbor = face_seam_neighbor(source).face_edge();
    state
        .install_seam_row(source, seam_row(source))
        .expect("the source row matches its edge");
    state
        .install_seam_row(neighbor, seam_row(neighbor))
        .expect("the neighbour row matches its edge");
    (source, neighbor)
}

#[test]
fn empty_invalidation_rebuilds_nothing() {
    // Invariant: an empty list is not "cheap work", it is zero work. Every stage
    // reports zero requested and zero rebuilt, and the epoch does not move, so a
    // host may call the orchestrator after every frame without cost.
    let (mut state, _) = edited_state();
    let epoch = state.epoch();
    let geometry = state.geometry_fingerprint();
    let empty = HeightEditInvalidation::default();
    let report =
        rebuild_regions(&mut state, &empty, RebuildLimits::roomy()).expect("empty is admitted");
    assert!(report.is_empty());
    assert!(report.is_complete());
    for stage in REGION_REBUILD_STAGES {
        let outcome = report.stage(stage).expect("every stage reports");
        assert_eq!(outcome.requested(), 0, "{stage} requested");
        assert_eq!(outcome.rebuilt(), 0, "{stage} rebuilt");
        assert_eq!(outcome.work_units(), 0, "{stage} work");
    }
    assert_eq!(report.work_units(), 0);
    assert_eq!(state.epoch(), epoch);
    assert_eq!(state.geometry_fingerprint(), geometry);
}

#[test]
fn empty_invalidation_is_admitted_by_zero_budgets() {
    // Invariant: fail-closed means "refuse when the work does not fit", not "refuse
    // when the budget is tight". No work therefore fits any budget, including zero.
    let (mut state, _) = edited_state();
    let empty = HeightEditInvalidation::default();
    let report = rebuild_regions(&mut state, &empty, RebuildLimits::new(0, 0, 0, 0, 0, 0))
        .expect("zero work fits a zero budget");
    assert!(report.is_empty());
}

#[test]
fn zero_budgets_refuse_a_non_empty_invalidation() {
    // Boundary: the same zero budget does refuse real work, and the report is the
    // partition of "nothing done, nothing attempted" - completed is empty and every
    // stage is still owed.
    let (mut state, invalidation) = edited_state();
    let error = rebuild_regions(
        &mut state,
        &invalidation,
        RebuildLimits::new(0, 0, 0, 0, 0, 0),
    )
    .expect_err("real work does not fit a zero budget");
    assert!(error.is_budget());
    assert_eq!(error.dimension(), Some(RebuildDimension::Tiles));
    assert!(error.completed().is_empty());
    assert_eq!(error.not_executed(), REGION_REBUILD_STAGES.as_slice());
    assert_eq!(state.epoch(), 0);
    assert!(
        state.mesh(listed_tile()).is_none(),
        "a refusal must not rebuild"
    );
}

#[test]
fn tiles_stage_rebuilds_exactly_the_listed_tiles() {
    // Invariant: the tiles list is a filter, not a hint. Both listed tiles get a
    // mesh at their current revision and the two unlisted tiles stay meshless.
    let (mut state, invalidation) = edited_state();
    assert_eq!(invalidation.tiles().len(), 2);
    let report = rebuild_regions(&mut state, &invalidation, RebuildLimits::roomy())
        .expect("the rebuild succeeds");
    assert_eq!(report.rebuilt(RebuildStage::Tiles), 2);
    for listed in invalidation.tiles() {
        let mesh = state.mesh(*listed).expect("a listed tile has a mesh");
        assert_eq!(Some(mesh.revision()), state.tile_revision(*listed));
        assert_eq!(mesh.positions().len(), (SPE * SPE) as usize);
    }
    for (tx, ty) in LOADED {
        if !invalidation.tiles().contains(&tile(tx, ty)) {
            assert!(
                state.mesh(tile(tx, ty)).is_none(),
                "an unlisted tile was rebuilt"
            );
        }
    }
}

#[test]
fn bricks_stage_re_extracts_every_listed_brick() {
    // Invariant: the brick stage re-extracts exactly the invalidation's closure.
    // With 9 samples per edge and an 8-sample brick the layout is 2x2 (the second
    // brick of each axis holds the one sample the first does not), the closure of
    // the reached brick is all four bricks, and every payload carries one vertex per
    // sample of the layout's own read window - the tile's edge row is not shared
    // twice and a corner window is small, not padded to the full grid.
    let (mut state, invalidation) = edited_state();
    let layout = HeightEditBrickLayout::new(SPE, HEIGHT_EDIT_BRICK_SAMPLES)
        .expect("the fixture layout is valid");
    assert_eq!(layout.dims(), [2, 2]);
    assert_eq!(layout.brick_count().expect("the layout counts"), 4);
    let report = rebuild_regions(&mut state, &invalidation, RebuildLimits::roomy())
        .expect("the rebuild succeeds");
    assert_eq!(invalidation.bricks().len(), 8);
    assert_eq!(report.rebuilt(RebuildStage::Bricks), 8);
    let mut samples = 0usize;
    for brick in invalidation.bricks() {
        let window = layout
            .read_window(brick.brick())
            .expect("a listed brick is inside the layout");
        let payload = state
            .brick(brick.tile(), brick.brick())
            .expect("a listed brick was extracted");
        assert_eq!(
            payload.generation(),
            state
                .tile_revision(brick.tile())
                .expect("the tile is installed")
        );
        assert_eq!(payload.window(), window);
        assert_eq!(
            payload.positions().len(),
            window.count().expect("the window counts")
        );
        assert_eq!(payload.normals().len(), payload.positions().len());
        assert_ne!(payload.digest(), 0);
        assert!(payload.normals().iter().all(|normal| normal[1] > 0.0));
        samples += payload.positions().len();
    }
    // Four bricks per tile, each extracted and each counted once.
    assert_eq!(samples, 2 * (81 + 18 + 18 + 4));
    assert_eq!(
        report.rebuilt(RebuildStage::Bricks),
        invalidation.bricks().len()
    );
}

#[test]
fn bricks_stage_requires_the_display_mesh() {
    // Contract: bricks are extracted *from* the display mesh, so a brick stage that
    // runs before the tiles stage is refused instead of publishing zeros.
    let (mut state, invalidation) = edited_state();
    let error = state
        .rebuild_stage(RebuildStage::Bricks, &invalidation, RebuildLimits::roomy())
        .expect_err("no mesh means no bricks");
    let RegionRebuildError::Stage { failed, cause, .. } = error else {
        panic!("expected a stage error");
    };
    assert_eq!(failed, RebuildStage::Bricks);
    assert!(matches!(cause, StageError::MissingMesh { .. }), "{cause:?}");
}

#[test]
fn seams_stage_defers_interior_boundaries_with_a_count() {
    // Contract: an in-face boundary shares its samples between two loaded tiles, so
    // there is nothing to weld. The stage must say so by counting the deferral, not
    // by reporting work it did not do.
    let (mut state, invalidation) = edited_state();
    assert_eq!(invalidation.seams().len(), 2);
    let report = rebuild_regions(&mut state, &invalidation, RebuildLimits::roomy())
        .expect("the rebuild succeeds");
    let outcome = report
        .stage(RebuildStage::Seams)
        .expect("the seam stage reports");
    assert_eq!(outcome.requested(), 2);
    assert_eq!(outcome.rebuilt(), 0);
    assert_eq!(outcome.deferred(), 2);
    assert_eq!(outcome.work_units(), 0);
    assert_eq!(report.deferrals().interior(), 2);
    assert_eq!(report.deferrals().unloaded(), 0);
    assert_eq!(report.deferrals().total(), 2);
    assert!(!report.is_complete());
}

#[test]
fn cross_face_pair_welds_through_the_shipped_weld() {
    // Contract: the cross-face branch the seam stage calls is `weld_seam_pair`, and
    // it delegates to the shipped weld. Two identical rows at the same LOD share all
    // five samples, produce no triangles, and their normals become the bisector.
    let (mut state, invalidation) = edited_state();
    rebuild_regions(&mut state, &invalidation, RebuildLimits::roomy()).expect("the rebuild");
    install_neighbor(&mut state);
    let (source_edge, neighbor_edge) = install_pair_rows(&mut state);
    assert_eq!(
        neighbor_edge,
        FaceEdge::new(CubeFace::NegativeZ, TileEdge::West)
    );
    let before = state.geometry_fingerprint();
    state
        .weld_seam_pair(listed_tile(), neighbor_tile(), source_edge, neighbor_edge)
        .expect("the pair is weldable");
    let weld = state.seam_weld(source_edge).expect("the weld is recorded");
    assert_eq!(weld.positions().len(), 5);
    assert_eq!(weld.stats().shared_vertices, 5);
    assert_eq!(weld.stats().lod_delta, 0);
    assert_eq!(weld.stats().triangles, 0);
    assert_eq!(weld.source_to_welded(), [0, 1, 2, 3, 4]);
    assert_eq!(weld.normals()[0], [0.0, 1.0, 0.0]);
    assert_eq!(weld.positions()[4], [4.0, 0.0, 0.0]);
    assert_ne!(state.geometry_fingerprint(), before);
}

#[test]
fn seam_row_must_match_its_key() {
    // Boundary: a row keyed under the wrong edge would silently weld the wrong
    // boundary, so installation refuses it.
    let (mut state, _) = edited_state();
    let key = positive_x_east();
    let other = FaceEdge::new(CubeFace::NegativeZ, TileEdge::West);
    let error = state
        .install_seam_row(key, seam_row(other))
        .expect_err("a row for another edge is refused");
    assert!(
        matches!(error, StageError::SeamRowEdgeMismatch { .. }),
        "{error:?}"
    );
    assert!(state.seam_row(key).is_none());
}

#[test]
fn weld_refuses_a_stale_row_and_accepts_a_refreshed_one() {
    // Contract: a row extruded before the latest rebuild of the pair describes
    // pre-edit vertices. Welding it would be exactly the silent inconsistency this
    // orchestrator exists to prevent, so it is refused; reinstalling the row makes
    // the same call succeed.
    let (mut state, invalidation) = edited_state();
    install_neighbor(&mut state);
    let (source_edge, neighbor_edge) = install_pair_rows(&mut state);
    // The rows are installed at epoch 0, then the pair is rebuilt at epoch 1.
    rebuild_regions(&mut state, &invalidation, RebuildLimits::roomy()).expect("the rebuild");
    let error = state
        .weld_seam_pair(listed_tile(), neighbor_tile(), source_edge, neighbor_edge)
        .expect_err("a row from before the rebuild is stale");
    let StageError::StaleSeamRow {
        row_epoch,
        mesh_epoch,
        ..
    } = error
    else {
        panic!("expected a stale-row refusal, found {error:?}");
    };
    assert_eq!(row_epoch, 0);
    assert_eq!(mesh_epoch, 1);
    let (source_edge, neighbor_edge) = install_pair_rows(&mut state);
    state
        .weld_seam_pair(listed_tile(), neighbor_tile(), source_edge, neighbor_edge)
        .expect("a refreshed pair welds");
}

#[test]
fn weld_requires_both_rows() {
    // Boundary: half a pair is not a weld. The missing side is named, because the
    // host has to install that row before the seam can be closed.
    let (mut state, invalidation) = edited_state();
    rebuild_regions(&mut state, &invalidation, RebuildLimits::roomy()).expect("the rebuild");
    install_neighbor(&mut state);
    let source = positive_x_east();
    let neighbor = face_seam_neighbor(source).face_edge();
    state
        .install_seam_row(source, seam_row(source))
        .expect("the source row installs");
    let error = state
        .weld_seam_pair(listed_tile(), neighbor_tile(), source, neighbor)
        .expect_err("half a pair does not weld");
    match error {
        StageError::MissingSeamRow { edge } => assert_eq!(edge, neighbor),
        other => panic!("expected a missing-row refusal, found {other:?}"),
    }
}

#[test]
fn bricks_must_run_before_seams() {
    // This is the order contract as an observable refusal, not a comment. The seam
    // stage reads the brick payload its row was extruded from; running it against a
    // stale closure would weld pre-edit vertices. Tiles alone are not enough - the
    // refusal survives a completed tiles stage and only lifts once the bricks have
    // been republished.
    let (mut state, invalidation) = edited_state();
    let limits = RebuildLimits::roomy();
    let error = state
        .rebuild_stage(RebuildStage::Seams, &invalidation, limits)
        .expect_err("seams before bricks is refused");
    assert!(
        matches!(
            error,
            RegionRebuildError::Stage {
                failed: RebuildStage::Seams,
                cause: StageError::StaleBricks { .. },
                ..
            }
        ),
        "{error:?}"
    );
    state
        .rebuild_stage(RebuildStage::Tiles, &invalidation, limits)
        .expect("tiles run first");
    let error = state
        .rebuild_stage(RebuildStage::Seams, &invalidation, limits)
        .expect_err("fresh meshes alone do not make the closure current");
    assert!(
        matches!(
            error,
            RegionRebuildError::Stage {
                cause: StageError::StaleBricks { .. },
                ..
            }
        ),
        "{error:?}"
    );
    state
        .rebuild_stage(RebuildStage::Bricks, &invalidation, limits)
        .expect("bricks run second");
    let outcome = state
        .rebuild_stage(RebuildStage::Seams, &invalidation, limits)
        .expect("seams run third");
    assert_eq!(outcome.rebuilt(), 0);
    assert_eq!(outcome.deferred(), 2);
    // The refused stage did not publish anything either, so a retry cannot be
    // confused by a half-written weld.
    assert!(state.seam_weld(positive_x_east()).is_none());
}

#[test]
fn collision_must_run_after_tiles() {
    // Contract: collision is exported from the display mesh, so the stage refuses a
    // tile whose mesh has not been rebuilt at its current revision.
    let (mut state, invalidation) = edited_state();
    let error = state
        .rebuild_stage(
            RebuildStage::Collision,
            &invalidation,
            RebuildLimits::roomy(),
        )
        .expect_err("collision before tiles is refused");
    assert!(
        matches!(
            error,
            RegionRebuildError::Stage {
                failed: RebuildStage::Collision,
                cause: StageError::StaleMesh { .. },
                ..
            }
        ),
        "{error:?}"
    );
    assert!(state.collision(listed_tile()).is_none());
}

#[test]
fn nav_must_run_after_collision() {
    // Contract: nav is carved from the collision representation, so a nav stage
    // without one is refused and names the tile that is missing.
    let (mut state, invalidation) = edited_state();
    let limits = RebuildLimits::roomy();
    state
        .rebuild_stage(RebuildStage::Tiles, &invalidation, limits)
        .expect("tiles run first");
    state
        .rebuild_stage(RebuildStage::Bricks, &invalidation, limits)
        .expect("bricks run second");
    let error = state
        .rebuild_stage(RebuildStage::Nav, &invalidation, limits)
        .expect_err("nav before collision is refused");
    match error {
        RegionRebuildError::Stage {
            failed: RebuildStage::Nav,
            cause: StageError::MissingCollision { tile },
            ..
        } => assert!(invalidation.nav_tiles().contains(&tile)),
        other => panic!("expected a missing-collision refusal, found {other:?}"),
    }
}

#[test]
fn full_pipeline_publishes_all_five_layers() {
    // The end-to-end claim: one call leaves every layer of the tile current with the
    // edit, and the report says which parts are still owed to another owner.
    let (mut state, invalidation) = edited_state();
    let report = rebuild_regions(&mut state, &invalidation, RebuildLimits::roomy())
        .expect("the rebuild succeeds");
    assert_eq!(report.rebuilt(RebuildStage::Tiles), 2);
    assert_eq!(report.rebuilt(RebuildStage::Bricks), 8);
    assert_eq!(report.rebuilt(RebuildStage::Seams), 0);
    assert_eq!(report.rebuilt(RebuildStage::Collision), 2);
    assert_eq!(report.rebuilt(RebuildStage::Nav), 2);
    assert_eq!(report.total_rebuilt(), 14);
    for listed in invalidation.collision_tiles() {
        let collision = state.collision(*listed).expect("collision is published");
        assert_eq!(collision.triangle_count(), 128);
        assert_eq!(collision.vertex_count(), 81);
        assert_ne!(state.collision_fingerprint(*listed), Some(0));
    }
    for listed in invalidation.nav_tiles() {
        let nav = state.nav(*listed).expect("nav is published");
        assert_eq!(nav.level(), LEVEL);
        // `cells` is the edge length in cells, not their product: 2^3 cells per edge.
        assert_eq!(nav.cells(), 1 << LEVEL);
        assert_eq!(nav.side(), (1 << LEVEL) + 1);
        assert!(nav.walkable_cells() > 0);
        assert_ne!(nav.fingerprint(), 0);
    }
    // Only the seams are still owed, and exactly two of them.
    assert_eq!(report.deferrals().interior(), 2);
    assert_eq!(report.total_deferred(), 2);
}

#[test]
fn second_run_of_the_same_invalidation_does_no_work() {
    // Invariant: idempotence. The second run finds every listed item current, so it
    // rebuilds nothing, spends nothing, does not advance the epoch and does not move
    // the geometry - while still reporting the listed items as requested.
    let (mut state, invalidation) = edited_state();
    let limits = RebuildLimits::roomy();
    let first = rebuild_regions(&mut state, &invalidation, limits).expect("the first rebuild");
    let epoch = state.epoch();
    let geometry = state.geometry_fingerprint();
    let second = rebuild_regions(&mut state, &invalidation, limits).expect("the second rebuild");
    assert!(second.is_empty(), "the second run rebuilt something");
    assert_eq!(second.total_rebuilt(), 0);
    assert_eq!(second.work_units(), 0);
    assert_eq!(second.stage(RebuildStage::Tiles).unwrap().requested(), 2);
    assert_eq!(second.stage(RebuildStage::Tiles).unwrap().skipped(), 2);
    assert_eq!(second.stage(RebuildStage::Bricks).unwrap().skipped(), 8);
    assert_eq!(second.stage(RebuildStage::Collision).unwrap().skipped(), 2);
    assert_eq!(second.stage(RebuildStage::Nav).unwrap().skipped(), 2);
    assert_eq!(state.epoch(), epoch);
    assert_eq!(state.geometry_fingerprint(), geometry);
    assert_eq!(first.geometry_fingerprint(), geometry);
    assert_ne!(
        first.fingerprint(),
        second.fingerprint(),
        "the counters differ"
    );
}

#[test]
fn two_independent_states_produce_bit_identical_reports() {
    // Determinism: the pipeline folds ordered maps and integer hashes only, so two
    // identical histories must produce equal reports *and* equal geometry, bit for
    // bit. This is what makes a rebuild reproducible across processes.
    let (mut left, left_invalidation) = edited_state();
    let (mut right, right_invalidation) = edited_state();
    assert_eq!(left_invalidation, right_invalidation);
    let left_report =
        rebuild_regions(&mut left, &left_invalidation, RebuildLimits::roomy()).expect("left");
    let right_report =
        rebuild_regions(&mut right, &right_invalidation, RebuildLimits::roomy()).expect("right");
    assert_eq!(left_report, right_report);
    assert_eq!(left_report.fingerprint(), right_report.fingerprint());
    assert_eq!(
        left_report.geometry_fingerprint(),
        right_report.geometry_fingerprint()
    );
    let plan = left.plan(&left_invalidation);
    assert_eq!(
        plan.fingerprint(),
        right.plan(&right_invalidation).fingerprint()
    );
}

#[test]
fn tile_budget_one_short_is_refused_without_mutation() {
    // Boundary: the tiles budget is compared against the pending count, and one
    // short is refused before the first mutation. The geometry fingerprint is the
    // witness that not a byte moved.
    let (mut state, invalidation) = edited_state();
    let plan = state.plan(&invalidation);
    let pending = plan.pending(RebuildStage::Tiles);
    assert_eq!(pending, 2);
    assert_eq!(plan.requested(RebuildStage::Tiles), 2);
    let geometry = state.geometry_fingerprint();
    let limits = RebuildLimits::roomy().with_max_tiles(pending - 1);
    let error =
        rebuild_regions(&mut state, &invalidation, limits).expect_err("one short must be refused");
    match error {
        RegionRebuildError::Budget {
            dimension,
            needed,
            limit,
        } => {
            assert_eq!(dimension, RebuildDimension::Tiles);
            assert_eq!(needed, pending);
            assert_eq!(limit, pending - 1);
        }
        other => panic!("expected a budget refusal, found {other:?}"),
    }
    assert_eq!(state.geometry_fingerprint(), geometry);
    assert_eq!(state.epoch(), 0);
    assert!(state.mesh(listed_tile()).is_none());
    // Exactly enough is admitted: the same list with `pending` slots succeeds.
    let report = rebuild_regions(
        &mut state,
        &invalidation,
        RebuildLimits::roomy().with_max_tiles(pending),
    )
    .expect("exactly enough is admitted");
    assert_eq!(report.rebuilt(RebuildStage::Tiles), 2);
}

#[test]
fn brick_budget_one_short_is_refused_without_mutation() {
    // Same clause for the brick dimension, which is the largest count in the plan.
    let (mut state, invalidation) = edited_state();
    let plan = state.plan(&invalidation);
    let pending = plan.pending(RebuildStage::Bricks);
    assert_eq!(pending, 8);
    let geometry = state.geometry_fingerprint();
    let error = rebuild_regions(
        &mut state,
        &invalidation,
        RebuildLimits::roomy().with_max_bricks(pending - 1),
    )
    .expect_err("one short must be refused");
    match error {
        RegionRebuildError::Budget { dimension, .. } => {
            assert_eq!(dimension, RebuildDimension::Bricks)
        }
        other => panic!("expected a budget refusal, found {other:?}"),
    }
    assert_eq!(state.geometry_fingerprint(), geometry);
    assert_eq!(state.epoch(), 0);
}

#[test]
fn seam_budget_one_short_is_refused_without_mutation() {
    // The seam dimension counts the seams that still need an outcome, including the
    // ones the stage will defer: judging a seam is work the budget has to admit.
    let (mut state, invalidation) = edited_state();
    let plan = state.plan(&invalidation);
    let pending = plan.pending(RebuildStage::Seams);
    assert_eq!(pending, 2);
    assert_eq!(plan.stage(RebuildStage::Seams).unwrap().work_units(), 0);
    let geometry = state.geometry_fingerprint();
    let error = rebuild_regions(
        &mut state,
        &invalidation,
        RebuildLimits::roomy().with_max_seams(pending - 1),
    )
    .expect_err("one short must be refused");
    match error {
        RegionRebuildError::Budget { dimension, .. } => {
            assert_eq!(dimension, RebuildDimension::Seams)
        }
        other => panic!("expected a budget refusal, found {other:?}"),
    }
    assert_eq!(state.geometry_fingerprint(), geometry);
    assert_eq!(state.epoch(), 0);
}

#[test]
fn collision_budget_one_short_is_refused_without_mutation() {
    let (mut state, invalidation) = edited_state();
    let plan = state.plan(&invalidation);
    let pending = plan.pending(RebuildStage::Collision);
    assert_eq!(pending, 2);
    let geometry = state.geometry_fingerprint();
    let error = rebuild_regions(
        &mut state,
        &invalidation,
        RebuildLimits::roomy().with_max_collision_tiles(pending - 1),
    )
    .expect_err("one short must be refused");
    match error {
        RegionRebuildError::Budget { dimension, .. } => {
            assert_eq!(dimension, RebuildDimension::Collision)
        }
        other => panic!("expected a budget refusal, found {other:?}"),
    }
    assert_eq!(state.geometry_fingerprint(), geometry);
    assert_eq!(state.epoch(), 0);
}

#[test]
fn nav_budget_one_short_is_refused_without_mutation() {
    let (mut state, invalidation) = edited_state();
    let plan = state.plan(&invalidation);
    let pending = plan.pending(RebuildStage::Nav);
    assert_eq!(pending, 2);
    let geometry = state.geometry_fingerprint();
    let error = rebuild_regions(
        &mut state,
        &invalidation,
        RebuildLimits::roomy().with_max_nav_tiles(pending - 1),
    )
    .expect_err("one short must be refused");
    match error {
        RegionRebuildError::Budget { dimension, .. } => {
            assert_eq!(dimension, RebuildDimension::Nav)
        }
        other => panic!("expected a budget refusal, found {other:?}"),
    }
    assert_eq!(state.geometry_fingerprint(), geometry);
    assert_eq!(state.epoch(), 0);
}

#[test]
fn work_budget_is_compared_against_the_total() {
    // The work dimension is the sum over stages, not a per-stage cap. A limit equal
    // to the largest single stage is admitted stage by stage and then refused as a
    // total, which is the fail-closed behaviour a host relies on.
    let (mut state, invalidation) = edited_state();
    let plan = state.plan(&invalidation);
    let total = plan.work_units();
    let largest = plan
        .stages()
        .iter()
        .map(|stage| stage.work_units())
        .max()
        .expect("five stages");
    assert!(largest < total, "the total must exceed any single stage");
    assert_eq!(
        plan.work_units(),
        plan.stages()
            .iter()
            .map(|stage| stage.work_units())
            .sum::<usize>()
    );
    let geometry = state.geometry_fingerprint();
    let error = rebuild_regions(
        &mut state,
        &invalidation,
        RebuildLimits::roomy().with_max_work_units(largest),
    )
    .expect_err("the total does not fit");
    match error {
        RegionRebuildError::Budget {
            dimension,
            needed,
            limit,
        } => {
            assert_eq!(dimension, RebuildDimension::Work);
            assert_eq!(needed, total);
            assert_eq!(limit, largest);
        }
        other => panic!("expected a budget refusal, found {other:?}"),
    }
    assert_eq!(state.geometry_fingerprint(), geometry);
    assert_eq!(state.epoch(), 0);
    let report = rebuild_regions(
        &mut state,
        &invalidation,
        RebuildLimits::roomy().with_max_work_units(total),
    )
    .expect("exactly the total is admitted");
    assert_eq!(report.work_units(), total);
}

#[test]
fn failure_after_tiles_reports_the_partition_and_resumes() {
    // Contract: no implicit rollback. When collision refuses, the meshes and bricks
    // that were already rebuilt stay rebuilt, the report names them as completed and
    // names the stages still owed, and a second call resumes from the failure point
    // instead of rebuilding the prefix.
    let (mut state, invalidation) = edited_state();
    // A one-triangle collision budget refuses the export after the first three
    // stages have succeeded.
    state.set_collision_limits(CollisionExportLimits::new(
        81,
        1,
        1 << 20,
        1 << 16,
        100_000.0,
    ));
    let error = rebuild_regions(&mut state, &invalidation, RebuildLimits::roomy())
        .expect_err("the collision export refuses");
    let RegionRebuildError::Stage {
        failed,
        cause,
        completed,
        not_executed,
    } = error
    else {
        panic!("expected a stage failure");
    };
    assert_eq!(failed, RebuildStage::Collision);
    assert!(matches!(cause, StageError::Collision { .. }), "{cause:?}");
    assert_eq!(
        completed
            .iter()
            .map(|outcome| outcome.stage())
            .collect::<Vec<_>>(),
        vec![
            RebuildStage::Tiles,
            RebuildStage::Bricks,
            RebuildStage::Seams
        ]
    );
    assert_eq!(
        not_executed,
        vec![RebuildStage::Collision, RebuildStage::Nav]
    );
    // The prefix is resident: the geometry moved and stays moved.
    assert!(state.mesh(listed_tile()).is_some());
    assert!(state
        .brick(listed_tile(), HeightEditBrickId::new([0, 0]))
        .is_some());
    assert!(state.collision(listed_tile()).is_none());
    assert!(state.nav(listed_tile()).is_none());
    // Resuming after fixing the limit runs only the tail.
    state.set_collision_limits(CollisionExportLimits::new(
        81,
        1024,
        1 << 20,
        1 << 16,
        100_000.0,
    ));
    let report = rebuild_regions(&mut state, &invalidation, RebuildLimits::roomy())
        .expect("the resumed rebuild completes");
    assert_eq!(report.rebuilt(RebuildStage::Tiles), 0);
    assert_eq!(report.rebuilt(RebuildStage::Bricks), 0);
    assert_eq!(report.rebuilt(RebuildStage::Collision), 2);
    assert_eq!(report.rebuilt(RebuildStage::Nav), 2);
    // The epoch advances once per republished tile mesh, so the first run left it at
    // two (the two listed tiles) and the resume must not advance it.
    assert_eq!(state.epoch(), 2, "the prefix was not rebuilt again");
}

#[test]
fn stage_order_contract_is_declared() {
    // The contract is machine-readable, so an owner can assert it without reading
    // prose: the canonical order, each stage's index, its dependencies, and a stable
    // label for reports.
    assert_eq!(
        REGION_REBUILD_STAGES,
        [
            RebuildStage::Tiles,
            RebuildStage::Bricks,
            RebuildStage::Seams,
            RebuildStage::Collision,
            RebuildStage::Nav,
        ]
    );
    for (index, stage) in REGION_REBUILD_STAGES.iter().enumerate() {
        assert_eq!(stage.index(), index);
        assert_eq!(stage.label(), stage.to_string());
        for dependency in stage.dependencies() {
            assert!(
                dependency.index() < stage.index(),
                "{stage} depends on later stage {dependency}"
            );
        }
    }
    assert!(RebuildStage::Tiles.dependencies().is_empty());
    assert_eq!(RebuildStage::Bricks.dependencies(), [RebuildStage::Tiles]);
    assert_eq!(
        RebuildStage::Seams.dependencies(),
        [RebuildStage::Tiles, RebuildStage::Bricks]
    );
    assert_eq!(
        RebuildStage::Collision.dependencies(),
        [RebuildStage::Tiles, RebuildStage::Bricks]
    );
    assert_eq!(RebuildStage::Nav.dependencies(), [RebuildStage::Collision]);
}

#[test]
fn a_plan_carries_no_state_and_is_reusable() {
    // The plan is the pure half of the pipeline: computing it twice must agree, and
    // computing it must not touch the state, so a host can size a budget before
    // committing to a rebuild.
    let (state, invalidation) = edited_state();
    let geometry = state.geometry_fingerprint();
    let first = state.plan(&invalidation);
    let second = state.plan(&invalidation);
    assert_eq!(first, second);
    assert_eq!(first.fingerprint(), second.fingerprint());
    assert_eq!(state.geometry_fingerprint(), geometry);
    assert!(admit_rebuild(&first, RebuildLimits::roomy()).is_ok());
    assert!(!first.is_empty());
}

#[test]
fn install_tile_rejects_a_foreign_sample_count() {
    // Boundary: a snapshot from another level would silently mis-index every
    // derived layer, so the state refuses it by samples per edge.
    let (mut state, _) = edited_state();
    let foreign_spec = HeightfieldSpec::new(5, SCALE_MM).expect("a five-sample spec is valid");
    let snapshot = HeightfieldTile::from_encoded_samples(
        listed_tile(),
        foreign_spec,
        0,
        vec![0i16; 25],
        bake_limits(),
    )
    .expect("the foreign snapshot is valid on its own");
    let error = state
        .install_tile(Arc::new(snapshot))
        .expect_err("a foreign resolution is refused");
    match error {
        StageError::TileSpecMismatch {
            expected, found, ..
        } => {
            assert_eq!(expected, SPE);
            assert_eq!(found, 5);
        }
        other => panic!("expected a spec refusal, found {other:?}"),
    }
}
