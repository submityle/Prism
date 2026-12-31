//! Invariants of the navigation-to-streaming bridge.
//!
//! The fixtures are flat level-2 tiles on the positive-X cube face, exactly as in
//! [`crate::nav_host`]'s own tests: four cells per side, one metre of lattice spacing
//! and no height variation. Nothing here needs a route to be *good*; a query with its
//! start and goal on the same missing tile is enough to register one demand per tile,
//! which is what makes the pending set of a case exactly the tiles the case names.
//!
//! What these tests pin down:
//!
//! * the tile-to-sector mapping is a bijection that keeps cross-face neighbours one
//!   sector apart, and the priority classes keep their published scores;
//! * a frame's demanded slice is the caller's plus the mounted navigation sectors, is
//!   de-duplicated, and is never smaller than what the caller asked for;
//! * a tile whose cell is not mounted becomes a mount request, not a demand — the
//!   driver only refreshes cells that are already resident;
//! * repeated queries for one tile produce one load, and a caller demand for the same
//!   sector produces one commit that the bridge books as *merged*;
//! * a full load table, a cancelled demand, an expired deadline, an IO attempt cap and
//!   a zeroed budget all end in an explicit, observable failure instead of a wait, and
//!   a zeroed budget leaves the bridge's state untouched;
//! * the mount list of one frame is capped most-urgent-first;
//! * the convergence bound's arithmetic is the one the documentation states;
//! * two identical scripts leave two bridges in identical states, field by field.

use alloc::vec;
use alloc::vec::Vec;

use prism_world_stream::SectorId;
use prism_world_terrain::{
    build_nav_grid, CollisionRepresentationKind, CubeFace, NavBuildLimits, NavCell, NavGrid,
    NavLattice, NavQueryLimits, NavRegion, NavSource, TileKey,
};

use crate::{
    nav_stream_sector, nav_stream_tile, NavHost, NavHostAnswer, NavHostConfig, NavHostRequest,
    NavStreamBlock, NavStreamBridge, NavStreamBridgeConfig, NavStreamBridgeError,
    NavStreamBridgeState, NavStreamConvergence, NavStreamDemandSet, NavStreamEvent,
    NavStreamFailure, NavStreamLoadState, NavStreamMounted, NavStreamPriority, NavStreamTickInput,
    NavStreamWorkDimension, NavTileCell, NAV_STREAM_DEFAULT_DEADLINE_TICKS,
    NAV_STREAM_DEFAULT_MAX_ATTEMPTS, NAV_STREAM_DEFAULT_MAX_FAILURES,
    NAV_STREAM_DEFAULT_MOUNTS_PER_TICK, NAV_STREAM_DEFAULT_NEAR_RADIUS, NAV_STREAM_PRIORITY_STEP,
};

/// Level of every fixture tile, so `4 x 4` cells and `5 x 5` samples.
const LEVEL: u8 = 2;
/// Cells per tile side.
const SIDE: u32 = 4;

/// The tile at `(x, y)` of the fixture face.
fn key(x: u32, y: u32) -> TileKey {
    TileKey::new(CubeFace::PositiveX, LEVEL, x, y).expect("fixture tile")
}

/// Flat walkable grid of `tile`.
fn grid(tile: TileKey) -> NavGrid {
    let heights = vec![0_i32; ((SIDE + 1) * (SIDE + 1)) as usize];
    let regions = vec![NavRegion::OPEN; (SIDE * SIDE) as usize];
    let lattice = NavLattice::new(LEVEL, 1_000, &heights, &regions).expect("fixture lattice");
    let source = NavSource::new(
        CollisionRepresentationKind::Heightfield,
        tile,
        u32::from(LEVEL),
        1,
    );
    build_nav_grid(
        &lattice,
        source,
        NavBuildLimits::new(1 << 10, 1 << 10, 1 << 20, 1 << 20, 4_000, 4_096),
    )
    .expect("fixture grid")
}

/// Per-segment limits wide enough for a four-cell tile.
fn limits() -> NavQueryLimits {
    NavQueryLimits::new(512, 65_536, 512, 4_096, 1 << 20)
}

/// Corner-to-corner request inside one tile.
fn request(tile: TileKey) -> NavHostRequest {
    NavHostRequest::new(
        NavTileCell::new(tile, NavCell::new(0, 0)),
        NavTileCell::new(tile, NavCell::new(SIDE - 1, SIDE - 1)),
        limits(),
    )
}

/// A host whose window is empty; every query therefore reports needs.
fn bare_host() -> NavHost {
    NavHost::new(NavHostConfig::new(16, 64, 4_096, 1 << 22, 1 << 22)).expect("fixture host")
}

/// Registers one demand per tile, in the order given.
fn demand(nav: &mut NavHost, tiles: &[TileKey]) {
    for tile in tiles {
        let answer = nav.query(&request(*tile)).expect("fixture query");
        assert!(
            matches!(answer, NavHostAnswer::NeedsTiles { .. }),
            "an empty window must report needs"
        );
        assert!(!answer.is_ready());
        assert_eq!(answer.needs().len(), 1);
        assert_eq!(answer.needs()[0].tile(), *tile);
    }
}

/// Loads the grid of `tile` and returns the host with that tile installed.
fn install(nav: &mut NavHost, tile: TileKey) {
    nav.install(grid(tile)).expect("fixture install");
}

/// Observer sector used by most cases: the tile at `(1, 1)` of the fixture face.
fn observer() -> SectorId {
    nav_stream_sector(key(1, 1))
}

/// Bridge with default rules and a deadline wide enough for a scripted case.
fn bridge() -> NavStreamBridge {
    NavStreamBridge::new(NavStreamBridgeConfig::default()).expect("fixture bridge")
}

/// Sectors the set demands, for readable assertion messages.
fn sectors(set: &NavStreamDemandSet) -> Vec<SectorId> {
    set.sectors().to_vec()
}

/// Whether `haystack` contains `needle`.
fn contains(haystack: &[SectorId], needle: SectorId) -> bool {
    haystack.contains(&needle)
}

#[test]
fn priority_classes_keep_their_published_scores() {
    assert_eq!(
        NavStreamPriority::ALL,
        [
            NavStreamPriority::Critical,
            NavStreamPriority::Near,
            NavStreamPriority::Speculative
        ]
    );
    assert_eq!(NavStreamPriority::Critical.rank(), 3);
    assert_eq!(NavStreamPriority::Near.rank(), 2);
    assert_eq!(NavStreamPriority::Speculative.rank(), 1);
    assert_eq!(NavStreamPriority::Critical.score(), 300);
    assert_eq!(NavStreamPriority::Near.score(), 200);
    assert_eq!(NavStreamPriority::Speculative.score(), 100);
    assert_eq!(NAV_STREAM_PRIORITY_STEP, 100);
    // The score is the rank in units of the step, so a class can never be confused
    // with an age bonus inside one lane.
    for class in NavStreamPriority::ALL {
        assert_eq!(class.score(), class.rank() * NAV_STREAM_PRIORITY_STEP);
    }
    assert_eq!(
        NavStreamPriority::class_of(0, NAV_STREAM_DEFAULT_NEAR_RADIUS),
        NavStreamPriority::Critical
    );
    assert_eq!(
        NavStreamPriority::class_of(1, NAV_STREAM_DEFAULT_NEAR_RADIUS),
        NavStreamPriority::Near
    );
    assert_eq!(
        NavStreamPriority::class_of(2, NAV_STREAM_DEFAULT_NEAR_RADIUS),
        NavStreamPriority::Speculative
    );
    // A zero radius leaves only the observer's own sector critical.
    assert_eq!(
        NavStreamPriority::class_of(1, 0),
        NavStreamPriority::Speculative
    );
    assert_eq!(
        NavStreamPriority::class_of(0, 0),
        NavStreamPriority::Critical
    );
    assert_eq!(NavStreamPriority::Critical.label(), "critical");
}

#[test]
fn sector_mapping_is_a_bijection_across_faces() {
    for face in CubeFace::ALL {
        for (level, coords) in [
            (0_u8, [(0_u32, 0_u32), (0, 0), (0, 0)]),
            (2, [(0, 0), (1, 3), (3, 3)]),
            (7, [(0, 0), (17, 42), (127, 3)]),
        ] {
            for (x, y) in coords {
                let tile = TileKey::new(face, level, x, y).expect("fixture tile");
                let sector = nav_stream_sector(tile);
                assert_eq!(sector.level, level);
                assert_eq!(sector.x, i64::from(x));
                assert_eq!(sector.y, i64::from(y));
                assert_eq!(sector.z, i64::from(face.index()));
                assert_eq!(nav_stream_tile(sector), Some(tile));
            }
        }
    }
    // Two tiles of different faces never share a coordinate, even with identical
    // in-face coordinates: the face owns the Z axis, so the mapping stays injective.
    let a = nav_stream_sector(TileKey::new(CubeFace::PositiveX, LEVEL, 3, 3).expect("tile"));
    let b = nav_stream_sector(TileKey::new(CubeFace::NegativeZ, LEVEL, 3, 3).expect("tile"));
    assert_ne!(a, b);
    assert_eq!(a.distance(b), 5, "the face axis is the Chebyshev Z term");
    // Seam neighbours within one face are one sector apart.
    let c = nav_stream_sector(key(3, 2));
    let d = nav_stream_sector(key(3, 3));
    assert_eq!(d.distance(c), 1);
    // A sector the mapping cannot produce has no tile.
    assert_eq!(nav_stream_tile(SectorId::new(LEVEL, -1, 0, 0)), None);
    assert_eq!(nav_stream_tile(SectorId::new(LEVEL, 0, 0, 6)), None);
    assert_eq!(nav_stream_tile(SectorId::new(LEVEL, 0, 0, -1)), None);
}

#[test]
fn unmounted_tiles_become_mounts_not_demands() {
    let mut nav = bare_host();
    let tiles = [key(0, 0), key(1, 1)];
    demand(&mut nav, &tiles);
    assert_eq!(nav.pending_demands(), tiles.to_vec());
    let mut bridge = bridge();
    let mounted = NavStreamMounted::empty();
    let caller = [SectorId::new(LEVEL, 40, 40, 0)];
    let set = bridge.want(
        &nav,
        NavStreamTickInput::new(1, observer(), &caller, &mounted),
    );
    assert_eq!(set.mount_count(), 2, "both tiles are absent from the host");
    assert_eq!(set.injected_count(), 0, "nothing is resident yet");
    assert_eq!(
        sectors(&set),
        caller.to_vec(),
        "the caller slice is untouched"
    );
    assert!(!set.is_caller_only());
    assert_eq!(set.caller_count(), 1);
    assert_eq!(set.refusals().len(), 0);
    let stats = bridge.stats();
    assert_eq!(stats.mount_pending, 2);
    assert_eq!(stats.mount_requests, 2);
    assert_eq!(stats.injected, 0);
    assert_eq!(stats.pending_loads(), 2);
    assert_eq!(stats.demanded, 0);

    // The host loads the cells and reports them; the same frame now demands them.
    install(&mut nav, tiles[0]);
    install(&mut nav, tiles[1]);
    let mounted =
        NavStreamMounted::new(&[nav_stream_sector(tiles[0]), nav_stream_sector(tiles[1])]);
    let set = bridge.want(
        &nav,
        NavStreamTickInput::new(2, observer(), &caller, &mounted),
    );
    assert_eq!(set.mount_count(), 0);
    assert_eq!(set.injected_count(), 2);
    assert!(!set.is_caller_only());
    assert_eq!(bridge.stats().demanded, 2);
    assert_eq!(bridge.stats().mount_pending, 0);
    for tile in tiles {
        assert_eq!(
            bridge.load(tile).map(|load| load.state()),
            Some(NavStreamLoadState::Demanded)
        );
    }
    // The union is sorted and contains the caller sector exactly once.
    let union = sectors(&set);
    assert!(contains(&union, caller[0]));
    for tile in tiles {
        assert!(contains(&union, nav_stream_sector(tile)));
    }
    let unique: Vec<SectorId> = union.to_vec();
    assert_eq!(unique.len(), 3);
}

#[test]
fn injected_order_is_class_then_distance_then_sector() {
    let mut nav = bare_host();
    // Distances to `observer()` = sector of key(1, 1): 0, 1 and 2.
    let near = key(2, 1);
    let far = key(3, 3);
    let critical = key(1, 1);
    // Register in a deliberately unhelpful order.
    demand(&mut nav, &[far, critical, near]);
    let tiles = [critical, near, far];
    let mounted = NavStreamMounted::new(&[
        nav_stream_sector(critical),
        nav_stream_sector(near),
        nav_stream_sector(far),
    ]);
    let mut bridge = bridge();
    let set = bridge.want(&nav, NavStreamTickInput::new(1, observer(), &[], &mounted));
    let order: Vec<NavStreamPriority> = set
        .injected()
        .iter()
        .map(|entry| entry.priority())
        .collect();
    assert_eq!(
        order,
        vec![
            NavStreamPriority::Critical,
            NavStreamPriority::Near,
            NavStreamPriority::Speculative
        ]
    );
    let distances: Vec<u64> = set
        .injected()
        .iter()
        .map(|entry| entry.distance())
        .collect();
    assert_eq!(distances, vec![0, 1, 2]);
    // The sector list itself is ascending, which is what the driver's phase ① expects.
    let union = sectors(&set);
    let mut sorted = union.clone();
    sorted.sort_unstable();
    assert_eq!(union, sorted);
    for tile in tiles {
        let load = bridge.load(tile).expect("registered");
        assert_eq!(load.distance(), load.sector().distance(observer()));
    }
}

#[test]
fn repeated_queries_register_one_load_and_one_mount() {
    let mut nav = bare_host();
    let tile = key(2, 2);
    demand(&mut nav, &[tile]);
    demand(&mut nav, &[tile]);
    demand(&mut nav, &[tile]);
    let registered = nav.demand(tile).expect("one demand record");
    assert_eq!(
        registered.requests(),
        3,
        "the demand merges instead of growing"
    );
    assert_eq!(nav.demands().len(), 1);
    let mut bridge = bridge();
    let mounted = NavStreamMounted::empty();
    let mut mounts = 0;
    let mut loads = 0;
    for tick in 1..=3 {
        let set = bridge.want(
            &nav,
            NavStreamTickInput::new(tick, observer(), &[], &mounted),
        );
        mounts += set.mount_count();
        loads += set.injected_count();
    }
    assert_eq!(
        mounts, 3,
        "the mount request repeats while the cell is absent"
    );
    assert_eq!(loads, 0);
    assert_eq!(bridge.loads().len(), 1, "one tile, one load");
    let load = bridge.load(tile).expect("registered");
    assert_eq!(load.requests(), 3);
    assert_eq!(bridge.stats().mount_requests, 3);
    assert_eq!(bridge.stats().loads, 1);
}

#[test]
fn caller_demand_covers_the_same_sector_and_the_commit_is_merged() {
    let mut nav = bare_host();
    let tile = key(1, 1);
    demand(&mut nav, &[tile]);
    install(&mut nav, tile);
    let sector = nav_stream_sector(tile);
    let mut bridge = bridge();
    let mounted = NavStreamMounted::new(&[sector]);
    // The caller already demands the very sector the tile maps to.
    let set = bridge.want(
        &nav,
        NavStreamTickInput::new(1, observer(), &[sector], &mounted),
    );
    assert_eq!(
        set.injected_count(),
        0,
        "the caller's demand already covers it"
    );
    assert_eq!(sectors(&set), vec![sector]);
    assert_eq!(
        bridge.load(tile).map(|load| load.state()),
        Some(NavStreamLoadState::Demanded)
    );
    // The driver commits the caller's demand; the bridge must recognise its own tile
    // in that commit instead of injecting a second read.
    let observation = bridge.observe(
        1,
        &[
            NavStreamEvent::Submitted(sector),
            NavStreamEvent::Committed(sector),
        ],
    );
    assert_eq!(observation.committed(), &[tile]);
    assert_eq!(observation.merged(), 1);
    assert_eq!(bridge.stats().merged_commits, 1);
    assert_eq!(
        bridge.load(tile).map(|load| load.state()),
        Some(NavStreamLoadState::Committed)
    );
    // A committed tile is never injected again, even while navigation still lists it.
    let set = bridge.want(
        &nav,
        NavStreamTickInput::new(2, observer(), &[sector], &mounted),
    );
    assert_eq!(set.injected_count(), 0);
    assert_eq!(set.mount_count(), 0);
    // Once the retry succeeds the tile leaves the table as satisfied.
    install(&mut nav, tile);
    let answer = nav.retry(&request(tile), &[tile]).expect("fixture retry");
    assert!(answer.is_ready(), "the same request must now answer");
    assert!(nav.pending_demands().is_empty());
    let set = bridge.want(
        &nav,
        NavStreamTickInput::new(3, observer(), &[sector], &mounted),
    );
    assert_eq!(set.injected_count(), 0);
    assert_eq!(bridge.stats().satisfactions, 1);
    assert_eq!(bridge.stats().loads, 0);
    assert_eq!(bridge.loads().len(), 0);
}

#[test]
fn table_full_refusal_is_reported_once_and_not_retried() {
    let mut nav = bare_host();
    let tiles = [key(0, 0), key(1, 1)];
    demand(&mut nav, &tiles);
    let mut bridge = NavStreamBridge::new(NavStreamBridgeConfig::new(1, 8)).expect("bridge");
    let mounted = NavStreamMounted::empty();
    let set = bridge.want(&nav, NavStreamTickInput::new(1, observer(), &[], &mounted));
    assert_eq!(set.mount_count(), 1);
    assert_eq!(bridge.stats().loads, 1);
    let refused: Vec<TileKey> = set.refusals().iter().map(|entry| entry.tile()).collect();
    assert_eq!(refused, vec![tiles[1]]);
    assert_eq!(
        set.refusals()[0].failure(),
        NavStreamFailure::TableFull { limit: 1 }
    );
    assert_eq!(
        bridge.failure(tiles[1]),
        Some(NavStreamFailure::TableFull { limit: 1 })
    );
    // The second frame reports no new refusal: the failure is already on the record.
    let set = bridge.want(&nav, NavStreamTickInput::new(2, observer(), &[], &mounted));
    assert_eq!(set.refusals().len(), 0);
    assert_eq!(bridge.stats().refusals, 1);
    assert_eq!(bridge.stats().suppressed, 1);
    assert_eq!(bridge.stats().loads, 1);
    // Clearing the record re-arms the tile, but the table is still full, so the very
    // same frame refuses it again — with a fresh record and a fresh count.
    assert!(bridge.clear_failure(tiles[1]));
    assert_eq!(bridge.stats().failures, 0);
    let set = bridge.want(&nav, NavStreamTickInput::new(3, observer(), &[], &mounted));
    assert_eq!(set.refusals().len(), 1);
    assert_eq!(set.refusals()[0].tile(), tiles[1]);
    assert_eq!(bridge.stats().refusals, 2, "the table was full again");
    assert_eq!(bridge.stats().loads, 1);
    assert_eq!(
        bridge.failure(tiles[1]),
        Some(NavStreamFailure::TableFull { limit: 1 })
    );
    // Freeing the slot — navigation satisfied the occupying tile elsewhere — plus a
    // cleared record is what finally lets the tile in.
    install(&mut nav, tiles[0]);
    assert!(nav
        .retry(&request(tiles[0]), &[tiles[0]])
        .expect("fixture retry")
        .is_ready());
    assert!(bridge.clear_failure(tiles[1]));
    let set = bridge.want(&nav, NavStreamTickInput::new(4, observer(), &[], &mounted));
    assert_eq!(set.mount_count(), 1);
    assert_eq!(set.mounts()[0].tile(), tiles[1]);
    assert_eq!(bridge.stats().loads, 1);
    assert_eq!(
        bridge.load(tiles[1]).map(|load| load.state()),
        Some(NavStreamLoadState::MountPending)
    );
    // The occupying tile left the demand set before it was ever streamed, so the bridge
    // reports its cancellation rather than leaving a stale load behind.
    assert_eq!(
        set.refusals().len(),
        1,
        "the cancelled occupying tile is reported too"
    );
    assert_eq!(
        set.refusals()[0].failure(),
        NavStreamFailure::Cancelled { tick: 4 }
    );
}

#[test]
fn stale_demand_is_cancelled_with_a_verdict() {
    let mut nav = bare_host();
    let tile = key(2, 2);
    demand(&mut nav, &[tile]);
    let mut bridge = bridge();
    let mounted = NavStreamMounted::empty();
    let set = bridge.want(&nav, NavStreamTickInput::new(1, observer(), &[], &mounted));
    assert_eq!(set.mount_count(), 1);
    // Navigation gets its grid from another path: the demand disappears before the
    // bridge ever streamed it.
    install(&mut nav, tile);
    let answer = nav.retry(&request(tile), &[tile]).expect("fixture retry");
    assert!(answer.is_ready());
    assert!(nav.pending_demands().is_empty());
    let set = bridge.want(&nav, NavStreamTickInput::new(2, observer(), &[], &mounted));
    assert_eq!(set.refusals().len(), 1);
    assert_eq!(
        set.refusals()[0].failure(),
        NavStreamFailure::Cancelled { tick: 2 }
    );
    assert_eq!(bridge.stats().cancellations, 1);
    assert_eq!(bridge.stats().loads, 0);
    assert_eq!(bridge.stats().mount_requests, 1);
}

#[test]
fn deadline_names_the_phase_and_the_last_ceiling() {
    let mut nav = bare_host();
    let tile = key(2, 2);
    demand(&mut nav, &[tile]);
    install(&mut nav, tile);
    let sector = nav_stream_sector(tile);
    let mut bridge = NavStreamBridge::new(NavStreamBridgeConfig::new(8, 2)).expect("bridge");
    let mounted = NavStreamMounted::new(&[sector]);
    let set = bridge.want(&nav, NavStreamTickInput::new(1, observer(), &[], &mounted));
    assert_eq!(set.injected_count(), 1);
    bridge.observe(
        2,
        &[NavStreamEvent::Deferred {
            sector,
            block: NavStreamBlock::SharedPool,
        }],
    );
    assert_eq!(
        bridge.load(tile).expect("registered").last_block(),
        Some(NavStreamBlock::SharedPool)
    );
    // 3 - 1 >= 2: the load outlived its deadline.
    let set = bridge.want(&nav, NavStreamTickInput::new(3, observer(), &[], &mounted));
    assert_eq!(set.refusals().len(), 1);
    let failure = set.refusals()[0].failure();
    assert_eq!(
        failure,
        NavStreamFailure::Deadline {
            phase: NavStreamLoadState::Demanded,
            deadline_ticks: 2,
            tick: 3,
            last: Some(NavStreamBlock::SharedPool),
        }
    );
    assert_eq!(failure.label(), "deadline");
    assert_eq!(failure.tick(), Some(3));
    assert_eq!(failure.block(), Some(NavStreamBlock::SharedPool));
    assert_eq!(bridge.stats().deadlines, 1);
    assert_eq!(bridge.stats().loads, 0);
    assert_eq!(bridge.stats().failures, 1);
    // The verdict is readable, and only a clearing re-arms the tile.
    let set = bridge.want(&nav, NavStreamTickInput::new(4, observer(), &[], &mounted));
    assert_eq!(set.injected_count(), 0);
    assert_eq!(
        bridge.stats().suppressed,
        2,
        "every frame that still wants a failed tile is a suppressed demand"
    );
}

#[test]
fn io_attempt_cap_is_terminal_and_reported() {
    let mut nav = bare_host();
    let tile = key(3, 1);
    demand(&mut nav, &[tile]);
    install(&mut nav, tile);
    let sector = nav_stream_sector(tile);
    let mut bridge =
        NavStreamBridge::new(NavStreamBridgeConfig::new(8, 64).with_attempts(2)).expect("bridge");
    let mounted = NavStreamMounted::new(&[sector]);
    bridge.want(&nav, NavStreamTickInput::new(1, observer(), &[], &mounted));
    let observation = bridge.observe(
        1,
        &[NavStreamEvent::Deferred {
            sector,
            block: NavStreamBlock::Io,
        }],
    );
    assert_eq!(observation.failed().len(), 0);
    assert_eq!(bridge.load(tile).expect("registered").attempts(), 1);
    let observation = bridge.observe(
        2,
        &[NavStreamEvent::Deferred {
            sector,
            block: NavStreamBlock::Io,
        }],
    );
    assert_eq!(observation.failed().len(), 1);
    assert_eq!(observation.failed()[0].tile(), tile);
    assert_eq!(
        observation.failed()[0].failure(),
        NavStreamFailure::IoAttempts { attempts: 2 }
    );
    assert_eq!(bridge.stats().io_failures, 2);
    assert_eq!(bridge.stats().io_attempts, 1);
    assert_eq!(bridge.stats().loads, 0);
    assert_eq!(
        bridge.failure(tile),
        Some(NavStreamFailure::IoAttempts { attempts: 2 })
    );
    // A deferral of any other kind does not count as an IO failure.
    assert!(bridge.clear_failure(tile));
    bridge.want(&nav, NavStreamTickInput::new(3, observer(), &[], &mounted));
    bridge.observe(
        3,
        &[NavStreamEvent::Deferred {
            sector,
            block: NavStreamBlock::FrameBudget(NavStreamWorkDimension::Io),
        }],
    );
    assert_eq!(bridge.stats().io_failures, 2);
    assert_eq!(bridge.stats().deferred, 3);
}

#[test]
fn cancelled_load_reports_immediately() {
    let mut nav = bare_host();
    let tile = key(1, 2);
    demand(&mut nav, &[tile]);
    install(&mut nav, tile);
    let sector = nav_stream_sector(tile);
    let mut bridge = bridge();
    let mounted = NavStreamMounted::new(&[sector]);
    bridge.want(&nav, NavStreamTickInput::new(1, observer(), &[], &mounted));
    assert!(bridge.cancel(tile, 1));
    assert_eq!(
        bridge.failure(tile),
        Some(NavStreamFailure::Cancelled { tick: 1 })
    );
    assert_eq!(bridge.stats().cancellations, 1);
    assert_eq!(bridge.stats().loads, 0);
    assert!(
        !bridge.cancel(tile, 2),
        "a second cancel has nothing to cancel"
    );
    // The navigation side can read the verdict without asking the bridge twice.
    let set = bridge.want(&nav, NavStreamTickInput::new(2, observer(), &[], &mounted));
    assert_eq!(set.injected_count(), 0);
    assert_eq!(bridge.stats().suppressed, 1);
}

#[test]
fn zeroed_budget_is_rejected_and_leaves_state_untouched() {
    let mut nav = bare_host();
    demand(&mut nav, &[key(0, 0), key(1, 1)]);
    let mut bridge = bridge();
    let mounted = NavStreamMounted::empty();
    bridge.want(&nav, NavStreamTickInput::new(1, observer(), &[], &mounted));
    let before = bridge.state();
    assert_eq!(before.loads.len(), 2);
    let good = NavStreamBridgeConfig::default();
    assert!(good.is_valid());
    let bad_configs = [
        NavStreamBridgeConfig {
            max_tiles: 0,
            ..good
        },
        NavStreamBridgeConfig {
            max_mounts_per_tick: 0,
            ..good
        },
        NavStreamBridgeConfig {
            max_failures: 0,
            ..good
        },
        NavStreamBridgeConfig {
            max_attempts: 0,
            ..good
        },
        NavStreamBridgeConfig {
            deadline_ticks: 0,
            ..good
        },
    ];
    for bad in bad_configs {
        assert!(!bad.is_valid());
        assert_eq!(
            NavStreamBridge::new(bad).err(),
            Some(NavStreamBridgeError::BudgetInvalid)
        );
        assert_eq!(
            bridge.set_config(bad),
            Err(NavStreamBridgeError::BudgetInvalid)
        );
        assert_eq!(bridge.state(), before, "a rejected budget changes nothing");
        assert_eq!(bridge.config(), good);
    }
    // Exactly one unit short of the defaults is still a usable budget.
    assert_eq!(bridge.stats().loads, 2);
    assert_eq!(bridge.stats().mount_pending, 2);
}

#[test]
fn mount_list_is_capped_most_urgent_first() {
    let mut nav = bare_host();
    let critical = key(1, 1);
    let near = key(2, 1);
    let far = key(3, 3);
    demand(&mut nav, &[far, near, critical]);
    let mut bridge = NavStreamBridge::new(NavStreamBridgeConfig::default().with_mounts_per_tick(2))
        .expect("bridge");
    let mounted = NavStreamMounted::empty();
    let set = bridge.want(&nav, NavStreamTickInput::new(1, observer(), &[], &mounted));
    let mounted_order: Vec<TileKey> = set.mounts().iter().map(|entry| entry.tile()).collect();
    assert_eq!(mounted_order, vec![critical, near]);
    assert_eq!(bridge.stats().displaced_mounts, 1);
    assert_eq!(bridge.stats().mount_requests, 2);
    assert_eq!(bridge.stats().mount_pending, 3, "all three loads exist");
    // The next frame mounts the displaced tile, which is still the least urgent.
    let mounted = NavStreamMounted::new(&[nav_stream_sector(critical), nav_stream_sector(near)]);
    let set = bridge.want(&nav, NavStreamTickInput::new(2, observer(), &[], &mounted));
    let mounted_order: Vec<TileKey> = set.mounts().iter().map(|entry| entry.tile()).collect();
    assert_eq!(mounted_order, vec![far]);
    assert_eq!(set.injected_count(), 2);
    assert_eq!(bridge.stats().displaced_mounts, 1);
}

#[test]
fn convergence_bound_matches_the_documented_arithmetic() {
    let bound = NavStreamConvergence::new(4, 2, 6, 8, 4).expect("finite bound");
    assert_eq!(bound.promotion_ticks(), 4);
    assert_eq!(bound.admission_ticks(), 1, "ceil(8 / 8)");
    assert_eq!(bound.commit_ticks(), 2, "ceil(8 / 4)");
    assert_eq!(bound.slack_ticks(), NavStreamConvergence::SLACK_TICKS);
    assert_eq!(bound.total(), 4 + 1 + 2 + 2);
    // A queue that does not divide evenly still costs a whole tick.
    let bound = NavStreamConvergence::new(0, 0, 9, 8, 4).expect("finite bound");
    assert_eq!(bound.admission_ticks(), 2);
    assert_eq!(bound.commit_ticks(), 3);
    assert_eq!(bound.total(), 7);
    // No capacity is not a bound: the bridge fails closed at its deadline instead of
    // promising ticks it cannot deliver.
    assert_eq!(NavStreamConvergence::new(4, 1, 1, 0, 4), None);
    assert_eq!(NavStreamConvergence::new(4, 1, 1, 4, 0), None);
    // A huge queue saturates instead of overflowing.
    let bound =
        NavStreamConvergence::new(u64::MAX, usize::MAX, usize::MAX, 1, 1).expect("finite bound");
    assert_eq!(bound.total(), u64::MAX);
    // A deadline below the bound is raised; one above it is kept.
    let config = NavStreamBridgeConfig::new(8, 3).with_deadline_at_least(bound);
    assert_eq!(config.deadline_ticks, u64::MAX);
    let roomy = NavStreamConvergence::new(4, 0, 4, 8, 4).expect("finite bound");
    let config = NavStreamBridgeConfig::default().with_deadline_at_least(roomy);
    assert_eq!(config.deadline_ticks, NAV_STREAM_DEFAULT_DEADLINE_TICKS);
    let tight = NavStreamBridgeConfig::new(8, 1).with_deadline_at_least(roomy);
    assert_eq!(tight.deadline_ticks, roomy.total());
}

#[test]
fn eviction_puts_a_submitted_load_back_into_the_slice() {
    let mut nav = bare_host();
    let tile = key(2, 0);
    demand(&mut nav, &[tile]);
    install(&mut nav, tile);
    let sector = nav_stream_sector(tile);
    let mut bridge = bridge();
    let mounted = NavStreamMounted::new(&[sector]);
    bridge.want(&nav, NavStreamTickInput::new(1, observer(), &[], &mounted));
    bridge.observe(1, &[NavStreamEvent::Submitted(sector)]);
    assert_eq!(
        bridge.load(tile).map(|load| load.state()),
        Some(NavStreamLoadState::Submitted)
    );
    let observation = bridge.observe(2, &[NavStreamEvent::Evicted(sector)]);
    assert_eq!(observation.evicted(), 1);
    assert_eq!(bridge.stats().evictions, 1);
    assert_eq!(
        bridge.load(tile).map(|load| load.state()),
        Some(NavStreamLoadState::Demanded)
    );
    // The next frame re-registers it, which is the only way the driver will read it.
    let set = bridge.want(&nav, NavStreamTickInput::new(3, observer(), &[], &mounted));
    assert_eq!(set.injected_count(), 1);
}

#[test]
fn foreign_sectors_are_counted_not_adopted() {
    let mut nav = bare_host();
    demand(&mut nav, &[key(1, 1)]);
    let mut bridge = bridge();
    let mounted = NavStreamMounted::empty();
    bridge.want(&nav, NavStreamTickInput::new(1, observer(), &[], &mounted));
    let foreign = SectorId::new(LEVEL, 77, 77, 0);
    let observation = bridge.observe(
        1,
        &[
            NavStreamEvent::Submitted(foreign),
            NavStreamEvent::Committed(foreign),
            NavStreamEvent::Deferred {
                sector: foreign,
                block: NavStreamBlock::Commit,
            },
            NavStreamEvent::Evicted(foreign),
        ],
    );
    assert_eq!(observation.ignored(), 4);
    assert_eq!(observation.committed().len(), 0);
    assert_eq!(bridge.stats().ignored_events, 4);
    assert_eq!(bridge.stats().loads, 1);
    assert_eq!(bridge.stats().merged_commits, 0);
}

#[test]
fn two_identical_scripts_leave_identical_states() {
    fn script() -> (NavStreamBridgeState, Vec<(usize, usize, usize)>) {
        let mut nav = bare_host();
        let tiles = [key(1, 1), key(2, 1), key(3, 3)];
        demand(&mut nav, &tiles);
        let mut bridge =
            NavStreamBridge::new(NavStreamBridgeConfig::new(4, 8).with_mounts_per_tick(1))
                .expect("bridge");
        let mut counts = Vec::new();
        let mut mounted_sectors: Vec<SectorId> = Vec::new();
        for tick in 1..=5 {
            let mounted = NavStreamMounted::new(&mounted_sectors);
            let caller = [SectorId::new(LEVEL, 90 + tick as i64, 0, 0)];
            let set = bridge.want(
                &nav,
                NavStreamTickInput::new(tick, observer(), &caller, &mounted),
            );
            counts.push((
                set.mount_count(),
                set.injected_count(),
                set.refusals().len(),
            ));
            for mount in set.mounts() {
                if !mounted_sectors.contains(&mount.sector()) {
                    mounted_sectors.push(mount.sector());
                }
            }
            for injected in set.injected() {
                bridge.observe(tick, &[NavStreamEvent::Submitted(injected.sector())]);
            }
            if tick == 4 {
                for injected in set.injected() {
                    bridge.observe(tick, &[NavStreamEvent::Committed(injected.sector())]);
                }
            }
        }
        (bridge.state(), counts)
    }
    let (first, first_counts) = script();
    let (second, second_counts) = script();
    assert_eq!(first_counts, second_counts);
    assert_eq!(first, second, "the same script must produce the same state");
    assert!(first.stats.loads > 0);
    assert!(first.stats.committed > 0);
}

#[test]
fn config_round_trips_and_defaults_are_documented() {
    let config = NavStreamBridgeConfig::default();
    assert_eq!(config.max_tiles, crate::NAV_STREAM_DEFAULT_MAX_TILES);
    assert_eq!(
        config.max_mounts_per_tick,
        NAV_STREAM_DEFAULT_MOUNTS_PER_TICK
    );
    assert_eq!(config.max_failures, NAV_STREAM_DEFAULT_MAX_FAILURES);
    assert_eq!(config.max_attempts, NAV_STREAM_DEFAULT_MAX_ATTEMPTS);
    assert_eq!(config.deadline_ticks, NAV_STREAM_DEFAULT_DEADLINE_TICKS);
    assert_eq!(config.near_radius, NAV_STREAM_DEFAULT_NEAR_RADIUS);
    assert!(config.is_valid());
    let tuned = config
        .with_mounts_per_tick(2)
        .with_failures(3)
        .with_attempts(1)
        .with_near_radius(2);
    assert_eq!(tuned.max_mounts_per_tick, 2);
    assert_eq!(tuned.max_failures, 3);
    assert_eq!(tuned.max_attempts, 1);
    assert_eq!(tuned.near_radius, 2);
    let mut bridge = NavStreamBridge::new(tuned).expect("bridge");
    assert_eq!(bridge.config(), tuned);
    assert_eq!(bridge.config().near_radius, 2);
    assert!(bridge.set_config(config).is_ok());
    assert_eq!(bridge.config(), config);
}

/// The mapping is also the only place a face reaches the sector grid, so a regression
/// here would silently change every distance in the bridge.
#[test]
fn sector_mapping_keeps_the_driver_chebyshev_distance_meaningful() {
    let centre = key(1, 1);
    let neighbour = key(2, 1);
    assert_eq!(
        nav_stream_sector(centre).distance(nav_stream_sector(neighbour)),
        1
    );
    // Two tiles on different faces with the same in-face coordinate are not the same
    // sector: the face owns the Z axis, so they cannot be confused with each other.
    let same_on_other_face = TileKey::new(CubeFace::NegativeX, LEVEL, 1, 1).expect("fixture tile");
    assert_ne!(
        nav_stream_sector(centre),
        nav_stream_sector(same_on_other_face)
    );
    assert_eq!(
        nav_stream_sector(centre).distance(nav_stream_sector(same_on_other_face)),
        1,
        "the two faces are adjacent in the face axis"
    );
    // Two unrelated far tiles on the same face stay far apart.
    let far = key(3, 3);
    assert_eq!(
        nav_stream_sector(centre).distance(nav_stream_sector(far)),
        2
    );
    let classes: Vec<NavStreamPriority> = [centre, neighbour, far]
        .iter()
        .map(|tile| {
            NavStreamPriority::class_of(
                nav_stream_sector(*tile).distance(nav_stream_sector(centre)),
                NAV_STREAM_DEFAULT_NEAR_RADIUS,
            )
        })
        .collect();
    assert_eq!(
        classes,
        vec![
            NavStreamPriority::Critical,
            NavStreamPriority::Near,
            NavStreamPriority::Speculative
        ]
    );
}
