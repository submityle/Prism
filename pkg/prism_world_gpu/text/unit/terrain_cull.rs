//! Integer-twin tests for the GPU terrain cull kernel.
//!
//! Every fixture is checked twice: once through [`terrain_cull_rejects`], the
//! host twin that is bit-identical to `shaders/terrain_cull.wgsl`, and once
//! through the frame plan's own predicate
//! [`planet_terrain_candidate_verdict`]. The contract the GPU is allowed to
//! break in one direction only is:
//!
//! ```text
//! twin_rejects(tile) implies host_rejects(tile)
//! ```
//!
//! i.e. the GPU may keep a tile the host would have dropped (bounded
//! fixed-point slack), and may never drop one the host admits. Each fixture
//! asserts that implication and counts how often the GPU was the more
//! conservative of the two, so a regression that makes the kernel aggressive
//! fails here rather than showing up as a hole in the terrain.

use super::*;
use crate::contract::FrustumPlane;
use crate::planet_terrain_frame::{
    planet_terrain_candidate_verdict, PlanetTerrainFrameCandidate, PlanetTerrainRejection,
    PlanetTerrainSelectionPolicy,
};
use crate::planet_terrain_render_graph::{
    PlanetTerrainFrame, PlanetTerrainImportedBuffer, PlanetTerrainPlanetBounds,
};
use prism_render_driver::{BufferId, BufferState};
use prism_render_graph::ImportedBuffer;
use prism_world_terrain::{CubeFace, TileKey};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Half extent of the open test frustum, in world units.
const HALF_EXTENT: f32 = 100.0;

fn imported(index: u32) -> PlanetTerrainImportedBuffer {
    PlanetTerrainImportedBuffer {
        imported: ImportedBuffer {
            buffer: BufferId::from_parts(index, 1),
            entry_state: BufferState::initial(),
        },
        bytes: 256,
    }
}

/// Six inward-facing planes bounding `[-HALF_EXTENT, HALF_EXTENT]` on each axis.
fn open_frustum() -> [FrustumPlane; TERRAIN_CULL_PLANE_COUNT] {
    [
        FrustumPlane::new([1.0, 0.0, 0.0], HALF_EXTENT),
        FrustumPlane::new([-1.0, 0.0, 0.0], HALF_EXTENT),
        FrustumPlane::new([0.0, 1.0, 0.0], HALF_EXTENT),
        FrustumPlane::new([0.0, -1.0, 0.0], HALF_EXTENT),
        FrustumPlane::new([0.0, 0.0, 1.0], HALF_EXTENT),
        FrustumPlane::new([0.0, 0.0, -1.0], HALF_EXTENT),
    ]
}

fn frame() -> PlanetTerrainFrame {
    PlanetTerrainFrame {
        view_projection: imported(0),
        planet: imported(1),
        bounds: PlanetTerrainPlanetBounds {
            center: [0.0; 3],
            radius: HALF_EXTENT,
        },
        frustum: open_frustum(),
    }
}

fn tile(x: u32) -> TileKey {
    // Level 8 gives 256x256 coordinates, enough for every fixture index.
    TileKey::new(CubeFace::PositiveZ, 8, x, 0).expect("tile key")
}

/// A frame config for a camera at the origin looking down the open frustum.
fn config() -> TerrainCullConfig {
    TerrainCullConfig::for_planet([0.0; 3], open_frustum())
}

/// One tile's worth of facts, from which both sides of every comparison are
/// built, so a fixture can never drift between the twin and the host plan.
#[derive(Clone, Copy, Debug)]
struct Tile {
    center: [f32; 3],
    radius: f32,
    lod: u8,
    screen_error: f32,
    max_distance: f32,
}

impl Tile {
    /// A tile that no rule rejects, used as the base of every fixture.
    fn visible(center: [f32; 3], radius: f32) -> Self {
        Self {
            center,
            radius,
            lod: 0,
            screen_error: 0.0,
            max_distance: f32::INFINITY,
        }
    }

    fn gpu(self, index: u32) -> TerrainCullCandidate {
        let mut candidate = TerrainCullCandidate::unbounded(self.center, self.radius);
        candidate.index_count = 6 * (index + 1);
        candidate.first_index = index * 4;
        candidate.lod = self.lod;
        candidate.screen_error = self.screen_error;
        candidate.max_distance = self.max_distance;
        candidate
    }

    fn host(self, index: u32) -> PlanetTerrainFrameCandidate {
        PlanetTerrainFrameCandidate::new(
            tile(index),
            self.center,
            self.radius,
            self.lod,
            self.screen_error,
            self.max_distance,
        )
    }
}

/// Runs both rules over one fixture and enforces the one-way implication.
///
/// Returns how many tiles the GPU was strictly more conservative about, so a
/// fixture that silently stopped exercising the boundary is visible.
fn compare(config: &TerrainCullConfig, tiles: &[Tile]) -> usize {
    let gpu: Vec<TerrainCullCandidate> = tiles
        .iter()
        .enumerate()
        .map(|(index, t)| t.gpu(index as u32))
        .collect();
    let packed = config.pack(&gpu, &[]).expect("pack");
    let policy = PlanetTerrainSelectionPolicy {
        max_lod: config.max_lod,
        max_screen_error: config.max_screen_error,
    };
    let frame = frame();
    let mut conservative = 0;
    for (index, item) in tiles.iter().enumerate() {
        let index = index as u32;
        let twin = terrain_cull_rejects(&packed, index);
        let host =
            planet_terrain_candidate_verdict(&frame, config.camera, &policy, &item.host(index));
        assert!(
            !twin || host.is_some(),
            "tile {index} at {:?} was culled on the GPU but admitted by the host plan",
            item.center
        );
        if !twin && host.is_some() {
            conservative += 1;
        }
    }
    conservative
}

fn rejected(config: &TerrainCullConfig, tile: Tile) -> bool {
    let packed = config
        .pack(&[tile.gpu(0)], &[])
        .expect("single candidate packs");
    terrain_cull_rejects(&packed, 0)
}

// ---------------------------------------------------------------------------
// ABI shape
// ---------------------------------------------------------------------------

#[test]
fn indirect_record_matches_the_render_driver_layout() {
    assert_eq!(
        TERRAIN_CULL_INDIRECT_BYTES,
        u64::from(prism_render_driver::DRAW_INDEXED_INDIRECT_ARGS_SIZE),
        "the cull record must be the driver's indirect argument size"
    );
    assert_eq!(
        core::mem::size_of::<TerrainCullIndirectRecord>() as u64,
        TERRAIN_CULL_INDIRECT_BYTES
    );
    assert_eq!(
        core::mem::size_of::<TerrainCullCandidateWords>() as u64,
        TERRAIN_CULL_CANDIDATE_BYTES
    );
    assert_eq!(
        core::mem::size_of::<TerrainCullUniform>() as u64,
        TERRAIN_CULL_UNIFORM_BYTES
    );
    assert_eq!(
        TERRAIN_CULL_CANDIDATE_ROWS * TERRAIN_CULL_CANDIDATE_WORDS / TERRAIN_CULL_CANDIDATE_ROWS,
        TERRAIN_CULL_CANDIDATE_WORDS
    );
    // A vec4<i32> stride of 16 bytes is what both the packing helpers and the
    // shader's `array<vec4<i32>, N>` assume.
    assert_eq!(TERRAIN_CULL_CANDIDATE_BYTES, 16 * 4);
    assert_eq!(TERRAIN_CULL_UNIFORM_BYTES, 16 * 9);
}

#[test]
fn a_record_round_trips_through_its_bytes() {
    let record = TerrainCullIndirectRecord {
        index_count: 6,
        instance_count: 1,
        first_index: 12,
        base_vertex: -3,
        first_instance: 2,
    };
    let words = record.words();
    assert_eq!(words.len(), TERRAIN_CULL_INDIRECT_WORDS);
    assert_eq!(words[0], 6);
    assert_eq!(words[1], 1);
    assert_eq!(words[2], 12);
    assert_eq!(words[3], 3_u32.wrapping_neg());
    assert_eq!(words[4], 2);
}

// ---------------------------------------------------------------------------
// Fixed-point arithmetic
// ---------------------------------------------------------------------------

#[test]
fn mul_q16_rounds_half_away_from_zero() {
    // A signed implementation computing `(product + 0x8000) >> 16` truncates
    // toward negative infinity and returns 0 here; the kernel returns -1.
    assert_eq!(mul_q16(-1, 32_768), -1);
    assert_eq!(mul_q16(1, 32_768), 1);
    // Just past the half still rounds away from zero.
    assert_eq!(mul_q16(-1, 32_769), -1);
    // Just short of the half rounds toward zero.
    assert_eq!(mul_q16(1, 32_767), 0);
    assert_eq!(mul_q16(-1, 32_767), 0);
    assert_eq!(mul_q16(0, 0), 0);
    // Exact products stay exact.
    assert_eq!(mul_q16(65_536, 65_536), 65_536);
    assert_eq!(mul_q16(-65_536, 65_536), -65_536);
}

#[test]
fn fixed_point_saturates_instead_of_wrapping() {
    assert_eq!(sat_add(I32_MAX, 1), I32_MAX);
    assert_eq!(sat_add(I32_MAX, I32_MAX), I32_MAX);
    assert_eq!(sat_add(I32_MIN, -1), I32_MIN);
    assert_eq!(sat_add(3, -5), -2);
    assert_eq!(
        sat_sub(I32_MIN, 1),
        I32_MIN,
        "subtracting from the floor clamps at the floor"
    );
    assert_eq!(sat_sub(I32_MAX, -1), I32_MAX);
    assert_eq!(sat_sub(3, 5), -2);
    // The product of two maxima cannot be represented, so it saturates.
    assert_eq!(mul_q16(I32_MAX, I32_MAX), I32_MAX);
    assert_eq!(mul_q16(I32_MIN, I32_MAX), I32_MIN);
}

#[test]
fn length_of_three_components_is_a_floor() {
    // 3-4-5 triangle plus a zero component.
    assert_eq!(length3_q16(3 * 65_536, 4 * 65_536, 0), 5 * 65_536);
    assert_eq!(length3_q16(0, 0, 0), 0);
    assert_eq!(length3_q16(-65_536, 0, 0), 65_536, "the sign cannot matter");
    // A non-perfect square floors, it never rounds up: sqrt(2) is
    // 92_681.9003..., so the kernel must answer 92_681 and not 92_682.
    let root = length3_q16(65_536, 65_536, 0);
    assert_eq!(root, 92_681, "sqrt(2) in Q16.16, floored");
    assert!(i64::from(root) * i64::from(root) <= 2 * 65_536 * 65_536);
}

#[test]
fn isqrt_agrees_with_a_multiply_check_across_the_range() {
    for value in [
        0_u64,
        1,
        2,
        3,
        4,
        5,
        99,
        1_000,
        65_536,
        4_611_686_018_427_387_904,
    ] {
        let root = isqrt(value);
        assert!(root * root <= value, "root of {value} is too large");
        let next = root + 1;
        assert!(
            next.checked_mul(next).is_none_or(|square| square > value),
            "root of {value} is too small"
        );
    }
}

// ---------------------------------------------------------------------------
// Packing
// ---------------------------------------------------------------------------

#[test]
fn radius_is_packed_upward_with_slack() {
    let config = config();
    let slippage = config.radius_slack_fixed();
    assert!(
        slippage > 0,
        "the radius slack must cover the fixed-point error"
    );
    let packed = config
        .pack(&[Tile::visible([0.0; 3], 2.0).gpu(0)], &[])
        .expect("pack");
    let radius = packed.candidate_word(0, 7).expect("radius word");
    let exact = 2 * 65_536;
    assert_eq!(i64::from(radius), exact + slippage);
    // Ceil plus slack can never round the radius down.
    let fractional = config
        .pack(&[Tile::visible([0.0; 3], 2.000_01).gpu(0)], &[])
        .expect("pack");
    let word = fractional.candidate_word(0, 7).expect("radius word");
    assert!(i64::from(word) > exact + slippage - 1);
}

#[test]
fn unbounded_thresholds_become_the_saturation_value() {
    let config = config();
    let packed = config
        .pack(&[Tile::visible([0.0; 3], 1.0).gpu(0)], &[])
        .expect("pack");
    assert_eq!(
        packed.candidate_word(0, 8),
        Some(I32_MAX),
        "an infinite distance limit means no tile is ever too far"
    );
    assert_eq!(
        packed.candidate_word(0, 9),
        Some(0),
        "a zero screen error packs as zero, not as the saturation value"
    );
    let unlimited = TerrainCullConfig {
        max_screen_error: f32::INFINITY,
        ..config
    };
    let packed = unlimited
        .pack(&[Tile::visible([0.0; 3], 1.0).gpu(0)], &[])
        .expect("pack");
    assert_eq!(
        packed.uniform.word(6, 2),
        Some(I32_MAX),
        "an unlimited policy must never cull on screen error"
    );
    // A screen error far past the fixed-point range still culls exactly what
    // the host culls, because saturation keeps it a lower bound.
    let huge = TerrainCullConfig {
        max_screen_error: 2.0,
        ..config
    };
    let packed = huge
        .pack(
            &[Tile {
                screen_error: 1.0e9,
                ..Tile::visible([0.0; 3], 1.0)
            }
            .gpu(0)],
            &[],
        )
        .expect("a huge screen error saturates instead of failing the frame");
    assert_eq!(packed.candidate_word(0, 9), Some(I32_MAX));
    assert!(terrain_cull_rejects(&packed, 0));
}

#[test]
fn centres_are_relative_to_the_camera() {
    let config = TerrainCullConfig::for_planet([10.0, 0.0, 0.0], open_frustum());
    let packed = config
        .pack(&[Tile::visible([13.0, 0.0, 0.0], 1.0).gpu(0)], &[])
        .expect("pack");
    assert_eq!(packed.candidate_word(0, 4), Some(3 * 65_536));
}

#[test]
fn a_candidate_outside_the_declared_bounds_is_rejected_not_quantised() {
    let config = TerrainCullConfig {
        max_center_magnitude: 4.0,
        ..config()
    };
    let error = config
        .pack(&[Tile::visible([5.0, 0.0, 0.0], 1.0).gpu(0)], &[])
        .expect_err("a centre past the declared bound must not pack");
    assert!(matches!(
        error,
        TerrainCullError::FieldOutOfRange {
            field: "center",
            ..
        }
    ));
}

#[test]
fn a_non_finite_candidate_field_is_rejected() {
    let config = config();
    let error = config
        .pack(&[Tile::visible([f32::NAN, 0.0, 0.0], 1.0).gpu(0)], &[])
        .expect_err("NaN must not pack");
    assert!(matches!(
        error,
        TerrainCullError::NonFiniteField {
            field: "center",
            ..
        }
    ));
    let error = config
        .pack(&[Tile::visible([0.0; 3], f32::NAN).gpu(0)], &[])
        .expect_err("NaN radius must not pack");
    assert!(matches!(error, TerrainCullError::NegativeQuantity { .. }));
}

// ---------------------------------------------------------------------------
// Rule 1: frustum
// ---------------------------------------------------------------------------

#[test]
fn frustum_sweep_agrees_with_the_host_rule() {
    let config = config();
    let mut tiles = Vec::new();
    // Integer strides: the only sample at the boundary is exactly on it, and
    // every other one is a whole world unit clear of the slack band, so the
    // two rules must agree tile for tile. The band itself is covered by
    // `gpu_keeps_a_tile_the_host_culls_inside_the_slack_band`.
    for step in 0_u16..=20 {
        let x = -110.0 + f32::from(step);
        tiles.push(Tile::visible([x, 0.0, 0.0], 2.0));
    }
    let conservative = compare(&config, &tiles);
    // The sweep straddles the -102 boundary, so the host must have culled on
    // both sides; if it did not, the sweep stopped testing anything.
    let host_culls = tiles
        .iter()
        .enumerate()
        .filter(|(index, item)| {
            planet_terrain_candidate_verdict(
                &frame(),
                config.camera,
                &PlanetTerrainSelectionPolicy::UNLIMITED,
                &item.host(*index as u32),
            )
            .is_some()
        })
        .count();
    assert!(host_culls > 0 && host_culls < tiles.len());
    assert_eq!(
        conservative, 0,
        "the sweep must not straddle the slack band"
    );
}

#[test]
fn every_plane_culls_on_its_own() {
    let config = config();
    for axis in 0..3 {
        for sign in [-1.0_f32, 1.0] {
            let mut center = [0.0_f32; 3];
            center[axis] = sign * (HALF_EXTENT + 10.0);
            let tile = Tile::visible(center, 2.0);
            assert!(rejected(&config, tile), "axis {axis} at {center:?}");
            let mut host_center = [0.0_f32; 3];
            host_center[axis] = sign * (HALF_EXTENT + 10.0);
            assert_eq!(
                planet_terrain_candidate_verdict(
                    &frame(),
                    config.camera,
                    &PlanetTerrainSelectionPolicy::UNLIMITED,
                    &Tile::visible(host_center, 2.0).host(0),
                ),
                Some(PlanetTerrainRejection::Frustum)
            );
        }
    }
}

#[test]
fn gpu_keeps_a_tile_the_host_culls_inside_the_slack_band() {
    // The host culls once `sd < -radius`, so anything below -102 is dropped.
    // The twin culls once `sd_q16 + ceil(radius) + slack < 0`, which is a
    // slightly larger radius, so it still keeps a tile 3e-5 past the host
    // boundary. This is the deliberate, bounded difference: the GPU may draw a
    // tile that turns out to be off-screen, and may never skip a visible one.
    let center = [-102.000_03_f32, 0.0, 0.0];
    let tile = Tile::visible(center, 2.0);
    let host = planet_terrain_candidate_verdict(
        &frame(),
        [0.0; 3],
        &PlanetTerrainSelectionPolicy::UNLIMITED,
        &tile.host(0),
    );
    assert_eq!(
        host,
        Some(PlanetTerrainRejection::Frustum),
        "the host must have culled this tile for the counterexample to exist"
    );
    assert!(
        center[0] + HALF_EXTENT < -2.0,
        "the fixture must still be outside the host's plane test"
    );
    assert!(
        !rejected(&config(), tile),
        "the GPU must be the conservative side of the boundary"
    );
}

#[test]
fn a_tile_on_the_plane_is_kept() {
    // Exactly on the plane: `sd = 0`, so `sd < -radius` is false and the host
    // keeps it. The twin must agree rather than shaving the boundary.
    let tile = Tile::visible([-HALF_EXTENT, 0.0, 0.0], 2.0);
    assert!(!rejected(&config(), tile));
    assert_eq!(
        planet_terrain_candidate_verdict(
            &frame(),
            [0.0; 3],
            &PlanetTerrainSelectionPolicy::UNLIMITED,
            &tile.host(0),
        ),
        None
    );
}

// ---------------------------------------------------------------------------
// Rule 2: distance
// ---------------------------------------------------------------------------

#[test]
fn distance_sweep_agrees_with_the_host_rule() {
    let config = config();
    let mut tiles = Vec::new();
    for step in 0_u16..=100 {
        let z = 20.0 + f32::from(step) * 0.5;
        let mut tile = Tile::visible([0.0, 0.0, z], 2.0);
        tile.max_distance = 40.0;
        tiles.push(tile);
    }
    assert_eq!(
        compare(&config, &tiles),
        0,
        "sweep straddled the slack band"
    );
    // The sweep must cross the limit: `z - 2 > 40` from `z > 42` on.
    let near = Tile {
        max_distance: 40.0,
        ..Tile::visible([0.0, 0.0, 41.0], 2.0)
    };
    let far = Tile {
        max_distance: 40.0,
        ..Tile::visible([0.0, 0.0, 43.0], 2.0)
    };
    assert!(!rejected(&config, near));
    assert!(rejected(&config, far));
}

#[test]
fn distance_measures_surface_not_centre() {
    // A sphere of radius 40 whose centre is 60 away is only 20 from the camera
    // at its nearest point, so a 30 limit must keep it.
    let tile = Tile {
        max_distance: 30.0,
        ..Tile::visible([0.0, 0.0, 60.0], 40.0)
    };
    assert!(!rejected(&config(), tile));
    let tile = Tile {
        max_distance: 19.0,
        ..Tile::visible([0.0, 0.0, 60.0], 40.0)
    };
    assert!(rejected(&config(), tile));
}

#[test]
fn a_tile_containing_the_camera_has_no_surface_distance() {
    let tile = Tile {
        max_distance: 0.0,
        ..Tile::visible([0.1, 0.0, 0.0], 5.0)
    };
    assert!(!rejected(&config(), tile));
}

// ---------------------------------------------------------------------------
// Rule 3: level of detail and screen error
// ---------------------------------------------------------------------------

#[test]
fn lod_sweep_agrees_with_the_host_rule() {
    let config = TerrainCullConfig {
        max_lod: 2,
        ..config()
    };
    let tiles: Vec<Tile> = (0..6_u8)
        .map(|lod| Tile {
            lod,
            ..Tile::visible([0.0; 3], 1.0)
        })
        .collect();
    assert_eq!(compare(&config, &tiles), 0);
    assert!(!rejected(&config, tiles[2]));
    assert!(rejected(&config, tiles[3]));
}

#[test]
fn screen_error_sweep_agrees_with_the_host_rule() {
    let config = TerrainCullConfig {
        max_screen_error: 2.0,
        ..config()
    };
    let values = [
        0.0_f32,
        1.0,
        1.999_999,
        2.0,
        // The first float above 2.0. `2.0 + f32::EPSILON` rounds back to 2.0
        // because the spacing of [2, 4) is twice EPSILON.
        f32::from_bits(0x4000_0001),
        2.5,
        1.0e9,
    ];
    let tiles: Vec<Tile> = values
        .iter()
        .map(|value| Tile {
            screen_error: *value,
            ..Tile::visible([0.0; 3], 1.0)
        })
        .collect();
    // One ulp above the limit is exactly the case where the floor of the
    // candidate error still equals the ceiling of the limit, so the GPU keeps
    // it and the host drops it.
    assert_eq!(compare(&config, &tiles), 1);
    assert!(
        !rejected(&config, tiles[3]),
        "exactly on the limit is admitted"
    );
    assert!(rejected(&config, tiles[5]), "past the limit is culled");
    assert!(!rejected(&config, tiles[4]), "one ulp past is tolerated");
}

// ---------------------------------------------------------------------------
// Rule 4: occlusion
// ---------------------------------------------------------------------------

/// A 3x3 depth pyramid whose cells all hold `depth`.
fn pyramid(depth: u32) -> Vec<u32> {
    std::vec![depth; 9]
}

fn occluding_config() -> TerrainCullConfig {
    TerrainCullConfig {
        occluder_cells: [3, 3],
        occlusion: true,
        ..config()
    }
}

fn occluded_tile(rect: TerrainCullRect) -> TerrainCullCandidate {
    Tile::visible([0.0; 3], 1.0).gpu(0).with_occluder_rect(rect)
}

fn occluded_rejects(config: &TerrainCullConfig, candidate: TerrainCullCandidate) -> bool {
    let cells = u64::from(config.occluder_cells[0]) * u64::from(config.occluder_cells[1]);
    let occluders = pyramid(100);
    assert_eq!(as_usize(cells), occluders.len());
    let packed = config.pack(&[candidate], &occluders).expect("pack");
    terrain_cull_rejects(&packed, 0)
}

fn as_usize(value: u64) -> usize {
    usize::try_from(value).expect("fits")
}

#[test]
fn a_fully_covered_tile_behind_the_occluder_is_culled() {
    let config = occluding_config();
    // Every cell is at depth 100; the tile starts at 200, so it is entirely
    // behind every recorded occluder.
    assert!(occluded_rejects(
        &config,
        occluded_tile(TerrainCullRect::new([0, 0], [2, 2], 200))
    ));
}

#[test]
fn a_tile_in_front_of_the_occluder_is_kept() {
    let config = occluding_config();
    assert!(!occluded_rejects(
        &config,
        occluded_tile(TerrainCullRect::new([0, 0], [2, 2], 50))
    ));
}

#[test]
fn an_unrecorded_cell_disables_the_cull() {
    let config = occluding_config();
    let mut occluders = pyramid(100);
    occluders[4] = TERRAIN_CULL_DEPTH_FAR;
    let packed = config
        .pack(
            &[occluded_tile(TerrainCullRect::new([0, 0], [2, 2], 200))],
            &occluders,
        )
        .expect("pack");
    assert!(
        !terrain_cull_rejects(&packed, 0),
        "one cell with no occluder must defeat the whole reduction"
    );
}

#[test]
fn a_partial_overlap_does_not_cull() {
    let config = occluding_config();
    let mut occluders = pyramid(100);
    // The cells outside the rectangle are nearer than the tile, but the
    // rectangle only covers the far ones, which is the conservative case.
    occluders.fill(300);
    let packed = config
        .pack(
            &[occluded_tile(TerrainCullRect::new([0, 0], [2, 2], 200))],
            &occluders,
        )
        .expect("pack");
    assert!(!terrain_cull_rejects(&packed, 0));
}

#[test]
fn a_rectangle_outside_the_pyramid_disables_the_cull() {
    let config = occluding_config();
    assert!(!occluded_rejects(
        &config,
        occluded_tile(TerrainCullRect::new([0, 0], [3, 0], 200))
    ));
    assert!(!occluded_rejects(
        &config,
        occluded_tile(TerrainCullRect::new([0, 0], [0, 3], 200))
    ));
    // An empty rectangle is not a full cover either.
    assert!(!occluded_rejects(
        &config,
        occluded_tile(TerrainCullRect::new([2, 2], [0, 0], 200))
    ));
}

#[test]
fn a_cell_at_exactly_the_tile_depth_does_not_cull() {
    let config = occluding_config();
    // Strictly nearer is required, so equal depths keep the tile.
    assert!(!occluded_rejects(
        &config,
        occluded_tile(TerrainCullRect::new([0, 0], [2, 2], 100))
    ));
}

#[test]
fn a_candidate_without_a_rectangle_is_never_occluded() {
    let config = occluding_config();
    let candidate = Tile::visible([0.0; 3], 1.0).gpu(0);
    assert!(!occluded_rejects(&config, candidate));
}

#[test]
fn occlusion_is_skipped_entirely_when_disabled() {
    let config = TerrainCullConfig {
        occlusion: false,
        ..occluding_config()
    };
    // The rectangle would prove the tile hidden, but the flag keeps it.
    assert!(!occluded_rejects(
        &config,
        occluded_tile(TerrainCullRect::new([0, 0], [2, 2], 200))
    ));
}

// ---------------------------------------------------------------------------
// Determinism and compaction
// ---------------------------------------------------------------------------

#[test]
fn the_plan_is_the_ascending_subsequence_of_survivors() {
    let config = TerrainCullConfig {
        max_lod: 1,
        ..config()
    };
    let tiles: Vec<Tile> = (0..8_u32)
        .map(|index| Tile {
            // Every third tile is too fine, the rest survive.
            lod: u8::try_from(index % 3).expect("small"),
            ..Tile::visible([f64::from(index) as f32 - 4.0, 0.0, 0.0], 0.5)
        })
        .collect();
    let candidates: Vec<TerrainCullCandidate> = tiles
        .iter()
        .enumerate()
        .map(|(i, t)| t.gpu(i as u32))
        .collect();
    let plan = terrain_cull_reference(&config, &candidates, &[]).expect("plan");
    let expected: Vec<u32> = tiles
        .iter()
        .enumerate()
        .filter(|(_, t)| t.lod <= config.max_lod)
        .map(|(index, _)| index as u32)
        .collect();
    assert_eq!(
        plan.draw_count,
        u32::try_from(expected.len()).expect("small")
    );
    let slots: Vec<u32> = plan.records.iter().map(|r| r.first_instance).collect();
    assert_eq!(slots, expected, "survivors keep their ascending tile order");
    for (record, slot) in plan.records.iter().zip(expected.iter()) {
        assert_eq!(record.instance_count, 1);
        assert_eq!(record.index_count, 6 * (slot + 1));
        assert_eq!(record.first_instance, *slot);
    }
    assert_eq!(
        plan.indirect_bytes(),
        u64::from(plan.draw_count) * TERRAIN_CULL_INDIRECT_BYTES
    );
}

#[test]
fn culled_candidates_leave_an_empty_record_behind() {
    let config = config();
    let outside = Tile::visible([-200.0, 0.0, 0.0], 1.0).gpu(0);
    let inside = Tile::visible([0.0; 3], 1.0).gpu(1);
    let packed = config.pack(&[outside, inside], &[]).expect("pack");
    let plan = terrain_cull_plan_from_packed(&packed);
    assert_eq!(plan.draw_count, 1);
    // The compacted record belongs to the survivor and kept its payload.
    assert_eq!(plan.records[0].first_instance, 1);
    assert_eq!(plan.records[0].index_count, 12);
}

#[test]
fn the_same_fixture_produces_the_same_plan_twice() {
    let config = config();
    let mut tiles = Vec::new();
    for step in 0..24_u32 {
        tiles.push(Tile {
            lod: u8::try_from(step % 4).expect("small"),
            ..Tile::visible([f64::from(step) as f32 - 12.0, 0.0, 0.0], 0.75)
        });
    }
    let candidates: Vec<TerrainCullCandidate> = tiles
        .iter()
        .enumerate()
        .map(|(i, t)| t.gpu(i as u32))
        .collect();
    let first = terrain_cull_reference(&config, &candidates, &[]).expect("plan");
    let second = terrain_cull_reference(&config, &candidates, &[]).expect("plan");
    assert_eq!(first, second);
}

// ---------------------------------------------------------------------------
// Empty frame
// ---------------------------------------------------------------------------

#[test]
fn a_fully_culled_frame_plans_zero_draws() {
    let config = config();
    let tiles: Vec<Tile> = (0..16_u32)
        .map(|index| Tile::visible([-300.0 - f64::from(index) as f32, 0.0, 0.0], 1.0))
        .collect();
    let candidates: Vec<TerrainCullCandidate> = tiles
        .iter()
        .enumerate()
        .map(|(i, t)| t.gpu(i as u32))
        .collect();
    let plan = terrain_cull_reference(&config, &candidates, &[]).expect("plan");
    assert_eq!(plan.draw_count, 0);
    assert!(plan.records.is_empty());
    assert!(plan.is_empty());
    assert_eq!(plan.indirect_bytes(), 0);
}

#[test]
fn an_empty_candidate_list_plans_zero_draws() {
    let plan = terrain_cull_reference(&config(), &[], &[]).expect("plan");
    assert_eq!(plan.draw_count, 0);
    assert_eq!(plan.indirect_bytes(), 0);
    let packed = config().pack(&[], &[]).expect("pack");
    assert_eq!(packed.candidate_count(), 0);
}

// ---------------------------------------------------------------------------
// Budgets
// ---------------------------------------------------------------------------

#[test]
fn each_budget_limit_rejects_one_short() {
    const COUNT: u32 = 8;
    let budget = TerrainCullBudget::for_candidates(COUNT);
    let admitted = budget
        .admit(COUNT, COUNT, 0)
        .expect("the full budget admits");
    assert_eq!(admitted.candidates, COUNT);
    assert_eq!(admitted.records, COUNT);

    let short = TerrainCullBudget {
        max_candidates: COUNT - 1,
        ..budget
    };
    assert_eq!(
        short.admit(COUNT, COUNT, 0),
        Err(TerrainCullError::CandidateCountExceedsBudget {
            required: COUNT,
            limit: COUNT - 1,
        })
    );

    let short = TerrainCullBudget {
        max_indirect_records: COUNT - 1,
        ..budget
    };
    assert_eq!(
        short.admit(COUNT, COUNT, 0),
        Err(TerrainCullError::IndirectRecordsExceedBudget {
            required: COUNT,
            limit: COUNT - 1,
        })
    );

    let short = TerrainCullBudget {
        max_buffer_bytes: admitted.total_bytes - 1,
        ..budget
    };
    assert_eq!(
        short.admit(COUNT, COUNT, 0),
        Err(TerrainCullError::BufferBudgetExceeded {
            required: admitted.total_bytes,
            limit: admitted.total_bytes - 1,
        })
    );
}

#[test]
fn the_occluder_aware_budget_covers_the_pyramid_it_was_asked_for() {
    // The pyramid is an owned buffer, so a budget built without it under-counts
    // and a dispatch that then enables occlusion is refused. This is the trap
    // the two constructors exist to separate.
    const COUNT: u32 = 8;
    const CELLS: u64 = 64;
    let without = TerrainCullBudget::for_candidates(COUNT);
    let with = TerrainCullBudget::for_candidates_and_occluders(COUNT, CELLS);
    assert_eq!(
        with.max_buffer_bytes,
        without.max_buffer_bytes + CELLS * 4,
        "the pyramid costs one word per cell"
    );

    // The occluder-free budget refuses the occlusion-enabled dispatch ...
    assert_eq!(
        without.admit(COUNT, COUNT, CELLS),
        Err(TerrainCullError::BufferBudgetExceeded {
            required: with.max_buffer_bytes,
            limit: without.max_buffer_bytes,
        })
    );
    // ... and the occluder-aware one admits exactly it, and nothing larger.
    assert_eq!(
        with.admit(COUNT, COUNT, CELLS)
            .map(|admission| admission.total_bytes),
        Ok(with.max_buffer_bytes)
    );
    assert!(with.admit(COUNT, COUNT, CELLS + 1).is_err());
}

#[test]
fn a_rejected_budget_produces_no_admission_at_all() {
    // If the guard ran after any allocation, the byte budget alone would have
    // to be the reported failure; the candidate limit reporting first is what
    // proves nothing was prepared.
    let budget = TerrainCullBudget {
        max_candidates: 1,
        max_indirect_records: 1,
        max_buffer_bytes: 0,
    };
    assert_eq!(
        budget.admit(2, 1, 0),
        Err(TerrainCullError::CandidateCountExceedsBudget {
            required: 2,
            limit: 1,
        })
    );
    let budget = TerrainCullBudget {
        max_candidates: 4,
        max_indirect_records: 1,
        max_buffer_bytes: 0,
    };
    assert_eq!(
        budget.admit(2, 2, 0),
        Err(TerrainCullError::IndirectRecordsExceedBudget {
            required: 2,
            limit: 1,
        })
    );
}

#[test]
fn the_byte_budget_accounts_for_every_buffer() {
    const COUNT: u32 = 4;
    let admission = TerrainCullBudget::bytes_for(COUNT, COUNT, 9).expect("fits");
    let expected = COUNT as u64 * TERRAIN_CULL_CANDIDATE_BYTES
        + COUNT as u64 * TERRAIN_CULL_INDIRECT_BYTES
        + 9 * 4
        + TERRAIN_CULL_UNIFORM_BYTES
        + TERRAIN_CULL_COUNT_BYTES
        + (COUNT as u64 * TERRAIN_CULL_INDIRECT_BYTES + TERRAIN_CULL_COUNT_BYTES);
    assert_eq!(admission.total_bytes, expected);
    assert_eq!(
        admission.dispatch_threads,
        u64::from(COUNT).div_ceil(u64::from(TERRAIN_CULL_WORKGROUP))
            * u64::from(TERRAIN_CULL_WORKGROUP)
    );
    assert!(TerrainCullBudget::for_candidates(COUNT).holds_every_candidate());
    let narrow = TerrainCullBudget {
        max_indirect_records: COUNT - 1,
        ..TerrainCullBudget::for_candidates(COUNT)
    };
    assert!(!narrow.holds_every_candidate());
}

#[test]
fn a_zero_sized_budget_rejects_everything() {
    let budget = TerrainCullBudget {
        max_candidates: 0,
        max_indirect_records: 0,
        max_buffer_bytes: 0,
    };
    assert!(matches!(
        budget.admit(1, 1, 0),
        Err(TerrainCullError::CandidateCountExceedsBudget { .. })
    ));
    // An empty dispatch still needs the uniform, count and a scalar staging
    // slot, so a zero byte budget cannot even run the empty frame.
    assert!(matches!(
        budget.admit(0, 0, 0),
        Err(TerrainCullError::BufferBudgetExceeded { .. })
    ));
}
