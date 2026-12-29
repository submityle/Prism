//! CPU oracle for the forward+ tile light cull.
//!
//! Every function here mirrors a WGSL helper in `lighting_gpu.rs`
//! (`light_cull_box_distance_squared`, `light_cull_illuminance_bound`,
//! `light_cull_is_relevant`, `light_cull_tile_word`, the tile-grid arithmetic in
//! `LIGHT_CULL_WGSL`). The point is not to re-test the shader against itself but
//! to state the *contract* the shader must satisfy, in a form that fails if the
//! cull ever stops being conservative:
//!
//! * a light this oracle drops may move no covered pixel of its tile by more
//!   than [`DROPPED_CONTRIBUTION_LIMIT`];
//! * a light that can move a pixel by more than that is always kept;
//! * a tile that cannot be listed keeps *every* light (the `FULL` record).
//!
//! The same mirror then feeds the end-to-end assertions in the GPU tests: the
//! frame statistics must show the pass exactly when the punctual count exceeds
//! [`LIGHT_CULL_TILE_CAP`], and the shaded result must still match an oracle
//! that sums all lights.

use crate::lighting_gpu::{
    light_cull_active, LIGHT_CULL_LUMINANCE, LIGHT_CULL_MIN_ILLUMINANCE, LIGHT_CULL_RANGE_EPSILON,
    LIGHT_CULL_RANGE_MARGIN, LIGHT_CULL_TEX_WIDTH, LIGHT_CULL_TILE, LIGHT_CULL_TILE_CAP,
    LIGHT_CULL_TILE_FULL, LIGHT_CULL_TILE_STRIDE,
};

/// The bound a dropped light must stay under, per pixel of its tile.
const DROPPED_CONTRIBUTION_LIMIT: f32 = 1.0e-6;

/// A punctual light as the cull pass sees it: position, range window, intensity.
#[derive(Clone, Copy, Debug)]
struct CullLight {
    position: [f32; 3],
    range: f32,
    intensity: [f32; 3],
}

impl CullLight {
    fn new(position: [f32; 3], range: f32, intensity: [f32; 3]) -> Self {
        Self {
            position,
            range,
            intensity,
        }
    }

    /// Luminance of the emitted intensity, the weight the cull ranks by.
    fn luminance(&self) -> f32 {
        self.intensity[0] * LIGHT_CULL_LUMINANCE[0]
            + self.intensity[1] * LIGHT_CULL_LUMINANCE[1]
            + self.intensity[2] * LIGHT_CULL_LUMINANCE[2]
    }
}

/// Mirrors `light_cull_box_distance_squared`: zero inside the box.
fn box_distance_squared(box_min: [f32; 3], box_max: [f32; 3], point: [f32; 3]) -> f32 {
    let mut sum = 0.0_f32;
    for axis in 0..3 {
        let outside = (box_min[axis] - point[axis])
            .max(point[axis] - box_max[axis])
            .max(0.0);
        sum += outside * outside;
    }
    sum
}

/// Mirrors `light_cull_illuminance_bound`.
fn illuminance_bound(light: CullLight, box_min: [f32; 3], box_max: [f32; 3]) -> f32 {
    let distance_squared = box_distance_squared(box_min, box_max, light.position);
    let luminance = light.luminance().max(0.0);
    luminance / distance_squared.max(1.0e-4)
}

/// Mirrors `light_cull_is_relevant`, including the range margin that keeps a
/// light sitting analytically on its cutoff.
fn is_relevant(light: CullLight, box_min: [f32; 3], box_max: [f32; 3]) -> bool {
    let distance_squared = box_distance_squared(box_min, box_max, light.position);
    if light.range.is_finite() && light.range > 0.0 {
        let range_squared = light.range * light.range;
        if distance_squared
            >= range_squared * (1.0 + LIGHT_CULL_RANGE_MARGIN) + LIGHT_CULL_RANGE_EPSILON
        {
            return false;
        }
    }
    illuminance_bound(light, box_min, box_max) >= LIGHT_CULL_MIN_ILLUMINANCE
}

/// Mirrors `punctual_attenuation`, the term whose exact zero past the range
/// window makes range culling sound. The spot cone and visibility factor only
/// shrink the result, so they are left at one here — dropping them can only
/// make the oracle *more* permissive, never hide a real contribution.
fn attenuation(light: CullLight, point: [f32; 3]) -> f32 {
    let delta = [
        light.position[0] - point[0],
        light.position[1] - point[1],
        light.position[2] - point[2],
    ];
    let distance_squared = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
    if !distance_squared.is_finite() || distance_squared <= 0.0 {
        return 0.0;
    }
    let mut attenuation = 1.0 / distance_squared.max(1.0e-4);
    if light.range.is_finite() && light.range > 0.0 {
        let ratio = (distance_squared / (light.range * light.range)).min(1.0);
        let window = (1.0 - ratio * ratio).max(0.0);
        attenuation *= window * window;
    }
    attenuation
}

/// Luminance a light adds at one pixel, ignoring the BRDF lobe (which is <= 1).
fn contribution(light: CullLight, point: [f32; 3]) -> f32 {
    light.luminance().max(0.0) * attenuation(light, point)
}

/// What a tile's record holds, mirroring the count word plus `FULL` sentinel.
#[derive(Clone, Debug, PartialEq, Eq)]
enum TileRecord {
    /// No covered pixel: the composite never shades inside this tile.
    Empty,
    /// An explicit list of punctual indices.
    Listed(Vec<u32>),
    /// The tile could not be listed and keeps the untouched full loop.
    Full,
}

/// Mirrors the tile AABB construction in the cull pass entry point.
///
/// Returns `None` for a tile with no covered pixel; non-finite positions make
/// the box unbounded, which the pass reports as [`TileRecord::Full`].
fn tile_box(covered: &[[f32; 3]]) -> Option<([f32; 3], [f32; 3])> {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for position in covered {
        for axis in 0..3 {
            min[axis] = min[axis].min(position[axis]);
            max[axis] = max[axis].max(position[axis]);
        }
    }
    if covered.is_empty() {
        None
    } else {
        Some((min, max))
    }
}

/// Mirrors the cull pass body for one tile.
fn build_tile_record(covered: &[[f32; 3]], lights: &[CullLight]) -> TileRecord {
    if covered.iter().any(|position| {
        !(position[0].abs() < 3.0e38 && position[1].abs() < 3.0e38 && position[2].abs() < 3.0e38)
    }) {
        return TileRecord::Full;
    }
    let Some((box_min, box_max)) = tile_box(covered) else {
        return TileRecord::Empty;
    };
    if lights.is_empty() {
        return TileRecord::Empty;
    }
    let mut kept = Vec::new();
    for (index, light) in lights.iter().enumerate() {
        if !is_relevant(*light, box_min, box_max) {
            continue;
        }
        if kept.len() as u32 == LIGHT_CULL_TILE_CAP {
            return TileRecord::Full;
        }
        kept.push(index as u32);
    }
    TileRecord::Listed(kept)
}

/// The indices the composite visits for a tile, mirroring
/// `light_cull_visit_count`/`light_cull_light_index` with the cull enabled.
fn visited_indices(record: &TileRecord, punctual_count: u32) -> Vec<u32> {
    match record {
        TileRecord::Empty => Vec::new(),
        TileRecord::Full => (0..punctual_count).collect(),
        TileRecord::Listed(indices) => indices
            .iter()
            .copied()
            .filter(|index| *index < punctual_count)
            .collect(),
    }
}

/// Mirrors `light_cull_tiles_x`.
fn tiles_x(extent: [u32; 2]) -> u32 {
    extent[0].div_ceil(LIGHT_CULL_TILE)
}

/// Mirrors the `tiles_y` expression in the cull pass entry point.
fn tiles_y(extent: [u32; 2]) -> u32 {
    extent[1].div_ceil(LIGHT_CULL_TILE)
}

/// Mirrors `light_cull_tile_index`.
fn tile_index(pixel: [u32; 2], extent: [u32; 2]) -> u32 {
    (pixel[1] / LIGHT_CULL_TILE) * tiles_x(extent) + (pixel[0] / LIGHT_CULL_TILE)
}

/// Mirrors `light_cull_tile_word`.
fn tile_word(tile_index: u32) -> u32 {
    tile_index * LIGHT_CULL_TILE_STRIDE
}

/// Mirrors `light_cull_texel`, returning `(x, y)` so the test can bound the
/// texture the host has to allocate.
fn texel(word: u32) -> (u32, u32) {
    (word % LIGHT_CULL_TEX_WIDTH, word / LIGHT_CULL_TEX_WIDTH)
}

#[test]
fn light_cull_tile_grid_matches_the_shader_floor_math() {
    for (width, height) in [(9u32, 7u32), (16, 16), (17, 16), (1920, 1080), (3840, 2160)] {
        let extent = [width, height];
        let expected_x = width.div_ceil(LIGHT_CULL_TILE);
        let expected_y = height.div_ceil(LIGHT_CULL_TILE);
        assert_eq!(tiles_x(extent), expected_x);
        assert_eq!(tiles_y(extent), expected_y);
        // The last pixel of the frame must land in the last tile, and the first
        // in tile zero: an off-by-one here would leave a strip unculled or index
        // past the record array.
        assert_eq!(tile_index([0, 0], extent), 0);
        assert_eq!(
            tile_index([width - 1, height - 1], extent),
            expected_y * expected_x - 1
        );
    }
}

#[test]
fn light_cull_tile_records_fit_the_flat_texture() {
    // A 4K frame is the largest common extent and has more tiles than any 2D
    // texture dimension allows rows for, which is why the record texture is a
    // flat word array: the invariant is `texel(word).1 < texture_height`.
    for (width, height) in [(9u32, 7u32), (1920, 1080), (3840, 2160)] {
        let tiles = tiles_x([width, height]) * height.div_ceil(LIGHT_CULL_TILE);
        let words = tiles * LIGHT_CULL_TILE_STRIDE;
        let texture_height = words.div_ceil(LIGHT_CULL_TEX_WIDTH).max(1);
        let last = texel(words - 1);
        assert_eq!(last.1, texture_height - 1);
        assert!(last.0 < LIGHT_CULL_TEX_WIDTH);
        // The mapping must be injective: two words may never share a texel.
        assert!(texture_height <= LIGHT_CULL_TEX_WIDTH);
        // Sanity: the record costs one 32-bit word per slot, no padding.
        assert_eq!(words, tiles * (LIGHT_CULL_TILE_CAP + 1));
    }
}

#[test]
fn light_cull_tile_box_contains_every_covered_pixel() {
    let covered = [
        [-1.5, 0.25, 4.0],
        [2.0, -0.5, 3.5],
        [0.0, 0.0, 4.25],
        [1.75, 0.125, 4.125],
    ];
    let (box_min, box_max) = tile_box(&covered).expect("a covered tile has a box");
    for position in covered {
        for axis in 0..3 {
            assert!(box_min[axis] <= position[axis]);
            assert!(position[axis] <= box_max[axis]);
        }
        // A pixel inside the box is at distance zero from it, so no light is
        // dropped because of a bounding-box error.
        assert_eq!(box_distance_squared(box_min, box_max, position), 0.0);
    }
    assert_eq!(tile_box(&[]), None);
}

#[test]
fn light_cull_keeps_a_light_sitting_on_its_range_cutoff() {
    // Box `[0,1]^3`; a light at x = 5 is 4 units from the box face at x = 1.
    let box_min = [0.0, 0.0, 0.0];
    let box_max = [1.0, 1.0, 1.0];
    let distance_squared = 16.0;
    let just_inside = CullLight::new([5.0, 0.5, 0.5], 4.0, [10.0; 3]);
    let just_outside = CullLight::new([5.0, 0.5, 0.5], 3.5, [10.0; 3]);
    assert_eq!(
        box_distance_squared(box_min, box_max, just_inside.position),
        distance_squared
    );
    // range == distance: `punctual_attenuation` is exactly zero at the cutoff,
    // yet the margin keeps the light so an analytic tie can never leak.
    assert!(is_relevant(just_inside, box_min, box_max));
    assert!(!is_relevant(just_outside, box_min, box_max));
    // The dropped one is exactly zero on the box surface, the nearest pixel it
    // could ever shade.
    assert_eq!(
        contribution(just_outside, [1.0, 0.5, 0.5]),
        0.0,
        "a range cutoff is a hard zero, not a small tail"
    );
}

#[test]
fn light_cull_drops_only_lights_below_the_contribution_limit() {
    // Deterministic pseudo-random lights: fixed seeds keep the test stable while
    // still covering ranges that straddle the tile, huge ranges, and dim lights.
    let mut state = 0x5eed_1234u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / ((1u32 << 24) as f32)
    };
    let mut lights = Vec::new();
    for index in 0..200u32 {
        let position = [
            next() * 40.0 - 20.0,
            next() * 40.0 - 20.0,
            next() * 40.0 - 20.0,
        ];
        // Every fourth light has no range window at all (infinite reach).
        let range = if index % 4 == 0 {
            f32::INFINITY
        } else {
            next() * 12.0
        };
        let intensity = [next() * 20.0, next() * 20.0, next() * 20.0];
        lights.push(CullLight::new(position, range, intensity));
    }

    // Three tiles: one straddling the origin, one far away, one entirely inside
    // the light cloud.
    let tiles = [
        vec![[0.0, 0.0, 0.0], [0.5, 0.25, 0.0], [0.0, 0.5, 0.25]],
        vec![[100.0, 100.0, 100.0], [100.5, 100.0, 100.5]],
        vec![[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 1.0, 2.0]],
    ];
    let mut dropped_any = false;
    for (tile, covered) in tiles.iter().enumerate() {
        let record = build_tile_record(covered, &lights);
        let visited = visited_indices(&record, lights.len() as u32);
        let visited_set = visited
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            visited.len(),
            visited_set.len(),
            "tile {tile}: a light may be visited once"
        );
        for (index, light) in lights.iter().enumerate() {
            let index = index as u32;
            if visited_set.contains(&index) {
                continue;
            }
            dropped_any = true;
            for point in covered {
                let contribution = contribution(*light, *point);
                assert!(
                    contribution < DROPPED_CONTRIBUTION_LIMIT,
                    "tile {tile}: culled light {index} still adds {contribution} at {point:?}"
                );
            }
        }
        // Conservativeness in the other direction: every light that can move a
        // covered pixel above the limit must be in the list.
        for (index, light) in lights.iter().enumerate() {
            let significant = covered
                .iter()
                .any(|point| contribution(*light, *point) >= DROPPED_CONTRIBUTION_LIMIT);
            if significant {
                assert!(
                    visited_set.contains(&(index as u32)),
                    "tile {tile}: significant light {index} was culled"
                );
            }
        }
    }
    assert!(
        dropped_any,
        "the fixture must cull at least one light, otherwise it proves nothing"
    );
}

#[test]
fn light_cull_lists_indices_in_ascending_order() {
    let covered = [[0.0, 0.0, 4.0]];
    let lights = [
        CullLight::new([0.0, 0.0, 0.0], 8.0, [1.0; 3]),
        CullLight::new([1.0, 0.0, 0.0], 8.0, [1.0; 3]),
        CullLight::new([2.0, 0.0, 0.0], 8.0, [1.0; 3]),
    ];
    let TileRecord::Listed(indices) = build_tile_record(&covered, &lights) else {
        panic!("three nearby lights fit in one tile record");
    };
    assert_eq!(indices, vec![0, 1, 2]);
}

#[test]
fn light_cull_overflow_requests_the_full_loop() {
    // One more relevant light than a record can hold: the tile must fall back to
    // the untouched loop instead of truncating the list.
    let covered = [[0.0, 0.0, 4.0]];
    let lights = (0..(LIGHT_CULL_TILE_CAP + 1))
        .map(|index| CullLight::new([index as f32 * 0.01, 0.0, 0.0], 16.0, [4.0; 3]))
        .collect::<Vec<_>>();
    assert_eq!(build_tile_record(&covered, &lights), TileRecord::Full);
    assert_eq!(
        visited_indices(&TileRecord::Full, lights.len() as u32),
        (0..lights.len() as u32).collect::<Vec<_>>(),
        "a full tile visits every light, exactly like the untouched loop"
    );
    // At exactly the cap the list still fits and is used.
    assert!(matches!(
        build_tile_record(&covered, &lights[..LIGHT_CULL_TILE_CAP as usize]),
        TileRecord::Listed(ref listed) if listed.len() as u32 == LIGHT_CULL_TILE_CAP
    ));
}

#[test]
fn light_cull_keeps_every_light_in_a_tile_it_cannot_bound() {
    let covered = [[0.0, 0.0, 4.0], [f32::NAN, 0.0, 0.0]];
    assert_eq!(
        build_tile_record(&covered, &[CullLight::new([0.0, 0.0, 0.0], 1.0, [1.0; 3])]),
        TileRecord::Full,
        "a non-finite position makes the tile unbounded"
    );
}

#[test]
fn light_cull_leaves_an_uncovered_tile_empty() {
    assert_eq!(
        build_tile_record(&[], &[CullLight::new([0.0, 0.0, 0.0], 100.0, [9.0; 3])]),
        TileRecord::Empty
    );
    assert!(visited_indices(&TileRecord::Empty, 8).is_empty());
    // The sentinel is a count no real list can reach, so it can never be
    // confused with a listed tile.
    assert_ne!(LIGHT_CULL_TILE_FULL, 0);
    assert!(LIGHT_CULL_TILE_FULL > LIGHT_CULL_TILE_CAP);
}

#[test]
fn light_cull_activates_only_above_the_cap_with_direct_lighting() {
    const DIRECT_AND_GI: u32 = 3;
    const DIRECT_ONLY: u32 = 1;
    const GI_ONLY: u32 = 2;
    assert!(!light_cull_active(DIRECT_AND_GI, 0));
    assert!(!light_cull_active(DIRECT_AND_GI, 1));
    assert!(!light_cull_active(DIRECT_AND_GI, LIGHT_CULL_TILE_CAP));
    assert!(light_cull_active(DIRECT_AND_GI, LIGHT_CULL_TILE_CAP + 1));
    assert!(light_cull_active(DIRECT_ONLY, LIGHT_CULL_TILE_CAP + 1));
    // A frame with no direct lighting never shades punctual lights, so it must
    // not pay for a cull pass either.
    assert!(!light_cull_active(GI_ONLY, LIGHT_CULL_TILE_CAP + 1));
    assert!(!light_cull_active(0, LIGHT_CULL_TILE_CAP + 1));
}

#[test]
fn light_cull_device_limits_probe() {
    let instance = prism_render_driver_wgpu::WgpuInstance::new();
    for adapter in instance.enumerate_adapters() {
        println!("ADAPTER {:?}", adapter.get_info());
        let limits = adapter.limits();
        println!(
            "  max_bind_groups={} max_storage_buffers_per_shader_stage={} \
             max_storage_textures_per_shader_stage={} \
             max_sampled_textures_per_shader_stage={} \
             max_compute_workgroups_per_dimension={} \
             max_compute_invocations_per_workgroup={} \
             max_texture_dimension_2d={} max_texture_array_layers={}",
            limits.max_bind_groups,
            limits.max_storage_buffers_per_shader_stage,
            limits.max_storage_textures_per_shader_stage,
            limits.max_sampled_textures_per_shader_stage,
            limits.max_compute_workgroups_per_dimension,
            limits.max_compute_invocations_per_workgroup,
            limits.max_texture_dimension_2d,
            limits.max_texture_array_layers,
        );
    }
}
