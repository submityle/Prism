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
//! Area lights are culled against an explicit budget instead of a cutoff: their
//! inverse-square falloff never reaches zero, so the oracle here proves the
//! stated bound (`luminance(radiance) * measure / d^2` at the box-to-box gap)
//! both encloses the composite's four sub-samples and stays below
//! [`LIGHT_CULL_AREA_EPSILON`] for every light the cull drops.
//!
//! The same mirror then feeds the end-to-end assertions in the GPU tests: the
//! frame statistics must show the pass exactly when the punctual count exceeds
//! [`LIGHT_CULL_TOKEN_CAP`], and the shaded result must still match an oracle
//! that sums all lights.

use crate::lighting_gpu::{
    light_cull_active, LIGHT_CULL_AREA_EPSILON, LIGHT_CULL_LUMINANCE, LIGHT_CULL_MIN_ILLUMINANCE,
    LIGHT_CULL_RANGE_EPSILON, LIGHT_CULL_RANGE_MARGIN, LIGHT_CULL_TABLE_AREA,
    LIGHT_CULL_TABLE_PUNCTUAL, LIGHT_CULL_TEX_WIDTH, LIGHT_CULL_TILE, LIGHT_CULL_TILE_FULL,
    LIGHT_CULL_TILE_STRIDE, LIGHT_CULL_TOKEN_CAP, LIGHT_CULL_TOKEN_INDEX_MASK,
    LIGHT_CULL_TOKEN_SHIFT,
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

/// An area light as the cull pass sees it.
///
/// `shape` mirrors `AreaLight::shape.xy`: rect half-extents, disk radius, capsule
/// radius. `kind` is `0` rect, `1` disk, `2` capsule.
#[derive(Clone, Copy, Debug)]
struct CullAreaLight {
    origin: [f32; 3],
    vector_a: [f32; 3],
    vector_b: [f32; 3],
    vector_c: [f32; 3],
    radiance: [f32; 3],
    shape: [f32; 2],
    kind: u32,
}

impl CullAreaLight {
    /// A rectangle of half-extents `shape.xy` spanning `vector_b`/`vector_c`.
    fn rect(
        origin: [f32; 3],
        vector_b: [f32; 3],
        vector_c: [f32; 3],
        half_extents: [f32; 2],
        radiance: [f32; 3],
    ) -> Self {
        Self {
            origin,
            vector_a: [0.0, -1.0, 0.0],
            vector_b,
            vector_c,
            radiance,
            shape: half_extents,
            kind: 0,
        }
    }

    /// A disk of `radius` around `origin`, facing `normal`.
    fn disk(origin: [f32; 3], normal: [f32; 3], radius: f32, radiance: [f32; 3]) -> Self {
        Self {
            origin,
            vector_a: normal,
            vector_b: [0.0; 3],
            vector_c: [0.0; 3],
            radiance,
            shape: [radius, 0.0],
            kind: 1,
        }
    }

    /// A capsule of `radius` around the segment `origin`-`end`.
    fn capsule(origin: [f32; 3], end: [f32; 3], radius: f32, radiance: [f32; 3]) -> Self {
        Self {
            origin,
            vector_a: end,
            vector_b: [0.0; 3],
            vector_c: [0.0; 3],
            radiance,
            shape: [radius, 0.0],
            kind: 2,
        }
    }

    /// Luminance of the emitted radiance, the weight the cull ranks by.
    fn luminance(&self) -> f32 {
        self.radiance[0] * LIGHT_CULL_LUMINANCE[0]
            + self.radiance[1] * LIGHT_CULL_LUMINANCE[1]
            + self.radiance[2] * LIGHT_CULL_LUMINANCE[2]
    }
}

/// Rec. 709 luminance of an RGB triple.
fn luminance(rgb: [f32; 3]) -> f32 {
    rgb[0] * LIGHT_CULL_LUMINANCE[0]
        + rgb[1] * LIGHT_CULL_LUMINANCE[1]
        + rgb[2] * LIGHT_CULL_LUMINANCE[2]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Mirrors `normalize_or`.
fn normalize_or(value: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let length_squared = dot(value, value);
    if !length_squared.is_finite() || length_squared <= 0.0 {
        return fallback;
    }
    let inverse = 1.0 / length_squared.sqrt();
    [value[0] * inverse, value[1] * inverse, value[2] * inverse]
}

/// Mirrors `basis_tangent`.
fn basis_tangent(direction: [f32; 3]) -> [f32; 3] {
    let n = normalize_or(direction, [0.0, 1.0, 0.0]);
    let reference = if n[1].abs() > 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    normalize_or(cross(reference, n), [1.0, 0.0, 0.0])
}

/// Mirrors `basis_bitangent`.
fn basis_bitangent(direction: [f32; 3]) -> [f32; 3] {
    let n = normalize_or(direction, [0.0, 1.0, 0.0]);
    normalize_or(cross(n, basis_tangent(n)), [0.0, 0.0, 1.0])
}

/// Mirrors `area_measure`.
fn area_measure(light: CullAreaLight) -> f32 {
    let pi = std::f32::consts::PI;
    match light.kind {
        0 => 4.0 * light.shape[0] * light.shape[1],
        1 => pi * light.shape[0] * light.shape[0],
        _ => {
            let length = dot(
                sub(light.vector_a, light.origin),
                sub(light.vector_a, light.origin),
            )
            .sqrt();
            2.0 * pi * light.shape[0] * length + 4.0 * pi * light.shape[0] * light.shape[0]
        }
    }
}

/// Mirrors `light_cull_area_bounds`; `None` is the shader's `valid: false`.
fn area_bounds(light: CullAreaLight) -> Option<([f32; 3], [f32; 3])> {
    if !(light.shape[0] >= 0.0) || !(light.shape[1] >= 0.0) {
        return None;
    }
    let radius = light.shape[0];
    let (min, max) = match light.kind {
        0 => {
            let half = [
                light.vector_b[0].abs() * light.shape[0] + light.vector_c[0].abs() * light.shape[1],
                light.vector_b[1].abs() * light.shape[0] + light.vector_c[1].abs() * light.shape[1],
                light.vector_b[2].abs() * light.shape[0] + light.vector_c[2].abs() * light.shape[1],
            ];
            (
                [
                    light.origin[0] - half[0],
                    light.origin[1] - half[1],
                    light.origin[2] - half[2],
                ],
                [
                    light.origin[0] + half[0],
                    light.origin[1] + half[1],
                    light.origin[2] + half[2],
                ],
            )
        }
        1 => (
            [
                light.origin[0] - radius,
                light.origin[1] - radius,
                light.origin[2] - radius,
            ],
            [
                light.origin[0] + radius,
                light.origin[1] + radius,
                light.origin[2] + radius,
            ],
        ),
        2 => (
            [
                light.origin[0].min(light.vector_a[0]) - radius,
                light.origin[1].min(light.vector_a[1]) - radius,
                light.origin[2].min(light.vector_a[2]) - radius,
            ],
            [
                light.origin[0].max(light.vector_a[0]) + radius,
                light.origin[1].max(light.vector_a[1]) + radius,
                light.origin[2].max(light.vector_a[2]) + radius,
            ],
        ),
        _ => return None,
    };
    let magnitude = [
        min[0].abs().max(max[0].abs()),
        min[1].abs().max(max[1].abs()),
        min[2].abs().max(max[2].abs()),
    ];
    if magnitude.iter().all(|value| *value < 3.0e38) {
        Some((min, max))
    } else {
        None
    }
}

/// Mirrors `light_cull_box_gap_squared`.
fn box_gap_squared(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> f32 {
    let mut sum = 0.0_f32;
    for axis in 0..3 {
        let gap = (b_min[axis] - a_max[axis])
            .max(a_min[axis] - b_max[axis])
            .max(0.0);
        sum += gap * gap;
    }
    sum
}

/// Mirrors `light_cull_area_illuminance_bound`.
fn area_illuminance_bound(
    light: CullAreaLight,
    bounds: ([f32; 3], [f32; 3]),
    box_min: [f32; 3],
    box_max: [f32; 3],
) -> f32 {
    let distance_squared = box_gap_squared(box_min, box_max, bounds.0, bounds.1);
    let radiance = [
        light.radiance[0].max(0.0),
        light.radiance[1].max(0.0),
        light.radiance[2].max(0.0),
    ];
    luminance(radiance) * area_measure(light) / distance_squared.max(1.0e-4)
}

/// Mirrors `light_cull_area_is_relevant`.
fn area_is_relevant(light: CullAreaLight, box_min: [f32; 3], box_max: [f32; 3]) -> bool {
    let Some(bounds) = area_bounds(light) else {
        return true;
    };
    let measure = area_measure(light);
    if !measure.is_finite() || measure <= 0.0 {
        return false;
    }
    if !(light.radiance[0] >= 0.0 && light.radiance[1] >= 0.0 && light.radiance[2] >= 0.0) {
        return true;
    }
    if !(light.radiance[0] < 3.0e38 && light.radiance[1] < 3.0e38 && light.radiance[2] < 3.0e38) {
        return true;
    }
    area_illuminance_bound(light, bounds, box_min, box_max) >= LIGHT_CULL_AREA_EPSILON
}

/// Mirrors `area_sample`: the four points the composite sums per area light.
fn area_sample(light: CullAreaLight, sample_index: usize) -> [f32; 3] {
    fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    }
    match light.kind {
        0 => {
            let uv = [
                [-0.577_350_26_f32, -0.577_350_26_f32],
                [0.577_350_26, -0.577_350_26],
                [-0.577_350_26, 0.577_350_26],
                [0.577_350_26, 0.577_350_26],
            ][sample_index];
            [
                light.origin[0]
                    + light.vector_b[0] * (light.shape[0] * uv[0])
                    + light.vector_c[0] * (light.shape[1] * uv[1]),
                light.origin[1]
                    + light.vector_b[1] * (light.shape[0] * uv[0])
                    + light.vector_c[1] * (light.shape[1] * uv[1]),
                light.origin[2]
                    + light.vector_b[2] * (light.shape[0] * uv[0])
                    + light.vector_c[2] * (light.shape[1] * uv[1]),
            ]
        }
        1 => {
            let offsets = [[0.5_f32, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.0, -0.5]][sample_index];
            let tangent = basis_tangent(light.vector_a);
            let bitangent = basis_bitangent(light.vector_a);
            [
                light.origin[0]
                    + tangent[0] * (light.shape[0] * offsets[0])
                    + bitangent[0] * (light.shape[0] * offsets[1]),
                light.origin[1]
                    + tangent[1] * (light.shape[0] * offsets[0])
                    + bitangent[1] * (light.shape[0] * offsets[1]),
                light.origin[2]
                    + tangent[2] * (light.shape[0] * offsets[0])
                    + bitangent[2] * (light.shape[0] * offsets[1]),
            ]
        }
        _ => {
            let segment = sub(light.vector_a, light.origin);
            let axis = normalize_or(segment, [0.0, 1.0, 0.0]);
            let t = [0.125_f32, 0.375, 0.625, 0.875][sample_index];
            let angle = [0.0_f32, 1.570_796_3, std::f32::consts::PI, 4.712_389][sample_index];
            let center = mix(light.origin, light.vector_a, t);
            let tangent = basis_tangent(axis);
            let bitangent = basis_bitangent(axis);
            let radial = [
                tangent[0] * angle.cos() + bitangent[0] * angle.sin(),
                tangent[1] * angle.cos() + bitangent[1] * angle.sin(),
                tangent[2] * angle.cos() + bitangent[2] * angle.sin(),
            ];
            [
                center[0] + radial[0] * light.shape[0],
                center[1] + radial[1] * light.shape[0],
                center[2] + radial[2] * light.shape[0],
            ]
        }
    }
}

/// Mirrors `composite_area_source_cosine`.
fn area_source_cosine(light: CullAreaLight, point: [f32; 3], direction: [f32; 3]) -> f32 {
    match light.kind {
        0 | 1 => {
            let normal = normalize_or(light.vector_a, [0.0, -1.0, 0.0]);
            dot(normal, [-direction[0], -direction[1], -direction[2]]).max(0.0)
        }
        _ => {
            let axis = normalize_or(sub(light.vector_a, light.origin), [0.0, 1.0, 0.0]);
            let center = [
                light.origin[0] + (light.vector_a[0] - light.origin[0]) * 0.5,
                light.origin[1] + (light.vector_a[1] - light.origin[1]) * 0.5,
                light.origin[2] + (light.vector_a[2] - light.origin[2]) * 0.5,
            ];
            let radial = normalize_or(sub(point, center), basis_tangent(axis));
            dot(radial, [-direction[0], -direction[1], -direction[2]]).max(0.0)
        }
    }
}

/// Luminance the composite's four sub-samples add at one pixel, exactly as the
/// shader sums them (the visibility clamp is at most one and is left out).
fn area_contribution(light: CullAreaLight, point: [f32; 3]) -> f32 {
    let measure = area_measure(light);
    if !measure.is_finite() || measure <= 0.0 {
        return 0.0;
    }
    let mut total = 0.0_f32;
    for sample_index in 0..4 {
        let sample_point = area_sample(light, sample_index);
        let to_light = sub(sample_point, point);
        let distance_squared = dot(to_light, to_light);
        if !distance_squared.is_finite() || distance_squared <= 1.0e-8 {
            continue;
        }
        let inverse = 1.0 / distance_squared.sqrt();
        let direction = [
            to_light[0] * inverse,
            to_light[1] * inverse,
            to_light[2] * inverse,
        ];
        let cosine = area_source_cosine(light, sample_point, direction);
        total += luminance(light.radiance) * measure * 0.25 * cosine / distance_squared;
    }
    total
}

/// What a tile's record holds, mirroring the count word plus `FULL` sentinel.
#[derive(Clone, Debug, PartialEq, Eq)]
enum TileRecord {
    /// No covered pixel: the composite never shades inside this tile.
    Empty,
    /// An explicit list of [`CullToken`]s, punctuals before areas.
    Listed(Vec<u32>),
    /// The tile could not be listed and keeps the untouched full loops.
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
///
/// The record order is the shader's: every relevant punctual in ascending index
/// order, then every relevant area in ascending index order. Exactly the first
/// [`LIGHT_CULL_TOKEN_CAP`] of that sequence fit; one more and the tile asks for
/// the untouched loops instead of truncating.
fn build_tile_record(
    covered: &[[f32; 3]],
    punctuals: &[CullLight],
    areas: &[CullAreaLight],
) -> TileRecord {
    if covered.iter().any(|position| {
        !(position[0].abs() < 3.0e38 && position[1].abs() < 3.0e38 && position[2].abs() < 3.0e38)
    }) {
        return TileRecord::Full;
    }
    let Some((box_min, box_max)) = tile_box(covered) else {
        return TileRecord::Empty;
    };
    if punctuals.is_empty() && areas.is_empty() {
        return TileRecord::Empty;
    }
    let mut kept = Vec::new();
    for (index, light) in punctuals.iter().enumerate() {
        if !is_relevant(*light, box_min, box_max) {
            continue;
        }
        if kept.len() as u32 == LIGHT_CULL_TOKEN_CAP {
            return TileRecord::Full;
        }
        kept.push(token(LIGHT_CULL_TABLE_PUNCTUAL, index as u32));
    }
    for (index, light) in areas.iter().enumerate() {
        if !area_is_relevant(*light, box_min, box_max) {
            continue;
        }
        if kept.len() as u32 == LIGHT_CULL_TOKEN_CAP {
            return TileRecord::Full;
        }
        kept.push(token(LIGHT_CULL_TABLE_AREA, index as u32));
    }
    TileRecord::Listed(kept)
}

/// Tags a table index the way the shader's tokens do.
fn token(table: u32, index: u32) -> u32 {
    (table << LIGHT_CULL_TOKEN_SHIFT) | (index & LIGHT_CULL_TOKEN_INDEX_MASK)
}

/// Mirrors `light_cull_token_table`.
fn token_table(value: u32) -> u32 {
    value >> LIGHT_CULL_TOKEN_SHIFT
}

/// Mirrors `light_cull_token_index`.
fn token_index(value: u32) -> u32 {
    value & LIGHT_CULL_TOKEN_INDEX_MASK
}

/// The tokens one table's loop visits for a tile, mirroring
/// `light_cull_visit_count` + `light_cull_light_index` with the cull enabled.
///
/// `fallback_count` is that table's light count, which is exactly what the loop
/// covers when the record is absent or `FULL`.
fn visited_tokens(record: &TileRecord, table: u32, fallback_count: u32) -> Vec<u32> {
    match record {
        TileRecord::Empty => Vec::new(),
        TileRecord::Full => (0..fallback_count)
            .map(|index| token(table, index))
            .collect(),
        TileRecord::Listed(tokens) => tokens
            .iter()
            .copied()
            .filter(|value| token_table(*value) == table && token_index(*value) < fallback_count)
            .collect(),
    }
}

/// The punctual indices the composite visits for a tile.
fn visited_indices(record: &TileRecord, punctual_count: u32) -> Vec<u32> {
    visited_tokens(record, LIGHT_CULL_TABLE_PUNCTUAL, punctual_count)
        .into_iter()
        .map(token_index)
        .collect()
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
        assert_eq!(words, tiles * (LIGHT_CULL_TOKEN_CAP + 1));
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
        let record = build_tile_record(covered, &lights, &[]);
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
    let TileRecord::Listed(tokens) = build_tile_record(&covered, &lights, &[]) else {
        panic!("three nearby lights fit in one tile record");
    };
    assert_eq!(
        tokens,
        vec![
            token(LIGHT_CULL_TABLE_PUNCTUAL, 0),
            token(LIGHT_CULL_TABLE_PUNCTUAL, 1),
            token(LIGHT_CULL_TABLE_PUNCTUAL, 2),
        ],
        "punctuals are listed in ascending index order"
    );
}

#[test]
fn light_cull_overflow_requests_the_full_loop() {
    // One more relevant light than a record can hold: the tile must fall back to
    // the untouched loop instead of truncating the list.
    let covered = [[0.0, 0.0, 4.0]];
    let lights = (0..(LIGHT_CULL_TOKEN_CAP + 1))
        .map(|index| CullLight::new([index as f32 * 0.01, 0.0, 0.0], 16.0, [4.0; 3]))
        .collect::<Vec<_>>();
    assert_eq!(build_tile_record(&covered, &lights, &[]), TileRecord::Full);
    assert_eq!(
        visited_indices(&TileRecord::Full, lights.len() as u32),
        (0..lights.len() as u32).collect::<Vec<_>>(),
        "a full tile visits every light, exactly like the untouched loop"
    );
    // At exactly the cap the list still fits and is used.
    assert!(matches!(
        build_tile_record(&covered, &lights[..LIGHT_CULL_TOKEN_CAP as usize], &[]),
        TileRecord::Listed(ref listed) if listed.len() as u32 == LIGHT_CULL_TOKEN_CAP
    ));
}

#[test]
fn light_cull_keeps_every_light_in_a_tile_it_cannot_bound() {
    let covered = [[0.0, 0.0, 4.0], [f32::NAN, 0.0, 0.0]];
    assert_eq!(
        build_tile_record(
            &covered,
            &[CullLight::new([0.0, 0.0, 0.0], 1.0, [1.0; 3])],
            &[]
        ),
        TileRecord::Full,
        "a non-finite position makes the tile unbounded"
    );
}

#[test]
fn light_cull_leaves_an_uncovered_tile_empty() {
    assert_eq!(
        build_tile_record(
            &[],
            &[CullLight::new([0.0, 0.0, 0.0], 100.0, [9.0; 3])],
            &[]
        ),
        TileRecord::Empty
    );
    assert!(visited_indices(&TileRecord::Empty, 8).is_empty());
    // The sentinel is a count no real list can reach, so it can never be
    // confused with a listed tile.
    assert_ne!(LIGHT_CULL_TILE_FULL, 0);
    assert!(LIGHT_CULL_TILE_FULL > LIGHT_CULL_TOKEN_CAP);
}

#[test]
fn light_cull_activates_only_above_the_cap_with_direct_lighting() {
    const DIRECT_AND_GI: u32 = 3;
    const DIRECT_ONLY: u32 = 1;
    const GI_ONLY: u32 = 2;
    assert!(!light_cull_active(DIRECT_AND_GI, 0, 0));
    assert!(!light_cull_active(DIRECT_AND_GI, 1, 0));
    assert!(!light_cull_active(DIRECT_AND_GI, LIGHT_CULL_TOKEN_CAP, 0));
    assert!(light_cull_active(
        DIRECT_AND_GI,
        LIGHT_CULL_TOKEN_CAP + 1,
        0
    ));
    assert!(light_cull_active(DIRECT_ONLY, LIGHT_CULL_TOKEN_CAP + 1, 0));
    // A frame with no direct lighting never shades punctual lights, so it must
    // not pay for a cull pass either.
    assert!(!light_cull_active(GI_ONLY, LIGHT_CULL_TOKEN_CAP + 1, 0));
    assert!(!light_cull_active(0, LIGHT_CULL_TOKEN_CAP + 1, 0));
    // Punctual and area share one budget, so the gate is their sum: 64 areas on
    // their own clear the cap, 32 + 32 sit exactly on it and still do not.
    assert!(!light_cull_active(DIRECT_ONLY, 0, LIGHT_CULL_TOKEN_CAP));
    assert!(light_cull_active(DIRECT_ONLY, 0, LIGHT_CULL_TOKEN_CAP + 1));
    assert!(!light_cull_active(DIRECT_ONLY, 32, 32));
    assert!(light_cull_active(DIRECT_ONLY, 32, 33));
    // A saturating sum must not wrap into a false negative.
    assert!(light_cull_active(DIRECT_ONLY, u32::MAX, u32::MAX));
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

#[test]
fn light_cull_area_bounds_enclose_every_sampled_point() {
    // Deterministic pseudo-random geometry of all three shapes: for each light the
    // four sub-sample points the composite actually shades must sit inside the
    // box the cull pass bounds it with, and the box must be at least as large as
    // the emitting geometry itself.
    let mut state = 0x1234_5678u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / ((1u32 << 24) as f32)
    };
    let mut lights = Vec::new();
    for index in 0..64u32 {
        let origin = [
            next() * 20.0 - 10.0,
            next() * 20.0 - 10.0,
            next() * 20.0 - 10.0,
        ];
        match index % 3 {
            0 => lights.push(CullAreaLight::rect(
                origin,
                normalize_or([next() - 0.5, next() - 0.5, next() - 0.5], [1.0, 0.0, 0.0]),
                normalize_or([next() - 0.5, next() - 0.5, next() - 0.5], [0.0, 1.0, 0.0]),
                [next() * 2.0, next() * 2.0],
                [next() * 4.0; 3],
            )),
            1 => lights.push(CullAreaLight::disk(
                origin,
                normalize_or([next() - 0.5, next() - 0.5, next() - 0.5], [0.0, -1.0, 0.0]),
                next() * 2.0 + 0.01,
                [next() * 4.0; 3],
            )),
            _ => lights.push(CullAreaLight::capsule(
                origin,
                [
                    origin[0] + next() * 4.0,
                    origin[1] + next() * 4.0,
                    origin[2] + next() * 4.0,
                ],
                next() * 0.5 + 0.01,
                [next() * 4.0; 3],
            )),
        }
    }
    for (index, light) in lights.iter().enumerate() {
        let (min, max) = area_bounds(*light).unwrap_or_else(|| panic!("light {index} must bound"));
        for sample_index in 0..4 {
            let point = area_sample(*light, sample_index);
            for axis in 0..3 {
                assert!(
                    min[axis] - 1.0e-4 <= point[axis] && point[axis] <= max[axis] + 1.0e-4,
                    "light {index} sample {sample_index} axis {axis}: {point:?} outside {min:?}..{max:?}"
                );
            }
        }
        // A pixel inside the box is at gap zero, so the bound is the largest one
        // the light can produce: no pixel in the box can beat it.
        assert_eq!(box_gap_squared(min, max, min, max), 0.0);
    }
}

#[test]
fn light_cull_area_bounds_reject_geometry_the_shader_cannot_describe() {
    // A mirrored rectangle has a positive `area_measure` (the two negative half
    // extents multiply), so a box built from `abs` would not describe what the
    // shader samples: the cull must refuse to bound it and keep the light.
    let mirrored = CullAreaLight::rect(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, -1.0],
        [1.0; 3],
    );
    assert_eq!(area_bounds(mirrored), None);
    assert!(area_is_relevant(mirrored, [0.0; 3], [1.0; 3]));

    // An unknown shape kind is kept for the same reason.
    let mut unknown = CullAreaLight::disk([0.0, 0.0, 0.0], [0.0, -1.0, 0.0], 1.0, [1.0; 3]);
    unknown.kind = 7;
    assert_eq!(area_bounds(unknown), None);
    assert!(area_is_relevant(unknown, [100.0; 3], [101.0; 3]));

    // A non-finite origin cannot be bounded either, even though `NaN >= 0.0` is
    // false for neither half extent.
    let mut infinite = CullAreaLight::disk([0.0, 0.0, 0.0], [0.0, -1.0, 0.0], 1.0, [1.0; 3]);
    infinite.origin = [f32::INFINITY, 0.0, 0.0];
    assert_eq!(area_bounds(infinite), None);
    assert!(area_is_relevant(infinite, [100.0; 3], [101.0; 3]));

    // A zero-measure light is the one degenerate case that *is* culled: the
    // composite skips it on every pixel, so it contributes exactly nothing.
    let zero_area = CullAreaLight::rect(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0],
        [1.0; 3],
    );
    assert_eq!(area_measure(zero_area), 0.0);
    assert!(!area_is_relevant(zero_area, [0.0; 3], [1.0; 3]));
    assert_eq!(area_contribution(zero_area, [0.5, 0.5, 0.5]), 0.0);

    // Negative radiance subtracts from the image, so it is never dropped.
    let negative = CullAreaLight::disk([0.0, 0.0, 0.0], [0.0, -1.0, 0.0], 0.001, [-10.0, 0.0, 0.0]);
    assert!(area_is_relevant(negative, [1000.0; 3], [1001.0; 3]));
}

#[test]
fn light_cull_drops_only_area_lights_below_the_contribution_budget() {
    // Deterministic pseudo-random area lights, deliberately spanning dim/far
    // lights (droppable), bright/near ones (must be kept) and all three shapes.
    let mut state = 0x0bad_c0deu32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / ((1u32 << 24) as f32)
    };
    let mut lights = Vec::new();
    for index in 0..200u32 {
        let origin = [
            next() * 40.0 - 20.0,
            next() * 40.0 - 20.0,
            next() * 40.0 - 20.0,
        ];
        // Radiance spans eight orders of magnitude so both sides of the budget are
        // populated in every tile: the dim end is far under `1e-5`, the bright end
        // is several orders over it.
        let scale = 10.0_f32.powf(next() * 8.0 - 7.0);
        match index % 3 {
            0 => lights.push(CullAreaLight::rect(
                origin,
                normalize_or([next() - 0.5, next() - 0.5, next() - 0.5], [1.0, 0.0, 0.0]),
                normalize_or([next() - 0.5, next() - 0.5, next() - 0.5], [0.0, 1.0, 0.0]),
                [next() * 1.5 + 0.01, next() * 1.5 + 0.01],
                [scale * 4.0; 3],
            )),
            1 => lights.push(CullAreaLight::disk(
                origin,
                normalize_or([next() - 0.5, next() - 0.5, next() - 0.5], [0.0, -1.0, 0.0]),
                next() * 1.5 + 0.01,
                [scale * 4.0; 3],
            )),
            _ => lights.push(CullAreaLight::capsule(
                origin,
                [
                    origin[0] + next() * 3.0,
                    origin[1] + next() * 3.0,
                    origin[2] + next() * 3.0,
                ],
                next() * 0.4 + 0.01,
                [scale * 4.0; 3],
            )),
        }
    }

    // Three tiles, each sampled as a full 16x16 grid of shaded pixels.
    let tile_origins = [[0.0, 0.0, 0.0], [100.0, 100.0, 100.0], [1.0, 1.0, 1.0]];
    let mut dropped_any = false;
    let mut kept_any = false;
    for (tile, origin) in tile_origins.iter().enumerate() {
        let mut covered = Vec::new();
        for y in 0..16 {
            for x in 0..16 {
                covered.push([
                    origin[0] + x as f32 * 0.03125,
                    origin[1] + y as f32 * 0.03125,
                    origin[2] + 2.0,
                ]);
            }
        }
        let record = build_tile_record(&covered, &[], &lights);
        let visited = visited_tokens(&record, LIGHT_CULL_TABLE_AREA, lights.len() as u32)
            .into_iter()
            .map(token_index)
            .collect::<std::collections::BTreeSet<_>>();
        for (index, light) in lights.iter().enumerate() {
            let index = index as u32;
            if !visited.contains(&index) {
                dropped_any = true;
                for point in &covered {
                    let contribution = area_contribution(*light, *point);
                    assert!(
                        contribution < LIGHT_CULL_AREA_EPSILON,
                        "tile {tile}: culled area light {index} still adds {contribution} at {point:?}"
                    );
                }
            }
            // Conservativeness the other way: a light that can move a covered
            // pixel by more than the budget must be listed.
            let significant = covered
                .iter()
                .any(|point| area_contribution(*light, *point) >= LIGHT_CULL_AREA_EPSILON);
            if significant {
                kept_any = true;
                assert!(
                    visited.contains(&index),
                    "tile {tile}: significant area light {index} was culled"
                );
            }
        }
    }
    assert!(
        dropped_any,
        "the fixture must cull at least one area light, otherwise it proves nothing"
    );
    assert!(
        kept_any,
        "the fixture must keep at least one significant area light"
    );
}

#[test]
fn light_cull_area_keeps_a_light_sitting_on_the_budget() {
    // One pixel-tile at the origin and one unit-radius disk centred 4 m away on
    // x: its bounds reach x = 3, so the tile-to-box gap is 3 and the bound is
    // `luminance(radiance) * pi * 1^2 / 9`. Scale the radiance so the bound lands
    // on either side of the budget and check the decision follows it.
    let box_min = [0.0, 0.0, 0.0];
    let box_max = [0.0, 0.0, 0.0];
    let gap_squared = 9.0_f32;
    let measure = std::f32::consts::PI;
    let at = |factor: f32| {
        // Rec. 709 weights sum to one, so grey radiance has luminance `radiance`.
        let radiance = LIGHT_CULL_AREA_EPSILON * gap_squared / measure * factor;
        CullAreaLight::disk([4.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 1.0, [radiance; 3])
    };
    // A few percent of headroom keeps the assertion about the *decision rule*
    // rather than about f32 rounding at the last bit of the budget.
    assert!(
        area_is_relevant(at(1.05), box_min, box_max),
        "a light whose bound sits above the budget must be kept"
    );
    assert!(
        !area_is_relevant(at(0.95), box_min, box_max),
        "a light whose bound sits below the budget may be dropped"
    );
    // And the drop is genuinely negligible where it counts: the summed
    // contribution at the nearest pixel stays under the budget too.
    let dropped = at(0.95);
    let contribution = area_contribution(dropped, [0.0, 0.0, 0.0]);
    assert!(
        contribution < LIGHT_CULL_AREA_EPSILON,
        "dropped light still adds {contribution}"
    );
}

#[test]
fn light_cull_token_round_trips_every_table_and_index() {
    for table in [
        crate::lighting_gpu::LIGHT_CULL_TABLE_DIRECTIONAL,
        LIGHT_CULL_TABLE_PUNCTUAL,
        LIGHT_CULL_TABLE_AREA,
    ] {
        for index in [0u32, 1, 7, 1023] {
            let tagged = token(table, index);
            assert_eq!(token_table(tagged), table);
            assert_eq!(token_index(tagged), index);
            // The tag never collides with the `FULL` sentinel: `FULL` has tag 3
            // and index 1023, a combination no real table may produce.
            assert_ne!(tagged, LIGHT_CULL_TILE_FULL);
        }
    }
    // Indices beyond the table width cannot be produced by the 10-bit mask, which
    // is what keeps a corrupt word from indexing outside `LightTables`.
    assert_eq!(token_index(token(LIGHT_CULL_TABLE_AREA, 2047 + 1)), 0);
}

#[test]
fn light_cull_mixed_tables_share_one_budget() {
    let covered = [[0.0, 0.0, 4.0]];
    let punctuals = (0..LIGHT_CULL_TOKEN_CAP)
        .map(|index| CullLight::new([index as f32 * 0.01, 0.0, 0.0], 16.0, [4.0; 3]))
        .collect::<Vec<_>>();
    let areas = (0..2u32)
        .map(|index| {
            CullAreaLight::disk(
                [index as f32 * 0.02, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                0.1,
                [8.0; 3],
            )
        })
        .collect::<Vec<_>>();

    // 64 punctuals fill the budget, so the area light overflows the tile instead
    // of being silently truncated.
    assert_eq!(
        build_tile_record(&covered, &punctuals, &areas),
        TileRecord::Full
    );

    // One fewer punctual leaves exactly one slot: the record lists every punctual
    // in ascending order and then the single area, all under the shared budget.
    let TileRecord::Listed(listed) = build_tile_record(
        &covered,
        &punctuals[..LIGHT_CULL_TOKEN_CAP as usize - 1],
        &areas[..1],
    ) else {
        panic!("63 punctuals plus one area fit exactly");
    };
    assert_eq!(listed.len() as u32, LIGHT_CULL_TOKEN_CAP);
    assert!(listed[..63]
        .iter()
        .all(|value| token_table(*value) == LIGHT_CULL_TABLE_PUNCTUAL));
    assert_eq!(
        token_table(listed[63]),
        LIGHT_CULL_TABLE_AREA,
        "areas are appended after every punctual"
    );
    assert_eq!(token_index(listed[63]), 0);

    // The order is a total order, so re-running the same tile writes the same
    // bytes: no sort instability, no dependence on iteration order.
    let repeat = build_tile_record(
        &covered,
        &punctuals[..LIGHT_CULL_TOKEN_CAP as usize - 1],
        &areas[..1],
    );
    assert_eq!(TileRecord::Listed(listed), repeat);

    // Each table's loop sees only its own tokens, and both see the same order the
    // unculled loops would use.
    let record = build_tile_record(&covered, &punctuals[..2], &areas);
    assert_eq!(
        visited_tokens(&record, LIGHT_CULL_TABLE_PUNCTUAL, 2)
            .into_iter()
            .map(token_index)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(
        visited_tokens(&record, LIGHT_CULL_TABLE_AREA, 2)
            .into_iter()
            .map(token_index)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    // A table with no token in the record visits nothing: the composite never
    // falls back to "no lights" for a table the cull simply did not list.
    assert!(visited_tokens(
        &record,
        crate::lighting_gpu::LIGHT_CULL_TABLE_DIRECTIONAL,
        4
    )
    .is_empty());
}
