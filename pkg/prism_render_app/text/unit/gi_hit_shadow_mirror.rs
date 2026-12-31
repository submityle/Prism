// CPU mirror of the secondary hit's punctual shadow path.
//
// `native_incident_shadow_*` in `shaders/native_gi_material_evaluator.wesl`
// attenuates a hit point's direct illuminance with this frame's shadow atlas.
// The GPU case can only say "the hit got darker"; this file repeats the
// arithmetic so the *decisions* are checked: which slot a punctual row resolves
// to, which cube face a receiver falls on, where the receiver projects, how the
// slope-scaled bias is applied, and — most importantly — whether a rejected hit
// touched the atlas at all.
//
// The atlas is a counting stub, like the composite's mirrors: "outside the
// cone, past the range, or no block at all" is a property of the schedule, not
// of the returned number, so the mirror counts comparison fetches instead of
// trusting `1.0`.
//
// Nothing here re-declares the suffix ABI. The word offsets are the host's
// (`incident_lighting::SHADOW_*`, `shadow::SHADOW_*`) and the shader's literals
// are read out of the `.wesl` itself, so the two are compared rather than
// transcribed twice.

use super::incident_lighting::{
    SHADOW_BLOCK_HEADER_WORDS, SHADOW_BLOCK_WORDS, SHADOW_MATRIX_WORDS,
    SHADOW_MATRIX_WORDS_PER_LAYER, SHADOW_UNIFORM_WORDS,
};
use crate::shadow::{
    AREA_SHADOW_SLOTS, SHADOW_CASCADE_SLOTS, SHADOW_MATRIX_COUNT, SHADOW_MATRIX_STRIDE,
    SHADOW_POINT_CUBES, SHADOW_POINT_SLOTS, SHADOW_POINT_STRIDE, SHADOW_SPOT_SLOTS,
    SHADOW_SPOT_STRIDE, SHADOW_UNIFORM_BYTES, ShadowFramePolicy, ShadowPointSlot, ShadowSpotSlot,
    ShadowUniforms,
};
use prism_math::{Mat4, Vec3};
use prism_render_architecture::lighting::shadow_point::{
    CubeFace, point_face_matrix, point_hardware_depth, point_near_plane,
};

const EVALUATOR_SOURCE: &str = include_str!("../../src/shaders/native_gi_material_evaluator.wesl");

/// Reads one `const NAME: u32 = <decimal>u;` out of the evaluator source.
fn shader_u32(name: &str) -> u32 {
    let prefix = format!("const {name}: u32 = ");
    let start = EVALUATOR_SOURCE
        .find(&prefix)
        .unwrap_or_else(|| panic!("the shader must declare `{name}`"))
        + prefix.len();
    let rest = &EVALUATOR_SOURCE[start..];
    let end = rest
        .find(';')
        .unwrap_or_else(|| panic!("`{name}` must end with `;`"));
    // The literal may be a sum (`16u + 308u + 608u`), so each term is added up:
    // the shader is allowed to spell the total as its parts, and the test still
    // compares the number the compiler sees.
    rest[..end]
        .split('+')
        .map(|term| {
            term.trim()
                .trim_end_matches('u')
                .trim()
                .parse::<u32>()
                .unwrap_or_else(|error| panic!("`{name}` must be decimal: {error}"))
        })
        .sum()
}

fn shader_text(fragment: &str) -> bool {
    EVALUATOR_SOURCE.contains(fragment)
}

#[test]
fn the_shader_and_the_host_agree_on_the_suffix_block_abi() {
    // The shader sizes and locates the block from the same words the producer
    // writes. Each literal is compared against the host constant, so a change
    // on either side fails here instead of in a Metal validation message.
    assert_eq!(shader_u32("NATIVE_SHADOW_BLOCK_HEADER_WORDS") as usize, SHADOW_BLOCK_HEADER_WORDS);
    assert_eq!(shader_u32("NATIVE_SHADOW_UNIFORM_WORDS") as usize, SHADOW_UNIFORM_WORDS);
    assert_eq!(shader_u32("NATIVE_SHADOW_MATRIX_WORDS") as usize, SHADOW_MATRIX_WORDS);
    assert_eq!(
        shader_u32("NATIVE_SHADOW_MATRIX_WORDS_PER_LAYER") as usize,
        SHADOW_MATRIX_WORDS_PER_LAYER
    );
    assert_eq!(
        shader_u32("NATIVE_SHADOW_MATRIX_WORDS_PER_LAYER") as usize,
        SHADOW_MATRIX_STRIDE / 4
    );
    assert_eq!(shader_u32("NATIVE_SHADOW_BLOCK_WORDS") as usize, SHADOW_BLOCK_WORDS);
    assert_eq!(shader_u32("NATIVE_SHADOW_MATRIX_COUNT") as usize, SHADOW_MATRIX_COUNT);
    assert_eq!(SHADOW_BLOCK_WORDS, SHADOW_BLOCK_HEADER_WORDS + SHADOW_UNIFORM_WORDS + SHADOW_MATRIX_WORDS);
    assert_eq!(SHADOW_UNIFORM_WORDS, SHADOW_UNIFORM_BYTES / 4);

    // The slot bands are addressed by word offset inside `ShadowUniforms`:
    // a 16-byte header, then the cascade, spot, area and point slots.
    let spot_word = 4 + SHADOW_CASCADE_SLOTS * 8;
    let point_word = spot_word + SHADOW_SPOT_SLOTS * 8 + AREA_SHADOW_SLOTS * 8;
    assert_eq!(shader_u32("NATIVE_SHADOW_WORD_SPOTS") as usize, spot_word);
    assert_eq!(shader_u32("NATIVE_SHADOW_WORD_POINTS") as usize, point_word);
    assert_eq!(point_word + SHADOW_POINT_SLOTS * 8, SHADOW_UNIFORM_WORDS);
    assert_eq!(shader_u32("NATIVE_SHADOW_WORD_RESOLUTION"), 2);
    assert_eq!(shader_u32("NATIVE_SHADOW_WORD_FLAGS"), 3);

    // Capacities come from the same bands, and the slot stride is one of the
    // composite's own, so the shader cannot walk a slot with a foreign stride.
    assert_eq!(shader_u32("NATIVE_SHADOW_SPOT_CAPACITY") as usize, SHADOW_SPOT_SLOTS);
    assert_eq!(shader_u32("NATIVE_SHADOW_POINT_CAPACITY") as usize, SHADOW_POINT_CUBES);
    // `SHADOW_*_STRIDE` is a byte stride; the slot band is addressed in words,
    // so the shader's literal is the stride divided by the word size.
    assert_eq!(shader_u32("NATIVE_SHADOW_SLOT_WORDS") as usize, SLOT_WORD_STRIDE);
    assert_eq!(SLOT_WORD_STRIDE * 4, SHADOW_SPOT_STRIDE);
    assert_eq!(SHADOW_SPOT_STRIDE, SHADOW_POINT_STRIDE);

    // Count fields decode from the flag word's high nibbles.
    assert!(shader_text(
        "const NATIVE_SHADOW_SPOT_COUNT_MASK: u32 = 0xfu << 12u;"
    ));
    assert!(shader_text(
        "const NATIVE_SHADOW_POINT_COUNT_MASK: u32 = 0xfu << 16u;"
    ));
    // The comparison kernel is the composite's, tap for tap.
    assert!(shader_text("const NATIVE_SHADOW_PCF_RADIUS: i32 = 1;"));
    assert!(shader_text("const NATIVE_SHADOW_PCF_TAPS: f32 = 9.0;"));
    // The block header is self-describing, so a foreign publication is refused.
    assert!(shader_text("execution_table[block]!=NATIVE_SHADOW_BLOCK_WORDS"));
    assert!(shader_text("execution_table[block+3u]!=NATIVE_SHADOW_MATRIX_COUNT"));
    // Both bindings are in the material group and both are gated by the block.
    assert!(shader_text("@group(1) @binding(10) var native_shadow_atlas: texture_depth_2d_array;"));
    assert!(shader_text(
        "@group(1) @binding(11) var native_shadow_sampler: sampler_comparison;"
    ));
}

/// Decodes one layer the way `native_incident_shadow_matrix` does: word
/// `layer*16 + column*4 + row`, bit-cast to `f32`.
fn decode_layer(words: &[u32], layer: u32) -> Mat4 {
    let base = layer as usize * SHADOW_MATRIX_WORDS_PER_LAYER;
    let mut columns = [0.0_f32; 16];
    for column in 0..4 {
        for row in 0..4 {
            columns[column * 4 + row] = f32::from_bits(words[base + column * 4 + row]);
        }
    }
    Mat4::from_cols_array(&columns)
}

#[test]
fn a_layer_decodes_to_the_matrix_the_host_published() {
    // The producer writes `point_face_matrix`'s `[f32; 16]` verbatim, which is
    // column-major. Decoding by the shader's index must reproduce it bit for
    // bit for every face — an off-by-one in the stride or the row/column order
    // would transpose or shift the projection and the shadow would land in the
    // wrong place rather than merely looking wrong.
    let light = Vec3::new(0.75, 3.0, -1.5);
    let far = 20.0;
    let mut words = alloc_vec_zeroed(SHADOW_MATRIX_WORDS);
    let mut expected = vec![0.0_f32; SHADOW_MATRIX_COUNT * 16];
    for (face_index, face) in CubeFace::ALL.into_iter().enumerate() {
        let layer = 6 + face_index as u32;
        let matrix = point_face_matrix(light.to_array(), face, far);
        let base = layer as usize * SHADOW_MATRIX_WORDS_PER_LAYER;
        for (offset, value) in matrix.into_iter().enumerate() {
            expected[base + offset] = value;
            words[base + offset] = value.to_bits();
        }
    }
    for (face_index, _) in CubeFace::ALL.into_iter().enumerate() {
        let layer = 6 + face_index as u32;
        let decoded = decode_layer(&words, layer).to_cols_array();
        let base = layer as usize * SHADOW_MATRIX_WORDS_PER_LAYER;
        let published = &expected[base..base + 16];
        for (index, (got, want)) in decoded.iter().zip(published).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "layer {layer} word {index} must decode to the published value"
            );
        }
    }
}

fn alloc_vec_zeroed(len: usize) -> Vec<u32> {
    vec![0; len]
}

/// `ShadowUniforms` as the shader reads it: `u32` words of the host's own
/// little-endian publication.
fn uniform_words(uniforms: &ShadowUniforms) -> Vec<u32> {
    let bytes = bytemuck::bytes_of(uniforms);
    assert_eq!(bytes.len(), SHADOW_UNIFORM_BYTES);
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

fn f32_word(words: &[u32], index: usize) -> f32 {
    f32::from_bits(words[index])
}

#[test]
fn the_slot_word_offsets_name_the_fields_the_host_wrote() {
    // The composite's slot structs are the only definition of these words. The
    // mirror decodes them by the shader's offsets and compares against the
    // struct's fields, so an offset that drifted by one word (which the point
    // slot's `reserved` word makes easy) fails here.
    let mut uniforms = ShadowUniforms::disabled();
    uniforms.resolution = 512;
    uniforms.flags = 2;
    uniforms.spots[0] = ShadowSpotSlot {
        light_index: 3,
        layer: 7,
        enabled: 1.0,
        cos_outer: 0.5,
        far: 32.0,
        texel_world_size: 0.25,
        depth_bias: 0.0005,
        normal_bias: 0.02,
    };
    uniforms.points[0] = ShadowPointSlot {
        light_index: 4,
        layer_base: 12,
        enabled: 1.0,
        far: 64.0,
        texel_world_size: 0.5,
        depth_bias: 0.001,
        normal_bias: 0.03,
        reserved: 0.0,
    };
    let words = uniform_words(&uniforms);

    let spot = 4 + SHADOW_CASCADE_SLOTS * 8;
    assert_eq!(words[spot], 3, "spot slot word 0 is light_index");
    assert_eq!(words[spot + 1], 7, "spot slot word 1 is layer");
    assert_eq!(f32_word(&words, spot + 2), 1.0, "spot slot word 2 is enabled");
    assert_eq!(f32_word(&words, spot + 3), 0.5, "spot slot word 3 is cos_outer");
    assert_eq!(f32_word(&words, spot + 4), 32.0, "spot slot word 4 is far");
    assert_eq!(f32_word(&words, spot + 5), 0.25, "spot slot word 5 is texel");
    assert_eq!(f32_word(&words, spot + 6), 0.0005, "spot slot word 6 is depth_bias");
    assert_eq!(f32_word(&words, spot + 7), 0.02, "spot slot word 7 is normal_bias");

    let point = spot + SHADOW_SPOT_SLOTS * 8 + AREA_SHADOW_SLOTS * 8;
    assert_eq!(words[point], 4, "point slot word 0 is light_index");
    assert_eq!(words[point + 1], 12, "point slot word 1 is layer_base");
    assert_eq!(f32_word(&words, point + 2), 1.0, "point slot word 2 is enabled");
    assert_eq!(f32_word(&words, point + 3), 64.0, "point slot word 3 is far");
    assert_eq!(f32_word(&words, point + 4), 0.5, "point slot word 4 is texel");
    assert_eq!(f32_word(&words, point + 5), 0.001, "point slot word 5 is depth_bias");
    assert_eq!(f32_word(&words, point + 6), 0.03, "point slot word 6 is normal_bias");
    assert_eq!(words[point + 7], 0, "point slot word 7 stays the reserved padding");

    // The shader's own readers must name the same words.
    assert!(shader_text("native_incident_shadow_uniform_f32(row+6u)"));
    assert!(shader_text("native_incident_shadow_uniform_f32(row+7u)"));
}

/// A depth atlas with the sampler's addressing (`ClampToEdge`) and comparison
/// (`LessEqual`), plus a fetch counter.
struct MirrorAtlas {
    resolution: u32,
    layers: u32,
    depth: Vec<f32>,
    reads: core::cell::Cell<u32>,
}

impl MirrorAtlas {
    fn new(resolution: u32, layers: u32) -> Self {
        Self {
            resolution,
            layers,
            depth: vec![1.0; (resolution * resolution * layers) as usize],
            reads: core::cell::Cell::new(0),
        }
    }

    fn write(&mut self, layer: u32, uv: (u32, u32), depth: f32) {
        assert!(layer < self.layers);
        let index = ((layer * self.resolution + uv.1) * self.resolution + uv.0) as usize;
        self.depth[index] = depth;
    }

    /// `textureSampleCompareLevel` with a nearest, clamp-to-edge `LessEqual`
    /// sampler: `1.0` when the stored depth is not in front of the reference.
    fn compare(&self, layer: u32, uv: (u32, u32), reference: f32) -> f32 {
        self.reads.set(self.reads.get() + 1);
        let x = uv.0.min(self.resolution - 1);
        let y = uv.1.min(self.resolution - 1);
        let index = ((layer * self.resolution + y) * self.resolution + x) as usize;
        if self.depth[index] <= reference {
            0.0
        } else {
            1.0
        }
    }

    /// Fills a whole layer, i.e. the depth every texel of a rendered face map
    /// would hold for a flat caster at that hardware depth.
    fn fill_layer(&mut self, layer: u32, depth: f32) {
        assert!(layer < self.layers);
        let start = (layer * self.resolution * self.resolution) as usize;
        let end = start + (self.resolution * self.resolution) as usize;
        self.depth[start..end].fill(depth);
    }

    fn take_reads(&self) -> u32 {
        self.reads.replace(0)
    }
}

/// One punctual row as the shader reads it out of the suffix.
#[derive(Clone, Copy)]
struct MirrorPunctual {
    /// Composite punctual-table index, i.e. the value a shadow slot names.
    light_index: u32,
    position: Vec3,
    range: f32,
    /// `spot_scale`; non-zero selects the spot path, zero the point cube.
    spot_scale: f32,
    axis: Vec3,
}

impl MirrorPunctual {
    fn point(light_index: u32, position: Vec3, range: f32) -> Self {
        Self {
            light_index,
            position,
            range,
            spot_scale: 0.0,
            axis: Vec3::ZERO,
        }
    }

    fn spot(light_index: u32, position: Vec3, range: f32, axis: Vec3, spot_scale: f32) -> Self {
        Self {
            light_index,
            position,
            range,
            spot_scale,
            axis,
        }
    }
}

/// Slot pitch in `u32` words (the composite stores the same pitch in bytes).
const SLOT_WORD_STRIDE: usize = SHADOW_SPOT_STRIDE / 4;

const FLAG_NORMAL_OFFSET: u32 = 2;
const PCF_TAPS: f32 = 9.0;

fn project(world: Vec3, matrix: Mat4) -> Vec3 {
    let clip = matrix * world.extend(1.0);
    let ndc = clip.truncate() / clip.w;
    Vec3::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z)
}

fn slope(ndotl: f32) -> f32 {
    let ndotl = ndotl.clamp(0.0, 1.0);
    (1.0 - ndotl * ndotl).max(0.0).sqrt() / ndotl.max(0.15)
}

fn face_of(offset: Vec3) -> u32 {
    let m = offset.abs();
    if m.x >= m.y && m.x >= m.z {
        return if offset.x < 0.0 { 1 } else { 0 };
    }
    if m.y >= m.z {
        return if offset.y < 0.0 { 3 } else { 2 };
    }
    if offset.z < 0.0 { 5 } else { 4 }
}

fn pcf(atlas: &MirrorAtlas, layer: u32, uv: Vec2Like, depth: f32, resolution: u32) -> f32 {
    let texel = 1.0 / resolution as f32;
    let mut sum = 0.0;
    for y in -1..=1_i32 {
        for x in -1..=1_i32 {
            let sample = (
                ((uv.x + x as f32 * texel) * resolution as f32).floor().max(0.0) as u32,
                ((uv.y + y as f32 * texel) * resolution as f32).floor().max(0.0) as u32,
            );
            sum += atlas.compare(layer, sample, depth);
        }
    }
    sum / PCF_TAPS
}

#[derive(Clone, Copy)]
struct Vec2Like {
    x: f32,
    y: f32,
}

/// The shader's `native_incident_shadow_point_visibility`, gate for gate.
fn point_visibility(
    atlas: &MirrorAtlas,
    uniforms: &[u32],
    words: &[u32],
    light: MirrorPunctual,
    world: Vec3,
    normal: Vec3,
) -> f32 {
    let point = 4 + SHADOW_CASCADE_SLOTS * 8 + SHADOW_SPOT_SLOTS * 8 + AREA_SHADOW_SLOTS * 8;
    let flags = uniforms[3];
    let count = (flags >> 16) & 0xf;
    let mut slot = None;
    for index in 0..count.min(SHADOW_POINT_CUBES as u32) {
        let row = point + index as usize * SLOT_WORD_STRIDE;
        if f32_word(uniforms, row + 2) > 0.5 && uniforms[row] == light.light_index {
            slot = Some(row);
            break;
        }
    }
    let Some(row) = slot else { return 1.0 };
    let to_light = light.position - world;
    let distance_squared = to_light.length_squared();
    if !distance_squared.is_finite() || distance_squared <= 1.0e-8 {
        return 1.0;
    }
    let to_light_direction = to_light / distance_squared.sqrt();
    if light.range > 0.0 && distance_squared >= light.range * light.range {
        return 1.0;
    }
    let layer_base = uniforms[row + 1];
    let normal_bias = f32_word(uniforms, row + 6);
    let depth_bias = f32_word(uniforms, row + 5);
    let offset_position = if flags & FLAG_NORMAL_OFFSET == 0 {
        world
    } else {
        world + normal * normal_bias
    };
    let layer = layer_base + face_of(offset_position - light.position);
    let uv_depth = project(offset_position, decode_layer(words, layer));
    if uv_depth.x < 0.0
        || uv_depth.y < 0.0
        || uv_depth.z < 0.0
        || uv_depth.x > 1.0
        || uv_depth.y > 1.0
        || uv_depth.z > 1.0
    {
        return 1.0;
    }
    let depth = uv_depth.z - depth_bias * (1.0 + slope(normal.dot(to_light_direction)));
    pcf(
        atlas,
        layer,
        Vec2Like {
            x: uv_depth.x,
            y: uv_depth.y,
        },
        depth,
        uniforms[2],
    )
}

/// The shader's `native_incident_shadow_spot_visibility`, gate for gate.
fn spot_visibility(
    atlas: &MirrorAtlas,
    uniforms: &[u32],
    words: &[u32],
    light: MirrorPunctual,
    world: Vec3,
    normal: Vec3,
) -> f32 {
    let spot = 4 + SHADOW_CASCADE_SLOTS * 8;
    let flags = uniforms[3];
    let count = (flags >> 12) & 0xf;
    let mut slot = None;
    for index in 0..count.min(SHADOW_SPOT_SLOTS as u32) {
        let row = spot + index as usize * SLOT_WORD_STRIDE;
        if f32_word(uniforms, row + 2) > 0.5 && uniforms[row] == light.light_index {
            slot = Some(row);
            break;
        }
    }
    let Some(row) = slot else { return 1.0 };
    let to_light = light.position - world;
    let distance_squared = to_light.length_squared();
    if !distance_squared.is_finite() || distance_squared <= 1.0e-8 {
        return 1.0;
    }
    let to_light_direction = to_light / distance_squared.sqrt();
    if light.axis.dot(-to_light_direction) < f32_word(uniforms, row + 3) {
        return 1.0;
    }
    if light.range > 0.0 && distance_squared >= light.range * light.range {
        return 1.0;
    }
    let layer = uniforms[row + 1];
    let normal_bias = f32_word(uniforms, row + 7);
    let depth_bias = f32_word(uniforms, row + 6);
    let offset_position = if flags & FLAG_NORMAL_OFFSET == 0 {
        world
    } else {
        world + normal * normal_bias
    };
    let uv_depth = project(offset_position, decode_layer(words, layer));
    if uv_depth.x < 0.0
        || uv_depth.y < 0.0
        || uv_depth.z < 0.0
        || uv_depth.x > 1.0
        || uv_depth.y > 1.0
        || uv_depth.z > 1.0
    {
        return 1.0;
    }
    let depth = uv_depth.z - depth_bias * (1.0 + slope(normal.dot(to_light_direction)));
    pcf(
        atlas,
        layer,
        Vec2Like {
            x: uv_depth.x,
            y: uv_depth.y,
        },
        depth,
        uniforms[2],
    )
}

const RESOLUTION: u32 = 16;
const POINT_LIGHT: Vec3 = Vec3::new(0.0, 3.0, 0.0);
const RECEIVER: Vec3 = Vec3::new(0.0, 0.0, 0.0);
const RECEIVER_NORMAL: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const FAR: f32 = 20.0;

/// A one-cube frame: slot 0 owns punctual row 0, whose six faces start at
/// layer 0.
fn point_frame() -> (Vec<u32>, Vec<u32>, MirrorPunctual) {
    let mut uniforms = ShadowUniforms::disabled();
    uniforms.resolution = RESOLUTION;
    uniforms.flags = 1 << 16; // one point cube
    uniforms.points[0] = ShadowPointSlot {
        light_index: 0,
        layer_base: 0,
        enabled: 1.0,
        far: FAR,
        texel_world_size: 0.1,
        depth_bias: 0.0,
        normal_bias: 0.0,
        reserved: 0.0,
    };
    let words = uniform_words(&uniforms);
    let mut matrices = alloc_vec_zeroed(SHADOW_MATRIX_WORDS);
    for (index, face) in CubeFace::ALL.into_iter().enumerate() {
        let base = index * SHADOW_MATRIX_WORDS_PER_LAYER;
        for (offset, value) in point_face_matrix(POINT_LIGHT.to_array(), face, FAR)
            .into_iter()
            .enumerate()
        {
            matrices[base + offset] = value.to_bits();
        }
    }
    (
        words,
        matrices,
        MirrorPunctual::point(0, POINT_LIGHT, FAR),
    )
}

#[test]
fn an_occluded_hit_loses_its_light_and_recovers_when_the_caster_is_removed() {
    let (uniforms, matrices, light) = point_frame();
    let mut atlas = MirrorAtlas::new(RESOLUTION, 6);
    // The receiver hangs below the light, so it is seen through the cube's -Y
    // face and its caster lands in that face's layer. Its depth comes from the
    // caster's own mapping: a plane 2.5 units from the light is nearer than the
    // receiver's 3.0, so the hardware depth it writes is *smaller* than the
    // receiver's.
    let layer = CubeFace::NegativeY.index() as u32;
    let caster_depth = point_hardware_depth(2.5, FAR);
    let receiver_depth = point_hardware_depth(3.0, FAR);
    assert!(
        caster_depth < receiver_depth,
        "the fixture must put the caster in front of the receiver"
    );
    atlas.fill_layer(layer, caster_depth);
    let shadowed = point_visibility(&atlas, &uniforms, &matrices, light, RECEIVER, RECEIVER_NORMAL);
    assert_eq!(shadowed, 0.0, "a caster in front of the receiver shadows the hit");
    assert!(atlas.take_reads() > 0, "the sampler was consulted");

    // "Remove the occluder": the layer keeps only its far value.
    let mut clear = MirrorAtlas::new(RESOLUTION, 6);
    clear.fill_layer(layer, 1.0);
    let lit = point_visibility(&clear, &uniforms, &matrices, light, RECEIVER, RECEIVER_NORMAL);
    assert_eq!(lit, 1.0, "an empty layer restores the hit's light");
    // Nine taps per surviving hit, the composite's kernel.
    assert_eq!(clear.take_reads(), 9);
}

#[test]
fn every_rejection_returns_before_the_atlas_is_read() {
    let (uniforms, matrices, light) = point_frame();
    let atlas = MirrorAtlas::new(RESOLUTION, 6);

    // A hit outside the range window: attenuation is already zero there, so the
    // map must not participate.
    let far_away = RECEIVER + Vec3::new(0.0, 0.0, FAR + 1.0);
    assert_eq!(
        point_visibility(&atlas, &uniforms, &matrices, light, far_away, RECEIVER_NORMAL),
        1.0
    );
    assert_eq!(atlas.take_reads(), 0, "past the range: no texel is fetched");

    // A slot that names a different punctual row never matches, so the same
    // hit keeps its light.
    let mut other = uniforms.clone();
    other[4 + SHADOW_CASCADE_SLOTS * 8 + SHADOW_SPOT_SLOTS * 8 + AREA_SHADOW_SLOTS * 8] = 7;
    assert_eq!(
        point_visibility(&atlas, &other, &matrices, light, RECEIVER, RECEIVER_NORMAL),
        1.0
    );
    assert_eq!(atlas.take_reads(), 0, "a foreign slot index is not sampled");

    // Disabled slot: the caster pass never rendered it, so nothing is known.
    let mut disabled = uniforms.clone();
    let enabled = 4 + SHADOW_CASCADE_SLOTS * 8 + SHADOW_SPOT_SLOTS * 8 + AREA_SHADOW_SLOTS * 8 + 2;
    disabled[enabled] = 0.0_f32.to_bits();
    assert_eq!(
        point_visibility(&atlas, &disabled, &matrices, light, RECEIVER, RECEIVER_NORMAL),
        1.0
    );
    assert_eq!(atlas.take_reads(), 0, "a disabled slot is not sampled");

    // A receiver outside the face's uv square: nothing was rendered there.
    let outside = Vec3::new(0.0, 0.0, -FAR * 2.0);
    assert_eq!(
        point_visibility(&atlas, &uniforms, &matrices, light, outside, RECEIVER_NORMAL),
        1.0
    );
    assert_eq!(atlas.take_reads(), 0, "outside the fit: no texel is fetched");
}

#[test]
fn a_spot_only_shadows_inside_its_cone() {
    let mut uniforms = ShadowUniforms::disabled();
    uniforms.resolution = RESOLUTION;
    uniforms.flags = 1 << 12; // one spot layer
    let axis = Vec3::new(0.0, -1.0, 0.0);
    uniforms.spots[0] = ShadowSpotSlot {
        light_index: 0,
        layer: 0,
        enabled: 1.0,
        // cos(30 degrees): the outer half-angle.
        cos_outer: 0.866_025_4,
        far: FAR,
        texel_world_size: 0.1,
        depth_bias: 0.0,
        normal_bias: 0.0,
    };
    let words = uniform_words(&uniforms);
    let mut matrices = alloc_vec_zeroed(SHADOW_MATRIX_WORDS);
    let matrix = point_face_matrix(POINT_LIGHT.to_array(), CubeFace::NegativeY, FAR);
    for (offset, value) in matrix.into_iter().enumerate() {
        matrices[offset] = value.to_bits();
    }
    let light = MirrorPunctual::spot(0, POINT_LIGHT, FAR, axis, 1.0);
    let mut atlas = MirrorAtlas::new(RESOLUTION, 1);
    atlas.fill_layer(0, point_hardware_depth(2.5, FAR));

    // Directly under the light: inside the cone, so the caster matters.
    assert_eq!(
        spot_visibility(&atlas, &words, &matrices, light, RECEIVER, RECEIVER_NORMAL),
        0.0
    );
    atlas.take_reads();

    // Far to the side: outside the cone, so the emitter delivers nothing and
    // the map must stay untouched.
    let outside = Vec3::new(6.0, 0.0, 0.0);
    assert_eq!(
        spot_visibility(&atlas, &words, &matrices, light, outside, RECEIVER_NORMAL),
        1.0
    );
    assert_eq!(atlas.take_reads(), 0, "outside the cone: no texel is fetched");
}

#[test]
fn the_face_selection_is_the_cube_convention() {
    // +X, -X, +Y, -Y, +Z, -Z in `CubeFace::ALL` order, and every tie goes to the
    // earlier face because each test is `>=`.
    assert_eq!(face_of(Vec3::new(2.0, 0.5, 0.5)), 0);
    assert_eq!(face_of(Vec3::new(-2.0, 0.5, 0.5)), 1);
    assert_eq!(face_of(Vec3::new(0.5, 2.0, 0.5)), 2);
    assert_eq!(face_of(Vec3::new(0.5, -2.0, 0.5)), 3);
    assert_eq!(face_of(Vec3::new(0.5, 0.5, 2.0)), 4);
    assert_eq!(face_of(Vec3::new(0.5, 0.5, -2.0)), 5);
    assert_eq!(face_of(Vec3::new(1.0, 1.0, 1.0)), 0, "ties prefer +X");
    assert_eq!(face_of(Vec3::new(0.0, 0.0, 0.0)), 0, "a zero offset stays defined");
    for face in CubeFace::ALL {
        assert_eq!(face_of(Vec3::from(face.forward())), face.index() as u32);
    }
}

#[test]
fn the_generated_evaluator_links_with_the_shadow_path() {
    // The mirror above pins the arithmetic, but only the linker can prove the
    // new functions and the depth-array texture resolve in both material
    // variants. This is the same check the covered trace runs, on the
    // production generated source.
    let link = prism_render_material::response_source::linked_registered_response_wgsl(&[]);
    for bindless in [false, true] {
        let source = super::native_registered_evaluator_shader_source(&link, bindless);
        let mut module: wesl::syntax::TranslationUnit = source
            .parse()
            .unwrap_or_else(|error| panic!("WGSL syntax (bindless={bindless}): {error:?}"));
        wesl::SyntaxUtil::retarget_idents(&mut module);
        wesl::validate_wgsl(&module)
            .unwrap_or_else(|error| panic!("WGSL linkage (bindless={bindless}): {error:?}"));
        assert!(
            source.contains("native_incident_shadow_punctual_visibility"),
            "the generated source must carry the hit-shadow sampler"
        );
    }
}

#[test]
fn a_frame_without_a_block_never_reaches_the_shadow_sampler() {
    // The gate the shader uses is the suffix flag bit; a plan that publishes
    // nothing leaves the word at zero, so the historical frame is reproduced.
    let mut plain = Vec::new();
    super::NativeGiIncidentLighting::Analytic(&Default::default())
        .append(&mut plain)
        .expect("the empty analytic publication is valid");
    assert_eq!(plain[5], 0, "no block: the flag bit stays clear");
    assert!(shader_text(
        "if (execution_table[base+5u]&1u)==0u {return INVALID;}"
    ));
    assert!(shader_text(
        "if native_incident_shadow_block_base()==INVALID {return 1.0;}"
    ));
    // A disabled plan is the same frame: `ShadowFramePolicy::default()` with no
    // shadowed light publishes no block, which is what the empty plan says.
    let plan = ShadowFramePolicy::default().plan([0.0, 0.0, 0.0].into(), &[]);
    assert!(!plan.is_active(), "no shadowed light leaves the plan inactive");
}
