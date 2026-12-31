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
    AREA_SHADOW_SLOTS, CASCADE_COUNT, MAX_SHADOW_DIRECTIONALS, SHADOW_CASCADE_SLOTS,
    SHADOW_CASCADE_STRIDE, SHADOW_MATRIX_COUNT, SHADOW_MATRIX_STRIDE, SHADOW_POINT_CUBES,
    SHADOW_POINT_SLOTS, SHADOW_POINT_STRIDE, SHADOW_SPOT_SLOTS, SHADOW_SPOT_STRIDE,
    SHADOW_UNIFORM_BYTES, ShadowCascadeSlot, ShadowFramePolicy, ShadowPointSlot, ShadowSpotSlot,
    ShadowUniforms,
};
use prism_math::{Mat4, Vec3, orthographic_rh};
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
    /// Fetches per array layer, so a test can assert *which* cascade a receiver
    /// resolved to instead of only that some layer was sampled.
    layer_reads: core::cell::RefCell<Vec<u32>>,
}

impl MirrorAtlas {
    fn new(resolution: u32, layers: u32) -> Self {
        Self {
            resolution,
            layers,
            depth: vec![1.0; (resolution * resolution * layers) as usize],
            reads: core::cell::Cell::new(0),
            layer_reads: core::cell::RefCell::new(vec![0; layers as usize]),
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
        self.layer_reads.borrow_mut()[layer as usize] += 1;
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

    /// The per-layer fetch counts since the last call, which then restarts the
    /// tally so one test can probe several receivers in sequence.
    fn take_layer_reads(&self) -> Vec<u32> {
        let mut reads = self.layer_reads.borrow_mut();
        let taken = reads.clone();
        reads.fill(0);
        taken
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

// ---------------------------------------------------------------------------
// The directional band: the composite's `shadow_visibility`.
//
// A cascade is a shell around the *camera*, and the composite picks one by the
// receiver's distance from `camera_view.position`. A hit point is not a pixel,
// so it recreates that decision from two published inputs: the camera block the
// composite itself samples (evaluator group 0 binding 3) and the cascade band of
// the same `ShadowUniforms` the composite binds. Everything below therefore
// pairs the shader's literals with the composite's constants instead of
// transcribing them: if each side kept its own copy of `CASCADE_COUNT`, the slot
// stride or the flag bits, this file could not tell the two copies apart — and
// that is exactly the drift it exists to prevent.
// ---------------------------------------------------------------------------

/// The `ShadowUniforms` header words the composite publishes before the cascade
/// band: `directional_count`, `cascade_count`, `resolution`, `flags`.
const CASCADE_WORD_BASE: usize = 4;

/// Suffix block flag bits (`incident_lighting::FLAGS_*`): the block exists, and
/// the frame could name the camera the cascade band measures from.
const FLAG_SHADOW_BLOCK: u32 = 1;
const FLAG_CAMERA_VIEW: u32 = 2;

/// The composite's PCF gate inside the uniform block's own flag word.
const FLAG_PCF: u32 = 1;

fn cascade_field(uniforms: &[u32], slot: usize, field: usize) -> f32 {
    f32_word(uniforms, CASCADE_WORD_BASE + slot * SLOT_WORD_STRIDE + field)
}

#[test]
fn the_shader_and_the_composite_share_one_cascade_band_layout() {
    // Sizes and the band's start: the shader locates the cascade slots from
    // these words and the composite writes its struct above them.
    assert_eq!(shader_u32("NATIVE_SHADOW_WORD_CASCADES") as usize, CASCADE_WORD_BASE);
    assert_eq!(
        CASCADE_WORD_BASE + SHADOW_CASCADE_SLOTS * 8,
        shader_u32("NATIVE_SHADOW_WORD_SPOTS") as usize,
        "the cascade band ends where the shader's spot band starts"
    );
    assert_eq!(shader_u32("NATIVE_SHADOW_CASCADE_CAPACITY") as usize, SHADOW_CASCADE_SLOTS);
    assert_eq!(SHADOW_CASCADE_SLOTS, MAX_SHADOW_DIRECTIONALS * CASCADE_COUNT);
    assert_eq!(shader_u32("NATIVE_SHADOW_CASCADES_PER_SET") as usize, CASCADE_COUNT);
    assert_eq!(shader_u32("NATIVE_SHADOW_CASCADE_SLOT_WORDS") as usize, SLOT_WORD_STRIDE);
    // The cascade band uses the punctual slot pitch, so a publication cannot be
    // addressed with one stride in the producer and another in the shader.
    assert_eq!(SHADOW_CASCADE_STRIDE, SHADOW_SPOT_STRIDE);
    assert_eq!(SLOT_WORD_STRIDE * 4, SHADOW_CASCADE_STRIDE);

    // Header words inside the uniform block.
    assert_eq!(shader_u32("NATIVE_SHADOW_WORD_DIRECTIONAL_COUNT"), 0);
    assert_eq!(shader_u32("NATIVE_SHADOW_WORD_CASCADE_COUNT"), 1);

    // Slot fields, by the offsets the shader adds to the slot's first word.
    assert_eq!(shader_u32("NATIVE_SHADOW_CASCADE_SPLIT_FAR"), 1);
    assert_eq!(shader_u32("NATIVE_SHADOW_CASCADE_DEPTH_BIAS"), 3);
    assert_eq!(shader_u32("NATIVE_SHADOW_CASCADE_NORMAL_BIAS"), 4);
    assert_eq!(shader_u32("NATIVE_SHADOW_CASCADE_ENABLED"), 5);
    assert_eq!(shader_u32("NATIVE_SHADOW_CASCADE_LAYER_BASE"), 6);

    // Flag bits: the uniform block's PCF and normal-offset bits, and the suffix
    // block's camera bit, which is what gates the whole band.
    assert_eq!(shader_u32("NATIVE_SHADOW_FLAG_PCF"), FLAG_PCF);
    assert_eq!(shader_u32("NATIVE_SHADOW_FLAG_NORMAL_OFFSET"), FLAG_NORMAL_OFFSET);
    assert_eq!(shader_u32("NATIVE_INCIDENT_FLAG_CAMERA_VIEW"), FLAG_CAMERA_VIEW);
    assert_eq!(
        shader_u32("NATIVE_INCIDENT_FLAG_CAMERA_VIEW"),
        super::incident_lighting::FLAGS_CAMERA_VIEW
    );
    assert_eq!(FLAG_SHADOW_BLOCK, super::incident_lighting::FLAGS_SHADOW_BLOCK);
    // The camera bit is announced in the publication's own header, whose word 5
    // is the flags word, so the gate reads through `native_incident_base()`.
    // Reading the same word off the shadow block's offset silently clears the
    // gate in every frame that does publish a camera.
    assert!(shader_text(
        "(execution_table[native_incident_base()+5u]&NATIVE_INCIDENT_FLAG_CAMERA_VIEW)==0u"
    ));
    // The suffix validator has to admit both announced bits. Clearing only bit 0
    // there rejects the whole publication for carrying a camera, which empties
    // every count and puts the sun out rather than merely skipping the band.
    assert!(shader_text("(flags&0xfffffffcu)!=0u"));
    assert!(shader_text("let block_words=select(0u,932u,(flags&1u)==1u);"));

    // Bias defaults: an unpublished slot is all zeros in the composite's own
    // disabled block, so a frame that publishes nothing cannot bias a depth it
    // never rendered.
    let disabled = ShadowUniforms::disabled();
    let words = uniform_words(&disabled);
    for field in 0..SLOT_WORD_STRIDE {
        assert_eq!(
            words[CASCADE_WORD_BASE + field], 0,
            "disabled cascade slot word {field} is zero"
        );
    }
    assert_eq!(ShadowCascadeSlot::default().depth_bias, 0.0);
    assert_eq!(ShadowCascadeSlot::default().normal_bias, 0.0);

    // The shader reads the two bias words, and indexes the matrix table and the
    // atlas layer the way the composite's producer writes them: one set is
    // `light_index * CASCADE_COUNT` slots of both.
    assert!(shader_text("NATIVE_SHADOW_CASCADE_DEPTH_BIAS)"));
    assert!(shader_text("NATIVE_SHADOW_CASCADE_NORMAL_BIAS)"));
    assert!(shader_text(
        "let matrix_index=light_index*NATIVE_SHADOW_CASCADES_PER_SET+u32(chosen);"
    ));
    assert!(shader_text("let layer=i32(layer_base)+chosen;"));
    // The selection loop keeps scanning after a candidate matches, so the
    // tightest cascade that contains the receiver wins.
    // The composite and the shader both stop at the first containing cascade;
    // scanning past it used to leave the widest slot of the set in `chosen`.
    assert!(shader_text("if enabled>0.5&&distance<=split_far {chosen=i32(index);break;}"));
    assert!(shader_text("let distance=length(world_position-native_camera_view.position);"));
}

const CASCADE_RESOLUTION: u32 = 16;
const CAMERA_HEIGHT: f32 = 30.0;
/// The primary camera. Cascades are shells around it, so the fixture hangs the
/// receivers on the ray it looks down.
const CAMERA: Vec3 = Vec3::new(0.0, CAMERA_HEIGHT, 0.0);
/// Split ladders of four published directionals; they differ so a set base read
/// from the wrong set cannot pass.
const DIRECTIONAL_SPLITS: [[f32; CASCADE_COUNT]; MAX_SHADOW_DIRECTIONALS] = [
    [3.0, 6.0, 9.0, 12.0],
    [10.0, 20.0, 30.0, 40.0],
    [50.0, 60.0, 70.0, 80.0],
    [90.0, 100.0, 110.0, 120.0],
];

fn receiver_at(distance: f32) -> Vec3 {
    Vec3::new(0.0, CAMERA_HEIGHT - distance, 0.0)
}

/// One cascade's world-to-light-clip matrix, looking down from the camera along
/// -Y. Each cascade sees a longer z range, as a real ladder does.
fn cascade_matrix(index: usize) -> Mat4 {
    let cascade = index % CASCADE_COUNT;
    // eye = (x, z, y - CAMERA_HEIGHT): the receivers hang below the camera, so
    // they project in front of it and their depth grows with their distance.
    let view = Mat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, -CAMERA_HEIGHT, 1.0,
    ]);
    let far = 60.0 * (cascade as f32 + 1.0);
    orthographic_rh(-32.0, 32.0, -32.0, 32.0, 0.1, far) * view
}

/// The hardware depth a flat caster two units in front of `distance` writes into
/// its cascade's layer.
fn caster_depth(distance: f32, cascade: usize) -> f32 {
    project(receiver_at(distance - 2.0), cascade_matrix(cascade)).z - 0.005
}

#[derive(Clone)]
struct DirectionalFrame {
    uniforms: Vec<u32>,
    matrices: Vec<u32>,
}

/// A two-directional frame: both sets are published and enabled, the first set
/// owning atlas layers 0..4 and the second 4..8.
fn directional_frame() -> DirectionalFrame {
    let mut uniforms = ShadowUniforms::disabled();
    uniforms.resolution = CASCADE_RESOLUTION;
    uniforms.directional_count = 2;
    uniforms.cascade_count = CASCADE_COUNT as u32;
    uniforms.flags = FLAG_PCF;
    for set in 0..MAX_SHADOW_DIRECTIONALS {
        for cascade in 0..CASCADE_COUNT {
            uniforms.cascades[set * CASCADE_COUNT + cascade] = ShadowCascadeSlot {
                split_near: if cascade == 0 {
                    0.0
                } else {
                    DIRECTIONAL_SPLITS[set][cascade - 1]
                },
                split_far: DIRECTIONAL_SPLITS[set][cascade],
                texel_world_size: 0.05,
                depth_bias: 0.0,
                normal_bias: 0.0,
                enabled: 1.0,
                // The composite's producer writes `set * CASCADE_COUNT`.
                layer_base: (set * CASCADE_COUNT) as f32,
                _pad: 0.0,
            };
        }
    }
    let mut matrices = alloc_vec_zeroed(SHADOW_MATRIX_WORDS);
    for index in 0..MAX_SHADOW_DIRECTIONALS * CASCADE_COUNT {
        let base = index * SHADOW_MATRIX_WORDS_PER_LAYER;
        for (offset, value) in cascade_matrix(index).to_cols_array().into_iter().enumerate() {
            matrices[base + offset] = value.to_bits();
        }
    }
    DirectionalFrame {
        uniforms: uniform_words(&uniforms),
        matrices,
    }
}

/// The same frame with the second set's ladder published widest-first.
///
/// The composite's producer writes an ascending ladder, but the loop it samples
/// with keeps scanning after a match, so with an ascending ladder the *widest*
/// enabled cascade always wins and only one cascade of a set is ever sampled.
/// A descending publication is a legal one — the shader's contract is the loop
/// over the slots, not the order the producer happens to write — and it is what
/// makes the selection land on two different cascades.
fn descending_ladder(mut frame: DirectionalFrame) -> DirectionalFrame {
    const SET: usize = 1;
    const DESCENDING: [f32; CASCADE_COUNT] = [40.0, 20.0, 10.0, 5.0];
    for cascade in 0..CASCADE_COUNT {
        let base = CASCADE_WORD_BASE + (SET * CASCADE_COUNT + cascade) * SLOT_WORD_STRIDE;
        frame.uniforms[base] = if cascade == 0 {
            0.0_f32.to_bits()
        } else {
            DESCENDING[cascade].to_bits()
        };
        frame.uniforms[base + 1] = DESCENDING[cascade].to_bits();
    }
    frame
}

/// The shader's `native_incident_shadow_directional_visibility`, gate for gate.
#[allow(clippy::too_many_arguments)]
// The composite's cascade selection on its own: the first enabled slot, in
// publication order, whose `split_far` still contains the receiver. On the
// producer's ascending ladder that is the tightest map fitted for this distance;
// it stays "first match" rather than "smallest split" because that is the rule
// the law lives by, and a widest-first ladder is what tells the two apart.
fn resolved_cascade(uniforms: &[u32], light_index: u32, distance: f32) -> Option<usize> {
    if uniforms[1] == 0 || light_index >= uniforms[0] {
        return None;
    }
    let published = uniforms[1].min(CASCADE_COUNT as u32);
    let set = light_index as usize * CASCADE_COUNT;
    for index in 0..published as usize {
        let slot = set + index;
        if cascade_field(uniforms, slot, 5) > 0.5 && distance <= cascade_field(uniforms, slot, 1) {
            return Some(index);
        }
    }
    None
}

fn directional_visibility(
    atlas: &MirrorAtlas,
    uniforms: &[u32],
    matrices: &[u32],
    block_flags: u32,
    camera: Option<Vec3>,
    light_index: u32,
    world: Vec3,
    normal: Vec3,
    to_light: Vec3,
) -> f32 {
    if block_flags & FLAG_SHADOW_BLOCK == 0 {
        return 1.0;
    }
    if block_flags & FLAG_CAMERA_VIEW == 0 {
        return 1.0;
    }
    // The flag promises a camera; the zeroed dummy a camera-less frame binds
    // cannot be measured from, so the band still refuses.
    let Some(camera_position) = camera else {
        return 1.0;
    };
    let cascade_count = uniforms[1];
    if cascade_count == 0 {
        return 1.0;
    }
    if light_index >= uniforms[0] {
        return 1.0;
    }
    let distance = (world - camera_position).length();
    let Some(chosen) = resolved_cascade(uniforms, light_index, distance) else {
        return 1.0;
    };
    let set = light_index as usize * CASCADE_COUNT;
    let slot = set + chosen;
    let offset_position = if uniforms[3] & FLAG_NORMAL_OFFSET == 0 {
        world
    } else {
        world + normal * cascade_field(uniforms, slot, 4)
    };
    let matrix_index = light_index as usize * CASCADE_COUNT + chosen;
    let layer = cascade_field(uniforms, slot, 6) as i32 + chosen as i32;
    if layer < 0 || layer as u32 >= SHADOW_MATRIX_COUNT as u32 {
        return 1.0;
    }
    let uv_depth = project(offset_position, decode_layer(matrices, matrix_index as u32));
    if uv_depth.x < 0.0
        || uv_depth.y < 0.0
        || uv_depth.z < 0.0
        || uv_depth.x > 1.0
        || uv_depth.y > 1.0
        || uv_depth.z > 1.0
    {
        return 1.0;
    }
    let depth = uv_depth.z - cascade_field(uniforms, slot, 3) * (1.0 + slope(normal.dot(to_light)));
    let uv = Vec2Like {
        x: uv_depth.x,
        y: uv_depth.y,
    };
    if uniforms[3] & FLAG_PCF == 0 {
        let texel = |value: f32| ((value * CASCADE_RESOLUTION as f32).floor().max(0.0) as u32);
        return atlas.compare(layer as u32, (texel(uv.x), texel(uv.y)), depth);
    }
    pcf(atlas, layer as u32, uv, depth, CASCADE_RESOLUTION)
}

const DIRECTIONAL_NORMAL: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const DIRECTIONAL_TO_LIGHT: Vec3 = Vec3::new(0.0, 1.0, 0.0);

fn directional_visibility_in(
    frame: &DirectionalFrame,
    atlas: &MirrorAtlas,
    light_index: u32,
    distance: f32,
) -> f32 {
    directional_visibility(
        atlas,
        &frame.uniforms,
        &frame.matrices,
        FLAG_SHADOW_BLOCK | FLAG_CAMERA_VIEW,
        Some(CAMERA),
        light_index,
        receiver_at(distance),
        DIRECTIONAL_NORMAL,
        DIRECTIONAL_TO_LIGHT,
    )
}

#[test]
fn a_directional_hit_shadows_through_the_tightest_cascade_that_contains_it() {
    let frame = directional_frame();
    // The producer writes an ascending ladder and the composite stops at the
    // first cascade whose split still contains the receiver, so a receiver 12
    // units out resolves to set 1's cascade 1 (splits 10/20/30/40): atlas layer
    // 5, matrix 5. Cascade 0 is only 10 units wide and cannot hold it. The loop
    // used to keep scanning and land on cascade 3, the widest slot of the set.
    let mut atlas = MirrorAtlas::new(CASCADE_RESOLUTION, 8);
    atlas.fill_layer(5, caster_depth(12.0, 1));
    assert_eq!(
        directional_visibility_in(&frame, &atlas, 1, 12.0),
        0.0,
        "a caster in the resolved cascade shadows the hit"
    );
    let reads = atlas.take_layer_reads();
    assert_eq!(reads[5], 9, "the 3x3 kernel reads the resolved cascade's layer");
    assert_eq!(reads[4], 0, "the tighter cascade cannot hold the receiver");
    assert_eq!(reads[6] + reads[7], 0, "no wider cascade was consulted");

    // The next band up is where a farther receiver belongs: 22 units out resolves
    // to cascade 2 (layer 6), and a caster stored for cascade 1 says nothing
    // about it.
    let mut farther = MirrorAtlas::new(CASCADE_RESOLUTION, 8);
    farther.fill_layer(6, caster_depth(22.0, 2));
    assert_eq!(directional_visibility_in(&frame, &farther, 1, 22.0), 0.0);
    assert_eq!(farther.take_layer_reads()[6], 9);
    assert_eq!(directional_visibility_in(&frame, &atlas, 1, 22.0), 1.0);
    let reads = atlas.take_layer_reads();
    assert_eq!(reads[6], 9, "22 units out samples cascade 2, not cascade 1");
    assert_eq!(reads[5], 0);

    // The nearest band is cascade 0: 5 units out is inside its 10 unit split and
    // in no tighter slot of the set.
    let mut nearest = MirrorAtlas::new(CASCADE_RESOLUTION, 8);
    nearest.fill_layer(4, caster_depth(5.0, 0));
    assert_eq!(directional_visibility_in(&frame, &nearest, 1, 5.0), 0.0);
    assert_eq!(nearest.take_layer_reads()[4], 9);

    // Clearing the layer restores the light: the multiplier is the map's, and an
    // empty map is the identity.
    let mut cleared = MirrorAtlas::new(CASCADE_RESOLUTION, 8);
    cleared.fill_layer(5, 1.0);
    assert_eq!(directional_visibility_in(&frame, &cleared, 1, 12.0), 1.0);
    assert_eq!(cleared.take_layer_reads()[5], 9);

    // A hit point behind the widest split is outside every cascade, so nothing
    // is sampled and the light is unchanged.
    let cold = MirrorAtlas::new(CASCADE_RESOLUTION, 8);
    let widest = DIRECTIONAL_SPLITS[1][CASCADE_COUNT - 1];
    assert_eq!(directional_visibility_in(&frame, &cold, 1, widest + 1.0), 1.0);
    assert_eq!(cold.take_reads(), 0, "past the last split: no texel is fetched");
}

// The tightness rule as a *structural* property rather than a table of numbers:
// whatever the ladder holds, the resolved slot must contain the receiver and the
// slot below it must not. A loop that kept scanning and left the last match in
// `chosen` fails the second half at every distance but the widest one, which is
// exactly the bug this rule replaced.
#[test]
fn the_selection_is_the_tightest_fit_not_the_last_match() {
    let frame = directional_frame();
    for step in 1..=36 {
        let distance = step as f32 * 1.1;
        let chosen = resolved_cascade(&frame.uniforms, 1, distance)
            .unwrap_or_else(|| panic!("{distance} units out fits set 1's widest split"));
        let slot = CASCADE_COUNT + chosen;
        let far = cascade_field(&frame.uniforms, slot, 1);
        assert!(
            distance <= far,
            "the resolved cascade must contain the receiver: {distance} > {far}"
        );
        if chosen > 0 {
            let tighter = cascade_field(&frame.uniforms, slot - 1, 1);
            assert!(
                distance > tighter,
                "{distance} units out would have fitted the tighter cascade {}",
                chosen - 1
            );
        }
    }
    // Order semantics, not production behaviour. This ladder is published
    // widest-first, so the first match *is* the widest slot and both receivers
    // resolve to cascade 0 — that is the probe for "first in publication order".
    // The producer's ladder ascends, where "first match" and "tightest fit" are
    // the same rule; do not read this case as "the widest cascade is correct".
    let reversed = descending_ladder(directional_frame());
    assert_eq!(resolved_cascade(&reversed.uniforms, 1, 12.0), Some(0));
    assert_eq!(resolved_cascade(&reversed.uniforms, 1, 22.0), Some(0));
}

#[test]
fn the_cascade_edges_select_their_own_layer() {
    // Two receivers, 12 and 22 units from the camera. On the producer's ascending
    // ladder they resolve to *different* cascades — cascade 1 (layer 5, matrix 5)
    // and cascade 2 (layer 6, matrix 6) — and the counters prove each sampled its
    // own layer, so neither "always the first slot" nor "always the last slot"
    // can pass.
    let frame = directional_frame();

    let mut near = MirrorAtlas::new(CASCADE_RESOLUTION, 8);
    near.fill_layer(5, caster_depth(12.0, 1));
    assert_eq!(directional_visibility_in(&frame, &near, 1, 12.0), 0.0);
    assert_eq!(directional_visibility_in(&frame, &near, 1, 22.0), 1.0);
    let reads = near.take_layer_reads();
    assert_eq!(reads[5], 9, "the near receiver sampled cascade 1's layer");
    assert_eq!(reads[6], 9, "the far receiver sampled cascade 2's layer");
    assert_eq!(reads[4] + reads[7], 0, "no other slot of the set was used");

    let mut far = MirrorAtlas::new(CASCADE_RESOLUTION, 8);
    far.fill_layer(6, caster_depth(22.0, 2));
    assert_eq!(directional_visibility_in(&frame, &far, 1, 22.0), 0.0);
    assert_eq!(directional_visibility_in(&frame, &far, 1, 12.0), 1.0);
    let reads = far.take_layer_reads();
    assert_eq!(reads[6], 9);
    assert_eq!(reads[5], 9);

    // The first directional keeps its own set: it owns layers 0..4 and keeps the
    // ascending ladder, so 12 units out resolves to its cascade 3 (split 12) —
    // layer 3, matrix 3 — and nothing of the second set is touched.
    let mut first = MirrorAtlas::new(CASCADE_RESOLUTION, 8);
    first.fill_layer(3, caster_depth(12.0, 3));
    assert_eq!(directional_visibility_in(&frame, &first, 0, 12.0), 0.0);
    let reads = first.take_layer_reads();
    assert_eq!(reads[3], 9, "the first set's cascade 3 is layer 3");
    assert_eq!(reads[4] + reads[5], 0, "the second set was not reached");

    // A ladder published widest-first probes the *order* the loop obeys, not the
    // production shape: 22 and 12 units out both resolve to cascade 0 (split 40),
    // because the rule is "the first slot in publication order that contains the
    // receiver", not "the slot with the smallest split". The producer publishes
    // ascending splits, where the first match is the tightest fit; this case only
    // exists so a minimum-split rewrite of the rule cannot pass unnoticed. The caster sits two units in front of the far
    // receiver, so it only occludes that one; the near receiver still samples the
    // same layer and keeps its light. A minimum-split rule would have put the
    // nearer receiver on cascade 1's layer 5 and never touched layer 4 twice.
    let reversed = descending_ladder(directional_frame());
    let mut wide = MirrorAtlas::new(CASCADE_RESOLUTION, 8);
    wide.fill_layer(4, caster_depth(22.0, 0));
    assert_eq!(directional_visibility_in(&reversed, &wide, 1, 22.0), 0.0);
    assert_eq!(directional_visibility_in(&reversed, &wide, 1, 12.0), 1.0);
    let reads = wide.take_layer_reads();
    assert_eq!(reads[4], 18, "both receivers landed on the published-first slot");
    assert_eq!(reads[5] + reads[6] + reads[7], 0);
}

#[test]
fn every_directional_rejection_returns_before_the_atlas_is_read() {
    let frame = directional_frame();
    let mut atlas = MirrorAtlas::new(CASCADE_RESOLUTION, 8);
    atlas.fill_layer(5, caster_depth(12.0, 1));

    let probe = |atlas: &MirrorAtlas,
                 uniforms: &[u32],
                 block_flags: u32,
                 camera: Option<Vec3>,
                 light_index: u32,
                 world: Vec3| {
        directional_visibility(
            atlas,
            uniforms,
            &frame.matrices,
            block_flags,
            camera,
            light_index,
            world,
            DIRECTIONAL_NORMAL,
            DIRECTIONAL_TO_LIGHT,
        )
    };
    let resolved = FLAG_SHADOW_BLOCK | FLAG_CAMERA_VIEW;
    let at = receiver_at(12.0);

    // Control: the accepted configuration would have sampled.
    assert_eq!(probe(&atlas, &frame.uniforms, resolved, Some(CAMERA), 1, at), 0.0);
    assert_eq!(atlas.take_reads(), 9, "the control reads the map");

    // A frame with no shadow block never had a map to sample.
    assert_eq!(probe(&atlas, &frame.uniforms, 0, Some(CAMERA), 1, at), 1.0);
    assert_eq!(atlas.take_reads(), 0, "no block: no texel is fetched");

    // A block published without a camera: the distance a cascade is selected by
    // is unknown, so the band refuses rather than guessing a position.
    assert_eq!(
        probe(&atlas, &frame.uniforms, FLAG_SHADOW_BLOCK, Some(CAMERA), 1, at),
        1.0
    );
    assert_eq!(atlas.take_reads(), 0, "no camera flag: no texel is fetched");

    // The flag set but the block zeroed — what a camera-less frame binds.
    assert_eq!(probe(&atlas, &frame.uniforms, resolved, None, 1, at), 1.0);
    assert_eq!(atlas.take_reads(), 0, "a camera-less block is not measured from");

    // No cascades published.
    let mut no_cascades = frame.uniforms.clone();
    no_cascades[1] = 0;
    assert_eq!(probe(&atlas, &no_cascades, resolved, Some(CAMERA), 1, at), 1.0);
    assert_eq!(atlas.take_reads(), 0, "no cascade: no texel is fetched");

    // An index past the published directional count.
    assert_eq!(probe(&atlas, &frame.uniforms, resolved, Some(CAMERA), 2, at), 1.0);
    assert_eq!(atlas.take_reads(), 0, "a light outside the band is not sampled");

    // Disabling the resolved cascade drops the hit into the next enabled one,
    // whose layer is empty. The read counter still moves, so the refusal is the
    // map's and not a gate's.
    let mut narrowed = frame.clone();
    narrowed.uniforms[CASCADE_WORD_BASE + (CASCADE_COUNT + 1) * SLOT_WORD_STRIDE + 5] =
        0.0_f32.to_bits();
    assert_eq!(probe(&atlas, &narrowed.uniforms, resolved, Some(CAMERA), 1, at), 1.0);
    assert_eq!(atlas.take_layer_reads()[6], 9, "the next enabled cascade was sampled");
    assert_eq!(atlas.take_reads(), 9);

    // Every cascade of that set disabled: the caster pass rendered none of them.
    let mut disabled = narrowed.clone();
    for cascade in 0..CASCADE_COUNT {
        disabled.uniforms[CASCADE_WORD_BASE + (CASCADE_COUNT + cascade) * SLOT_WORD_STRIDE + 5] =
            0.0_f32.to_bits();
    }
    assert_eq!(probe(&atlas, &disabled.uniforms, resolved, Some(CAMERA), 1, at), 1.0);
    assert_eq!(atlas.take_reads(), 0, "every cascade disabled: nothing is sampled");

    // A receiver outside the cascade's fit.
    let outside = Vec3::new(200.0, CAMERA_HEIGHT - 12.0, 0.0);
    assert_eq!(probe(&atlas, &frame.uniforms, resolved, Some(CAMERA), 1, outside), 1.0);
    assert_eq!(atlas.take_reads(), 0, "outside the fit: no texel is fetched");
}

#[test]
fn the_normal_offset_gate_moves_the_sampled_position() {
    // The bias moves the receiver, not the stored depth: the caster's depth is
    // placed between the un-offset and the offset receiver, so the gate decides
    // which side of the caster the hit point is on. Both are inside the same
    // cascade, so the same layer is sampled either way.
    let frame = directional_frame();
    let unbiased = project(receiver_at(12.0), cascade_matrix(5)).z;
    let biased = project(receiver_at(12.0) + DIRECTIONAL_NORMAL * 1.5, cascade_matrix(5)).z;
    assert!(biased < unbiased, "the fixture must move the receiver toward the light");
    let mut atlas = MirrorAtlas::new(CASCADE_RESOLUTION, 8);
    atlas.fill_layer(5, (unbiased + biased) * 0.5);

    // Gate closed: the offset word is ignored and the caster is in front.
    assert_eq!(directional_visibility_in(&frame, &atlas, 1, 12.0), 0.0);
    assert_eq!(atlas.take_layer_reads()[5], 9);

    // Gate open with the slot's own bias: the receiver moves 1.5 units toward the
    // camera, projects shallower than the caster, and keeps its light.
    let mut offset = frame.uniforms.clone();
    offset[3] |= FLAG_NORMAL_OFFSET;
    offset[CASCADE_WORD_BASE + (CASCADE_COUNT + 1) * SLOT_WORD_STRIDE + 4] = 1.5_f32.to_bits();
    let offset_frame = DirectionalFrame {
        uniforms: offset,
        matrices: frame.matrices.clone(),
    };
    assert_eq!(directional_visibility_in(&offset_frame, &atlas, 1, 12.0), 1.0);
    assert_eq!(
        atlas.take_layer_reads()[5],
        9,
        "the same cascade's layer was sampled, only the reference moved"
    );
}
