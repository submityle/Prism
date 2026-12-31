//! Borrowed incident-light publication for the secondary-hit evaluator.
//!
//! The existing execution storage owns a compact suffix. No light-array copy,
//! storage binding or per-instance shader variant is introduced by capture.
//!
//! Suffix layout (all words are `u32`; the reader is
//! `native_incident_lighting_is_valid` in `shaders/native_gi_material_evaluator.wesl`):
//!
//! | offset | words | meaning |
//! | --- | --- | --- |
//! | 0 | 1 | `MAGIC` |
//! | 1 | 1 | mode: 0 unavailable, 1 analytic, 2 test oracle, 3 analytic with areas |
//! | 2 | 1 | directional count |
//! | 3 | 1 | punctual count |
//! | 4 | 1 | area count |
//! | 5 | 1 | flags: bit 0 = shadow block present, bit 1 = camera view present, all other bits reserved (must be zero) |
//! | 6 | 2 | reserved, always zero |
//! | 8 | 16 | `NativeStylizedParams` |
//! | 24 | 8 each | `LightingDirectionalInput` |
//! | 24 + dc*8 | 20 each | `LightingPunctualInput` |
//! | 24 + dc*8 + pc*20 | 28 each | `LightingAreaInput` |
//! | above + ac*28 | `SHADOW_BLOCK_WORDS` | shadow block, only when flags bit 0 is set |
//!
//! The shadow block is self-describing, so a sampler finds both tables from the
//! block header alone (offsets below are relative to the block):
//!
//! | offset | words | meaning |
//! | --- | --- | --- |
//! | 0 | 1 | `SHADOW_BLOCK_WORDS`: the whole block's word count |
//! | 1 | 1 | `layer_count`: extent of the shadow atlas this frame |
//! | 2 | 1 | uniform words (`SHADOW_UNIFORM_WORDS`) |
//! | 3 | 1 | matrix count (`SHADOW_MATRIX_COUNT`) |
//! | 4 | 1 | matrix words (`SHADOW_MATRIX_WORDS`) |
//! | 5 | 1 | spot count |
//! | 6 | 1 | spot base layer |
//! | 7 | 1 | area count |
//! | 8 | 1 | area base layer |
//! | 9 | 1 | point cubes |
//! | 10 | 1 | point base layer |
//! | 11 | 5 | reserved, always zero |
//! | 16 | 308 | `ShadowUniforms` bytes as little-endian `u32` words |
//! | 324 | 608 | world-to-light-clip matrices, column-major `mat4x4`, by layer |
//!
//! Header word 5 is zero whenever the block is absent, which is why a
//! publication without shadows is byte-identical to the pre-shadow layout.

use super::TraceGpuError;
#[cfg(test)]
use crate::lighting::NativeStylizedParams;
use crate::lighting::{ExtractedLightingInputs, LightingAreaInput};
use crate::shadow::{
    SHADOW_CUBE_FACES, SHADOW_MATRIX_COUNT, SHADOW_MATRIX_STRIDE, SHADOW_UNIFORM_BYTES,
};

pub(super) const MAGIC: u32 = 0x5047_4931;
/// `[MAGIC, mode, dc, pc, ac, flags, 0, 0]` followed by the stylized block.
pub(super) const HEADER_WORDS: usize = 24;
/// First word of the stylized block, i.e. the header prefix length.
pub(super) const STYLIZED_OFFSET: usize = 8;
pub(super) const DIRECTIONAL_WORDS: usize = 8;
pub(super) const PUNCTUAL_WORDS: usize = 20;
pub(super) const AREA_WORDS: usize = core::mem::size_of::<LightingAreaInput>() / 4;
/// Largest count any single light group may publish.
const MAX_GROUP_COUNT: usize = 1024;

const _: () = assert!(HEADER_WORDS == STYLIZED_OFFSET + 16);
const _: () = assert!(core::mem::size_of::<crate::lighting::NativeStylizedParams>() == 16 * 4);
const _: () = assert!(core::mem::size_of::<crate::lighting::LightingDirectionalInput>() == 8 * 4);
const _: () = assert!(core::mem::size_of::<crate::lighting::LightingPunctualInput>() == 20 * 4);
const _: () = assert!(AREA_WORDS == 28);
const _: () = assert!(DIRECTIONAL_WORDS == 8);
const _: () = assert!(PUNCTUAL_WORDS == 20);

/// Header word that carries the publication flags.
pub(super) const FLAGS_WORD: usize = 5;
/// Header `flags` bit: the shadow block follows the area rows.
pub(super) const FLAGS_SHADOW_BLOCK: u32 = 1;
/// Header `flags` bit: this publication also names the primary frame's camera.
///
/// The cascade band's selection measures the receiver's distance from that
/// camera, so a publication that cannot prove it keeps the bit clear and the
/// evaluator refuses the directional band instead of guessing a position. A
/// frame that publishes no camera therefore writes the same words it wrote
/// before the directional band existed.
///
/// The flag bits are the whole contract: `bit 0` = the shadow block follows,
/// `bit 1` = a camera view is bound (`group 0`, `binding 3`), every other bit is
/// reserved and a publication that sets one is rejected as a version mismatch
/// by [`read_shadow_block`]. The pairing is honest by construction — the only
/// writer is [`IncidentLighting::append_with_shadow`], whose `camera` argument
/// is what sets this bit, and the caller passes the same
/// `NativeGiMaterialEvaluatorInput::camera_view` that chooses the bound buffer
/// (see `prepare`: the buffer and this flag come from one `Option`), so "bit set
/// but no camera buffer" cannot be published. The reader still refuses the band
/// before touching the camera when the bit is clear, which is the case that
/// matters for an older or foreign suffix.
pub(super) const FLAGS_CAMERA_VIEW: u32 = 2;
/// Every `flags` bit outside these two is reserved and must be 0.
pub(super) const FLAGS_RESERVED_MASK: u32 = !(FLAGS_SHADOW_BLOCK | FLAGS_CAMERA_VIEW);

/// `ShadowUniforms` as `u32` words (`SHADOW_UNIFORM_BYTES / 4`).
pub(super) const SHADOW_UNIFORM_WORDS: usize = SHADOW_UNIFORM_BYTES / 4;
/// Words of one column-major `mat4x4` (`SHADOW_MATRIX_STRIDE / 4`).
pub(super) const SHADOW_MATRIX_WORDS_PER_LAYER: usize = SHADOW_MATRIX_STRIDE / 4;
/// Every layer matrix as `u32` words (`SHADOW_MATRIX_COUNT * 16`).
pub(super) const SHADOW_MATRIX_WORDS: usize = SHADOW_MATRIX_COUNT * SHADOW_MATRIX_WORDS_PER_LAYER;
/// Every layer matrix as bytes (`SHADOW_MATRIX_COUNT * SHADOW_MATRIX_STRIDE`).
pub(super) const SHADOW_MATRIX_BYTES: usize = SHADOW_MATRIX_COUNT * SHADOW_MATRIX_STRIDE;
/// Header words of the self-describing shadow block.
pub(super) const SHADOW_BLOCK_HEADER_WORDS: usize = 16;
/// Words the whole shadow block occupies, header and both tables included.
///
/// Published as block word 0, so a reader sizes the block without trusting the
/// frame's atlas extent first.
pub(super) const SHADOW_BLOCK_WORDS: usize =
    SHADOW_BLOCK_HEADER_WORDS + SHADOW_UNIFORM_WORDS + SHADOW_MATRIX_WORDS;

const _: () = assert!(SHADOW_UNIFORM_BYTES == 1232);
const _: () = assert!(SHADOW_UNIFORM_WORDS == 308);
const _: () = assert!(SHADOW_MATRIX_COUNT == 38);
const _: () = assert!(SHADOW_MATRIX_WORDS_PER_LAYER == 16);
const _: () = assert!(SHADOW_MATRIX_WORDS == 608);
const _: () = assert!(SHADOW_MATRIX_BYTES == 608 * 4);
const _: () = assert!(SHADOW_BLOCK_WORDS == 932);
const _: () =
    assert!(core::mem::size_of::<crate::shadow::ShadowUniforms>() == SHADOW_UNIFORM_BYTES);

/// Words this suffix occupies after the execution table for one publication.
///
/// The evaluator shader rebuilds the same three row offsets from the header
/// counts, so this helper and the shader must move together.
pub(super) const fn suffix_words(directionals: usize, punctuals: usize, areas: usize) -> usize {
    HEADER_WORDS
        + directionals * DIRECTIONAL_WORDS
        + punctuals * PUNCTUAL_WORDS
        + areas * AREA_WORDS
}

/// Words this suffix occupies when it also carries the shadow block.
///
/// The block is fixed size, so the shadowed layout is the historical layout
/// plus [`SHADOW_BLOCK_WORDS`]. Callers that publish no shadow must keep using
/// [`suffix_words`], so their bytes stay identical to the pre-shadow layout.
///
/// Nothing in the renderer measures the shadowed layout yet: the producer wires
/// it together with the shader-side decode, and the tests below pin it until
/// then.
#[allow(dead_code)]
pub(super) const fn suffix_words_with_shadow(
    directionals: usize,
    punctuals: usize,
    areas: usize,
) -> usize {
    suffix_words(directionals, punctuals, areas) + SHADOW_BLOCK_WORDS
}

/// The three atlas groups a shadow publication names.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ShadowLayerGroup {
    /// Spot lights, packed in importance order.
    Spot,
    /// Area lights, packed in importance order.
    Area,
    /// The frame's one point light, which owns six cube-face layers.
    Point,
}

/// Why a shadow publication could not be packed, or could not be read back.
///
/// Fail-closed and named: a malformed publication is rejected before a single
/// word reaches the execution table, and a rejected read names the exact field
/// that disagreed instead of panicking.
///
/// Half of these variants are raised by [`read_shadow_block`], so a build
/// without the reader's caller would otherwise read as unused.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ShadowSuffixError {
    /// `ShadowUniforms` bytes are not exactly `SHADOW_UNIFORM_BYTES`.
    UniformBytes { bytes: usize },
    /// The matrix bytes are not exactly `SHADOW_MATRIX_BYTES`.
    MatrixBytes { bytes: usize },
    /// The published atlas extent exceeds `SHADOW_MATRIX_COUNT`.
    LayerCount { layer_count: u32, capacity: u32 },
    /// `base_layer + count` exceeds `SHADOW_MATRIX_COUNT`, or overflows.
    LayerRange {
        group: ShadowLayerGroup,
        base: u32,
        count: u32,
        capacity: u32,
    },
    /// A matrix element is not finite.
    NonFiniteMatrix { layer: u32 },
    /// A header `flags` bit outside [`FLAGS_SHADOW_BLOCK`] and
    /// [`FLAGS_CAMERA_VIEW`] is set.
    ReservedFlags { flags: u32 },
    /// The word at offset 0 is not [`MAGIC`].
    Magic { found: u32 },
    /// A header light count exceeds `MAX_GROUP_COUNT`.
    HeaderCount { word: usize, count: u32 },
    /// The header says there is no shadow block, so there is nothing to read.
    ShadowBlockAbsent,
    /// Block word 0 does not equal the fixed block size.
    BlockWords { published: usize, expected: usize },
    /// Block word 2 is not `SHADOW_UNIFORM_WORDS`.
    BlockUniformWords { published: u32 },
    /// Block word 3 is not `SHADOW_MATRIX_COUNT`.
    BlockMatrixCount { published: u32 },
    /// Block word 4 is not `SHADOW_MATRIX_WORDS`.
    BlockMatrixWords { published: u32 },
    /// One of the block's reserved words (11..16) is not zero.
    BlockReserved { index: usize, value: u32 },
    /// The slice ends before the layout it declares.
    Truncated { published: usize, needed: usize },
    /// The slice is longer than the layout it declares.
    TrailingWords { published: usize, expected: usize },
}

impl From<ShadowSuffixError> for TraceGpuError {
    fn from(_: ShadowSuffixError) -> Self {
        // The execution-table ABI has one incident-lighting value error. The
        // typed cause stays available at the pack site and in the reader, so a
        // caller that needs to explain a refusal does not have to re-derive it.
        Self::InvalidIncidentLighting
    }
}

/// The frame's shadow tables, as the execution suffix publishes them.
///
/// Deliberately a narrow borrow rather than `ShadowFramePlan`: this module owns
/// the suffix ABI and must not inherit the plan's construction policy.
#[derive(Clone, Copy, Debug)]
pub(super) struct ShadowPublication<'a> {
    /// `ShadowUniforms` bytes for the frame, exactly `SHADOW_UNIFORM_BYTES`.
    pub uniforms: &'a [u8],
    /// A column-major `mat4x4` per atlas layer, exactly `SHADOW_MATRIX_BYTES`.
    pub matrices: &'a [u8],
    /// Atlas extent: highest occupied layer plus one, at most 38.
    pub layer_count: u32,
    /// Shadowed spot lights this frame.
    pub spot_count: u32,
    /// First atlas layer a spot light owns.
    pub spot_base_layer: u32,
    /// Shadowed area lights this frame.
    pub area_count: u32,
    /// First atlas layer an area light owns.
    pub area_base_layer: u32,
    /// Shadowed point lights this frame, counted in cubes.
    pub point_cubes: u32,
    /// First atlas layer the point light's cube owns.
    pub point_base_layer: u32,
}

impl ShadowPublication<'_> {
    /// Words this publication's block occupies (`SHADOW_BLOCK_WORDS`).
    pub(super) const fn words(&self) -> usize {
        SHADOW_BLOCK_WORDS
    }

    /// Rejects every malformed table before it can reach the execution table.
    pub(super) fn validate(&self) -> Result<(), ShadowSuffixError> {
        if self.uniforms.len() != SHADOW_UNIFORM_BYTES {
            return Err(ShadowSuffixError::UniformBytes {
                bytes: self.uniforms.len(),
            });
        }
        if self.matrices.len() != SHADOW_MATRIX_BYTES {
            return Err(ShadowSuffixError::MatrixBytes {
                bytes: self.matrices.len(),
            });
        }
        validate_shadow_layers(
            self.layer_count,
            self.spot_count,
            self.spot_base_layer,
            self.area_count,
            self.area_base_layer,
            self.point_cubes,
            self.point_base_layer,
        )?;
        for (index, word) in self.matrices.chunks_exact(4).enumerate() {
            check_matrix_word(index, little_endian_word(word))?;
        }
        Ok(())
    }

    /// Appends the self-describing block: header, uniform words, matrix words.
    ///
    /// The caller validates first, so the layout here is unconditional: the
    /// block length is fixed and both tables have already been checked against
    /// it.
    fn append(&self, packed: &mut Vec<u32>) {
        packed.reserve(SHADOW_BLOCK_WORDS);
        packed.extend([
            SHADOW_BLOCK_WORDS as u32,
            self.layer_count,
            SHADOW_UNIFORM_WORDS as u32,
            SHADOW_MATRIX_COUNT as u32,
            SHADOW_MATRIX_WORDS as u32,
            self.spot_count,
            self.spot_base_layer,
            self.area_count,
            self.area_base_layer,
            self.point_cubes,
            self.point_base_layer,
            0,
            0,
            0,
            0,
            0,
        ]);
        for word in self.uniforms.chunks_exact(4) {
            packed.push(little_endian_word(word));
        }
        for word in self.matrices.chunks_exact(4) {
            packed.push(little_endian_word(word));
        }
    }
}

/// One frame's shadow tables read back out of a published suffix.
///
/// The reader's consumer — the evaluator's shadow sampling — lands with the
/// shader-side decode, so the type is pinned by the tests until then.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ShadowBlockRef<'a> {
    /// Atlas extent the producer published.
    pub layer_count: u32,
    /// Shadowed spot lights this frame.
    pub spot_count: u32,
    /// First atlas layer a spot light owns.
    pub spot_base_layer: u32,
    /// Shadowed area lights this frame.
    pub area_count: u32,
    /// First atlas layer an area light owns.
    pub area_base_layer: u32,
    /// Shadowed point lights this frame, counted in cubes.
    pub point_cubes: u32,
    /// First atlas layer the point light's cube owns.
    pub point_base_layer: u32,
    /// `SHADOW_UNIFORM_WORDS` little-endian `ShadowUniforms` words.
    pub uniforms: &'a [u32],
    /// `SHADOW_MATRIX_WORDS` little-endian matrix words, column-major by layer.
    pub matrices: &'a [u32],
}

#[allow(dead_code)]
impl ShadowBlockRef<'_> {
    /// The uniform block re-encoded as the bytes the producer supplied.
    pub(super) fn uniform_bytes(&self) -> Vec<u8> {
        words_to_bytes(self.uniforms)
    }

    /// The matrix block re-encoded as the bytes the producer supplied.
    pub(super) fn matrix_bytes(&self) -> Vec<u8> {
        words_to_bytes(self.matrices)
    }
}

#[allow(dead_code)]
fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn little_endian_word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn check_matrix_word(index: usize, bits: u32) -> Result<(), ShadowSuffixError> {
    if !f32::from_bits(bits).is_finite() {
        return Err(ShadowSuffixError::NonFiniteMatrix {
            layer: (index / SHADOW_MATRIX_WORDS_PER_LAYER) as u32,
        });
    }
    Ok(())
}

fn validate_group_range(
    group: ShadowLayerGroup,
    base: u32,
    count: u32,
    capacity: u32,
) -> Result<(), ShadowSuffixError> {
    match base.checked_add(count) {
        Some(end) if end <= capacity => Ok(()),
        _ => Err(ShadowSuffixError::LayerRange {
            group,
            base,
            count,
            capacity,
        }),
    }
}

fn validate_shadow_layers(
    layer_count: u32,
    spot_count: u32,
    spot_base_layer: u32,
    area_count: u32,
    area_base_layer: u32,
    point_cubes: u32,
    point_base_layer: u32,
) -> Result<(), ShadowSuffixError> {
    let capacity = SHADOW_MATRIX_COUNT as u32;
    if layer_count > capacity {
        return Err(ShadowSuffixError::LayerCount {
            layer_count,
            capacity,
        });
    }
    validate_group_range(
        ShadowLayerGroup::Spot,
        spot_base_layer,
        spot_count,
        capacity,
    )?;
    validate_group_range(
        ShadowLayerGroup::Area,
        area_base_layer,
        area_count,
        capacity,
    )?;
    // A point light owns six consecutive face layers, so its atlas footprint is
    // `faces * cubes` rather than the cube count itself.
    let faces =
        point_cubes
            .checked_mul(SHADOW_CUBE_FACES as u32)
            .ok_or(ShadowSuffixError::LayerRange {
                group: ShadowLayerGroup::Point,
                base: point_base_layer,
                count: point_cubes,
                capacity,
            })?;
    validate_group_range(ShadowLayerGroup::Point, point_base_layer, faces, capacity)
}

/// Reads the shadow block back out of a published suffix.
///
/// `words` must start at the publication's first word (the shader's
/// `native_incident_base()`), not at the buffer start: the three row offsets are
/// rebuilt from the header counts exactly like `native_incident_punctual_base`
/// and `native_incident_area_base` do, so the CPU reader and the shader cannot
/// disagree about where the block begins.
///
/// The slice must also *end* at the block: the suffix is the last thing the
/// execution table carries, so a longer slice means the caller passed something
/// the reader does not know about and is refused rather than silently trimmed.
#[allow(dead_code)]
pub(super) fn read_shadow_block(words: &[u32]) -> Result<ShadowBlockRef<'_>, ShadowSuffixError> {
    if words.len() < HEADER_WORDS {
        return Err(ShadowSuffixError::Truncated {
            published: words.len(),
            needed: HEADER_WORDS,
        });
    }
    if words[0] != MAGIC {
        return Err(ShadowSuffixError::Magic { found: words[0] });
    }
    let flags = words[FLAGS_WORD];
    if flags & FLAGS_RESERVED_MASK != 0 {
        return Err(ShadowSuffixError::ReservedFlags { flags });
    }
    let (directionals, punctuals, areas) =
        (words[2] as usize, words[3] as usize, words[4] as usize);
    for (word, count) in [(2, directionals), (3, punctuals), (4, areas)] {
        if count > MAX_GROUP_COUNT {
            return Err(ShadowSuffixError::HeaderCount {
                word,
                count: count as u32,
            });
        }
    }
    let rows_end = suffix_words(directionals, punctuals, areas);
    if words.len() < rows_end {
        return Err(ShadowSuffixError::Truncated {
            published: words.len(),
            needed: rows_end,
        });
    }
    if flags & FLAGS_SHADOW_BLOCK == 0 {
        if words.len() != rows_end {
            return Err(ShadowSuffixError::TrailingWords {
                published: words.len(),
                expected: rows_end,
            });
        }
        return Err(ShadowSuffixError::ShadowBlockAbsent);
    }
    let block_end = rows_end + SHADOW_BLOCK_WORDS;
    if words.len() < rows_end + SHADOW_BLOCK_HEADER_WORDS {
        return Err(ShadowSuffixError::Truncated {
            published: words.len(),
            needed: rows_end + SHADOW_BLOCK_HEADER_WORDS,
        });
    }
    let header = &words[rows_end..rows_end + SHADOW_BLOCK_HEADER_WORDS];
    if header[0] as usize != SHADOW_BLOCK_WORDS {
        return Err(ShadowSuffixError::BlockWords {
            published: header[0] as usize,
            expected: SHADOW_BLOCK_WORDS,
        });
    }
    if header[2] as usize != SHADOW_UNIFORM_WORDS {
        return Err(ShadowSuffixError::BlockUniformWords {
            published: header[2],
        });
    }
    if header[3] as usize != SHADOW_MATRIX_COUNT {
        return Err(ShadowSuffixError::BlockMatrixCount {
            published: header[3],
        });
    }
    if header[4] as usize != SHADOW_MATRIX_WORDS {
        return Err(ShadowSuffixError::BlockMatrixWords {
            published: header[4],
        });
    }
    for (offset, value) in header[11..SHADOW_BLOCK_HEADER_WORDS].iter().enumerate() {
        if *value != 0 {
            return Err(ShadowSuffixError::BlockReserved {
                index: 11 + offset,
                value: *value,
            });
        }
    }
    if words.len() < block_end {
        return Err(ShadowSuffixError::Truncated {
            published: words.len(),
            needed: block_end,
        });
    }
    if words.len() != block_end {
        return Err(ShadowSuffixError::TrailingWords {
            published: words.len(),
            expected: block_end,
        });
    }
    validate_shadow_layers(
        header[1], header[5], header[6], header[7], header[8], header[9], header[10],
    )?;
    let uniform_start = rows_end + SHADOW_BLOCK_HEADER_WORDS;
    let uniforms = &words[uniform_start..uniform_start + SHADOW_UNIFORM_WORDS];
    let matrices = &words[uniform_start + SHADOW_UNIFORM_WORDS..block_end];
    for (index, bits) in matrices.iter().enumerate() {
        check_matrix_word(index, *bits)?;
    }
    Ok(ShadowBlockRef {
        layer_count: header[1],
        spot_count: header[5],
        spot_base_layer: header[6],
        area_count: header[7],
        area_base_layer: header[8],
        point_cubes: header[9],
        point_base_layer: header[10],
        uniforms,
        matrices,
    })
}

/// Explicit incident-light source for one secondary-hit material dispatch.
#[derive(Clone, Copy, Debug, Default)]
pub enum NativeGiIncidentLighting<'a> {
    /// Capture has not yet been paired with the frame's lighting publication.
    #[default]
    Unavailable,
    /// Scene directionals/points/spots/areas with their published visibility.
    /// Per-hit shadow traversal and environment integration are separate
    /// capabilities; unsupported inputs fail before uploading this snapshot.
    Analytic(&'a ExtractedLightingInputs),
    /// Deliberate normal-incidence oracle, unavailable in production builds.
    #[cfg(test)]
    UnitNormalProbe,
}

impl<'a> NativeGiIncidentLighting<'a> {
    /// The published sources this snapshot was captured from, when there are
    /// any. The light tree is packed from the same publication the execution
    /// suffix is packed from, so both describe one snapshot instead of two.
    pub(super) fn analytic(self) -> Option<&'a ExtractedLightingInputs> {
        match self {
            Self::Analytic(inputs) => Some(inputs),
            Self::Unavailable => None,
            #[cfg(test)]
            Self::UnitNormalProbe => None,
        }
    }

    /// The mode stored in the packed header and in the evaluator config.
    ///
    /// Mode 3 marks an analytic publication that also carries area emitters;
    /// modes 1 and 2 keep their historical meaning so the shader's oracle
    /// branch stays byte-identical. The config ABI names the same value
    /// (`NativeGiMaterialEvaluatorConfig::lighting_mode` accepts `1 | 2 | 3`),
    /// so a producer can never publish area rows behind a class that cannot
    /// express them.
    pub(super) fn mode(self) -> u32 {
        match self {
            Self::Unavailable => 0,
            Self::Analytic(inputs) => {
                if inputs.areas.is_empty() {
                    1
                } else {
                    3
                }
            }
            #[cfg(test)]
            Self::UnitNormalProbe => 2,
        }
    }

    pub(super) fn validate(self) -> Result<(), TraceGpuError> {
        let Self::Analytic(inputs) = self else {
            return if self.mode() == 2 {
                Ok(())
            } else {
                Err(TraceGpuError::IncidentLightingUnavailable)
            };
        };
        if inputs.light_scene_error.is_some()
            || !inputs.light_scene_rejections.is_empty()
            || inputs.directionals.len() > MAX_GROUP_COUNT
            || inputs.punctuals.len() > MAX_GROUP_COUNT
            || inputs.areas.len() > MAX_GROUP_COUNT
            || !inputs.stylized.is_valid()
        {
            return Err(TraceGpuError::UnsupportedIncidentLighting);
        }
        for light in &inputs.directionals {
            let length: f32 = light.direction_to_light.iter().map(|v| v * v).sum();
            if !bytemuck::cast_slice::<_, f32>(core::slice::from_ref(light))
                .iter()
                .all(|v| v.is_finite())
                || !length.is_finite()
                || length <= 1.0e-12
                || light.illuminance.iter().any(|v| *v < 0.0)
                || !(0.0..=1.0).contains(&light.visibility)
                || light._padding.to_bits() != 0
            {
                return Err(TraceGpuError::InvalidIncidentLighting);
            }
        }
        for light in &inputs.punctuals {
            let length: f32 = light.direction.iter().map(|v| v * v).sum();
            if !bytemuck::cast_slice::<_, f32>(core::slice::from_ref(light))
                .iter()
                .all(|v| v.is_finite())
                || light.range < 0.0
                || light.spot_scale < 0.0
                || light.intensity.iter().any(|v| *v < 0.0)
                || !(0.0..=1.0).contains(&light.visibility)
                || light._padding.iter().any(|v| v.to_bits() != 0)
                || (light.spot_scale != 0.0
                    && (!length.is_finite() || (length - 1.0).abs() > 1.0e-3))
            {
                return Err(TraceGpuError::InvalidIncidentLighting);
            }
        }
        for light in &inputs.areas {
            if light.shape_kind[0] > 2 {
                // A kind outside rect/disk/capsule is a capability gap, not a
                // malformed row: it must fail as unsupported rather than as a
                // value error the caller could try to clamp away.
                return Err(TraceGpuError::UnsupportedIncidentLighting);
            }
            // The last `shape_kind` vec4 is integer-typed, so the leading 24
            // words are exactly the finite-precision payload.
            let finite = bytemuck::cast_slice::<_, f32>(core::slice::from_ref(light))[..24]
                .iter()
                .all(|v| v.is_finite());
            let length: f32 = light.vector_a[..3].iter().map(|v| v * v).sum();
            let direction_shaped = light.shape_kind[0] != 2;
            if !finite
                || light.shape_kind[1] > 1
                || light.shape_kind[2..].iter().any(|v| *v != 0)
                || light.radiance[..3].iter().any(|v| *v < 0.0)
                || light.shape.iter().any(|v| *v < 0.0)
                || (direction_shaped && (!length.is_finite() || (length - 1.0).abs() > 1.0e-3))
            {
                return Err(TraceGpuError::InvalidIncidentLighting);
            }
        }
        Ok(())
    }

    pub(super) fn append(self, packed: &mut Vec<u32>) -> Result<(), TraceGpuError> {
        self.append_with_shadow(packed, None, false)
    }

    /// Appends the suffix, optionally followed by this frame's shadow block.
    ///
    /// `None` publishes the historical layout word for word: header flag bit 0
    /// stays clear and the suffix stops after the area rows. `Some` sets that
    /// bit and appends the self-describing block, whose tables are validated
    /// before a single word reaches `packed` — a refused shadow publication
    /// leaves the execution table exactly as it was.
    ///
    /// `camera` sets flag bit 1 and only has meaning with a block: the block's
    /// cascade band selects by distance from the camera the composite used, and
    /// the evaluator refuses the band when this bit is clear.
    pub(super) fn append_with_shadow(
        self,
        packed: &mut Vec<u32>,
        shadow: Option<&ShadowPublication<'_>>,
        camera: bool,
    ) -> Result<(), TraceGpuError> {
        if let Some(shadow) = shadow {
            shadow.validate()?;
        }
        self.validate()?;
        let (directionals, punctuals, areas, stylized) = match self {
            Self::Analytic(inputs) => (
                inputs.directionals.as_slice(),
                inputs.punctuals.as_slice(),
                inputs.areas.as_slice(),
                inputs.stylized,
            ),
            #[cfg(test)]
            Self::UnitNormalProbe => (&[][..], &[][..], &[][..], NativeStylizedParams::default()),
            Self::Unavailable => return Err(TraceGpuError::IncidentLightingUnavailable),
        };
        let rows = suffix_words(directionals.len(), punctuals.len(), areas.len());
        packed.reserve(rows + shadow.map_or(0, |shadow| shadow.words()));
        packed.extend([
            MAGIC,
            self.mode(),
            directionals.len() as u32,
            punctuals.len() as u32,
            areas.len() as u32,
            (if shadow.is_some() { FLAGS_SHADOW_BLOCK } else { 0 })
                | (if shadow.is_some() && camera {
                    FLAGS_CAMERA_VIEW
                } else {
                    0
                }),
            0,
            0,
        ]);
        packed.extend_from_slice(bytemuck::cast_slice(core::slice::from_ref(&stylized)));
        packed.extend_from_slice(bytemuck::cast_slice(directionals));
        packed.extend_from_slice(bytemuck::cast_slice(punctuals));
        packed.extend_from_slice(bytemuck::cast_slice(areas));
        if let Some(shadow) = shadow {
            shadow.append(packed);
        }
        Ok(())
    }
}
