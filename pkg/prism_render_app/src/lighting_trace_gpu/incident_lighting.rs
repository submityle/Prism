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
//! | 5 | 3 | reserved, always zero |
//! | 8 | 16 | `NativeStylizedParams` |
//! | 24 | 8 each | `LightingDirectionalInput` |
//! | 24 + dc*8 | 20 each | `LightingPunctualInput` |
//! | 24 + dc*8 + pc*20 | 28 each | `LightingAreaInput` |

use super::TraceGpuError;
#[cfg(test)]
use crate::lighting::NativeStylizedParams;
use crate::lighting::{ExtractedLightingInputs, LightingAreaInput};

pub(super) const MAGIC: u32 = 0x5047_4931;
/// `[MAGIC, mode, dc, pc, ac, 0, 0, 0]` followed by the stylized block.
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

    /// The mode stored in the packed header. Mode 3 marks an analytic
    /// publication that also carries area emitters; modes 1 and 2 keep their
    /// historical meaning so the shader's oracle branch stays byte-identical.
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

    /// The mode the evaluator config ABI can name (1 analytic, 2 oracle).
    ///
    /// The architecture config still rejects any mode outside `1 | 2`
    /// (`prism_render_architecture/src/ray_scene/native_material_evaluator.rs:212`),
    /// so the config carries the capability class while the suffix header
    /// carries the finer mode. Areas therefore reach the shader as header mode
    /// 3 behind a class-1 config.
    pub(super) fn config_mode(self) -> u32 {
        match self.mode() {
            3 => 1,
            mode => mode,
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
        packed.reserve(suffix_words(
            directionals.len(),
            punctuals.len(),
            areas.len(),
        ));
        packed.extend([
            MAGIC,
            self.mode(),
            directionals.len() as u32,
            punctuals.len() as u32,
            areas.len() as u32,
            0,
            0,
            0,
        ]);
        packed.extend_from_slice(bytemuck::cast_slice(core::slice::from_ref(&stylized)));
        packed.extend_from_slice(bytemuck::cast_slice(directionals));
        packed.extend_from_slice(bytemuck::cast_slice(punctuals));
        packed.extend_from_slice(bytemuck::cast_slice(areas));
        Ok(())
    }
}
