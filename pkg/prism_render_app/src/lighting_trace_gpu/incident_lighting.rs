//! Borrowed incident-light publication for the secondary-hit evaluator.
//!
//! The existing execution storage owns a compact suffix. No light-array copy,
//! storage binding or per-instance shader variant is introduced by capture.

use super::TraceGpuError;
use crate::lighting::ExtractedLightingInputs;
#[cfg(test)]
use crate::lighting::NativeStylizedParams;

pub(super) const MAGIC: u32 = 0x5047_4931;
pub(super) const HEADER_WORDS: usize = 20;
const _: () = assert!(core::mem::size_of::<crate::lighting::NativeStylizedParams>() == 16 * 4);
const _: () = assert!(core::mem::size_of::<crate::lighting::LightingDirectionalInput>() == 8 * 4);
const _: () = assert!(core::mem::size_of::<crate::lighting::LightingPunctualInput>() == 20 * 4);

/// Explicit incident-light source for one secondary-hit material dispatch.
#[derive(Clone, Copy, Debug, Default)]
pub enum NativeGiIncidentLighting<'a> {
    /// Capture has not yet been paired with the frame's lighting publication.
    #[default]
    Unavailable,
    /// Scene directionals/points/spots with their published scalar visibility.
    /// Per-hit shadow traversal, area and environment integration are separate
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

    pub(super) fn mode(self) -> u32 {
        match self {
            Self::Unavailable => 0,
            Self::Analytic(_) => 1,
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
            || inputs.directionals.len() > 1024
            || inputs.punctuals.len() > 1024
            || !inputs.areas.is_empty()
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
        Ok(())
    }

    pub(super) fn append(self, packed: &mut Vec<u32>) -> Result<(), TraceGpuError> {
        self.validate()?;
        let (directionals, punctuals, stylized) = match self {
            Self::Analytic(inputs) => (
                inputs.directionals.as_slice(),
                inputs.punctuals.as_slice(),
                inputs.stylized,
            ),
            #[cfg(test)]
            Self::UnitNormalProbe => (&[][..], &[][..], NativeStylizedParams::default()),
            Self::Unavailable => return Err(TraceGpuError::IncidentLightingUnavailable),
        };
        packed.reserve(HEADER_WORDS + directionals.len() * 8 + punctuals.len() * 20);
        packed.extend([
            MAGIC,
            self.mode(),
            directionals.len() as u32,
            punctuals.len() as u32,
        ]);
        packed.extend_from_slice(bytemuck::cast_slice(core::slice::from_ref(&stylized)));
        packed.extend_from_slice(bytemuck::cast_slice(directionals));
        packed.extend_from_slice(bytemuck::cast_slice(punctuals));
        Ok(())
    }
}
