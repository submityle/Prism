//! Renderer-owned environment input for the IBL prefilter path.
//!
//! The light-scene owner supplies the selected radiance cube and intensity.
//! This crate deliberately does not inspect Bevy environment-light components
//! or choose an environment source.

use bevy_asset::AssetId;
use bevy_ecs::prelude::Resource;
use bevy_image::Image;

/// The radiance cube-map the prefilter pass should convolve this frame.
///
/// `specular_map` is `None` when the renderer has no environment source, in
/// which case the prefilter pass idles and resolve uses its ambient fallback.
#[derive(Resource, Default, Debug, Clone, PartialEq)]
pub(crate) struct IblSceneInput {
    /// Asset id of the selected radiance environment, if any.
    pub(crate) specular_map: Option<AssetId<Image>>,
    /// Intensity multiplier applied to the prefiltered radiance.
    pub(crate) intensity: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_source_is_empty() {
        let source = IblSceneInput::default();
        assert!(source.specular_map.is_none());
        assert_eq!(source.intensity, 0.0);
    }
}
