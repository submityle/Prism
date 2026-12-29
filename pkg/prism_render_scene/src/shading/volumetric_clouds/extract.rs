//! Main-world publication of real authored/simulated weather and cloud tunables.
//!
//! Only the immutable Arc snapshot crosses worlds, not a synthesized weather
//! field. Missing source state actively revokes the prior publication; the
//! generic ExtractResource extractor intentionally does not handle removal.

use bevy_app::App;
use bevy_ecs::prelude::*;
use bevy_render::{Extract, ExtractSchedule, RenderApp};

use super::settings::PrismVolumetricCloudsSettings;

/// Initialize without overwriting caller content, including in a headless app.
/// Kept separate from GPU setup so the actual registration is CPU-testable.
pub(crate) fn register_volumetric_cloud_extraction(app: &mut App) {
    app.init_resource::<PrismVolumetricCloudsSettings>();
    if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
        render_app
            .init_resource::<PrismVolumetricCloudsSettings>()
            .add_systems(ExtractSchedule, extract_volumetric_cloud_settings);
    }
}

fn extract_volumetric_cloud_settings(
    source: Extract<Option<Res<PrismVolumetricCloudsSettings>>>,
    mut destination: ResMut<PrismVolumetricCloudsSettings>,
) {
    match source.as_ref() {
        Some(source) => {
            // Avoid deep WeatherField equality/cell cloning every frame. The
            // retained Arc also makes caller Arc::make_mut edits snapshot-safe.
            if source.is_changed() || destination.is_added() {
                *destination = (**source).clone();
            }
        }
        None => {
            // Keep the resource required by prepare systems, but revoke both
            // enable and weather before PrepareResources can reuse a domain.
            destination.set_if_neq(PrismVolumetricCloudsSettings::default());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bevy_app::SubApp;
    use bevy_math::{UVec2, UVec3};
    use bevy_render::MainWorld;
    use prism_render_architecture::volumetric::{
        weather::WeatherField, WeatherMapHandle, WeatherSample,
    };

    use super::super::weather::{WeatherUpload, WeatherUploadError};
    use super::*;

    fn field() -> Arc<WeatherField> {
        Arc::new(
            WeatherField::from_cells(
                WeatherMapHandle(29),
                2,
                1,
                vec![
                    WeatherSample::from_rgba(0.25, 0.5, 0.75, 1.0),
                    WeatherSample::from_rgba(1.0, 0.75, 0.5, 0.25),
                ],
            )
            .unwrap(),
        )
    }

    fn settings() -> PrismVolumetricCloudsSettings {
        let mut settings = PrismVolumetricCloudsSettings {
            enabled: true,
            density_dim: UVec3::new(16, 8, 32),
            wind: [-2.0, 3.0],
            ..Default::default()
        };
        settings.publish_weather(field());
        settings
    }

    // Runs the production registration and Extract system without a renderer,
    // adapter, pipeline, GPU allocation, or placeholder content producer.
    fn extraction_app(source: Option<PrismVolumetricCloudsSettings>) -> App {
        let mut app = App::new();
        if let Some(source) = source {
            app.insert_resource(source);
        }
        let mut render_app = SubApp::new();
        render_app.add_schedule(Schedule::new(ExtractSchedule));
        app.insert_sub_app(RenderApp, render_app);
        register_volumetric_cloud_extraction(&mut app);

        let mut main_world = MainWorld::default();
        main_world.insert_resource(
            app.world()
                .resource::<PrismVolumetricCloudsSettings>()
                .clone(),
        );
        app.sub_app_mut(RenderApp)
            .world_mut()
            .insert_resource(main_world);
        app
    }

    fn render_world(app: &mut App) -> &mut World {
        app.sub_app_mut(RenderApp).world_mut()
    }

    fn extract(app: &mut App) {
        let world = render_world(app);
        world.resource_mut::<MainWorld>().increment_change_tick();
        world.run_schedule(ExtractSchedule);
    }

    #[test]
    fn cloud_publication_uses_exact_source_extent_without_enabling_or_resampling() {
        let mut settings = PrismVolumetricCloudsSettings::default();
        let source = field();
        settings.publish_weather(Arc::clone(&source));
        assert!(!settings.enabled);
        assert_eq!(settings.weather_dim, UVec2::new(2, 1));
        assert!(Arc::ptr_eq(settings.weather.as_ref().unwrap(), &source));
        assert_eq!(settings.weather.as_ref().unwrap().cells(), source.cells());
    }

    #[test]
    fn cloud_extraction_registers_without_overwriting_caller_settings() {
        let source = settings();
        let mut app = extraction_app(Some(source.clone()));
        assert_eq!(
            app.world().resource::<PrismVolumetricCloudsSettings>(),
            &source
        );
        extract(&mut app);
        let extracted = render_world(&mut app).resource::<PrismVolumetricCloudsSettings>();
        assert_eq!(extracted, &source);
        assert!(Arc::ptr_eq(
            extracted.weather.as_ref().unwrap(),
            source.weather.as_ref().unwrap()
        ));
    }

    #[test]
    fn cloud_extraction_defaults_remain_disabled_without_fabricated_weather() {
        let mut app = extraction_app(None);
        extract(&mut app);
        let extracted = render_world(&mut app).resource::<PrismVolumetricCloudsSettings>();
        assert!(!extracted.enabled);
        assert!(extracted.weather.is_none());
        assert!(extracted.weather_source().is_none());
    }

    #[test]
    fn cloud_extraction_unchanged_frames_preserve_snapshot_and_change_tick() {
        let mut app = extraction_app(Some(settings()));
        extract(&mut app);
        let world = render_world(&mut app);
        let initial = world.resource_ref::<PrismVolumetricCloudsSettings>();
        let tick = initial.last_changed();
        let snapshot = Arc::clone(initial.weather.as_ref().unwrap());
        extract(&mut app);
        let current = render_world(&mut app).resource_ref::<PrismVolumetricCloudsSettings>();
        assert_eq!(current.last_changed(), tick);
        assert!(Arc::ptr_eq(current.weather.as_ref().unwrap(), &snapshot));
    }

    #[test]
    fn cloud_extraction_copy_on_write_edits_preserve_previous_frame_snapshot() {
        let mut app = extraction_app(Some(settings()));
        extract(&mut app);
        let previous = Arc::clone(
            render_world(&mut app)
                .resource::<PrismVolumetricCloudsSettings>()
                .weather
                .as_ref()
                .unwrap(),
        );
        let changed = WeatherSample::from_rgba(0.5, 0.25, 1.0, 0.75);
        {
            let world = render_world(&mut app);
            let mut main_world = world.resource_mut::<MainWorld>();
            let mut source = main_world.resource_mut::<PrismVolumetricCloudsSettings>();
            assert!(Arc::make_mut(source.weather.as_mut().unwrap()).set(1, 0, changed));
            source.advect_dt = 0.125;
        }
        // Editing the owner cannot mutate a snapshot still in use by rendering.
        assert_eq!(previous.get(1, 0).coverage, 1.0);
        extract(&mut app);
        let current = render_world(&mut app).resource::<PrismVolumetricCloudsSettings>();
        assert_eq!(current.weather.as_ref().unwrap().get(1, 0), changed);
        assert!(!Arc::ptr_eq(current.weather.as_ref().unwrap(), &previous));
        assert_eq!(current.advect_dt, 0.125);
    }

    #[test]
    fn cloud_extraction_preserves_invalid_input_for_upload_rejection_without_repair() {
        let mut source = settings();
        let mut invalid = source.weather.as_ref().unwrap().get(0, 0);
        invalid.precipitation = f32::NAN;
        assert!(Arc::make_mut(source.weather.as_mut().unwrap()).set(0, 0, invalid));
        // Direct field publication may be malformed. Extraction must not
        // silently resample it or clamp channels into apparently valid content.
        source.weather_dim = UVec2::new(4, 4);
        let snapshot = Arc::clone(source.weather.as_ref().unwrap());
        let mut app = extraction_app(Some(source));
        extract(&mut app);
        let current = render_world(&mut app).resource::<PrismVolumetricCloudsSettings>();
        assert_eq!(current.weather_dim, UVec2::new(4, 4));
        assert!(Arc::ptr_eq(current.weather.as_ref().unwrap(), &snapshot));
        assert!(current
            .weather
            .as_ref()
            .unwrap()
            .get(0, 0)
            .precipitation
            .is_nan());
        assert!(matches!(
            WeatherUpload::new(current.weather_source().unwrap(), current.weather_dim, 4096),
            Err(WeatherUploadError::InvalidDimensions)
        ));
    }

    #[test]
    fn cloud_extraction_invalid_publications_fail_real_upload_admission() {
        // Exercise the same packer used by WeatherTextures::new/sync, after
        // running the registered extractor. No adapter or GPU stand-in needed.
        for case in 0..5 {
            let mut source = settings();
            let expected_error = match case {
                0 => {
                    source.publish_weather(Arc::new(WeatherField::new(WeatherMapHandle(31), 0, 1)));
                    WeatherUploadError::InvalidDimensions
                }
                1 => {
                    source.weather_dim = UVec2::new(1, 2);
                    WeatherUploadError::InvalidDimensions
                }
                2 => WeatherUploadError::InvalidDimensions,
                _ => {
                    let mut invalid = source.weather.as_ref().unwrap().get(0, 0);
                    if case == 3 {
                        invalid.precipitation = f32::NAN;
                    } else {
                        invalid.wind_disturbance = 1.25;
                    }
                    assert!(Arc::make_mut(source.weather.as_mut().unwrap()).set(0, 0, invalid));
                    WeatherUploadError::InvalidChannels
                }
            };
            let mut app = extraction_app(Some(source));
            extract(&mut app);
            let current = render_world(&mut app).resource::<PrismVolumetricCloudsSettings>();
            let max_dimension = if case == 2 { 1 } else { 4096 };
            assert!(
                matches!(
                    WeatherUpload::new(current.weather_source().unwrap(), current.weather_dim, max_dimension),
                    Err(error) if error == expected_error
                ),
                "invalid publication case {case} must not become uploadable content"
            );
        }
    }

    #[test]
    fn cloud_extraction_forwards_disable_and_weather_withdrawal() {
        let mut app = extraction_app(Some(settings()));
        extract(&mut app);
        render_world(&mut app)
            .resource_mut::<MainWorld>()
            .resource_mut::<PrismVolumetricCloudsSettings>()
            .enabled = false;
        extract(&mut app);
        let current = render_world(&mut app).resource::<PrismVolumetricCloudsSettings>();
        assert!(!current.enabled);
        assert!(
            current.weather.is_some(),
            "disable must not invent or destroy owner content"
        );
        assert!(current.weather_source().is_none());
        {
            let world = render_world(&mut app);
            let mut main_world = world.resource_mut::<MainWorld>();
            let mut source = main_world.resource_mut::<PrismVolumetricCloudsSettings>();
            source.enabled = true;
            source.weather = None;
        }
        extract(&mut app);
        let current = render_world(&mut app).resource::<PrismVolumetricCloudsSettings>();
        assert!(current.enabled);
        assert!(current.weather.is_none(), "prepare must now fail closed");
        assert!(current.weather_source().is_none());
    }

    #[test]
    fn cloud_extraction_resource_removal_revokes_and_reinsertion_republishes() {
        let mut app = extraction_app(Some(settings()));
        extract(&mut app);
        render_world(&mut app)
            .resource_mut::<MainWorld>()
            .remove_resource::<PrismVolumetricCloudsSettings>();
        extract(&mut app);
        assert_eq!(
            render_world(&mut app).resource::<PrismVolumetricCloudsSettings>(),
            &PrismVolumetricCloudsSettings::default()
        );
        assert!(render_world(&mut app)
            .resource::<PrismVolumetricCloudsSettings>()
            .weather_source()
            .is_none());
        let mut replacement = settings();
        replacement.publish_weather(Arc::new(WeatherField::filled(
            WeatherMapHandle(30),
            1,
            2,
            WeatherSample::from_rgba(0.5, 1.0, 0.25, 0.75),
        )));
        render_world(&mut app)
            .resource_mut::<MainWorld>()
            .insert_resource(replacement.clone());
        extract(&mut app);
        assert_eq!(
            render_world(&mut app).resource::<PrismVolumetricCloudsSettings>(),
            &replacement
        );
    }

    #[test]
    fn cloud_publication_initializes_headless_main_world_without_replacing_content() {
        let mut app = App::new();
        register_volumetric_cloud_extraction(&mut app);
        assert!(app
            .world()
            .resource::<PrismVolumetricCloudsSettings>()
            .weather
            .is_none());
        let source = settings();
        app.insert_resource(source.clone());
        register_volumetric_cloud_extraction(&mut app);
        assert_eq!(
            app.world().resource::<PrismVolumetricCloudsSettings>(),
            &source
        );
    }
}
