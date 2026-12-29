//! One-way adapter from Prism's canonical light scene to the Bevy render-world
//! bindings still consumed by this crate's shading passes.
//!
//! `LightScene` is the only authoring/runtime authority.  The adapter copies a
//! deterministic snapshot into the render world; it never reads Bevy light
//! components and it never mutates the canonical scene.  Unsupported records
//! are reported explicitly so a missing native representation cannot become an
//! accidental black or unitless light.

use bevy_ecs::prelude::*;
use bevy_render::Extract;
use core::f32::consts::PI;
use prism_render_architecture::lighting::{
    LightClass, LightGeometry, LightScene, LightSceneHandle, LightUnit,
};
use prism_render_shading::PunctualLight;

use super::{GpuDirectionalLight, GpuPunctualLight, SceneLightInputs};

/// Main-world owner-facing resource containing Prism's canonical scene.
///
/// Applications mutate the contained [`LightScene`] through its checked
/// `insert`/`update`/`remove` operations.  The render-world adapter only
/// observes this resource during extraction.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct CanonicalLightingScene {
    /// Generation-safe retained light records owned by Prism.
    pub scene: LightScene,
}

/// Render-world diagnostics for canonical records that the current native
/// lighting ABI cannot represent.
///
/// This is a snapshot, not a second light registry.  The canonical scene
/// remains the only source of truth; this resource only makes adapter
/// decisions observable to render diagnostics and tooling.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct CanonicalLightingDiagnostics {
    /// Canonical scene lineage represented by the latest extraction.
    pub source_identity: u64,
    /// Canonical scene epoch represented by the latest extraction.
    pub source_epoch: u64,
    /// Canonical scene sequence represented by the latest extraction.
    pub source_sequence: u64,
    /// Records rejected by the native ABI adapter during the latest extraction.
    pub rejections: Vec<NativeLightRejection>,
}

/// A canonical record that could not be represented by this Bevy-era shader
/// binding surface.  The record remains present in the canonical scene and is
/// not silently converted to a different emitter type.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeLightRejection {
    /// The current bindings do not carry this emitter class.
    UnsupportedClass {
        handle: LightSceneHandle,
        class: LightClass,
    },
    /// No explicit conversion exists for the record's measurement unit.
    UnsupportedUnit {
        handle: LightSceneHandle,
        unit: LightUnit,
    },
    /// The current bindings cannot express a non-default visibility mask.
    UnsupportedLayerMask { handle: LightSceneHandle, mask: u32 },
    /// The current punctual cone representation cannot express this profile.
    UnsupportedSpotProfile { handle: LightSceneHandle },
    /// The current bindings do not carry renderer behavior flags.
    UnsupportedFlags { handle: LightSceneHandle, bits: u32 },
}

/// Extracts the canonical scene into the render-world native snapshot.
pub(crate) fn extract_canonical_lighting(
    canonical: Extract<Res<CanonicalLightingScene>>,
    mut extracted: ResMut<SceneLightInputs>,
    mut diagnostics: ResMut<CanonicalLightingDiagnostics>,
) {
    extracted.replace_from_scene(&canonical.scene);
    diagnostics.replace_from(&extracted);
}

impl CanonicalLightingDiagnostics {
    fn replace_from(&mut self, extracted: &SceneLightInputs) {
        self.source_identity = extracted.source_identity;
        self.source_epoch = extracted.source_epoch;
        self.source_sequence = extracted.source_sequence;
        self.rejections.clone_from(&extracted.rejections);
    }
}

impl SceneLightInputs {
    fn replace_from_scene(&mut self, scene: &LightScene) {
        self.directionals.clear();
        self.punctuals.clear();
        self.rejections.clear();
        self.environment = super::GpuLightEnvironment::default();
        self.source_identity = scene.identity();
        self.source_epoch = scene.scene_epoch();
        self.source_sequence = scene.sequence();

        for (handle, record) in scene.iter() {
            if !record.visibility.enabled {
                continue;
            }
            if record.visibility.layer_mask != u32::MAX {
                self.rejections
                    .push(NativeLightRejection::UnsupportedLayerMask {
                        handle,
                        mask: record.visibility.layer_mask,
                    });
                continue;
            }
            if record.flags.bits() != 0 {
                self.rejections
                    .push(NativeLightRejection::UnsupportedFlags {
                        handle,
                        bits: record.flags.bits(),
                    });
                continue;
            }

            match record.geometry {
                LightGeometry::Directional { direction } => {
                    if record.emission.unit != LightUnit::Lux {
                        self.rejections.push(NativeLightRejection::UnsupportedUnit {
                            handle,
                            unit: record.emission.unit,
                        });
                        continue;
                    }
                    self.directionals.push(GpuDirectionalLight {
                        direction_to_light: direction.map(|value| -value),
                        visibility: 1.0,
                        illuminance: scale_rgb(record.emission.color, record.emission.value),
                        _padding: 0.0,
                    });
                }
                LightGeometry::Point {
                    position, range, ..
                } => {
                    let Some(intensity) =
                        punctual_intensity(record.emission.unit, record.emission.value, None)
                    else {
                        self.rejections.push(NativeLightRejection::UnsupportedUnit {
                            handle,
                            unit: record.emission.unit,
                        });
                        continue;
                    };
                    self.punctuals
                        .push(GpuPunctualLight::from(PunctualLight::point(
                            position,
                            scale_rgb(record.emission.color, intensity),
                            range,
                        )));
                }
                LightGeometry::Spot {
                    position,
                    direction,
                    inner_angle,
                    outer_angle,
                    range,
                    ..
                } => {
                    let cosine_width = inner_angle.cos() - outer_angle.cos();
                    if !cosine_width.is_finite() || cosine_width <= f32::EPSILON {
                        self.rejections
                            .push(NativeLightRejection::UnsupportedSpotProfile { handle });
                        continue;
                    }
                    let solid_angle = 2.0 * PI * ((1.0 - inner_angle.cos()) + cosine_width / 3.0);
                    let Some(intensity) = punctual_intensity(
                        record.emission.unit,
                        record.emission.value,
                        Some(solid_angle),
                    ) else {
                        self.rejections.push(NativeLightRejection::UnsupportedUnit {
                            handle,
                            unit: record.emission.unit,
                        });
                        continue;
                    };
                    self.punctuals
                        .push(GpuPunctualLight::from(PunctualLight::spot(
                            position,
                            scale_rgb(record.emission.color, intensity),
                            range,
                            direction,
                            inner_angle.cos(),
                            outer_angle.cos(),
                        )));
                }
                geometry => {
                    self.rejections
                        .push(NativeLightRejection::UnsupportedClass {
                            handle,
                            class: geometry.class(),
                        });
                }
            }
        }

        self.environment.directional_count = self.directionals.len() as u32;
        self.environment.punctual_count = self.punctuals.len() as u32;
    }
}

fn punctual_intensity(unit: LightUnit, value: f32, spot_solid_angle: Option<f32>) -> Option<f32> {
    match unit {
        LightUnit::Candela => Some(value),
        LightUnit::Lumen => {
            let denominator = spot_solid_angle.unwrap_or(4.0 * PI);
            (denominator.is_finite() && denominator > 0.0).then_some(value / denominator)
        }
        _ => None,
    }
}

fn scale_rgb(color: [f32; 3], value: f32) -> [f32; 3] {
    [color[0] * value, color[1] * value, color[2] * value]
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_render_architecture::lighting::{
        LightClassification, LightEmission, LightMobility, LightRecord,
    };

    fn record(geometry: LightGeometry, emission: LightEmission) -> LightRecord {
        LightRecord::new(
            LightClassification {
                class: geometry.class(),
                mobility: LightMobility::Dynamic,
            },
            emission,
            geometry,
        )
    }

    #[test]
    fn canonical_directional_and_punctual_records_are_adapted() {
        let mut scene = LightScene::new();
        scene
            .insert(
                record(
                    LightGeometry::Directional {
                        direction: [0.0, -1.0, 0.0],
                    },
                    LightEmission::new([2.0, 3.0, 4.0], 5.0, LightUnit::Lux),
                ),
                1,
            )
            .expect("directional insert");
        scene
            .insert(
                record(
                    LightGeometry::Point {
                        position: [1.0, 2.0, 3.0],
                        radius: 0.0,
                        range: 10.0,
                    },
                    LightEmission::new([1.0; 3], 4.0 * PI, LightUnit::Lumen),
                ),
                2,
            )
            .expect("point insert");

        let mut extracted = SceneLightInputs::default();
        extracted.replace_from_scene(&scene);

        assert_eq!(extracted.directionals.len(), 1);
        assert_eq!(
            extracted.directionals[0].direction_to_light,
            [0.0, 1.0, 0.0]
        );
        assert_eq!(extracted.directionals[0].illuminance, [10.0, 15.0, 20.0]);
        assert_eq!(extracted.punctuals.len(), 1);
        assert_eq!(extracted.punctuals[0].intensity, [1.0; 3]);
        assert!(extracted.rejections.is_empty());
        assert_eq!(extracted.environment.directional_count, 1);
        assert_eq!(extracted.environment.punctual_count, 1);
    }

    #[test]
    fn unsupported_native_records_are_reported_and_not_retyped() {
        let mut scene = LightScene::new();
        scene
            .insert(
                record(
                    LightGeometry::Rect {
                        position: [0.0; 3],
                        direction: [0.0, -1.0, 0.0],
                        right: [1.0, 0.0, 0.0],
                        up: [0.0, 0.0, 1.0],
                        width: 2.0,
                        height: 2.0,
                    },
                    LightEmission::new([1.0; 3], 10.0, LightUnit::Nits),
                ),
                1,
            )
            .expect("rect insert");
        let mut extracted = SceneLightInputs::default();
        extracted.replace_from_scene(&scene);

        assert!(extracted.directionals.is_empty());
        assert!(extracted.punctuals.is_empty());
        assert_eq!(extracted.rejections.len(), 1);
        assert!(matches!(
            extracted.rejections[0],
            NativeLightRejection::UnsupportedClass {
                class: LightClass::Rect,
                ..
            }
        ));
    }

    #[test]
    fn diagnostics_mirror_rejections_and_scene_lineage() {
        let mut scene = LightScene::new();
        scene
            .insert(
                record(
                    LightGeometry::Sky {
                        rotation: [0.0, 0.0, 0.0, 1.0],
                    },
                    LightEmission::new([1.0; 3], 1.0, LightUnit::Nits),
                ),
                7,
            )
            .expect("sky insert");

        let mut extracted = SceneLightInputs::default();
        extracted.replace_from_scene(&scene);
        let mut diagnostics = CanonicalLightingDiagnostics::default();
        diagnostics.replace_from(&extracted);

        assert_eq!(diagnostics.source_identity, scene.identity());
        assert_eq!(diagnostics.source_epoch, scene.scene_epoch());
        assert_eq!(diagnostics.source_sequence, scene.sequence());
        assert_eq!(diagnostics.rejections, extracted.rejections);
        assert!(matches!(
            diagnostics.rejections.as_slice(),
            [NativeLightRejection::UnsupportedClass {
                class: LightClass::Sky,
                ..
            }]
        ));
    }

    #[test]
    fn disabled_records_are_intentionally_absent_without_rejection() {
        let mut scene = LightScene::new();
        let (handle, _) = scene
            .insert(
                record(
                    LightGeometry::Point {
                        position: [0.0; 3],
                        radius: 0.0,
                        range: 0.0,
                    },
                    LightEmission::new([1.0; 3], 1.0, LightUnit::Candela),
                ),
                1,
            )
            .expect("point insert");
        scene
            .update(
                handle,
                prism_render_architecture::lighting::LightPatch::new().with_visibility(
                    prism_render_architecture::lighting::LightVisibility {
                        enabled: false,
                        layer_mask: u32::MAX,
                    },
                ),
                2,
            )
            .expect("disable point");

        let mut extracted = SceneLightInputs::default();
        extracted.replace_from_scene(&scene);
        assert!(extracted.directionals.is_empty());
        assert!(extracted.punctuals.is_empty());
        assert!(extracted.rejections.is_empty());
    }
}
