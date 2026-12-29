//! Render-world extraction of canonical Prism extended emitters.
//!
//! The main-world [`CanonicalLightingScene`] is the only authoring authority.
//! This module converts its validated Rect/Disk/Capsule records into the
//! render-world `GpuAreaLight` table. No Bevy light component is queried and no
//! alternate area-light registry is maintained.

use bevy_ecs::prelude::*;
use bevy_render::Extract;
use core::f32::consts::PI;
use prism_render_architecture::lighting::{LightGeometry, LightUnit};

use crate::lighting::{CanonicalLightingScene, NativeLightRejection};

use super::abi::{
    GpuAreaLight, AREA_LIGHT_SHAPE_DISK, AREA_LIGHT_SHAPE_RECT, AREA_LIGHT_SHAPE_TUBE,
};

/// The canonical extended emitters extracted for one render frame.
#[derive(Resource, Default, Debug, Clone, PartialEq)]
pub(crate) struct ExtractedAreaLights {
    /// GPU records in deterministic canonical slot order.
    pub lights: Vec<GpuAreaLight>,
    /// Canonical handles aligned one-to-one with `lights`.
    pub handles: Vec<prism_render_architecture::lighting::LightSceneHandle>,
    /// Records that remain in the canonical scene but are not representable by
    /// this render binding or have an invalid conversion.
    pub rejections: Vec<NativeLightRejection>,
    /// Canonical scene identity represented by this snapshot.
    pub source_identity: u64,
    /// Canonical scene epoch represented by this snapshot.
    pub source_epoch: u64,
    /// Canonical scene sequence represented by this snapshot.
    pub source_sequence: u64,
}

impl ExtractedAreaLights {
    fn clear_for_snapshot(&mut self, scene: &prism_render_architecture::lighting::LightScene) {
        self.lights.clear();
        self.handles.clear();
        self.rejections.clear();
        self.source_identity = scene.identity();
        self.source_epoch = scene.scene_epoch();
        self.source_sequence = scene.sequence();
    }
}

fn rgb(color: [f32; 3], value: f32) -> [f32; 3] {
    color.map(|component| component * value)
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

fn area_radiance(color: [f32; 3], value: f32, unit: LightUnit, area: f32) -> Option<[f32; 3]> {
    if !area.is_finite() || area <= 0.0 || !value.is_finite() || value < 0.0 {
        return None;
    }
    let radiance = match unit {
        LightUnit::Nits | LightUnit::Radiance => value,
        LightUnit::Lumen => value / (PI * area),
        LightUnit::Unitless => value,
        _ => return None,
    };
    radiance.is_finite().then_some(rgb(color, radiance))
}

fn rect_record(
    position: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    width: f32,
    height: f32,
    color: [f32; 3],
    value: f32,
    unit: LightUnit,
) -> Option<GpuAreaLight> {
    let radiance = area_radiance(color, value, unit, width * height)?;
    Some(GpuAreaLight::rect(
        position,
        right,
        up,
        width * 0.5,
        height * 0.5,
        radiance,
        1.0,
    ))
}

fn disk_record(
    position: [f32; 3],
    direction: [f32; 3],
    radius: f32,
    color: [f32; 3],
    value: f32,
    unit: LightUnit,
) -> Option<GpuAreaLight> {
    let area = PI * radius * radius;
    let radiance = area_radiance(color, value, unit, area)?;
    let (axis_u, axis_v) = orthonormal_basis(direction);
    Some(GpuAreaLight::disk(
        position, axis_u, axis_v, radius, radiance, 1.0,
    ))
}

fn capsule_record(
    a: [f32; 3],
    b: [f32; 3],
    radius: f32,
    color: [f32; 3],
    value: f32,
    unit: LightUnit,
) -> Option<GpuAreaLight> {
    let length = distance(a, b);
    let area = 2.0 * PI * radius * length + 4.0 * PI * radius * radius;
    let radiance = area_radiance(color, value, unit, area)?;
    let axis = normalize_or([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [1.0, 0.0, 0.0]);
    let (axis_v, _) = orthonormal_basis(axis);
    Some(GpuAreaLight::tube(
        [
            (a[0] + b[0]) * 0.5,
            (a[1] + b[1]) * 0.5,
            (a[2] + b[2]) * 0.5,
        ],
        axis,
        axis_v,
        length * 0.5,
        radius,
        radiance,
        1.0,
    ))
}

fn normalize_or(value: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let length = (value[0] * value[0] + value[1] * value[1] + value[2] * value[2]).sqrt();
    if length.is_finite() && length > 1.0e-6 {
        [value[0] / length, value[1] / length, value[2] / length]
    } else {
        fallback
    }
}

fn orthonormal_basis(normal: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let n = normalize_or(normal, [0.0, 1.0, 0.0]);
    let helper = if n[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = normalize_or(
        [
            helper[1] * n[2] - helper[2] * n[1],
            helper[2] * n[0] - helper[0] * n[2],
            helper[0] * n[1] - helper[1] * n[0],
        ],
        [1.0, 0.0, 0.0],
    );
    let v = [
        n[1] * u[2] - n[2] * u[1],
        n[2] * u[0] - n[0] * u[2],
        n[0] * u[1] - n[1] * u[0],
    ];
    (u, normalize_or(v, [0.0, 0.0, 1.0]))
}

fn append_canonical_area_lights(
    extracted: &mut ExtractedAreaLights,
    scene: &prism_render_architecture::lighting::LightScene,
) {
    extracted.clear_for_snapshot(scene);
    for (handle, record) in scene.iter() {
        if !record.visibility.enabled {
            continue;
        }
        if record.visibility.layer_mask != u32::MAX {
            extracted
                .rejections
                .push(NativeLightRejection::UnsupportedLayerMask {
                    handle,
                    mask: record.visibility.layer_mask,
                });
            continue;
        }
        if record.flags.bits() != 0 {
            extracted
                .rejections
                .push(NativeLightRejection::UnsupportedFlags {
                    handle,
                    bits: record.flags.bits(),
                });
            continue;
        }
        let emission = record.emission;
        let (gpu, class) = match record.geometry {
            LightGeometry::Rect {
                position,
                right,
                up,
                width,
                height,
                ..
            } => (
                rect_record(
                    position,
                    right,
                    up,
                    width,
                    height,
                    emission.color,
                    emission.value,
                    emission.unit,
                ),
                Some(AREA_LIGHT_SHAPE_RECT),
            ),
            LightGeometry::Disk {
                position,
                direction,
                radius,
            } => (
                disk_record(
                    position,
                    direction,
                    radius,
                    emission.color,
                    emission.value,
                    emission.unit,
                ),
                Some(AREA_LIGHT_SHAPE_DISK),
            ),
            LightGeometry::Capsule { a, b, radius } => (
                capsule_record(a, b, radius, emission.color, emission.value, emission.unit),
                Some(AREA_LIGHT_SHAPE_TUBE),
            ),
            geometry => {
                extracted
                    .rejections
                    .push(NativeLightRejection::UnsupportedClass {
                        handle,
                        class: geometry.class(),
                    });
                continue;
            }
        };
        let Some(gpu) = gpu else {
            extracted
                .rejections
                .push(NativeLightRejection::UnsupportedUnit {
                    handle,
                    unit: emission.unit,
                });
            continue;
        };
        debug_assert_eq!(
            gpu.shape,
            class.expect("area class exists for area geometry")
        );
        extracted.lights.push(gpu);
        extracted.handles.push(handle);
    }
}

/// Extracts canonical extended emitters into the render-world area table.
pub(crate) fn extract_area_lights(
    canonical: Extract<Res<CanonicalLightingScene>>,
    mut extracted: ResMut<ExtractedAreaLights>,
) {
    append_canonical_area_lights(&mut extracted, &canonical.scene);
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_render_architecture::lighting::{
        LightClassification, LightEmission, LightMobility, LightRecord, LightScene,
    };

    fn record(geometry: LightGeometry, unit: LightUnit) -> LightRecord {
        LightRecord::new(
            LightClassification {
                class: geometry.class(),
                mobility: LightMobility::Dynamic,
            },
            LightEmission::new([1.0; 3], 10.0, unit),
            geometry,
        )
    }

    #[test]
    fn canonical_extended_emitters_are_converted_without_bevy_components() {
        let mut scene = LightScene::new();
        scene
            .insert(
                record(
                    LightGeometry::Rect {
                        position: [0.0, 0.0, 2.0],
                        direction: [0.0, 0.0, 1.0],
                        right: [1.0, 0.0, 0.0],
                        up: [0.0, 1.0, 0.0],
                        width: 2.0,
                        height: 1.0,
                    },
                    LightUnit::Nits,
                ),
                1,
            )
            .unwrap();
        scene
            .insert(
                record(
                    LightGeometry::Disk {
                        position: [0.0, 1.0, 2.0],
                        direction: [0.0, 0.0, 1.0],
                        radius: 0.5,
                    },
                    LightUnit::Nits,
                ),
                2,
            )
            .unwrap();
        scene
            .insert(
                record(
                    LightGeometry::Capsule {
                        a: [-1.0, 0.0, 2.0],
                        b: [1.0, 0.0, 2.0],
                        radius: 0.1,
                    },
                    LightUnit::Nits,
                ),
                3,
            )
            .unwrap();

        let mut extracted = ExtractedAreaLights::default();
        append_canonical_area_lights(&mut extracted, &scene);
        assert_eq!(extracted.lights.len(), 3);
        assert_eq!(extracted.handles.len(), 3);
        assert_eq!(extracted.lights[0].shape, AREA_LIGHT_SHAPE_RECT);
        assert_eq!(extracted.lights[1].shape, AREA_LIGHT_SHAPE_DISK);
        assert_eq!(extracted.lights[2].shape, AREA_LIGHT_SHAPE_TUBE);
        assert!(extracted.rejections.is_empty());
    }

    #[test]
    fn unsupported_units_are_rejected_without_affecting_valid_emitters() {
        let mut scene = LightScene::new();
        scene
            .insert(
                record(
                    LightGeometry::Rect {
                        position: [0.0; 3],
                        direction: [0.0, 0.0, 1.0],
                        right: [1.0, 0.0, 0.0],
                        up: [0.0, 1.0, 0.0],
                        width: 1.0,
                        height: 1.0,
                    },
                    LightUnit::Candela,
                ),
                1,
            )
            .unwrap_err();
        scene
            .insert(
                record(
                    LightGeometry::Disk {
                        position: [0.0; 3],
                        direction: [0.0, 0.0, 1.0],
                        radius: 1.0,
                    },
                    LightUnit::Nits,
                ),
                2,
            )
            .unwrap();
        let mut extracted = ExtractedAreaLights::default();
        append_canonical_area_lights(&mut extracted, &scene);
        assert_eq!(extracted.lights.len(), 1);
        assert_eq!(extracted.rejections.len(), 0);
    }
}
