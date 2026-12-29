//! Canonical main-world light scene and native direct-light adapter.

use crate::lighting::{LightingAreaInput, LightingDirectionalInput, LightingPunctualInput};
use prism_ecs::prelude::Resource;
use prism_render_architecture::lighting::{
    LightClass, LightEmission, LightGeometry, LightScene, LightSceneHandle, LightUnit,
};

/// Sole authoritative CPU light table in the application world.
#[derive(Clone, Debug, Default, Resource)]
pub struct LightingLightScene {
    /// Generation-safe retained light records.
    pub scene: LightScene,
}

/// Diagnostic produced while adapting the canonical scene to the direct-light ABI.
///
/// Emitter-local variants are collected in [`NativeLights::rejections`] and do
/// not invalidate other records. `CapacityExceeded` is snapshot-wide and is
/// the only fatal extraction result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LightingSceneExtractError {
    /// The current direct-light path does not represent this emitter class.
    UnsupportedClass {
        handle: LightSceneHandle,
        class: LightClass,
    },
    /// No explicit photometric conversion to the current ABI exists.
    UnsupportedUnit {
        handle: LightSceneHandle,
        unit: LightUnit,
    },
    /// A non-default layer mask cannot be represented by the current ABI.
    UnsupportedLayerMask { handle: LightSceneHandle, mask: u32 },
    /// The cone is hard-edged or too narrow for a reliable native f32 ramp.
    UnsupportedSpotProfile { handle: LightSceneHandle },
    /// The native f32 shape measure degenerates or overflows.
    UnrepresentableGeometry { handle: LightSceneHandle },
    /// Converted RGB cannot be represented as finite, nonnegative f32 values.
    UnrepresentableEmission { handle: LightSceneHandle },
    /// Renderer flags are not represented by the current direct-light ABI.
    UnsupportedFlags { handle: LightSceneHandle, bits: u32 },
    /// More records than the current GPU light buffers can represent.
    CapacityExceeded {
        directionals: usize,
        punctuals: usize,
        areas: usize,
    },
}

/// Derived direct-light ABI values.
#[derive(Clone, Debug, Default)]
pub struct NativeLights {
    /// Directionals in stable slot order.
    pub directionals: Vec<LightingDirectionalInput>,
    /// Canonical handles aligned one-to-one with `directionals`.
    pub directional_handles: Vec<LightSceneHandle>,
    /// Point and spot lights in stable slot order.
    pub punctuals: Vec<LightingPunctualInput>,
    /// Canonical handles aligned one-to-one with `punctuals`.
    pub punctual_handles: Vec<LightSceneHandle>,
    /// Rect, disk, and capsule emitters in stable slot order.
    pub areas: Vec<LightingAreaInput>,
    /// Canonical handles aligned one-to-one with `areas`.
    pub area_handles: Vec<LightSceneHandle>,
    /// Recoverable diagnostics for enabled emitters omitted from the native ABI.
    pub rejections: Vec<LightingSceneExtractError>,
}

/// Converts every representable enabled record and diagnoses rejected emitters.
///
/// The canonical directional vector points along light propagation, matching
/// the documented rect/disk emission direction. The direct-light ABI instead
/// stores a vector from the shaded point toward the source, so directionals
/// are negated exactly once here. Punctual `direction` remains the emitted
/// direction consumed by the shader's `dot(light_direction, -to_light)` test.
pub fn derive_native_lights(scene: &LightScene) -> Result<NativeLights, LightingSceneExtractError> {
    let mut native = NativeLights::default();
    for (handle, record) in scene.iter() {
        if !record.visibility.enabled {
            continue;
        }
        if record.visibility.layer_mask != u32::MAX {
            native
                .rejections
                .push(LightingSceneExtractError::UnsupportedLayerMask {
                    handle,
                    mask: record.visibility.layer_mask,
                });
            continue;
        }
        if record.flags.bits() != 0 {
            native
                .rejections
                .push(LightingSceneExtractError::UnsupportedFlags {
                    handle,
                    bits: record.flags.bits(),
                });
            continue;
        }
        let emission = record.emission;
        match record.geometry {
            LightGeometry::Directional { direction } => {
                if emission.unit != LightUnit::Lux {
                    native
                        .rejections
                        .push(LightingSceneExtractError::UnsupportedUnit {
                            handle,
                            unit: emission.unit,
                        });
                    continue;
                }
                let illuminance = match rgb(emission, 1.0, handle) {
                    Ok(rgb) => rgb,
                    Err(error) => {
                        native.rejections.push(error);
                        continue;
                    }
                };
                native.directionals.push(LightingDirectionalInput {
                    direction_to_light: direction.map(|v| -v),
                    visibility: 1.0,
                    illuminance,
                    _padding: 0.0,
                });
                native.directional_handles.push(handle);
            }
            LightGeometry::Point {
                position, range, ..
            } => {
                let solid_angle = match emission.unit {
                    LightUnit::Candela => 1.0,
                    LightUnit::Lumen => 4.0 * core::f64::consts::PI,
                    unit => {
                        native
                            .rejections
                            .push(LightingSceneExtractError::UnsupportedUnit { handle, unit });
                        continue;
                    }
                };
                let intensity = match rgb(emission, solid_angle, handle) {
                    Ok(rgb) => rgb,
                    Err(error) => {
                        native.rejections.push(error);
                        continue;
                    }
                };
                native.punctuals.push(LightingPunctualInput {
                    position,
                    range,
                    intensity,
                    spot_scale: 0.0,
                    direction: [0.0, 0.0, -1.0],
                    spot_offset: 1.0,
                    visibility: 1.0,
                    _padding: [0.0; 7],
                });
                native.punctual_handles.push(handle);
            }
            LightGeometry::Spot {
                position,
                direction,
                inner_angle,
                outer_angle,
                range,
                ..
            } => {
                let cos_inner = inner_angle.cos();
                let cos_outer = outer_angle.cos();
                let cosine_width = cos_inner - cos_outer;
                // Equal angles describe a hard edge. Collapsed or near-equal
                // f32 cosines also cannot preserve a reliable linear ramp.
                if cosine_width <= f32::EPSILON {
                    native
                        .rejections
                        .push(LightingSceneExtractError::UnsupportedSpotProfile { handle });
                    continue;
                }
                let spot_scale = 1.0 / cosine_width;
                let spot_offset = -cos_outer / cosine_width;
                // Normalize the squared cone defined by the uploaded f32
                // coefficients. Their rounding can shift a narrow ramp by a
                // significant fraction of its width, so integrating the ideal
                // inner/outer cosines can silently change total luminous flux.
                let effective_solid_angle = spot_solid_angle(spot_scale, spot_offset);
                let solid_angle = match emission.unit {
                    LightUnit::Candela => 1.0,
                    LightUnit::Lumen => effective_solid_angle,
                    unit => {
                        native
                            .rejections
                            .push(LightingSceneExtractError::UnsupportedUnit { handle, unit });
                        continue;
                    }
                };
                let intensity = match rgb(emission, solid_angle, handle) {
                    Ok(rgb) => rgb,
                    Err(error) => {
                        native.rejections.push(error);
                        continue;
                    }
                };
                native.punctuals.push(LightingPunctualInput {
                    position,
                    range,
                    intensity,
                    spot_scale,
                    direction,
                    spot_offset,
                    visibility: 1.0,
                    _padding: [0.0; 7],
                });
                native.punctual_handles.push(handle);
            }
            LightGeometry::Rect {
                position,
                direction,
                right,
                up,
                width,
                height,
            } => {
                let half_width = width * 0.5;
                let half_height = height * 0.5;
                // Match the measure evaluated from the uploaded half extents,
                // including f32 overflow or half-extent underflow in the ABI.
                let area = 4.0 * half_width * half_height;
                let radiance = match area_radiance(emission, area, handle) {
                    Ok(rgb) => rgb,
                    Err(error) => {
                        native.rejections.push(error);
                        continue;
                    }
                };
                native.areas.push(LightingAreaInput {
                    origin: [position[0], position[1], position[2], 0.0],
                    vector_a: [direction[0], direction[1], direction[2], 0.0],
                    vector_b: [right[0], right[1], right[2], 0.0],
                    vector_c: [up[0], up[1], up[2], 0.0],
                    radiance: [radiance[0], radiance[1], radiance[2], 0.0],
                    shape: [half_width, half_height, 0.0, 0.0],
                    shape_kind: [0, 1, 0, 0],
                });
                native.area_handles.push(handle);
            }
            LightGeometry::Disk {
                position,
                direction,
                radius,
            } => {
                let area = core::f32::consts::PI * radius * radius;
                let radiance = match area_radiance(emission, area, handle) {
                    Ok(rgb) => rgb,
                    Err(error) => {
                        native.rejections.push(error);
                        continue;
                    }
                };
                native.areas.push(LightingAreaInput {
                    origin: [position[0], position[1], position[2], 0.0],
                    vector_a: [direction[0], direction[1], direction[2], 0.0],
                    vector_b: [0.0; 4],
                    vector_c: [0.0; 4],
                    radiance: [radiance[0], radiance[1], radiance[2], 0.0],
                    shape: [radius, 0.0, 0.0, 0.0],
                    shape_kind: [1, 1, 0, 0],
                });
                native.area_handles.push(handle);
            }
            LightGeometry::Capsule { a, b, radius } => {
                let length = distance(a, b);
                let surface_area = 2.0 * core::f32::consts::PI * radius * length
                    + 4.0 * core::f32::consts::PI * radius * radius;
                let radiance = match area_radiance(emission, surface_area, handle) {
                    Ok(rgb) => rgb,
                    Err(error) => {
                        native.rejections.push(error);
                        continue;
                    }
                };
                native.areas.push(LightingAreaInput {
                    origin: [a[0], a[1], a[2], 0.0],
                    vector_a: [b[0], b[1], b[2], 0.0],
                    vector_b: [0.0; 4],
                    vector_c: [0.0; 4],
                    radiance: [radiance[0], radiance[1], radiance[2], 0.0],
                    shape: [radius, 0.0, 0.0, 0.0],
                    shape_kind: [2, 1, 0, 0],
                });
                native.area_handles.push(handle);
            }
            geometry => {
                native
                    .rejections
                    .push(LightingSceneExtractError::UnsupportedClass {
                        handle,
                        class: geometry.class(),
                    });
            }
        }
    }
    if native.directionals.len() > 1024
        || native.punctuals.len() > 1024
        || native.areas.len() > 1024
    {
        return Err(LightingSceneExtractError::CapacityExceeded {
            directionals: native.directionals.len(),
            punctuals: native.punctuals.len(),
            areas: native.areas.len(),
        });
    }
    Ok(native)
}

fn spot_solid_angle(spot_scale: f32, spot_offset: f32) -> f64 {
    let scale = f64::from(spot_scale);
    let offset = f64::from(spot_offset);
    // Integrate clamp(scale * mu + offset, 0, 1)^2 in mu = cos(theta).
    // Use the rounded coefficients in f64 to avoid cancellation while finding
    // the actual ramp endpoints; clipping covers the full physical [-1, 1].
    let outer = (-offset / scale).clamp(-1.0, 1.0);
    let inner = ((1.0 - offset) / scale).clamp(outer, 1.0);
    let low = (scale * outer + offset).clamp(0.0, 1.0);
    let high = (scale * inner + offset).clamp(0.0, 1.0);
    let ramp = (inner - outer) * (low * low + low * high + high * high) / 3.0;
    2.0 * core::f64::consts::PI * (ramp + (1.0 - inner))
}

fn area_radiance(
    emission: LightEmission,
    area: f32,
    handle: LightSceneHandle,
) -> Result<[f32; 3], LightingSceneExtractError> {
    let divisor = match emission.unit {
        LightUnit::Nits => 1.0,
        // Do not overflow pi * area in f32 before dividing the flux.
        LightUnit::Lumen => core::f64::consts::PI * f64::from(area),
        unit => return Err(LightingSceneExtractError::UnsupportedUnit { handle, unit }),
    };
    if !area.is_finite() || area <= 0.0 {
        return Err(LightingSceneExtractError::UnrepresentableGeometry { handle });
    }
    rgb(emission, divisor, handle)
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let delta = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt()
}

fn rgb(
    emission: LightEmission,
    divisor: f64,
    handle: LightSceneHandle,
) -> Result<[f32; 3], LightingSceneExtractError> {
    // The scene validates the factors, not their product or unit conversion.
    // Form the final channel in f64 so a representable tinted result does not
    // overflow at an intermediate peak intensity (or produce 0 * infinity).
    let channels = emission
        .color
        .map(|component| (f64::from(component) * f64::from(emission.value) / divisor) as f32);
    if channels
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(LightingSceneExtractError::UnrepresentableEmission { handle });
    }
    Ok(channels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_render_architecture::lighting::{
        LightClassification, LightEmission, LightFlags, LightMobility, LightPatch, LightRecord,
        LightVisibility,
    };

    fn point_record(value: f32) -> prism_render_architecture::lighting::LightRecord {
        LightRecord::new(
            LightClassification {
                class: LightClass::Point,
                mobility: LightMobility::Dynamic,
            },
            LightEmission::new([0.5, 1.0, 2.0], value, LightUnit::Candela),
            LightGeometry::Point {
                position: [1.0, 2.0, 3.0],
                radius: 0.1,
                range: 10.0,
            },
        )
    }

    fn emitter_record(geometry: LightGeometry, emission: LightEmission) -> LightRecord {
        LightRecord::new(
            LightClassification {
                class: geometry.class(),
                mobility: LightMobility::Dynamic,
            },
            emission,
            geometry,
        )
    }

    fn spot_geometry(inner_angle: f32, outer_angle: f32) -> LightGeometry {
        LightGeometry::Spot {
            position: [0.0; 3],
            direction: [0.0, 0.0, -1.0],
            inner_angle,
            outer_angle,
            radius: 0.0,
            range: 0.0,
        }
    }

    fn rect_geometry(width: f32, height: f32) -> LightGeometry {
        LightGeometry::Rect {
            position: [0.0; 3],
            direction: [0.0, -1.0, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width,
            height,
        }
    }

    #[test]
    fn finite_rgb_overflow_rejects_only_the_affected_emitter() {
        let emitters = [
            (
                LightGeometry::Directional {
                    direction: [0.0, -1.0, 0.0],
                },
                LightUnit::Lux,
            ),
            (point_record(1.0).geometry, LightUnit::Candela),
            (spot_geometry(0.2, 0.6), LightUnit::Candela),
            (rect_geometry(1.0, 1.0), LightUnit::Nits),
            (
                LightGeometry::Disk {
                    position: [0.0; 3],
                    direction: [0.0, -1.0, 0.0],
                    radius: 1.0,
                },
                LightUnit::Nits,
            ),
            (
                LightGeometry::Capsule {
                    a: [0.0; 3],
                    b: [0.0; 3],
                    radius: 1.0,
                },
                LightUnit::Nits,
            ),
        ];
        for (geometry, unit) in emitters {
            let mut scene = LightScene::new();
            let (bad, _) = scene
                .insert(
                    emitter_record(
                        geometry,
                        LightEmission::new([0.0, 2.0, 0.0], f32::MAX, unit),
                    ),
                    1,
                )
                .expect("finite factors are valid canonical emission");
            let (good, _) = scene.insert(point_record(1.0), 2).expect("good neighbor");
            let native = derive_native_lights(&scene).expect("recoverable RGB overflow");
            assert_eq!(
                native.rejections,
                vec![LightingSceneExtractError::UnrepresentableEmission { handle: bad }]
            );
            assert!(native.directionals.is_empty());
            assert!(native.directional_handles.is_empty());
            assert!(native.areas.is_empty());
            assert!(native.area_handles.is_empty());
            assert_eq!(native.punctual_handles, vec![good]);
            assert_eq!(native.punctuals.len(), 1);
            assert_eq!(native.punctuals[0].intensity, [0.5, 1.0, 2.0]);
        }
    }

    #[test]
    fn spot_lumen_conversion_preserves_finite_tints_when_peak_intensity_overflows() {
        let mut scene = LightScene::new();
        scene
            .insert(
                emitter_record(
                    spot_geometry(0.0, 0.2),
                    LightEmission::new([0.0, 0.001, 0.002], f32::MAX, LightUnit::Lumen),
                ),
                1,
            )
            .expect("finite scene inputs");
        let native = derive_native_lights(&scene).expect("finite tinted spot");
        assert!(native.rejections.is_empty());
        let light = native.punctuals[0];
        assert_eq!(light.intensity[0], 0.0);
        let solid_angle = 2.0 * core::f64::consts::PI * (1.0 - f64::from(0.2_f32.cos())) / 3.0;
        assert!(f64::from(f32::MAX) / solid_angle > f64::from(f32::MAX));
        for (actual, tint) in light.intensity[1..].iter().zip([0.001_f32, 0.002]) {
            let expected = f64::from(f32::MAX) * f64::from(tint) / solid_angle;
            assert!(actual.is_finite());
            assert!((f64::from(*actual) / expected - 1.0).abs() < 1.0e-6);
        }
    }

    #[test]
    fn area_lumen_conversion_avoids_intermediate_overflow() {
        for (width, height, flux, tint) in [
            (1.1e19, 1.1e19, 1.0e38, [1.0; 3]),
            (1.0e-10, 1.0e-10, f32::MAX, [0.0, 1.0e-22, 1.0e-23]),
        ] {
            let mut scene = LightScene::new();
            scene
                .insert(
                    emitter_record(
                        rect_geometry(width, height),
                        LightEmission::new(tint, flux, LightUnit::Lumen),
                    ),
                    1,
                )
                .expect("finite rectangle");
            let native = derive_native_lights(&scene).expect("finite area emission");
            assert!(native.rejections.is_empty());
            let light = native.areas[0];
            let area = 4.0 * light.shape[0] * light.shape[1];
            assert!((core::f32::consts::PI * area).is_infinite() || (flux / area).is_infinite());
            for (actual, tint) in light.radiance[..3].iter().zip(tint) {
                let expected =
                    f64::from(tint) * f64::from(flux) / (core::f64::consts::PI * f64::from(area));
                assert!(actual.is_finite());
                if expected == 0.0 {
                    assert_eq!(*actual, 0.0);
                } else {
                    assert!((f64::from(*actual) / expected - 1.0).abs() < 1.0e-6);
                }
            }
        }
    }

    #[test]
    fn native_area_measure_degeneracy_is_not_reported_as_an_unsupported_unit() {
        for geometry in [
            // Positive canonical area, but the uploaded half-width becomes zero.
            rect_geometry(f32::from_bits(1), 1.0e38),
            // width * height is finite, but the shader's 4 * half-width overflows.
            rect_geometry(f32::MAX, 1.0),
            rect_geometry(1.0e30, 1.0e30),
            LightGeometry::Disk {
                position: [0.0; 3],
                direction: [0.0, -1.0, 0.0],
                radius: 1.0e-30,
            },
            LightGeometry::Disk {
                position: [0.0; 3],
                direction: [0.0, -1.0, 0.0],
                radius: 1.0e20,
            },
            LightGeometry::Capsule {
                a: [0.0; 3],
                b: [1.0e20, 0.0, 0.0],
                radius: 1.0e-10,
            },
            LightGeometry::Capsule {
                a: [0.0; 3],
                b: [0.0; 3],
                radius: 1.0e-30,
            },
            LightGeometry::Capsule {
                a: [0.0; 3],
                b: [0.0; 3],
                radius: 1.0e20,
            },
        ] {
            for unit in [LightUnit::Nits, LightUnit::Lumen] {
                let mut scene = LightScene::new();
                let (bad, _) = scene
                    .insert(
                        emitter_record(geometry, LightEmission::new([1.0; 3], 1.0, unit)),
                        1,
                    )
                    .expect("canonical finite geometry");
                let (good, _) = scene.insert(point_record(1.0), 2).expect("good neighbor");
                let native = derive_native_lights(&scene).expect("local geometry rejection");
                assert_eq!(
                    native.rejections,
                    vec![LightingSceneExtractError::UnrepresentableGeometry { handle: bad }]
                );
                assert!(native.areas.is_empty());
                assert!(native.area_handles.is_empty());
                assert_eq!(native.punctual_handles, vec![good]);
                assert_eq!(native.punctuals.len(), 1);
            }
        }
    }

    #[test]
    fn capsule_flux_normalization_includes_caps_and_sphere_degeneracy() {
        for length in [0.0_f32, 2.0] {
            let radius = 0.5;
            let area = 2.0 * core::f64::consts::PI * f64::from(radius) * f64::from(length)
                + 4.0 * core::f64::consts::PI * f64::from(radius).powi(2);
            let flux = (core::f64::consts::PI * area) as f32;
            let mut scene = LightScene::new();
            scene
                .insert(
                    emitter_record(
                        LightGeometry::Capsule {
                            a: [0.0; 3],
                            b: [0.0, length, 0.0],
                            radius,
                        },
                        LightEmission::new([0.5, 1.0, 2.0], flux, LightUnit::Lumen),
                    ),
                    1,
                )
                .expect("capsule including a == b is canonical");
            let native = derive_native_lights(&scene).expect("capsule conversion");
            assert!(native.rejections.is_empty());
            assert_eq!(native.areas[0].shape_kind[0], 2);
            for (actual, expected) in native.areas[0].radiance[..3].iter().zip([0.5, 1.0, 2.0]) {
                assert!((*actual - expected).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn spot_lumens_match_independent_solid_angle_quadrature() {
        for (inner, outer) in [
            (0.0, 0.2),
            (0.2, 0.6),
            (0.7, 1.4),
            (0.0, core::f32::consts::FRAC_PI_2),
        ] {
            let flux = 123.0;
            let mut scene = LightScene::new();
            scene
                .insert(
                    emitter_record(
                        spot_geometry(inner, outer),
                        LightEmission::new([1.0; 3], flux, LightUnit::Lumen),
                    ),
                    1,
                )
                .expect("spot");
            let native = derive_native_lights(&scene).expect("spot conversion");
            assert!(native.rejections.is_empty());
            let light = native.punctuals[0];
            // Integrate the uploaded ramp squared in mu = cos(theta), rather
            // than repeating the adapter's analytic normalization formula.
            // This checks CPU ABI math only, not GPU execution or readback.
            let lower = f64::from(outer.cos());
            let steps = 8192;
            let step = (1.0 - lower) / f64::from(steps);
            let mut integral = 0.0;
            for sample in 0..steps {
                let mu = lower + (f64::from(sample) + 0.5) * step;
                let cone = (mu * f64::from(light.spot_scale) + f64::from(light.spot_offset))
                    .clamp(0.0, 1.0);
                integral += cone * cone * step;
            }
            let recovered = 2.0 * core::f64::consts::PI * integral * f64::from(light.intensity[0]);
            assert!((recovered / f64::from(flux) - 1.0).abs() < 1.0e-5);
        }
    }

    #[test]
    fn narrow_spot_lumens_normalize_uploaded_coefficients_without_changing_candela() {
        for (inner, outer) in [(0.00044, 0.00074), (0.00025, 0.00065), (0.0, 0.0006)] {
            let mut scene = LightScene::new();
            let geometry = spot_geometry(inner, outer);
            let tint = [0.5, 1.0, 2.0];
            let flux = 123.0;
            let (lumens, _) = scene
                .insert(
                    emitter_record(
                        geometry,
                        LightEmission::new(tint, flux, LightUnit::Lumen).with_temperature(3200.0),
                    ),
                    1,
                )
                .expect("representable narrow cone");
            let (candela, _) = scene
                .insert(
                    emitter_record(geometry, LightEmission::new(tint, 3.0, LightUnit::Candela)),
                    2,
                )
                .expect("same cone in candela");
            let (point, _) = scene.insert(point_record(1.0), 3).expect("point neighbor");
            let native = derive_native_lights(&scene).expect("no additional profile rejection");
            assert!(native.rejections.is_empty());
            assert_eq!(native.punctual_handles, vec![lumens, candela, point]);
            assert_eq!(native.punctuals.len(), 3);
            let light = native.punctuals[0];
            assert_eq!(native.punctuals[1].intensity, [1.5, 3.0, 6.0]);
            assert_eq!(native.punctuals[1].spot_scale, light.spot_scale);
            assert_eq!(native.punctuals[1].spot_offset, light.spot_offset);
            assert_eq!(native.punctuals[2].intensity, [0.5, 1.0, 2.0]);
            // Independent midpoint quadrature of the ABI's affine cone, not
            // a GPU-execution test. Start at its actual support so a rounded
            // offset moving the cone outside the authored support is included.
            let lower = -f64::from(light.spot_offset) / f64::from(light.spot_scale);
            let steps = 8192;
            let step = (1.0 - lower) / f64::from(steps);
            let mut integral = 0.0;
            for sample in 0..steps {
                let mu = lower + (f64::from(sample) + 0.5) * step;
                let cone = (mu * f64::from(light.spot_scale) + f64::from(light.spot_offset))
                    .clamp(0.0, 1.0);
                integral += cone * cone * step;
            }
            for (intensity, tint) in light.intensity.into_iter().zip(tint) {
                let recovered = 2.0 * core::f64::consts::PI * integral * f64::from(intensity);
                let expected = f64::from(flux) * f64::from(tint);
                assert!((recovered / expected - 1.0).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn near_degenerate_spot_cosine_widths_remain_explicitly_rejected() {
        let outer = 0.0005_f32;
        let width = 1.0 - outer.cos();
        assert!(width > 0.0 && width <= f32::EPSILON);
        let mut scene = LightScene::new();
        let (handle, _) = scene
            .insert(
                emitter_record(
                    spot_geometry(0.0, outer),
                    LightEmission::new([1.0; 3], 1.0, LightUnit::Candela),
                ),
                1,
            )
            .expect("distinct cone");
        let native = derive_native_lights(&scene).expect("local precision rejection");
        assert!(native.punctuals.is_empty());
        assert!(native.punctual_handles.is_empty());
        assert_eq!(
            native.rejections,
            vec![LightingSceneExtractError::UnsupportedSpotProfile { handle }]
        );
    }

    #[test]
    fn hard_edge_and_cosine_collapsed_spots_reject_only_the_affected_emitter() {
        for (inner, outer) in [(0.4, 0.4), (0.0, 1.0e-8)] {
            let mut scene = LightScene::new();
            let (bad, _) = scene
                .insert(
                    emitter_record(
                        spot_geometry(inner, outer),
                        LightEmission::new([1.0; 3], 1.0, LightUnit::Lumen),
                    ),
                    1,
                )
                .expect("valid canonical cone");
            let (good, _) = scene.insert(point_record(1.0), 2).expect("good neighbor");
            let native = derive_native_lights(&scene).expect("local profile rejection");
            assert_eq!(
                native.rejections,
                vec![LightingSceneExtractError::UnsupportedSpotProfile { handle: bad }]
            );
            assert_eq!(native.punctual_handles, vec![good]);
            assert_eq!(native.punctuals.len(), 1);
        }
    }

    #[test]
    fn nonfinite_authoring_inputs_are_rejected_before_native_extraction() {
        let mut scene = LightScene::new();
        let (good, _) = scene.insert(point_record(1.0), 1).expect("valid record");
        let sequence = scene.sequence();
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for emission in [
                LightEmission::new([1.0; 3], invalid, LightUnit::Candela),
                LightEmission::new([0.0, invalid, 0.0], 1.0, LightUnit::Candela),
                LightEmission::new([1.0; 3], 1.0, LightUnit::Candela).with_temperature(invalid),
            ] {
                let mut record = point_record(1.0);
                record.emission = emission;
                assert!(scene.insert(record, 2).is_err());
                assert!(scene
                    .update(good, LightPatch::new().with_emission(emission), 2)
                    .is_err());
            }
            for geometry in [
                LightGeometry::Point {
                    position: [invalid, 0.0, 0.0],
                    radius: 0.0,
                    range: 0.0,
                },
                LightGeometry::Point {
                    position: [0.0; 3],
                    radius: invalid,
                    range: 0.0,
                },
                LightGeometry::Point {
                    position: [0.0; 3],
                    radius: 0.0,
                    range: invalid,
                },
                spot_geometry(invalid, 0.5),
                spot_geometry(0.0, invalid),
                rect_geometry(invalid, 1.0),
                LightGeometry::Disk {
                    position: [0.0; 3],
                    direction: [0.0, invalid, 0.0],
                    radius: 1.0,
                },
                LightGeometry::Capsule {
                    a: [0.0; 3],
                    b: [0.0, invalid, 0.0],
                    radius: 1.0,
                },
            ] {
                let unit = match geometry.class() {
                    LightClass::Point | LightClass::Spot => LightUnit::Candela,
                    _ => LightUnit::Nits,
                };
                assert!(scene
                    .insert(
                        emitter_record(geometry, LightEmission::new([1.0; 3], 1.0, unit)),
                        2
                    )
                    .is_err());
            }
        }
        assert_eq!(scene.sequence(), sequence);
        let native = derive_native_lights(&scene).expect("unchanged finite scene");
        assert!(native.rejections.is_empty());
        assert_eq!(native.punctual_handles, vec![good]);
        assert_eq!(native.punctuals.len(), 1);
        assert_eq!(native.punctuals[0].intensity, [0.5, 1.0, 2.0]);
    }

    #[test]
    fn canonical_insert_update_remove_and_generation_freshness() {
        let mut scene = LightScene::new();
        let (old, _) = scene.insert(point_record(2.0), 1).expect("insert");
        let extracted = derive_native_lights(&scene).expect("derive insert");
        assert_eq!(extracted.punctuals.len(), 1);
        assert_eq!(extracted.punctual_handles, vec![old]);
        assert_eq!(extracted.punctual_handles.len(), extracted.punctuals.len());
        assert_eq!(extracted.punctuals[0].intensity, [1.0, 2.0, 4.0]);
        let insert_sequence = scene.sequence();

        scene
            .update(
                old,
                LightPatch::new().with_emission(LightEmission::new(
                    [1.0; 3],
                    3.0,
                    LightUnit::Candela,
                )),
                2,
            )
            .expect("update");
        assert_eq!(
            derive_native_lights(&scene)
                .expect("derive update")
                .punctuals[0]
                .intensity,
            [3.0; 3]
        );
        assert!(scene.sequence() > insert_sequence);

        scene.remove(old, 3).expect("remove");
        assert!(derive_native_lights(&scene)
            .expect("derive remove")
            .punctuals
            .is_empty());
        assert!(scene.get(old).is_none());
        let (new, _) = scene.insert(point_record(4.0), 4).expect("reinsert");
        assert_eq!(old.slot(), new.slot());
        assert_ne!(old.generation(), new.generation());
        assert!(scene.get(old).is_none());
    }

    #[test]
    fn native_handles_preserve_scene_lineage_and_restore_branch_incarnations() {
        let mut scene = LightScene::new();
        let (original, _) = scene.insert(point_record(1.0), 1).expect("original");
        let checkpoint = scene.checkpoint();
        let mut independent = LightScene::new();
        let (foreign, _) = independent
            .insert(point_record(1.0), 1)
            .expect("independent");
        assert_eq!(
            (original.slot(), original.generation()),
            (foreign.slot(), foreign.generation())
        );
        assert_ne!(original.scene_identity(), foreign.scene_identity());
        assert_eq!(
            derive_native_lights(&scene).unwrap().punctual_handles,
            vec![original]
        );
        assert_eq!(
            derive_native_lights(&independent).unwrap().punctual_handles,
            vec![foreign]
        );

        scene.remove(original, 2).expect("remove original");
        let (future, _) = scene.insert(point_record(2.0), 3).expect("first branch");
        let future_native = derive_native_lights(&scene).expect("first branch snapshot");
        scene.restore(&checkpoint).expect("restore lineage");
        assert_eq!(
            derive_native_lights(&scene).unwrap().punctual_handles,
            vec![original]
        );
        scene.remove(original, 2).expect("remove restored original");
        let (branch, _) = scene.insert(point_record(3.0), 3).expect("second branch");
        assert_eq!(branch.scene_identity(), future.scene_identity());
        assert_eq!(
            (branch.slot(), branch.generation()),
            (future.slot(), future.generation())
        );
        assert_ne!(branch.identity(), future.identity());
        let native = derive_native_lights(&scene).expect("second branch snapshot");
        assert_eq!(native.punctual_handles, vec![branch]);
        assert_eq!(native.punctuals[0].intensity, [1.5, 3.0, 6.0]);
        assert_eq!(future_native.punctual_handles, vec![future]);
        assert_eq!(future_native.punctuals[0].intensity, [1.0, 2.0, 4.0]);
    }

    #[test]
    fn native_handle_alignment_survives_class_changes_and_local_rejections() {
        let mut scene = LightScene::new();
        let (moving, _) = scene.insert(point_record(1.0), 1).expect("moving point");
        let (neighbor, _) = scene.insert(point_record(2.0), 2).expect("point neighbor");
        let (rejected, _) = scene
            .insert(
                emitter_record(
                    rect_geometry(1.0, 1.0),
                    LightEmission::new([1.0; 3], 1.0, LightUnit::Radiance),
                ),
                3,
            )
            .expect("canonical radiometric emitter");
        for (geometry, unit) in [
            (rect_geometry(2.0, 1.0), LightUnit::Nits),
            (
                LightGeometry::Directional {
                    direction: [0.0, -1.0, 0.0],
                },
                LightUnit::Lux,
            ),
            (spot_geometry(0.2, 0.6), LightUnit::Candela),
        ] {
            scene
                .update(
                    moving,
                    LightPatch::new()
                        .with_classification(LightClassification {
                            class: geometry.class(),
                            mobility: LightMobility::Dynamic,
                        })
                        .with_geometry(geometry)
                        .with_emission(LightEmission::new([1.0; 3], 7.0, unit)),
                    4,
                )
                .expect("atomic class migration");
            let native = derive_native_lights(&scene).expect("local unit rejection");
            assert_eq!(
                native.rejections,
                vec![LightingSceneExtractError::UnsupportedUnit {
                    handle: rejected,
                    unit: LightUnit::Radiance,
                }]
            );
            assert_eq!(native.directionals.len(), native.directional_handles.len());
            assert_eq!(native.punctuals.len(), native.punctual_handles.len());
            assert_eq!(native.areas.len(), native.area_handles.len());
            match geometry.class() {
                LightClass::Rect => {
                    assert_eq!(native.area_handles, vec![moving]);
                    assert_eq!(native.areas[0].radiance, [7.0, 7.0, 7.0, 0.0]);
                    assert!(native.directionals.is_empty());
                    assert_eq!(native.punctual_handles, vec![neighbor]);
                }
                LightClass::Directional => {
                    assert_eq!(native.directional_handles, vec![moving]);
                    assert_eq!(native.directionals[0].illuminance, [7.0; 3]);
                    assert!(native.areas.is_empty());
                    assert_eq!(native.punctual_handles, vec![neighbor]);
                }
                LightClass::Spot => {
                    assert_eq!(native.punctual_handles, vec![moving, neighbor]);
                    assert_eq!(native.punctuals[0].intensity, [7.0; 3]);
                    assert!(native.directionals.is_empty());
                    assert!(native.areas.is_empty());
                }
                _ => unreachable!("only tested migrations"),
            }
            assert_eq!(native.punctuals.last().unwrap().intensity, [1.0, 2.0, 4.0]);
        }
    }

    #[test]
    fn explicit_lumen_conversion_and_supported_area_emitter_conversion() {
        let mut point_scene = LightScene::new();
        let record = LightRecord::new(
            LightClassification {
                class: LightClass::Point,
                mobility: LightMobility::Dynamic,
            },
            LightEmission::new([1.0; 3], 4.0 * core::f32::consts::PI, LightUnit::Lumen),
            LightGeometry::Point {
                position: [0.0; 3],
                radius: 0.1,
                range: 0.0,
            },
        );
        point_scene.insert(record, 1).expect("point");
        assert_eq!(
            derive_native_lights(&point_scene)
                .expect("convert")
                .punctuals[0]
                .intensity,
            [1.0; 3]
        );

        let mut area_scene = LightScene::new();
        let area = LightRecord::new(
            LightClassification {
                class: LightClass::Rect,
                mobility: LightMobility::Static,
            },
            LightEmission::new([1.0; 3], 1.0, LightUnit::Nits),
            LightGeometry::Rect {
                position: [0.0; 3],
                direction: [0.0, -1.0, 0.0],
                right: [1.0, 0.0, 0.0],
                up: [0.0, 0.0, 1.0],
                width: 1.0,
                height: 1.0,
            },
        );
        area_scene.insert(area, 1).expect("valid area record");
        let extracted = derive_native_lights(&area_scene).expect("convert area emitter");
        assert!(extracted.directionals.is_empty());
        assert!(extracted.punctuals.is_empty());
        assert_eq!(extracted.area_handles.len(), 1);
        assert_eq!(extracted.areas.len(), 1);
        assert!(extracted.rejections.is_empty());
    }

    #[test]
    fn area_emitters_convert_to_radiance_and_keep_generation_safe_handles() {
        let mut scene = LightScene::new();
        let (rect, _) = scene
            .insert(
                LightRecord::new(
                    LightClassification {
                        class: LightClass::Rect,
                        mobility: LightMobility::Static,
                    },
                    LightEmission::new([1.0; 3], core::f32::consts::PI * 2.0, LightUnit::Lumen),
                    LightGeometry::Rect {
                        position: [0.0, 1.0, 0.0],
                        direction: [0.0, -1.0, 0.0],
                        right: [1.0, 0.0, 0.0],
                        up: [0.0, 0.0, 1.0],
                        width: 2.0,
                        height: 1.0,
                    },
                ),
                1,
            )
            .expect("rect");
        let (disk, _) = scene
            .insert(
                LightRecord::new(
                    LightClassification {
                        class: LightClass::Disk,
                        mobility: LightMobility::Dynamic,
                    },
                    LightEmission::new([2.0; 3], 4.0, LightUnit::Nits),
                    LightGeometry::Disk {
                        position: [2.0, 1.0, 0.0],
                        direction: [0.0, -1.0, 0.0],
                        radius: 0.5,
                    },
                ),
                2,
            )
            .expect("disk");
        let extracted = derive_native_lights(&scene).expect("derive areas");
        assert_eq!(extracted.area_handles, vec![rect, disk]);
        assert_eq!(extracted.areas.len(), extracted.area_handles.len());
        assert!((extracted.areas[0].radiance[0] - 1.0).abs() < 1.0e-5);
        assert_eq!(extracted.areas[0].shape_kind[0], 0);
        assert_eq!(extracted.areas[1].shape_kind[0], 1);
        assert!((extracted.areas[1].radiance[0] - 8.0).abs() < 1.0e-5);
    }

    #[test]
    fn directional_sign_and_spot_inner_outer_lumen_normalization_match_shader_profile() {
        let mut directional_scene = LightScene::new();
        directional_scene
            .insert(
                LightRecord::new(
                    LightClassification {
                        class: LightClass::Directional,
                        mobility: LightMobility::Static,
                    },
                    LightEmission::new([1.0; 3], 5.0, LightUnit::Lux),
                    LightGeometry::Directional {
                        direction: [0.0, -1.0, 0.0],
                    },
                ),
                1,
            )
            .expect("directional");
        assert_eq!(
            derive_native_lights(&directional_scene)
                .expect("directional conversion")
                .directionals[0]
                .direction_to_light,
            [0.0, 1.0, 0.0]
        );

        let inner_angle = 0.2_f32;
        let outer_angle = 0.6_f32;
        let lumens = 120.0_f32;
        let cos_inner = inner_angle.cos();
        let cos_outer = outer_angle.cos();
        let width = cos_inner - cos_outer;
        let effective_solid_angle = 2.0 * core::f32::consts::PI * ((1.0 - cos_inner) + width / 3.0);
        let mut spot_scene = LightScene::new();
        spot_scene
            .insert(
                LightRecord::new(
                    LightClassification {
                        class: LightClass::Spot,
                        mobility: LightMobility::Dynamic,
                    },
                    LightEmission::new([1.0; 3], lumens, LightUnit::Lumen),
                    LightGeometry::Spot {
                        position: [0.0; 3],
                        direction: [0.0, 0.0, -1.0],
                        inner_angle,
                        outer_angle,
                        radius: 0.0,
                        range: 10.0,
                    },
                ),
                1,
            )
            .expect("spot");
        let spot = derive_native_lights(&spot_scene)
            .expect("spot conversion")
            .punctuals[0];
        assert!((spot.spot_scale - 1.0 / width).abs() < 1.0e-5);
        assert!((spot.spot_offset + cos_outer / width).abs() < 1.0e-5);
        assert!((spot.intensity[0] * effective_solid_angle - lumens).abs() < 1.0e-4);
    }

    #[test]
    fn unsupported_layer_masks_and_flags_reject_only_the_affected_emitter() {
        let mut scene = LightScene::new();
        let (handle, _) = scene.insert(point_record(1.0), 1).expect("insert");
        scene
            .update(
                handle,
                LightPatch::new().with_visibility(LightVisibility {
                    enabled: true,
                    layer_mask: 1,
                }),
                2,
            )
            .expect("set layer mask");
        let extracted = derive_native_lights(&scene).expect("recoverable layer rejection");
        assert!(extracted.punctuals.is_empty());
        assert!(matches!(
            extracted.rejections.as_slice(),
            [LightingSceneExtractError::UnsupportedLayerMask { mask: 1, .. }]
        ));

        let mut flagged_scene = LightScene::new();
        let (handle, _) = flagged_scene.insert(point_record(1.0), 1).expect("insert");
        flagged_scene
            .update(
                handle,
                LightPatch::new().with_flags(LightFlags::CAST_SHADOW),
                2,
            )
            .expect("set flags");
        let extracted = derive_native_lights(&flagged_scene).expect("recoverable flag rejection");
        assert!(extracted.punctuals.is_empty());
        assert!(matches!(
            extracted.rejections.as_slice(),
            [LightingSceneExtractError::UnsupportedFlags { bits, .. }]
                if *bits == LightFlags::CAST_SHADOW.bits()
        ));
    }

    #[test]
    fn direct_light_capacity_excess_remains_a_snapshot_fatal_error() {
        let mut scene = LightScene::new();
        for frame in 1..=1025 {
            scene
                .insert(point_record(1.0), frame)
                .expect("valid point within canonical scene capacity");
        }
        assert!(matches!(
            derive_native_lights(&scene),
            Err(LightingSceneExtractError::CapacityExceeded {
                directionals: 0,
                punctuals: 1025,
                areas: 0,
            })
        ));
    }

    #[test]
    fn native_capacity_is_per_class_and_failed_derivation_leaves_snapshots_unchanged() {
        let records = [
            emitter_record(
                LightGeometry::Directional {
                    direction: [0.0, -1.0, 0.0],
                },
                LightEmission::new([1.0; 3], 1.0, LightUnit::Lux),
            ),
            point_record(1.0),
            emitter_record(
                rect_geometry(1.0, 1.0),
                LightEmission::new([1.0; 3], 1.0, LightUnit::Nits),
            ),
        ];
        let mut full = LightScene::new();
        for record in records {
            for _ in 0..1024 {
                full.insert(record, 1).expect("canonical capacity");
            }
        }
        let published = derive_native_lights(&full).expect("1024 in each independent native table");
        assert_eq!(
            (
                published.directionals.len(),
                published.punctuals.len(),
                published.areas.len()
            ),
            (1024, 1024, 1024)
        );
        assert!(published.rejections.is_empty());
        for (index, record) in records.into_iter().enumerate() {
            let mut scene = full.clone();
            let (overflow, _) = scene.insert(record, 2).expect("one over native capacity");
            let before = scene.clone();
            let mut counts = [1024; 3];
            counts[index] += 1;
            assert_eq!(
                derive_native_lights(&scene).unwrap_err(),
                LightingSceneExtractError::CapacityExceeded {
                    directionals: counts[0],
                    punctuals: counts[1],
                    areas: counts[2],
                }
            );
            assert_eq!(scene, before);
            scene.remove(overflow, 3).expect("remove excess light");
            let restored = derive_native_lights(&scene).expect("derive after failure");
            assert_eq!(restored.directionals, published.directionals);
            assert_eq!(restored.directional_handles, published.directional_handles);
            assert_eq!(restored.punctuals, published.punctuals);
            assert_eq!(restored.punctual_handles, published.punctual_handles);
            assert_eq!(restored.areas, published.areas);
            assert_eq!(restored.area_handles, published.area_handles);
            assert!(restored.rejections.is_empty());
        }
    }

    #[test]
    fn disabled_records_are_not_native_inputs() {
        let mut scene = LightScene::new();
        let (handle, _) = scene.insert(point_record(1.0), 1).expect("insert");
        scene
            .update(
                handle,
                LightPatch::new().with_visibility(LightVisibility {
                    enabled: false,
                    layer_mask: 0,
                }),
                2,
            )
            .expect("disable");
        assert!(derive_native_lights(&scene)
            .expect("derive")
            .punctuals
            .is_empty());
        assert_eq!((scene.sequence(), scene.scene_epoch()), (2, 2));
    }
}
