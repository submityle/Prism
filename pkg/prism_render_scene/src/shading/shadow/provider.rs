//! Native shadow provider for the render-scene light tables.
//!
//! The provider is deliberately kept beside the shadow consumer.  It turns the
//! already-authoritative native light ABI into atlas admission, GPU shadow
//! records, and the depth-draw list consumed by the existing render-graph
//! nodes.  No Bevy light component is queried here.
//!
//! Invalid inputs are rejected per light and surfaced in structured diagnostics.
//! A rejected light remains in the direct-light table and is therefore still
//! lit; only its shadow term falls back to fully lit.  This makes atlas pressure
//! and malformed geometry observable without allowing one bad light to corrupt
//! the other shadow records.

use bevy_math::Mat4;
use bevy_render::view::ExtractedView;
use prism_render_shading::{
    allocate_shadow_atlas, compute_cascade_matrices, compute_cascade_splits,
    plan_shadow_depth_draws, spot_view_projection, AtlasConfig, CascadeSplits, ShadowKind,
    ShadowRequest, ShadowViewGeometry, MAX_CASCADE_COUNT,
};

use crate::scene_lighting::{GpuPunctualLight, SceneLightInputs};

use super::abi::{
    GpuDirectionalShadow, GpuShadowGlobals, GpuSpotShadow, MAX_SHADOW_DIRECTIONALS,
    MAX_SHADOW_POINTS, MAX_SHADOW_SPOTS,
};
use super::resources::{ExtractedShadows, ShadowAtlasConfig, ShadowDepthDraw};
use super::settings::PrismShadowSettings;
use super::ShadowAllocationId;

/// Request-id ranges used to share one deterministic atlas allocation between
/// directional, point, and spot shadows without colliding ids.
pub(crate) const POINT_REQUEST_ID_BASE: u32 = ShadowAllocationId::POINT_BASE;
pub(crate) const SPOT_REQUEST_ID_BASE: u32 = ShadowAllocationId::SPOT_BASE;

/// Light topology named in a provider rejection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ShadowProviderLightKind {
    Directional,
    Point,
    Spot,
}

/// A recoverable reason why one light did not receive a shadow slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ShadowProviderRejection {
    /// Directional fitting needs a render camera, but no view was available.
    MissingCamera { light_index: u32 },
    /// The light direction could not define a finite shadow basis.
    InvalidDirection {
        kind: ShadowProviderLightKind,
        light_index: u32,
    },
    /// A finite point/spot depth range is required by the atlas depth encoding.
    InvalidRange { light_index: u32 },
    /// The encoded spot cone could not be reconstructed as a finite cone.
    InvalidSpotCone { light_index: u32 },
    /// The fixed ABI cap was reached before this light could be represented.
    Capacity {
        kind: ShadowProviderLightKind,
        light_index: u32,
    },
    /// Atlas admission rejected this light for lack of layers.
    AtlasCapacity {
        kind: ShadowProviderLightKind,
        light_index: u32,
        required_layers: u32,
    },
    /// The allocator returned an identity for which the source candidate was
    /// no longer present. This is fail-closed and leaves that light lit.
    MissingSourceCandidate {
        kind: ShadowProviderLightKind,
        allocation_id: u32,
    },
}

/// Per-frame provider accounting.  The counters describe admitted records;
/// every omitted light has one corresponding [`ShadowProviderRejection`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ShadowProviderDiagnostics {
    pub admitted_directionals: u32,
    pub admitted_points: u32,
    pub admitted_spots: u32,
    pub used_atlas_layers: u32,
    pub rejections: Vec<ShadowProviderRejection>,
}

#[derive(Clone, Copy)]
struct DirectionalCandidate {
    light_index: u32,
    matrices: [prism_render_shading::CascadeMatrix; MAX_CASCADE_COUNT],
    splits: CascadeSplits,
    importance: f32,
}

#[derive(Clone, Copy)]
struct PointCandidate {
    light_index: u32,
    position: [f32; 3],
    range: f32,
    importance: f32,
}

#[derive(Clone, Copy)]
struct SpotCandidate {
    light_index: u32,
    view_projection: [f32; 16],
    texel_world_size: f32,
    importance: f32,
}

/// Finite camera data needed by the stable directional cascade fitter.
#[derive(Clone, Copy)]
struct ShadowCamera {
    inverse_view_projection: Mat4,
    near: f32,
    far: f32,
}

fn camera_from_view(view: &ExtractedView, max_distance: f32) -> ShadowCamera {
    let clip_from_world = view
        .clip_from_world
        .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
    let near = view.clip_from_view.w_axis.z.abs().max(1.0e-4);
    let far = max_distance.max(near + 1.0e-3);
    ShadowCamera {
        inverse_view_projection: clip_from_world.inverse(),
        near,
        far,
    }
}

fn luminance(value: [f32; 3]) -> f32 {
    (0.2126 * value[0] + 0.7152 * value[1] + 0.0722 * value[2]).max(0.0)
}

fn finite_vec3(value: [f32; 3]) -> bool {
    value.into_iter().all(f32::is_finite)
}

fn normalized_direction(value: [f32; 3]) -> Option<[f32; 3]> {
    if !finite_vec3(value) {
        return None;
    }
    let length = (value[0] * value[0] + value[1] * value[1] + value[2] * value[2]).sqrt();
    (length > 1.0e-5).then_some([value[0] / length, value[1] / length, value[2] / length])
}

fn point_candidate(
    light_index: u32,
    light: GpuPunctualLight,
) -> Result<PointCandidate, ShadowProviderRejection> {
    if !finite_vec3(light.position) || !light.range.is_finite() || light.range <= 1.0e-4 {
        return Err(ShadowProviderRejection::InvalidRange { light_index });
    }
    Ok(PointCandidate {
        light_index,
        position: light.position,
        range: light.range,
        importance: luminance(light.intensity),
    })
}

fn spot_candidate(
    light_index: u32,
    light: GpuPunctualLight,
    resolution: u32,
    settings: PrismShadowSettings,
) -> Result<SpotCandidate, ShadowProviderRejection> {
    let direction =
        normalized_direction(light.direction).ok_or(ShadowProviderRejection::InvalidDirection {
            kind: ShadowProviderLightKind::Spot,
            light_index,
        })?;
    if !finite_vec3(light.position) || !light.range.is_finite() || light.range <= 1.0e-4 {
        return Err(ShadowProviderRejection::InvalidRange { light_index });
    }
    if !light.spot_scale.is_finite() || light.spot_scale <= 1.0e-5 {
        return Err(ShadowProviderRejection::InvalidSpotCone { light_index });
    }
    let cos_outer = (-light.spot_offset / light.spot_scale).clamp(-1.0, 1.0);
    let cos_inner = (cos_outer + 1.0 / light.spot_scale).clamp(-1.0, 1.0);
    if !cos_outer.is_finite()
        || !cos_inner.is_finite()
        || cos_inner <= cos_outer
        || cos_outer <= 0.0
        || cos_inner > 1.0
    {
        return Err(ShadowProviderRejection::InvalidSpotCone { light_index });
    }
    let outer_angle = cos_outer.acos();
    let near = 0.05;
    let far = light.range;
    let view_projection = spot_view_projection(light.position, direction, outer_angle, near, far);
    let texel_world_size = (2.0 * far * outer_angle.tan() / resolution.max(1) as f32).max(1.0e-5);
    let _ = settings;
    Ok(SpotCandidate {
        light_index,
        view_projection,
        texel_world_size,
        importance: luminance(light.intensity),
    })
}

/// Rebuilds the render-scene shadow frame from the native light tables.
///
/// This is the production entry point called by `rebuild_shadow_buffers`, so
/// atlas admission, record packing and depth submission cannot silently drift
/// apart.  It supports directional cascades, point cube maps and spot maps;
/// invalid or over-budget lights are retained in direct lighting and reported
/// as explicit fallbacks in the returned diagnostics.
pub(crate) fn produce_shadow_frame(
    lights: &SceneLightInputs,
    view: Option<&ExtractedView>,
    settings: PrismShadowSettings,
    atlas_config: ShadowAtlasConfig,
    output: &mut ExtractedShadows,
) -> ShadowProviderDiagnostics {
    output.directionals.clear();
    output.points.clear();
    output.spots.clear();
    output.depth_draws.clear();
    output.globals = GpuShadowGlobals {
        atlas_resolution: atlas_config.resolution,
        ..GpuShadowGlobals::default()
    };

    let mut diagnostics = ShadowProviderDiagnostics::default();
    let camera = view.map(|view| camera_from_view(view, settings.max_distance));
    let cascade_count = settings.cascade_count.clamp(1, MAX_CASCADE_COUNT as u32) as usize;
    let texel_uv_size = atlas_config.texel_uv_size();

    let mut directionals = Vec::new();
    for (light_index, light) in lights.directionals.iter().copied().enumerate() {
        let light_index = light_index as u32;
        if directionals.len() >= MAX_SHADOW_DIRECTIONALS {
            diagnostics
                .rejections
                .push(ShadowProviderRejection::Capacity {
                    kind: ShadowProviderLightKind::Directional,
                    light_index,
                });
            continue;
        }
        let Some(camera) = camera else {
            diagnostics
                .rejections
                .push(ShadowProviderRejection::MissingCamera { light_index });
            continue;
        };
        let Some(direction_to_light) = normalized_direction(light.direction_to_light) else {
            diagnostics
                .rejections
                .push(ShadowProviderRejection::InvalidDirection {
                    kind: ShadowProviderLightKind::Directional,
                    light_index,
                });
            continue;
        };
        let direction = [
            -direction_to_light[0],
            -direction_to_light[1],
            -direction_to_light[2],
        ];
        let splits = compute_cascade_splits(
            camera.near,
            camera.far,
            cascade_count,
            settings.split_lambda,
        );
        let matrices = compute_cascade_matrices(
            &camera.inverse_view_projection.to_cols_array(),
            direction,
            camera.near,
            camera.far,
            &splits,
            atlas_config.resolution,
        );
        directionals.push(DirectionalCandidate {
            light_index,
            matrices,
            splits,
            importance: f32::INFINITY,
        });
    }

    let mut points = Vec::new();
    let mut spots = Vec::new();
    for (light_index, light) in lights.punctuals.iter().copied().enumerate() {
        let light_index = light_index as u32;
        if light.spot_scale.abs() <= 1.0e-5 {
            if points.len() >= MAX_SHADOW_POINTS {
                diagnostics
                    .rejections
                    .push(ShadowProviderRejection::Capacity {
                        kind: ShadowProviderLightKind::Point,
                        light_index,
                    });
                continue;
            }
            match point_candidate(light_index, light) {
                Ok(candidate) => points.push(candidate),
                Err(reason) => diagnostics.rejections.push(reason),
            }
        } else {
            if spots.len() >= MAX_SHADOW_SPOTS {
                diagnostics
                    .rejections
                    .push(ShadowProviderRejection::Capacity {
                        kind: ShadowProviderLightKind::Spot,
                        light_index,
                    });
                continue;
            }
            match spot_candidate(light_index, light, atlas_config.resolution, settings) {
                Ok(candidate) => spots.push(candidate),
                Err(reason) => diagnostics.rejections.push(reason),
            }
        }
    }

    let mut requests = Vec::with_capacity(directionals.len() + points.len() + spots.len());
    requests.extend(directionals.iter().map(|candidate| ShadowRequest {
        light_id: ShadowAllocationId::directional(candidate.light_index).raw(),
        kind: ShadowKind::Directional {
            cascades: candidate.splits.count as u32,
        },
        importance: candidate.importance,
    }));
    requests.extend(points.iter().map(|candidate| ShadowRequest {
        light_id: ShadowAllocationId::point(candidate.light_index).raw(),
        kind: ShadowKind::Point,
        importance: candidate.importance,
    }));
    requests.extend(spots.iter().map(|candidate| ShadowRequest {
        light_id: ShadowAllocationId::spot(candidate.light_index).raw(),
        kind: ShadowKind::Spot,
        importance: candidate.importance,
    }));

    let allocation = allocate_shadow_atlas(
        AtlasConfig::new(atlas_config.max_layers, atlas_config.resolution),
        &requests,
    );
    for dropped in &allocation.dropped {
        let (kind, light_index, required_layers) = if *dropped >= SPOT_REQUEST_ID_BASE {
            (
                ShadowProviderLightKind::Spot,
                dropped - SPOT_REQUEST_ID_BASE,
                1,
            )
        } else if *dropped >= POINT_REQUEST_ID_BASE {
            (
                ShadowProviderLightKind::Point,
                dropped - POINT_REQUEST_ID_BASE,
                6,
            )
        } else {
            let required = directionals
                .iter()
                .find(|candidate| candidate.light_index == *dropped)
                .map_or(1, |candidate| candidate.splits.count as u32);
            (ShadowProviderLightKind::Directional, *dropped, required)
        };
        diagnostics
            .rejections
            .push(ShadowProviderRejection::AtlasCapacity {
                kind,
                light_index,
                required_layers,
            });
    }

    let mut depth_allocation = allocation.clone();
    depth_allocation.slots.retain(|slot| {
        let allocation_id = ShadowAllocationId::from_raw(slot.light_id);
        let present = match slot.kind {
            ShadowKind::Directional { .. } => directionals
                .iter()
                .any(|candidate| candidate.light_index == allocation_id.raw()),
            ShadowKind::Point => points
                .iter()
                .any(|candidate| ShadowAllocationId::point(candidate.light_index) == allocation_id),
            ShadowKind::Spot => spots
                .iter()
                .any(|candidate| ShadowAllocationId::spot(candidate.light_index) == allocation_id),
        };
        if !present {
            diagnostics
                .rejections
                .push(ShadowProviderRejection::MissingSourceCandidate {
                    kind: match slot.kind {
                        ShadowKind::Directional { .. } => ShadowProviderLightKind::Directional,
                        ShadowKind::Point => ShadowProviderLightKind::Point,
                        ShadowKind::Spot => ShadowProviderLightKind::Spot,
                    },
                    allocation_id: allocation_id.raw(),
                });
        }
        present
    });

    for slot in &allocation.slots {
        let allocation_id = ShadowAllocationId::from_raw(slot.light_id);
        match slot.kind {
            ShadowKind::Directional { .. } => {
                let Some(candidate) = directionals
                    .iter()
                    .find(|candidate| candidate.light_index == allocation_id.raw())
                else {
                    continue;
                };
                output.directionals.push(
                    GpuDirectionalShadow::from_reference(
                        &candidate.matrices,
                        &candidate.splits,
                        &settings.directional,
                        texel_uv_size,
                        slot.base_layer,
                        candidate.light_index,
                    )
                    .with_allocation_id(allocation_id),
                );
            }
            ShadowKind::Point => {
                let Some(candidate) = points.iter().find(|candidate| {
                    ShadowAllocationId::point(candidate.light_index) == allocation_id
                }) else {
                    continue;
                };
                output.points.push(
                    super::abi::GpuPointShadow::from_reference(
                        candidate.position,
                        candidate.range,
                        &settings.point,
                        slot.base_layer,
                        candidate.light_index,
                    )
                    .with_allocation_id(allocation_id),
                );
            }
            ShadowKind::Spot => {
                let Some(candidate) = spots.iter().find(|candidate| {
                    ShadowAllocationId::spot(candidate.light_index) == allocation_id
                }) else {
                    continue;
                };
                output.spots.push(
                    GpuSpotShadow::from_reference(
                        candidate.view_projection,
                        &settings.spot,
                        candidate.texel_world_size,
                        texel_uv_size,
                        slot.base_layer,
                        candidate.light_index,
                    )
                    .with_allocation_id(allocation_id),
                );
            }
        }
    }

    output.globals.directional_count = output.directionals.len() as u32;
    output.globals.point_count = output.points.len() as u32;
    output.globals.spot_count = output.spots.len() as u32;
    output.depth_draws.clear();
    for slot in &depth_allocation.slots {
        let allocation_id = ShadowAllocationId::from_raw(slot.light_id);
        let geometry = match slot.kind {
            ShadowKind::Directional { .. } => directionals
                .iter()
                .find(|candidate| candidate.light_index == allocation_id.raw())
                .map(|candidate| ShadowViewGeometry::Directional {
                    cascades: candidate.matrices,
                }),
            ShadowKind::Point => points
                .iter()
                .find(|candidate| ShadowAllocationId::point(candidate.light_index) == allocation_id)
                .map(|candidate| ShadowViewGeometry::Point {
                    position: candidate.position,
                    near: 0.05,
                    far: candidate.range,
                }),
            ShadowKind::Spot => spots
                .iter()
                .find(|candidate| ShadowAllocationId::spot(candidate.light_index) == allocation_id)
                .map(|candidate| ShadowViewGeometry::Spot {
                    view_projection: candidate.view_projection,
                }),
        };
        let Some(geometry) = geometry else {
            continue;
        };
        let single = prism_render_shading::AtlasAllocation {
            slots: vec![*slot],
            dropped: Vec::new(),
            used_layers: slot.layer_count,
            resolution: allocation.resolution,
        };
        output.depth_draws.extend(
            plan_shadow_depth_draws(&single, |_| geometry)
                .into_iter()
                .map(|draw| ShadowDepthDraw::new(allocation_id, draw)),
        );
    }

    diagnostics.admitted_directionals = output.directionals.len() as u32;
    diagnostics.admitted_points = output.points.len() as u32;
    diagnostics.admitted_spots = output.spots.len() as u32;
    diagnostics.used_atlas_layers = allocation.used_layers;
    diagnostics
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene_lighting::{GpuDirectionalLight, GpuPunctualLight};
    use bevy_render::sync_world::MainEntity;

    fn view() -> ExtractedView {
        ExtractedView {
            retained_view_entity: bevy_render::view::RetainedViewEntity::new(
                MainEntity::from(bevy_ecs::entity::Entity::from_raw_u32(1).unwrap()),
                None,
                0,
            ),
            clip_from_view: Mat4::perspective_rh(1.0, 1.6, 0.1, 200.0),
            world_from_view: bevy_transform::components::GlobalTransform::IDENTITY,
            clip_from_world: None,
            target_format: bevy_render::render_resource::TextureFormat::Rgba16Float,
            viewport: bevy_math::UVec4::new(0, 0, 1280, 720),
            color_grading: Default::default(),
            invert_culling: false,
        }
    }

    #[test]
    fn provider_emits_directional_and_spot_records_and_depth_draws() {
        let mut lights = SceneLightInputs::default();
        lights.directionals.push(GpuDirectionalLight {
            direction_to_light: [0.0, 1.0, 0.0],
            illuminance: [10.0; 3],
            ..Default::default()
        });
        lights.punctuals.push(GpuPunctualLight {
            position: [0.0, 2.0, 0.0],
            range: 20.0,
            intensity: [20.0; 3],
            direction: [0.0, -1.0, 0.0],
            spot_scale: 4.0,
            spot_offset: -3.0,
            ..Default::default()
        });
        let mut output = ExtractedShadows::default();
        let diagnostics = produce_shadow_frame(
            &lights,
            Some(&view()),
            PrismShadowSettings::default(),
            ShadowAtlasConfig::new(8, 512),
            &mut output,
        );
        assert_eq!(diagnostics.admitted_directionals, 1);
        assert_eq!(diagnostics.admitted_spots, 1);
        assert_eq!(output.directionals.len(), 1);
        assert_eq!(output.spots.len(), 1);
        assert_eq!(output.depth_draws.len(), 5);
        assert!(output
            .depth_draws
            .iter()
            .any(|draw| draw.draw.view.mode == prism_render_shading::ShadowDepthMode::Ndc));
        assert_eq!(
            output.directionals[0].allocation_id(),
            Some(ShadowAllocationId::directional(0))
        );
        assert_eq!(
            output.spots[0].allocation_id(),
            Some(ShadowAllocationId::spot(0))
        );
        assert!(output
            .depth_draws
            .iter()
            .all(|draw| draw.allocation_id == ShadowAllocationId::from_raw(draw.draw.light_id)));
    }

    #[test]
    fn rejected_directional_does_not_shift_later_allocation_identity() {
        let mut lights = SceneLightInputs::default();
        lights.directionals.push(GpuDirectionalLight {
            direction_to_light: [0.0; 3],
            ..Default::default()
        });
        lights.directionals.push(GpuDirectionalLight {
            direction_to_light: [0.0, 1.0, 0.0],
            ..Default::default()
        });
        let mut output = ExtractedShadows::default();
        let diagnostics = produce_shadow_frame(
            &lights,
            Some(&view()),
            PrismShadowSettings::default(),
            ShadowAtlasConfig::new(8, 512),
            &mut output,
        );
        assert!(diagnostics.rejections.iter().any(|rejection| matches!(
            rejection,
            ShadowProviderRejection::InvalidDirection { light_index: 0, .. }
        )));
        assert_eq!(output.directionals.len(), 1);
        assert_eq!(output.directionals[0].light_index, 1);
        assert_eq!(
            output.directionals[0].allocation_id(),
            Some(ShadowAllocationId::directional(1))
        );
        assert_eq!(
            output.depth_draws[0].allocation_id,
            ShadowAllocationId::directional(1)
        );
    }

    #[test]
    fn provider_reports_atlas_rejection_without_corrupting_admitted_records() {
        let mut lights = SceneLightInputs::default();
        lights.directionals.push(GpuDirectionalLight::default());
        lights
            .punctuals
            .extend((0..2).map(|index| GpuPunctualLight {
                position: [index as f32, 1.0, 0.0],
                range: 10.0,
                intensity: [100.0 - index as f32; 3],
                ..Default::default()
            }));
        let mut output = ExtractedShadows::default();
        let diagnostics = produce_shadow_frame(
            &lights,
            Some(&view()),
            PrismShadowSettings::default(),
            ShadowAtlasConfig::new(4, 256),
            &mut output,
        );
        assert_eq!(output.directionals.len(), 1);
        assert!(diagnostics.rejections.iter().any(|rejection| matches!(
            rejection,
            ShadowProviderRejection::AtlasCapacity {
                kind: ShadowProviderLightKind::Point,
                ..
            }
        )));
        assert_eq!(diagnostics.admitted_directionals, 1);
    }

    #[test]
    fn provider_rejects_invalid_spot_as_structured_fallback() {
        let mut lights = SceneLightInputs::default();
        lights.punctuals.push(GpuPunctualLight {
            range: 10.0,
            direction: [0.0; 3],
            spot_scale: 2.0,
            spot_offset: -1.0,
            ..Default::default()
        });
        let mut output = ExtractedShadows::default();
        let diagnostics = produce_shadow_frame(
            &lights,
            Some(&view()),
            PrismShadowSettings::default(),
            ShadowAtlasConfig::new(8, 256),
            &mut output,
        );
        assert!(output.spots.is_empty());
        assert!(diagnostics.rejections.iter().any(|rejection| matches!(
            rejection,
            ShadowProviderRejection::InvalidDirection {
                kind: ShadowProviderLightKind::Spot,
                light_index: 0
            }
        )));
    }
}
