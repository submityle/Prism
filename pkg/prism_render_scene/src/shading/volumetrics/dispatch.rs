//! `Core3d` scheduling-system producer of the four typed SceneFabric passes for
//! every view: scatter, integrate, apply, and fog copy-back to scene colour.
//! The frozen pass access declarations and graph compiler own ordering and
//! resource hazards; this system supplies live textures, templates, dispatches,
//! and the copy recorder.
//!
//! Every entry bounds-checks its invocations, so a partially-filled edge
//! workgroup is safe. Gated on [`PrismVolumetricsSettings::enabled`]; the
//! per-view components only exist on views the prepare/bind-group steps ran, so
//! a disabled frame records nothing. All work also skips when the view lacks the
//! SSR depth and visibility scene-colour inputs required by the apply pass.

use crate::{
    fabric_frame::RenderFabricFrame,
    fabric_runtime::{
        SceneFabricAccess, SceneFabricCoordinatorInput, SceneFabricCoordinatorInputError,
        SceneFabricDispatch, SceneFabricPass, SceneFabricPushConstants, SceneFabricRequest,
        SceneFabricResource, SceneFabricTextureCopy,
    },
};
use bevy_ecs::prelude::*;
use bevy_log::error;
use bevy_render::{
    render_resource::{BindGroup, ComputePipeline, PipelineCache, Texture, TextureView},
    renderer::ViewQuery,
};
use prism_render_architecture::render_fabric::{
    builtin_resource_templates, PassKey, ResourceKey, ResourceLayout, ResourceTemplate,
    TextureDimension, TextureFormat, TextureUsages, VOLUME_APPLY_PASS, VOLUME_COPY_BACK_PASS,
    VOLUME_EXTINCTION_RESOURCE, VOLUME_FOG_APPLIED_RESOURCE, VOLUME_INTEGRATED_SCATTERING_RESOURCE,
    VOLUME_INTEGRATED_TRANSMITTANCE_RESOURCE, VOLUME_INTEGRATE_PASS, VOLUME_SCATTERING_RESOURCE,
    VOLUME_SCATTER_PASS, VOLUME_SCENE_COLOR_RESOURCE, VOLUME_SCENE_DEPTH_RESOURCE,
};
use prism_render_driver::{Extent3d, TextureState};
use thiserror::Error;

use super::super::resources::{ViewVisibilityBuffer, SCENE_COLOR_FORMAT};
use super::super::ssr::ViewSsrTextures;
use super::abi::{
    VOLUMETRICS_APPLY_WORKGROUP_SIZE, VOLUMETRICS_INTEGRATE_WORKGROUP_SIZE,
    VOLUMETRICS_SCATTER_WORKGROUP_SIZE,
};
use super::bind_groups::ViewVolumetricsBindGroups;
use super::pipeline::{VolumetricsPipeline, VOLUMETRICS_FROXEL_FORMAT};
use super::resources::ViewVolumetrics;
use super::settings::PrismVolumetricsSettings;

const VOLUMETRICS_ACTIVE_PASSES: &[PassKey] = &[
    VOLUME_SCATTER_PASS,
    VOLUME_INTEGRATE_PASS,
    VOLUME_APPLY_PASS,
    VOLUME_COPY_BACK_PASS,
];

const VOLUMETRICS_RESOURCE_KEYS: &[ResourceKey] = &[
    VOLUME_SCATTERING_RESOURCE,
    VOLUME_EXTINCTION_RESOURCE,
    VOLUME_INTEGRATED_SCATTERING_RESOURCE,
    VOLUME_INTEGRATED_TRANSMITTANCE_RESOURCE,
    VOLUME_FOG_APPLIED_RESOURCE,
    VOLUME_SCENE_DEPTH_RESOURCE,
    VOLUME_SCENE_COLOR_RESOURCE,
];

/// Result of admitting one real volumetrics request to the shared coordinator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum VolumetricsBatchAppendResult {
    Disabled,
    Appended {
        pass_count: usize,
        resource_count: usize,
    },
}

/// Admission errors from the volumetrics batch boundary.
///
/// These errors deliberately occur before the coordinator input is mutated,
/// except for the coordinator's own transactional `push_request` operation.
#[derive(Debug, Error, PartialEq, Eq)]
pub(crate) enum VolumetricsBatchAppendError {
    #[error("volumetrics scatter/integrate pipeline is unavailable")]
    PipelineUnavailable,
    #[error("volumetrics froxel grid has a zero dimension")]
    InvalidGrid,
    #[error("volumetrics requires a non-zero viewport, scene color, and scene depth")]
    MissingSceneInputs,
    #[error("volumetrics producer template {key:?} conflicts with an existing template")]
    TemplateConflict { key: ResourceKey },
    #[error(
        "volumetrics packet publication crossed frames without coordinator consumption: queued {queued}, incoming {incoming}"
    )]
    StalePacket { queued: u64, incoming: u64 },
    #[error(transparent)]
    CoordinatorInput(#[from] SceneFabricCoordinatorInputError),
}

/// Owned producer packet for one prepared view.
///
/// The packet owns only cloneable Bevy GPU handles and the immediate blocks;
/// cloning these handles retains the same native objects and does not allocate
/// another GPU resource. This lets the legacy scheduling hook publish work
/// without borrowing ECS components across schedules. The external
/// coordinator borrows the packet while it appends the request and therefore
/// remains the sole owner of prepare, record, submit, and completion.
pub(crate) struct VolumetricsSceneFabricPacket {
    frame: u64,
    grid: bevy_math::UVec3,
    size: bevy_math::UVec2,
    scatter_params: super::abi::GpuVolumetricsScatterParams,
    integrate_params: super::abi::GpuVolumetricsIntegrateParams,
    apply_params: super::abi::GpuVolumetricsApplyParams,
    scattering_texture: Texture,
    scattering_view: TextureView,
    extinction_texture: Texture,
    extinction_view: TextureView,
    integrated_scattering_texture: Texture,
    integrated_scattering_view: TextureView,
    integrated_transmittance_texture: Texture,
    integrated_transmittance_view: TextureView,
    fog_applied_texture: Texture,
    fog_applied_view: TextureView,
    scene_depth_texture: Texture,
    scene_depth_view: TextureView,
    scene_color_texture: Texture,
    scene_color_view: TextureView,
    scatter_group: BindGroup,
    integrate_group: BindGroup,
    apply_group: BindGroup,
    scatter_pipeline: ComputePipeline,
    integrate_pipeline: ComputePipeline,
    apply_pipeline: ComputePipeline,
}

struct VolumetricsSceneFabricPacketView<'a> {
    frame: u64,
    grid: bevy_math::UVec3,
    size: bevy_math::UVec2,
    scatter_params: super::abi::GpuVolumetricsScatterParams,
    integrate_params: super::abi::GpuVolumetricsIntegrateParams,
    apply_params: super::abi::GpuVolumetricsApplyParams,
    scattering_texture: &'a Texture,
    scattering_view: &'a TextureView,
    extinction_texture: &'a Texture,
    extinction_view: &'a TextureView,
    integrated_scattering_texture: &'a Texture,
    integrated_scattering_view: &'a TextureView,
    integrated_transmittance_texture: &'a Texture,
    integrated_transmittance_view: &'a TextureView,
    fog_applied_texture: &'a Texture,
    fog_applied_view: &'a TextureView,
    scene_depth_texture: &'a Texture,
    scene_depth_view: &'a TextureView,
    scene_color_texture: &'a Texture,
    scene_color_view: &'a TextureView,
    scatter_group: &'a BindGroup,
    integrate_group: &'a BindGroup,
    apply_group: &'a BindGroup,
    scatter_pipeline: &'a ComputePipeline,
    integrate_pipeline: &'a ComputePipeline,
    apply_pipeline: &'a ComputePipeline,
}

impl VolumetricsSceneFabricPacket {
    fn from_prepared(
        frame: u64,
        volumetrics: &ViewVolumetrics,
        groups: &ViewVolumetricsBindGroups,
        visibility: &ViewVisibilityBuffer,
        ssr: &ViewSsrTextures,
        scatter: &ComputePipeline,
        integrate: &ComputePipeline,
        apply: &ComputePipeline,
    ) -> Self {
        let prepared = VolumetricsSceneFabricPacketView::from_prepared(
            frame,
            volumetrics,
            groups,
            visibility,
            ssr,
            scatter,
            integrate,
            apply,
        );
        Self {
            frame: prepared.frame,
            grid: prepared.grid,
            size: prepared.size,
            scatter_params: prepared.scatter_params,
            integrate_params: prepared.integrate_params,
            apply_params: prepared.apply_params,
            scattering_texture: prepared.scattering_texture.clone(),
            scattering_view: prepared.scattering_view.clone(),
            extinction_texture: prepared.extinction_texture.clone(),
            extinction_view: prepared.extinction_view.clone(),
            integrated_scattering_texture: prepared.integrated_scattering_texture.clone(),
            integrated_scattering_view: prepared.integrated_scattering_view.clone(),
            integrated_transmittance_texture: prepared.integrated_transmittance_texture.clone(),
            integrated_transmittance_view: prepared.integrated_transmittance_view.clone(),
            fog_applied_texture: prepared.fog_applied_texture.clone(),
            fog_applied_view: prepared.fog_applied_view.clone(),
            scene_depth_texture: prepared.scene_depth_texture.clone(),
            scene_depth_view: prepared.scene_depth_view.clone(),
            scene_color_texture: prepared.scene_color_texture.clone(),
            scene_color_view: prepared.scene_color_view.clone(),
            scatter_group: prepared.scatter_group.clone(),
            integrate_group: prepared.integrate_group.clone(),
            apply_group: prepared.apply_group.clone(),
            scatter_pipeline: prepared.scatter_pipeline.clone(),
            integrate_pipeline: prepared.integrate_pipeline.clone(),
            apply_pipeline: prepared.apply_pipeline.clone(),
        }
    }

    /// Appends this packet's four real passes to the caller-owned frame input.
    /// The caller must subsequently let the shared coordinator prepare, record,
    /// submit, and observe completion for the complete frame.
    pub(crate) fn append<'a, 'lease>(
        &'a self,
        input: &mut SceneFabricCoordinatorInput<'a, 'lease>,
        producer_templates: &mut Vec<ResourceTemplate>,
    ) -> Result<VolumetricsBatchAppendResult, VolumetricsBatchAppendError> {
        append_packet_view(
            input,
            producer_templates,
            VolumetricsSceneFabricPacketView::from_owned(self),
        )
    }

    pub(crate) const fn frame(&self) -> u64 {
        self.frame
    }
}

impl<'a> VolumetricsSceneFabricPacketView<'a> {
    fn from_owned(packet: &'a VolumetricsSceneFabricPacket) -> Self {
        Self {
            frame: packet.frame,
            grid: packet.grid,
            size: packet.size,
            scatter_params: packet.scatter_params,
            integrate_params: packet.integrate_params,
            apply_params: packet.apply_params,
            scattering_texture: &packet.scattering_texture,
            scattering_view: &packet.scattering_view,
            extinction_texture: &packet.extinction_texture,
            extinction_view: &packet.extinction_view,
            integrated_scattering_texture: &packet.integrated_scattering_texture,
            integrated_scattering_view: &packet.integrated_scattering_view,
            integrated_transmittance_texture: &packet.integrated_transmittance_texture,
            integrated_transmittance_view: &packet.integrated_transmittance_view,
            fog_applied_texture: &packet.fog_applied_texture,
            fog_applied_view: &packet.fog_applied_view,
            scene_depth_texture: &packet.scene_depth_texture,
            scene_depth_view: &packet.scene_depth_view,
            scene_color_texture: &packet.scene_color_texture,
            scene_color_view: &packet.scene_color_view,
            scatter_group: &packet.scatter_group,
            integrate_group: &packet.integrate_group,
            apply_group: &packet.apply_group,
            scatter_pipeline: &packet.scatter_pipeline,
            integrate_pipeline: &packet.integrate_pipeline,
            apply_pipeline: &packet.apply_pipeline,
        }
    }

    fn from_prepared(
        frame: u64,
        volumetrics: &'a ViewVolumetrics,
        groups: &'a ViewVolumetricsBindGroups,
        visibility: &'a ViewVisibilityBuffer,
        ssr: &'a ViewSsrTextures,
        scatter: &'a ComputePipeline,
        integrate: &'a ComputePipeline,
        apply: &'a ComputePipeline,
    ) -> Self {
        Self {
            frame,
            grid: volumetrics.grid,
            size: volumetrics.size,
            scatter_params: volumetrics.scatter_params,
            integrate_params: volumetrics.integrate_params,
            apply_params: volumetrics.apply_params,
            scattering_texture: volumetrics.scattering_texture(),
            scattering_view: volumetrics.scattering_view(),
            extinction_texture: volumetrics.extinction_texture(),
            extinction_view: volumetrics.extinction_view(),
            integrated_scattering_texture: volumetrics.integrated_scattering_texture(),
            integrated_scattering_view: volumetrics.integrated_scattering_view(),
            integrated_transmittance_texture: volumetrics.integrated_transmittance_texture(),
            integrated_transmittance_view: volumetrics.integrated_transmittance_view(),
            fog_applied_texture: volumetrics.fog_applied_texture(),
            fog_applied_view: volumetrics.fog_applied_view(),
            scene_depth_texture: ssr.scene_depth_texture(),
            scene_depth_view: ssr.scene_depth_sampled(),
            scene_color_texture: visibility.scene_color_texture(),
            scene_color_view: visibility.scene_color_view(),
            scatter_group: groups.scatter(),
            integrate_group: groups.integrate(),
            apply_group: groups.apply().expect("validated volumetrics apply group"),
            scatter_pipeline: scatter,
            integrate_pipeline: integrate,
            apply_pipeline: apply,
        }
    }
}

fn append_packet_view<'a, 'lease>(
    input: &mut SceneFabricCoordinatorInput<'a, 'lease>,
    producer_templates: &mut Vec<ResourceTemplate>,
    packet: VolumetricsSceneFabricPacketView<'a>,
) -> Result<VolumetricsBatchAppendResult, VolumetricsBatchAppendError> {
    let (request, templates) = build_volumetrics_request(packet);
    validate_template_append(producer_templates, &templates)?;
    let pass_count = request.active_passes.len();
    let resource_count = request.resources.len();
    input.push_request(request)?;
    producer_templates.extend(templates);
    Ok(VolumetricsBatchAppendResult::Appended {
        pass_count,
        resource_count,
    })
}

/// Packets published by the render-world producer and consumed by the shared
/// coordinator. A stale packet is never silently discarded: the coordinator
/// must take the exact frame it is about to aggregate.
#[derive(Resource, Default)]
pub(crate) struct VolumetricsSceneFabricPackets {
    frame: Option<u64>,
    packets: Vec<VolumetricsSceneFabricPacket>,
}

impl VolumetricsSceneFabricPackets {
    fn push(
        &mut self,
        packet: VolumetricsSceneFabricPacket,
    ) -> Result<(), VolumetricsBatchAppendError> {
        validate_packet_frame(self.frame, !self.packets.is_empty(), packet.frame())?;
        self.frame = Some(packet.frame());
        self.packets.push(packet);
        Ok(())
    }

    /// Takes all packets for one frame. A different frame yields no packet and
    /// is reported by the caller as a missing producer publication.
    pub(crate) fn take_for_frame(
        &mut self,
        frame: u64,
    ) -> Option<Vec<VolumetricsSceneFabricPacket>> {
        if self.frame != Some(frame) {
            return None;
        }
        self.frame = None;
        Some(core::mem::take(&mut self.packets))
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.packets.len()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct VolumetricsWorkgroups {
    scatter: [u32; 3],
    integrate: [u32; 3],
    apply: [u32; 3],
}

fn volumetrics_workgroups(grid: [u32; 3], size: [u32; 2]) -> VolumetricsWorkgroups {
    VolumetricsWorkgroups {
        scatter: [
            grid[0].div_ceil(VOLUMETRICS_SCATTER_WORKGROUP_SIZE),
            grid[1].div_ceil(VOLUMETRICS_SCATTER_WORKGROUP_SIZE),
            grid[2].div_ceil(VOLUMETRICS_SCATTER_WORKGROUP_SIZE),
        ],
        integrate: [
            grid[0].div_ceil(VOLUMETRICS_INTEGRATE_WORKGROUP_SIZE),
            grid[1].div_ceil(VOLUMETRICS_INTEGRATE_WORKGROUP_SIZE),
            1,
        ],
        apply: [
            size[0].div_ceil(VOLUMETRICS_APPLY_WORKGROUP_SIZE),
            size[1].div_ceil(VOLUMETRICS_APPLY_WORKGROUP_SIZE),
            1,
        ],
    }
}

/// Builds the complete real volumetrics request consumed by the shared
/// SceneFabric coordinator.
///
/// The request owns its vectors, while every native handle remains borrowed
/// from the caller. This avoids a self-referential adapter and makes the
/// coordinator's completion boundary the only place that can outlive the
/// Bevy system borrow.
fn build_volumetrics_request<'a, 'lease>(
    packet: VolumetricsSceneFabricPacketView<'a>,
) -> (SceneFabricRequest<'a, 'lease>, Vec<ResourceTemplate>) {
    let frame = packet.frame;
    let grid = packet.grid;
    let size = packet.size;
    let extent = Extent3d::new_2d(size.x, size.y);
    let mut resources = Vec::with_capacity(VOLUMETRICS_RESOURCE_KEYS.len());
    let mut templates = Vec::with_capacity(VOLUMETRICS_RESOURCE_KEYS.len());
    macro_rules! add_texture {
        ($($args:expr),+ $(,)?) => {{
            let (resource, template) = texture_resource($($args),+);
            resources.push(resource);
            templates.push(template);
        }};
    }
    add_texture!(
        VOLUME_SCATTERING_RESOURCE,
        frame,
        packet.scattering_texture,
        packet.scattering_view,
        [grid.x, grid.y, grid.z],
        bevy_render::render_resource::TextureDimension::D3,
        VOLUMETRICS_FROXEL_FORMAT,
        bevy_render::render_resource::TextureUsages::STORAGE_BINDING
            | bevy_render::render_resource::TextureUsages::TEXTURE_BINDING,
    );
    add_texture!(
        VOLUME_EXTINCTION_RESOURCE,
        frame,
        packet.extinction_texture,
        packet.extinction_view,
        [grid.x, grid.y, grid.z],
        bevy_render::render_resource::TextureDimension::D3,
        VOLUMETRICS_FROXEL_FORMAT,
        bevy_render::render_resource::TextureUsages::STORAGE_BINDING
            | bevy_render::render_resource::TextureUsages::TEXTURE_BINDING,
    );
    add_texture!(
        VOLUME_INTEGRATED_SCATTERING_RESOURCE,
        frame,
        packet.integrated_scattering_texture,
        packet.integrated_scattering_view,
        [grid.x, grid.y, grid.z],
        bevy_render::render_resource::TextureDimension::D3,
        VOLUMETRICS_FROXEL_FORMAT,
        bevy_render::render_resource::TextureUsages::STORAGE_BINDING
            | bevy_render::render_resource::TextureUsages::TEXTURE_BINDING,
    );
    add_texture!(
        VOLUME_INTEGRATED_TRANSMITTANCE_RESOURCE,
        frame,
        packet.integrated_transmittance_texture,
        packet.integrated_transmittance_view,
        [grid.x, grid.y, grid.z],
        bevy_render::render_resource::TextureDimension::D3,
        VOLUMETRICS_FROXEL_FORMAT,
        bevy_render::render_resource::TextureUsages::STORAGE_BINDING
            | bevy_render::render_resource::TextureUsages::TEXTURE_BINDING,
    );
    add_texture!(
        VOLUME_FOG_APPLIED_RESOURCE,
        frame,
        packet.fog_applied_texture,
        packet.fog_applied_view,
        [size.x, size.y, 1],
        bevy_render::render_resource::TextureDimension::D2,
        SCENE_COLOR_FORMAT,
        bevy_render::render_resource::TextureUsages::STORAGE_BINDING
            | bevy_render::render_resource::TextureUsages::COPY_SRC,
    );
    add_texture!(
        VOLUME_SCENE_DEPTH_RESOURCE,
        frame,
        packet.scene_depth_texture,
        packet.scene_depth_view,
        [size.x, size.y, 1],
        bevy_render::render_resource::TextureDimension::D2,
        bevy_render::render_resource::TextureFormat::R32Float,
        bevy_render::render_resource::TextureUsages::TEXTURE_BINDING
            | bevy_render::render_resource::TextureUsages::STORAGE_BINDING
            | bevy_render::render_resource::TextureUsages::COPY_SRC,
    );
    let (mut scene_color_resource, scene_color_template) = texture_resource(
        VOLUME_SCENE_COLOR_RESOURCE,
        frame,
        packet.scene_color_texture,
        packet.scene_color_view,
        [size.x, size.y, 1],
        bevy_render::render_resource::TextureDimension::D2,
        SCENE_COLOR_FORMAT,
        bevy_render::render_resource::TextureUsages::STORAGE_BINDING
            | bevy_render::render_resource::TextureUsages::TEXTURE_BINDING
            | bevy_render::render_resource::TextureUsages::COPY_DST,
    );
    if let SceneFabricResource::Texture {
        entry_state,
        exit_state,
        ..
    } = &mut scene_color_resource
    {
        *entry_state = TextureState::initial();
        *exit_state = TextureState::initial();
    }
    resources.push(scene_color_resource);
    templates.push(scene_color_template);

    let access = |ordinal| SceneFabricAccess {
        ordinal,
        identity: None,
    };
    let workgroups = volumetrics_workgroups([grid.x, grid.y, grid.z], [size.x, size.y]);
    let request = SceneFabricRequest {
        frame,
        extent,
        items: &[],
        active_passes: VOLUMETRICS_ACTIVE_PASSES,
        fulfilled_dependencies: &[],
        resources,
        recorders: vec![
            SceneFabricPass::Compute {
                pass: VOLUME_SCATTER_PASS,
                dispatches: vec![SceneFabricDispatch {
                    pipeline: packet.scatter_pipeline,
                    bind_group: packet.scatter_group,
                    bind_group_index: 0,
                    workgroups: workgroups.scatter,
                    push_constants: Some(SceneFabricPushConstants {
                        offset: 0,
                        data: bytemuck::bytes_of(&packet.scatter_params).to_vec(),
                    }),
                }],
            },
            SceneFabricPass::Compute {
                pass: VOLUME_INTEGRATE_PASS,
                dispatches: vec![SceneFabricDispatch {
                    pipeline: packet.integrate_pipeline,
                    bind_group: packet.integrate_group,
                    bind_group_index: 0,
                    workgroups: workgroups.integrate,
                    push_constants: Some(SceneFabricPushConstants {
                        offset: 0,
                        data: bytemuck::bytes_of(&packet.integrate_params).to_vec(),
                    }),
                }],
            },
            SceneFabricPass::Compute {
                pass: VOLUME_APPLY_PASS,
                dispatches: vec![SceneFabricDispatch {
                    pipeline: packet.apply_pipeline,
                    bind_group: packet.apply_group,
                    bind_group_index: 0,
                    workgroups: workgroups.apply,
                    push_constants: Some(SceneFabricPushConstants {
                        offset: 0,
                        data: bytemuck::bytes_of(&packet.apply_params).to_vec(),
                    }),
                }],
            },
            SceneFabricPass::Transfer {
                pass: VOLUME_COPY_BACK_PASS,
                texture_copies: vec![SceneFabricTextureCopy {
                    source: access(0),
                    source_mip_level: 0,
                    source_origin: [0, 0, 0],
                    destination: access(1),
                    destination_mip_level: 0,
                    destination_origin: [0, 0, 0],
                    extent,
                }],
            },
        ],
    };
    (request, templates)
}

fn texture_resource<'a, 'lease>(
    key: ResourceKey,
    frame: u64,
    texture: &'a Texture,
    view: &'a TextureView,
    extent: [u32; 3],
    dimension: bevy_render::render_resource::TextureDimension,
    format: bevy_render::render_resource::TextureFormat,
    usage: bevy_render::render_resource::TextureUsages,
) -> (SceneFabricResource<'a, 'lease>, ResourceTemplate) {
    let mut template = builtin_resource_templates()
        .iter()
        .find(|template| template.key == key)
        .copied()
        .expect("Volumetrics resource is part of the frozen catalog");
    template.layout = ResourceLayout::Texture {
        extent,
        dimension: match dimension {
            bevy_render::render_resource::TextureDimension::D1 => TextureDimension::D1,
            bevy_render::render_resource::TextureDimension::D2 => TextureDimension::D2,
            bevy_render::render_resource::TextureDimension::D3 => TextureDimension::D3,
        },
        format: match format {
            bevy_render::render_resource::TextureFormat::Rgba16Float => TextureFormat::Rgba16Float,
            bevy_render::render_resource::TextureFormat::R32Float => TextureFormat::R32Float,
            _ => unreachable!("catalogued Volumetrics texture format mapping"),
        },
        mip_levels: 1,
        samples: 1,
        usage: {
            let mut mapped = TextureUsages::from_bits_truncate(0);
            if usage.contains(bevy_render::render_resource::TextureUsages::TEXTURE_BINDING) {
                mapped |= TextureUsages::TEXTURE_BINDING;
            }
            if usage.contains(bevy_render::render_resource::TextureUsages::STORAGE_BINDING) {
                mapped |= TextureUsages::STORAGE_BINDING;
            }
            if usage.contains(bevy_render::render_resource::TextureUsages::COPY_SRC) {
                mapped |= TextureUsages::COPY_SRC;
            }
            if usage.contains(bevy_render::render_resource::TextureUsages::COPY_DST) {
                mapped |= TextureUsages::COPY_DST;
            }
            mapped
        },
    };
    let resource = SceneFabricResource::Texture {
        key,
        frame,
        version: 0,
        texture,
        default_view: view,
        entry_state: TextureState::initial(),
        exit_state: TextureState::initial(),
        mip_levels: 1,
        array_layers: if dimension == bevy_render::render_resource::TextureDimension::D3 {
            1
        } else {
            extent[2]
        },
    };
    (resource, template)
}

fn validate_template_append(
    existing: &[ResourceTemplate],
    incoming: &[ResourceTemplate],
) -> Result<(), VolumetricsBatchAppendError> {
    for incoming_template in incoming {
        if let Some(existing_template) = existing
            .iter()
            .find(|candidate| candidate.key == incoming_template.key)
            && existing_template != incoming_template
        {
            return Err(VolumetricsBatchAppendError::TemplateConflict {
                key: incoming_template.key,
            });
        }
    }
    Ok(())
}

fn validate_packet_frame(
    queued_frame: Option<u64>,
    has_queued_packets: bool,
    incoming_frame: u64,
) -> Result<(), VolumetricsBatchAppendError> {
    if let Some(queued_frame) = queued_frame
        && queued_frame != incoming_frame
        && has_queued_packets
    {
        return Err(VolumetricsBatchAppendError::StalePacket {
            queued: queued_frame,
            incoming: incoming_frame,
        });
    }
    Ok(())
}

/// Appends the complete real volumetrics batch to a shared coordinator input.
///
/// This is the producer boundary for the unified plugin system. It
/// admits exactly the four catalogued passes and all seven live texture
/// imports, including the dynamic resize-dependent layouts. No empty recorder
/// or synthetic resource is accepted. Validation happens before the input or
/// template list is mutated, so a missing capability, stale view, or duplicate
/// coordinator pass leaves the caller's batch unchanged.
pub(crate) fn append_volumetrics_batch<'a, 'lease>(
    input: &mut SceneFabricCoordinatorInput<'a, 'lease>,
    producer_templates: &mut Vec<ResourceTemplate>,
    settings: &PrismVolumetricsSettings,
    frame: u64,
    volumetrics: Option<&'a ViewVolumetrics>,
    groups: Option<&'a ViewVolumetricsBindGroups>,
    visibility: Option<&'a ViewVisibilityBuffer>,
    ssr: Option<&'a ViewSsrTextures>,
    scatter: Option<&'a ComputePipeline>,
    integrate: Option<&'a ComputePipeline>,
    apply: Option<&'a ComputePipeline>,
) -> Result<VolumetricsBatchAppendResult, VolumetricsBatchAppendError> {
    if !settings.enabled {
        return Ok(VolumetricsBatchAppendResult::Disabled);
    }

    let (Some(scatter), Some(integrate)) = (scatter, integrate) else {
        return Err(VolumetricsBatchAppendError::PipelineUnavailable);
    };
    let Some(volumetrics) = volumetrics else {
        return Err(VolumetricsBatchAppendError::MissingSceneInputs);
    };
    let grid = volumetrics.grid;
    if grid.x == 0 || grid.y == 0 || grid.z == 0 {
        return Err(VolumetricsBatchAppendError::InvalidGrid);
    }
    let size = volumetrics.size;
    let (Some(visibility), Some(ssr)) = (visibility, ssr) else {
        return Err(VolumetricsBatchAppendError::MissingSceneInputs);
    };
    if size.x == 0 || size.y == 0 {
        return Err(VolumetricsBatchAppendError::MissingSceneInputs);
    }
    let (Some(groups), Some(apply)) = (groups, apply) else {
        return Err(VolumetricsBatchAppendError::MissingSceneInputs);
    };
    if groups.apply().is_none() {
        return Err(VolumetricsBatchAppendError::MissingSceneInputs);
    }

    let packet = VolumetricsSceneFabricPacketView::from_prepared(
        frame,
        volumetrics,
        groups,
        visibility,
        ssr,
        scatter,
        integrate,
        apply,
    );
    append_packet_view(input, producer_templates, packet)
}

/// Publishes one prepared view packet for the shared SceneFabric coordinator.
///
/// This system intentionally does not prepare, record, submit, or track a
/// command buffer. It remains under the old Core3d schedule only as a producer
/// boundary until the top-level coordinator consumes
/// [`VolumetricsSceneFabricPackets`]. The coordinator must call
/// [`append_volumetrics_batch`] (or [`VolumetricsSceneFabricPacket::append`])
/// and owns the complete frame lifecycle.
pub(crate) fn volumetrics_pass(
    settings: Res<PrismVolumetricsSettings>,
    view: ViewQuery<(
        &ViewVolumetrics,
        &ViewVolumetricsBindGroups,
        Option<&ViewVisibilityBuffer>,
        Option<&ViewSsrTextures>,
    )>,
    pipeline: Res<VolumetricsPipeline>,
    cache: Res<PipelineCache>,
    frame: Res<RenderFabricFrame>,
    mut commands: Commands,
    packets: Option<ResMut<VolumetricsSceneFabricPackets>>,
) {
    if !settings.enabled {
        return;
    }
    let (volumetrics, groups, visibility, ssr) = view.into_inner();

    // The scatter + integrate pipelines must be resident before either pass
    // records; the integrate pass reads what the scatter pass writes, so it is
    // pointless to run one without the other. The apply pipeline is gated
    // separately alongside its bind group + scene-colour target below.
    let (Some(scatter), Some(integrate)) = (
        cache.get_compute_pipeline(pipeline.scatter()),
        cache.get_compute_pipeline(pipeline.integrate()),
    ) else {
        error!("Volumetrics packet publication rejected: scatter/integrate pipeline unavailable");
        return;
    };

    let grid = volumetrics.grid;
    if grid.x == 0 || grid.y == 0 || grid.z == 0 {
        error!("Volumetrics packet publication rejected: froxel grid has a zero dimension");
        return;
    }
    let size = volumetrics.size;
    if size.x == 0 || size.y == 0 || visibility.is_none() || ssr.is_none() {
        error!("Volumetrics packet publication rejected: missing scene inputs");
        return;
    };
    let (Some(apply), Some(visibility), Some(ssr)) = (
        cache.get_compute_pipeline(pipeline.apply()),
        visibility,
        ssr,
    ) else {
        error!(
            "Volumetrics packet publication rejected: apply pipeline or scene input unavailable"
        );
        return;
    };
    if groups.apply().is_none() {
        error!("Volumetrics packet publication rejected: apply bind group unavailable");
        return;
    }
    let packet = VolumetricsSceneFabricPacket::from_prepared(
        frame.frame(),
        volumetrics,
        groups,
        visibility,
        ssr,
        scatter,
        integrate,
        apply,
    );
    if let Some(mut packets) = packets {
        if let Err(error) = packets.push(packet) {
            error!("Volumetrics packet publication rejected: {error}");
        }
    } else {
        commands.insert_resource(VolumetricsSceneFabricPackets {
            frame: Some(packet.frame()),
            packets: vec![packet],
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volumetrics_batch_contract_has_all_real_passes_and_resources() {
        assert_eq!(
            VOLUMETRICS_ACTIVE_PASSES,
            &[
                VOLUME_SCATTER_PASS,
                VOLUME_INTEGRATE_PASS,
                VOLUME_APPLY_PASS,
                VOLUME_COPY_BACK_PASS,
            ]
        );
        assert_eq!(VOLUMETRICS_ACTIVE_PASSES.len(), 4);
        assert!(VOLUMETRICS_ACTIVE_PASSES
            .iter()
            .enumerate()
            .all(|(index, pass)| !VOLUMETRICS_ACTIVE_PASSES[..index].contains(pass)));

        assert_eq!(VOLUMETRICS_RESOURCE_KEYS.len(), 7);
        assert!(VOLUMETRICS_RESOURCE_KEYS
            .iter()
            .enumerate()
            .all(|(index, key)| !VOLUMETRICS_RESOURCE_KEYS[..index].contains(key)));
        for key in VOLUMETRICS_RESOURCE_KEYS {
            assert!(
                builtin_resource_templates()
                    .iter()
                    .any(|template| template.key == *key),
                "volumetrics resource {key:?} must have a frozen template"
            );
        }
    }

    #[test]
    fn volumetrics_workgroups_cover_non_multiple_edges() {
        let workgroups = volumetrics_workgroups([17, 9, 33], [19, 17]);
        assert_eq!(
            workgroups,
            VolumetricsWorkgroups {
                scatter: [5, 3, 9],
                integrate: [3, 2, 1],
                apply: [3, 3, 1],
            }
        );
        assert!(workgroups
            .scatter
            .into_iter()
            .chain(workgroups.integrate)
            .chain(workgroups.apply)
            .all(|groups| groups > 0));
    }

    #[test]
    fn disabled_batch_does_not_require_native_inputs_or_mutate_coordinator() {
        let mut input = SceneFabricCoordinatorInput::new(7, Extent3d::new_2d(16, 9));
        let mut templates = Vec::new();
        let settings = PrismVolumetricsSettings {
            enabled: false,
            ..Default::default()
        };

        let result = append_volumetrics_batch(
            &mut input,
            &mut templates,
            &settings,
            7,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect("disabled volumetrics is a valid no-work result");

        assert_eq!(result, VolumetricsBatchAppendResult::Disabled);
        assert_eq!(input.pass_count(), 0);
        assert_eq!(input.resource_count(), 0);
        assert!(templates.is_empty());
    }

    #[test]
    fn template_conflicts_are_rejected_before_any_template_mutation() {
        let canonical = *builtin_resource_templates()
            .iter()
            .find(|template| template.key == VOLUME_SCATTERING_RESOURCE)
            .expect("volume scattering template");
        let mut conflicting = canonical;
        let ResourceLayout::Texture {
            mut extent,
            dimension,
            format,
            mip_levels,
            samples,
            usage,
        } = conflicting.layout
        else {
            panic!("volume scattering must be a texture template");
        };
        extent[0] += 1;
        conflicting.layout = ResourceLayout::Texture {
            extent,
            dimension,
            format,
            mip_levels,
            samples,
            usage,
        };

        let error = validate_template_append(&[canonical], &[conflicting])
            .expect_err("a changed dynamic layout must not silently replace a template");
        assert!(matches!(
            error,
            VolumetricsBatchAppendError::TemplateConflict {
                key: VOLUME_SCATTERING_RESOURCE
            }
        ));
        assert!(validate_template_append(&[canonical], &[canonical]).is_ok());
    }

    #[test]
    fn packet_frame_gate_rejects_unconsumed_cross_frame_publications() {
        let error = validate_packet_frame(Some(11), true, 12)
            .expect_err("a queued packet from another frame must be consumed first");
        assert_eq!(
            error,
            VolumetricsBatchAppendError::StalePacket {
                queued: 11,
                incoming: 12,
            }
        );
        assert!(validate_packet_frame(Some(11), false, 12).is_ok());
        assert!(validate_packet_frame(Some(11), true, 11).is_ok());
    }

    #[test]
    fn empty_packet_queue_has_no_frame_to_consume() {
        let mut packets = VolumetricsSceneFabricPackets::default();
        assert!(packets.take_for_frame(11).is_none());
        assert_eq!(packets.len(), 0);
    }
}
