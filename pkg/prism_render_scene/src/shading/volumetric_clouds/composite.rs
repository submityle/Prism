//! Fold a current, completely encoded cloud solve over the actual scene color.
//! The receipt is a host command-buffer handoff, not a GPU-completion fence.

use bevy_asset::load_embedded_asset;
use bevy_ecs::prelude::*;
use bevy_material::{
    bind_group_layout_entries::{
        binding_types::{texture_2d, texture_storage_2d},
        BindGroupLayoutEntries,
    },
    descriptor::BindGroupLayoutDescriptor,
};
use bevy_math::UVec2;
use bevy_render::{
    render_resource::{
        BindGroup, BindGroupEntries, BindGroupLayout, CachedComputePipelineId, CommandEncoder,
        CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline,
        ComputePipelineDescriptor, Extent3d, Origin3d, PipelineCache, ShaderStages,
        StorageTextureAccess, TexelCopyTextureInfo, Texture, TextureAspect, TextureSampleType,
    },
    renderer::{RenderContext, RenderDevice, ViewQuery},
    view::ExtractedView,
};

use super::{
    pipeline::VC_STORAGE_FORMAT,
    resources::{ViewVolumetricClouds, VolumetricCloudDomain, VolumetricCloudViewCache},
    settings::PrismVolumetricCloudsSettings,
};
use crate::{fabric_frame::RenderFabricFrame, shading::resources::ViewVisibilityBuffer};

#[derive(Resource)]
pub(crate) struct CloudCompositePipeline {
    pipeline: CachedComputePipelineId,
    layout: BindGroupLayout,
}

pub(super) fn composite_entries() -> BindGroupLayoutEntries<3> {
    BindGroupLayoutEntries::sequential(
        ShaderStages::COMPUTE,
        (
            texture_2d(TextureSampleType::Float { filterable: false }),
            texture_2d(TextureSampleType::Float { filterable: false }),
            texture_storage_2d(VC_STORAGE_FORMAT, StorageTextureAccess::WriteOnly),
        ),
    )
}

pub(crate) fn init_cloud_composite_pipeline(
    mut commands: Commands,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    assets: Res<bevy_asset::AssetServer>,
) {
    let entries = composite_entries();
    let layout = device.create_bind_group_layout("prism cloud scene-color fold", &entries);
    let pipeline = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("prism cloud scene-color fold".into()),
        layout: vec![BindGroupLayoutDescriptor::new(
            "prism cloud scene-color fold",
            &entries,
        )],
        shader: load_embedded_asset!(assets.as_ref(), "composite.wgsl"),
        entry_point: Some("cloud_scene_color_fold".into()),
        ..Default::default()
    });
    commands.insert_resource(CloudCompositePipeline { pipeline, layout });
}

/// Shared by production and device regression: record the fold, then copy its
/// distinct storage output into the real downstream scene-color allocation.
pub(super) fn encode_cloud_composite(
    encoder: &mut CommandEncoder,
    pipeline: &ComputePipeline,
    group: &BindGroup,
    scratch: &Texture,
    scene_color: &Texture,
    size: UVec2,
) {
    assert!(size.min_element() > 0);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("prism cloud scene-color fold"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(size.x.div_ceil(8), size.y.div_ceil(8), 1);
    }
    encoder.copy_texture_to_texture(
        TexelCopyTextureInfo {
            texture: scratch,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        TexelCopyTextureInfo {
            texture: scene_color,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
    );
}

/// Runs once for CurrentView, after surface response and before post processing.
/// Missing domain/current receipt/pipeline means no copy and no state advance.
pub(crate) fn composite_volumetric_clouds(
    settings: Res<PrismVolumetricCloudsSettings>,
    domain: Option<Res<VolumetricCloudDomain>>,
    view: ViewQuery<(&ExtractedView, &ViewVolumetricClouds, &ViewVisibilityBuffer)>,
    pipeline: Res<CloudCompositePipeline>,
    cache: Res<PipelineCache>,
    frame: Res<RenderFabricFrame>,
    mut histories: ResMut<VolumetricCloudViewCache>,
    mut ctx: RenderContext,
) {
    if !settings.enabled || domain.is_none() {
        return;
    }
    let (extracted, cloud, visibility) = view.into_inner();
    let frame = frame.frame();
    if cloud.full_size != visibility.size
        || !histories.can_composite(&extracted.retained_view_entity, cloud, frame)
    {
        return;
    }
    let Some(compute) = cache.get_compute_pipeline(pipeline.pipeline) else {
        return;
    };
    let group = ctx.render_device().create_bind_group(
        "prism cloud current-frame scene fold",
        &pipeline.layout,
        &BindGroupEntries::sequential((
            visibility.scene_color_view(),
            cloud.output_dst(),
            &cloud.composite_view,
        )),
    );
    let mut encoder = ctx
        .render_device()
        .create_command_encoder(&CommandEncoderDescriptor {
            label: Some("prism cloud current-frame composition"),
        });
    encode_cloud_composite(
        &mut encoder,
        compute,
        &group,
        &cloud.composite_texture,
        visibility.scene_color_texture(),
        cloud.full_size,
    );
    ctx.add_command_buffer(encoder.finish());
    histories.record_composited(&extracted.retained_view_entity, cloud, frame);
}
