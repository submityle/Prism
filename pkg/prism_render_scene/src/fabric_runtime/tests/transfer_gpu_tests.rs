//! End-to-end SceneFabric texture transfer and completion-gated readback.
use super::multipass_gpu::hardware_context;
use super::*;
use bevy_render::{render_resource::Texture, renderer::RenderQueue};
use prism_render_architecture::{
    render_fabric::ResourceLifetime,
    render_fabric::{
        AccessKind, CapabilitySet, DeviceFabric, FeatureCatalog, FeatureDefinition, FeatureId,
        FeatureVariant, FrozenRoots, PassTemplate, QueueClass, RenderDomain, RenderQualityTier,
        ResourceInput, ResourceScope, ResourceUse, ServiceSet, VariantId,
    },
};
use prism_render_driver::{Extent3d, TextureDimension, TextureFormat, TextureUsages};

const FEATURE: FeatureId = FeatureId(0xfa10);
const SOURCE: ResourceKey = ResourceKey::of(FEATURE, 0);
const DESTINATION: ResourceKey = ResourceKey::of(FEATURE, 1);
const PASS: PassKey = PassKey(0xfa10);
const FRAME: u64 = 31;
const WIDTH: u32 = 8;
const HEIGHT: u32 = 4;

fn table<T>(values: Vec<T>) -> &'static [T] {
    Box::leak(values.into_boxed_slice())
}

#[test]
fn real_scene_fabric_texture_transfer_copies_imported_pixels() {
    let Some((device, queue, adapter, render_device)) = hardware_context() else {
        return;
    };
    let rhi = SceneRhi::from_bevy(&adapter, &render_device, &RenderQueue::new(queue.clone()));
    let builtin = builtin_catalog().unwrap();
    let builtin_roots = builtin_roots(&builtin).unwrap();
    let mut features: Vec<_> = builtin.features().copied().collect();
    let usage = |key, access| ResourceUse {
        key,
        access,
        scope: ResourceScope::Whole,
        frame_lag: None,
        input: ResourceInput::Initial,
    };
    features.push(FeatureDefinition::subsystem(
        FEATURE,
        RenderDomain::Surface,
        ServiceSet::EMPTY,
        table(vec![FeatureVariant {
            id: VariantId(0xfa10),
            rank: 0,
            min_quality: RenderQualityTier::Low,
            required_caps: CapabilitySet::EMPTY,
            requires_services_extra: ServiceSet::EMPTY,
            shader_permutation: None,
            passes: table(vec![PassTemplate {
                id: PASS,
                queue: QueueClass::Transfer,
                depends_on: &[],
                accesses: table(vec![
                    usage(SOURCE, AccessKind::TransferRead),
                    usage(DESTINATION, AccessKind::TransferWrite),
                ]),
            }]),
        }]),
    ));
    let mut resources: Vec<_> = builtin.resources().collect();
    resources.extend([SOURCE, DESTINATION]);
    let catalog = FeatureCatalog::new(table(features), table(resources)).unwrap();
    let mut subsystems = builtin_roots.subsystems().to_vec();
    subsystems.push(FEATURE);
    let roots = FrozenRoots::from_build_profile(
        &catalog,
        table(subsystems),
        table(builtin_roots.responses().to_vec()),
    )
    .unwrap();
    let scene = SceneFabric(
        DeviceFabric::new(
            catalog,
            roots,
            CapabilitySet::WEBGPU_BASELINE,
            RenderQualityTier::High,
        )
        .unwrap(),
    );
    let layout = |key, usage| ResourceTemplate {
        key,
        lifetime: ResourceLifetime::Imported,
        alignment: 4,
        layout: ResourceLayout::Texture {
            extent: [WIDTH, HEIGHT, 1],
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage,
        },
    };
    let templates = [
        layout(SOURCE, TextureUsages::COPY_SRC | TextureUsages::COPY_DST),
        layout(
            DESTINATION,
            TextureUsages::COPY_SRC | TextureUsages::COPY_DST,
        ),
    ];
    let extent = wgpu::Extent3d {
        width: WIDTH,
        height: HEIGHT,
        depth_or_array_layers: 1,
    };
    let source = Texture::from(device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scene-fabric-transfer-source"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    }));
    let source_view = source.create_view(&Default::default());
    let destination = Texture::from(device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scene-fabric-transfer-destination"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    }));
    let destination_view = destination.create_view(&Default::default());
    let pixels: Vec<u8> = (0..HEIGHT)
        .flat_map(|y| (0..WIDTH).flat_map(move |x| [x * 19, y * 47, (x + y) * 13, 255]))
        .map(|channel| channel as u8)
        .collect();
    queue.write_texture(
        source.as_image_copy(),
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(WIDTH * 4),
            rows_per_image: Some(HEIGHT),
        },
        extent,
    );
    let runtime = prepare_with_objects(
        &scene,
        &rhi,
        SceneFabricRequest {
            frame: FRAME,
            extent: Extent3d::new_2d(WIDTH, HEIGHT),
            items: &[],
            active_passes: &[PASS],
            fulfilled_dependencies: &[],
            resources: vec![
                SceneFabricResource::Texture {
                    key: SOURCE,
                    frame: FRAME,
                    version: 0,
                    texture: &source,
                    default_view: &source_view,
                    entry_state: TextureState::copy_dst(),
                    exit_state: TextureState::copy_src(),
                    mip_levels: 1,
                    array_layers: 1,
                },
                SceneFabricResource::Texture {
                    key: DESTINATION,
                    frame: FRAME,
                    version: 0,
                    texture: &destination,
                    default_view: &destination_view,
                    entry_state: TextureState::initial(),
                    exit_state: TextureState::copy_src(),
                    mip_levels: 1,
                    array_layers: 1,
                },
            ],
            recorders: vec![SceneFabricPass::Transfer {
                pass: PASS,
                texture_copies: vec![SceneFabricTextureCopy {
                    source: SceneFabricAccess {
                        ordinal: 0,
                        identity: None,
                    },
                    source_mip_level: 0,
                    source_origin: [0, 0, 0],
                    destination: SceneFabricAccess {
                        ordinal: 1,
                        identity: None,
                    },
                    destination_mip_level: 0,
                    destination_origin: [0, 0, 0],
                    extent: Extent3d::new_2d(WIDTH, HEIGHT),
                }],
            }],
        },
        &templates,
        &[],
        Vec::new(),
    )
    .unwrap();
    runtime
        .submit_tracked(&rhi)
        .wait_for_completion(&rhi)
        .expect("SceneFabric transfer completes before readback");

    let padded_bytes_per_row = 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scene-fabric-transfer-readback"),
        size: u64::from(padded_bytes_per_row * HEIGHT),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        destination.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(HEIGHT),
            },
        },
        extent,
    );
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |result| {
        result.expect("transfer readback map");
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = readback.slice(..).get_mapped_range().unwrap();
    for y in 0..HEIGHT as usize {
        let row = &mapped[y * padded_bytes_per_row as usize
            ..y * padded_bytes_per_row as usize + WIDTH as usize * 4];
        let expected = &pixels[y * WIDTH as usize * 4..(y + 1) * WIDTH as usize * 4];
        assert_eq!(row, expected, "transferred row {y}");
    }
}
