//! Real graph capture -> asynchronous GPU pixels -> Loom layout -> compositor.
#![cfg(feature = "frame-graph-preview")]

use prism_editor_profiler::{
    capture_feature_graph, gpu_preview::*, GraphCaptureInputs, GraphCaptureLimits,
    GraphCaptureReport,
};
use prism_editor_ui::{
    FrameGraphPanelAction, FrameGraphPanelController, FrameGraphPreviewAction,
    FrameGraphPreviewController, FrameGraphPreviewError as Error, FrameGraphPreviewLimits,
    FrameGraphPreviewState as State, UiEvent,
};
use prism_render_architecture::render_fabric::*;
use prism_render_graph::capacity::GraphLimits;
use prism_render_graph::frame_graph::{AccessKind, QueueClass, ResourceLifetime};
use prism_ui::{
    layout::{AvailableSpace, Rect, Size},
    Element, Key, Ui,
};
use prism_ui_render_backend::RetainedScene;
use std::{collections::BTreeMap, sync::Arc};

fn table<T>(items: Vec<T>) -> &'static [T] {
    Box::leak(items.into_boxed_slice())
}
fn report() -> Arc<GraphCaptureReport> {
    let feature = FeatureId(993);
    let key = ResourceKey::of(feature, 0);
    let variants = table(vec![FeatureVariant {
        id: VariantId(1),
        rank: 0,
        min_quality: RenderQualityTier::Low,
        required_caps: CapabilitySet::EMPTY,
        requires_services_extra: ServiceSet::EMPTY,
        shader_permutation: None,
        passes: table(vec![PassTemplate {
            id: PassKey(1),
            queue: QueueClass::Graphics,
            depends_on: &[],
            accesses: table(vec![ResourceUse {
                key,
                access: AccessKind::ColorAttachment,
                scope: ResourceScope::Whole,
                frame_lag: None,
                input: ResourceInput::Automatic,
            }]),
        }]),
    }]);
    let catalog = FeatureCatalog::new(
        table(vec![FeatureDefinition::subsystem(
            feature,
            RenderDomain::Surface,
            ServiceSet::EMPTY,
            variants,
        )]),
        table(vec![key]),
    )
    .unwrap();
    let roots = FrozenRoots::from_build_profile(&catalog, table(vec![feature]), &[]).unwrap();
    let selected = FeatureSelection::resolve(
        &catalog,
        &roots,
        CapabilitySet::WEBGPU_BASELINE,
        RenderQualityTier::Low,
    )
    .unwrap();
    let templates = ResourceTemplates::new(
        &catalog,
        &[ResourceTemplate {
            key,
            lifetime: ResourceLifetime::Transient,
            alignment: 256,
            layout: ResourceLayout::Texture {
                extent: [4, 2, 2],
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                mip_levels: 2,
                samples: 1,
                usage: TextureUsages::COPY_SRC
                    | TextureUsages::COPY_DST
                    | TextureUsages::RENDER_ATTACHMENT,
            },
        }],
    )
    .unwrap();
    let graph = templates
        .compile(&selected, 73, &[], &[], GraphLimits::default())
        .unwrap();
    Arc::new(
        capture_feature_graph(
            &graph,
            GraphCaptureInputs::default(),
            GraphCaptureLimits::default(),
        )
        .unwrap(),
    )
}
fn binding(report: &Arc<GraphCaptureReport>) -> TexturePreviewBinding {
    TexturePreviewBinding::new(report.clone(), 0, 0).unwrap()
}
fn collect_keys(e: &Element, keys: &mut Vec<Option<String>>) {
    keys.push(match e.explicit_key() {
        Some(Key::Str(key)) => Some(key.clone()),
        _ => None,
    });
    for child in e.child_elements() {
        collect_keys(child, keys);
    }
}
fn layout(e: &Element) -> BTreeMap<String, Rect> {
    let mut ui = Ui::new(RetainedScene::new());
    ui.mount(e);
    ui.compute_layout(Size::new(
        AvailableSpace::Definite(800.),
        AvailableSpace::MaxContent,
    ));
    let mut keys = Vec::new();
    collect_keys(e, &mut keys);
    let mut rects = Vec::new();
    ui.backend().visit_layout(|_, rect| rects.push(rect));
    assert_eq!(keys.len(), rects.len());
    let mut map = BTreeMap::new();
    for (key, rect) in keys.into_iter().zip(rects) {
        if let Some(key) = key {
            assert!(map.insert(key, rect).is_none(), "unique retained keys");
        }
    }
    map
}

#[test]
fn bounded_real_controls_selection_and_publication_fences() {
    assert!(matches!(
        FrameGraphPreviewController::new(FrameGraphPreviewLimits {
            max_pixels: 0,
            ..Default::default()
        }),
        Err(Error::InvalidLimits)
    ));
    let report = report();
    let mut panel = FrameGraphPanelController::default();
    panel.publish(Some(report.clone())).unwrap();
    assert_eq!(panel.preview().state(), State::Empty);
    panel.apply(FrameGraphPanelAction::Pass(0)).unwrap();
    let before = panel.build();
    let key = "frame-graph:access:0:0:preview";
    assert!(before.bindings().any(|(k, _)| k == key));
    assert!(layout(before.element())[key].size.width > 0.);
    panel
        .handle_event(&before, key, &UiEvent::Activate)
        .unwrap();
    assert!(panel.preview().binding().unwrap().matches(&report, 0, 0));
    let view = panel.build();
    let preview = view.preview().unwrap();
    assert!(preview.image().is_none());
    let rects = layout(preview.element());
    assert!(preview.bindings().count() <= 20);
    for (key, _) in preview.bindings() {
        assert!(
            rects[key].size.width > 0. && rects[key].size.height > 0.,
            "real control {key}"
        );
    }
    assert_eq!(
        panel.handle_preview_event(&view, "frame-graph:preview:blue", &UiEvent::Activate),
        Ok(FrameGraphPreviewAction::Channel(Some(2)))
    );
    assert_eq!(panel.preview().display().channel, Some(2));
    assert_eq!(
        panel.handle_preview_event(&view, "frame-graph:preview:red", &UiEvent::Activate),
        Err(Error::StaleView)
    );
    let view = panel.build();
    panel.publish(Some(Arc::new((*report).clone()))).unwrap();
    assert_eq!(panel.preview().state(), State::Empty);
    assert_eq!(
        panel.handle_preview_event(&view, "frame-graph:preview:capture", &UiEvent::Activate),
        Err(Error::StaleView)
    );
}

#[test]
fn selection_and_display_errors_preserve_last_valid_state() {
    let report = report();
    let mut c = FrameGraphPreviewController::default();
    c.select(binding(&report), 0, 0).unwrap();
    let old = c.build();
    assert_eq!(
        c.select(binding(&report), 2, 0),
        Err(Error::InvalidSelection)
    );
    assert_eq!(
        c.select(binding(&report), 0, 2),
        Err(Error::InvalidSelection)
    );
    for display in [
        TexturePreviewDisplay {
            exposure_ev: f32::NAN,
            ..Default::default()
        },
        TexturePreviewDisplay {
            channel: Some(4),
            ..Default::default()
        },
        TexturePreviewDisplay {
            range: [1., 1.],
            ..Default::default()
        },
        TexturePreviewDisplay {
            range: [-f64::MAX, f64::MAX],
            ..Default::default()
        },
    ] {
        assert_eq!(c.set_display(display), Err(Error::InvalidDisplay));
    }
    assert_eq!(
        c.handle_event(&old, "frame-graph:preview:capture", &UiEvent::Activate),
        Ok(FrameGraphPreviewAction::Capture)
    );
    let mut small = FrameGraphPreviewController::new(FrameGraphPreviewLimits {
        max_pixels: 2,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(small.select(binding(&report), 0, 0), Err(Error::Capacity));
    assert_eq!(small.state(), State::Empty);
    small.select(binding(&report), 1, 0).unwrap();
    assert_eq!(small.state(), State::Selected);
}

#[test]
fn reservations_are_bounded_across_selection_changes_and_owner_fenced() {
    let report = report();
    let mut c = FrameGraphPreviewController::new(FrameGraphPreviewLimits {
        max_requests: 2,
        max_staging_bytes: 1024,
        ..Default::default()
    })
    .unwrap();
    let limits = TexturePreviewLimits {
        max_in_flight: 2,
        max_bytes_per_texture: 512,
        max_total_bytes: 1024,
        max_pixels: 64,
    };
    c.select(binding(&report), 0, 0).unwrap();
    let first = c.reserve(limits).unwrap();
    assert_eq!(first.capture_limits().max_in_flight, 1);
    assert_eq!(first.capture_limits().max_total_bytes, 512);
    assert_eq!(first.subresource(), [0, 0]);
    assert!(first.binding().matches(&report, 0, 0));
    assert!(matches!(c.reserve(limits), Err(Error::InvalidState)));
    c.select(binding(&report), 1, 1).unwrap();
    let second = c.reserve(limits).unwrap();
    assert_eq!(c.occupied_requests(), 2);
    assert_eq!(c.reserved_staging_bytes(), 1024);
    c.clear();
    c.select(binding(&Arc::new((*report).clone())), 0, 0)
        .unwrap();
    assert!(matches!(c.reserve(limits), Err(Error::Capacity)));
    let mut other = FrameGraphPreviewController::default();
    assert_eq!(other.abandon(&first), Err(Error::StaleRequest));
    c.abandon(&first).unwrap();
    assert_eq!(c.state(), State::Selected);
    assert_eq!(c.abandon(&first), Err(Error::StaleRequest));
    let third = c.reserve(limits).unwrap();
    c.abandon(&second).unwrap();
    assert_eq!(
        c.state(),
        State::Pending,
        "old receipt must not end newer request"
    );
    c.abandon(&third).unwrap();
    assert_eq!(c.occupied_requests(), 0);
    assert_eq!(c.reserved_staging_bytes(), 0);
}

#[test]
fn staging_ceiling_and_invalid_reservations_do_not_consume_admission() {
    let report = report();
    let mut c = FrameGraphPreviewController::new(FrameGraphPreviewLimits {
        max_requests: 3,
        max_staging_bytes: 512,
        ..Default::default()
    })
    .unwrap();
    c.select(binding(&report), 0, 0).unwrap();
    for limits in [
        TexturePreviewLimits {
            max_pixels: 0,
            ..Default::default()
        },
        TexturePreviewLimits {
            max_in_flight: 0,
            ..Default::default()
        },
        TexturePreviewLimits {
            max_bytes_per_texture: 0,
            ..Default::default()
        },
        TexturePreviewLimits {
            max_total_bytes: 1,
            ..Default::default()
        },
    ] {
        assert!(matches!(c.reserve(limits), Err(Error::InvalidLimits)));
        assert_eq!(c.occupied_requests(), 0);
        assert_eq!(c.state(), State::Selected);
    }
    let limits = TexturePreviewLimits {
        max_bytes_per_texture: 512,
        max_total_bytes: 512,
        ..Default::default()
    };
    let first = c.reserve(limits).unwrap();
    c.select(binding(&report), 1, 0).unwrap();
    assert!(
        matches!(c.reserve(limits), Err(Error::Capacity)),
        "bytes bind before slot count"
    );
    c.abandon(&first).unwrap();
    assert_eq!(c.state(), State::Selected);
}

#[test]
fn canvas_transforms_are_bounded_pointer_anchored_and_view_fenced() {
    let report = report();
    let mut c = FrameGraphPreviewController::default();
    c.select(binding(&report), 0, 0).unwrap();
    let view = c.build();
    c.zoom_at(&view, 2., [85., 45.], [10., 20., 100., 50.])
        .unwrap();
    assert_eq!(c.transform(), (2., [-25., 0.]));
    assert_eq!(c.pan_by(&view, [1., 0.]), Err(Error::StaleView));
    let view = c.build();
    let before = c.transform();
    for (factor, anchor, viewport) in [
        (f32::NAN, [85., 45.], [10., 20., 100., 50.]),
        (0., [85., 45.], [10., 20., 100., 50.]),
        (2., [f32::INFINITY, 45.], [10., 20., 100., 50.]),
        (2., [9., 45.], [10., 20., 100., 50.]),
        (2., [85., 45.], [10., 20., 0., 50.]),
        (2., [85., 45.], [10., 20., 100., f32::NAN]),
    ] {
        assert_eq!(
            c.zoom_at(&view, factor, anchor, viewport),
            Err(Error::InvalidTransform)
        );
        assert_eq!(c.transform(), before);
    }
    assert_eq!(
        c.pan_by(&view, [f32::NAN, 0.]),
        Err(Error::InvalidTransform)
    );
    for (zoom, pan) in [(0., [0.; 2]), (65., [0.; 2]), (1., [1_000_001., 0.])] {
        assert_eq!(c.set_transform(zoom, pan), Err(Error::InvalidTransform));
    }
    assert_eq!(c.transform(), before);
    c.pan_by(&view, [5., 3.]).unwrap();
    assert_eq!(c.transform(), (2., [-20., 3.]));
    let view = c.build();
    c.handle_event(&view, "frame-graph:preview:zoom-in", &UiEvent::Activate)
        .unwrap();
    assert_eq!(c.transform(), (4., [-20., 3.]));
    let view = c.build();
    c.handle_event(&view, "frame-graph:preview:fit", &UiEvent::Activate)
        .unwrap();
    assert_eq!(c.transform(), (1., [0.; 2]));
    c.select(binding(&report), 1, 1).unwrap();
    assert_eq!(c.pan_by(&view, [1., 0.]), Err(Error::StaleView));
}

#[cfg(feature = "gpu-tests")]
mod hardware {
    use super::*;
    use prism_editor_profiler::runtime_preview::RuntimePreviewFrame;
    use prism_editor_viewport::image::{ImageLimits, ImageQuad, ImageRenderer};
    use prism_render_driver::{Extent3d, TextureState};
    use prism_render_driver_wgpu::{WgpuDevice, WgpuInstance, WgpuQueue};
    use prism_render_graph::ImportedTexture;
    use std::time::Duration;

    fn gpu() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = futures_lite::future::block_on(instance.request_adapter(&Default::default()))
            .expect("actual hardware is required; never silently skip");
        assert_ne!(adapter.get_info().device_type, wgpu::DeviceType::Cpu);
        eprintln!("REAL GPU frame graph preview {:?}", adapter.get_info());
        futures_lite::future::block_on(adapter.request_device(&Default::default())).unwrap()
    }
    fn paint_preview(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        renderer: &mut ImageRenderer,
        view: &prism_editor_ui::BoundFrameGraphPreview,
        resident: &mut Option<(
            Arc<prism_editor_ui::FrameGraphPreviewImage>,
            prism_editor_viewport::image::ImageHandle,
        )>,
    ) -> ([u32; 4], Vec<u8>) {
        let image = view.image().unwrap();
        let rect = layout(view.element())[image.visual_key()];
        let viewport = [rect.left(), rect.top(), rect.size.width, rect.size.height];
        let handle = view.sync_image(renderer, resident).unwrap().unwrap();
        let quad = view
            .image_quad(handle, viewport, [0., 0., 800., 512.], 1.)
            .unwrap();
        renderer.prepare([800, 512], &[quad]).unwrap();
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("interactive preview pixels"),
            size: wgpu::Extent3d {
                width: 800,
                height: 512,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let stride = 3328;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: stride * 512,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let target_view = target.create_view(&Default::default());
        {
            let attachments = [Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })];
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &attachments,
                ..Default::default()
            });
        }
        renderer.encode(&mut encoder, &target).unwrap();
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride as u32),
                    rows_per_image: Some(512),
                },
            },
            target.size(),
        );
        let submission = queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                tx.send(result).unwrap();
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(10)),
            })
            .unwrap();
        rx.recv_timeout(Duration::from_secs(10)).unwrap().unwrap();
        let pixels = buffer.slice(..).get_mapped_range().unwrap().to_vec();
        buffer.unmap();
        (
            [
                viewport[0] as u32,
                viewport[1] as u32,
                viewport[2] as u32,
                viewport[3] as u32,
            ],
            pixels,
        )
    }
    fn painted_pixel(pixels: &[u8], x: u32, y: u32) -> [u8; 4] {
        let offset = (y * 3328 + x * 4) as usize;
        pixels[offset..offset + 4].try_into().unwrap()
    }
    fn copy_request(
        producer: &mut TexturePreviewProducer,
        request: &prism_editor_ui::FrameGraphPreviewRequest,
        texture: &wgpu::Texture,
    ) {
        producer
            .copy_texture(request.handle(), texture, request.mip(), request.layer())
            .unwrap();
    }
    fn complete(
        producer: &mut TexturePreviewProducer,
        device: &wgpu::Device,
        request: &prism_editor_ui::FrameGraphPreviewRequest,
    ) -> TexturePreviewResult {
        let submission = producer.submit(request.handle()).unwrap();
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(10)),
            })
            .unwrap();
        let mut results = producer.poll().unwrap();
        assert_eq!(results.len(), 1);
        results.remove(0)
    }
    fn texture(device: &wgpu::Device) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("actual frame graph UI source"),
            size: wgpu::Extent3d {
                width: 4,
                height: 2,
                depth_or_array_layers: 2,
            },
            mip_level_count: 2,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
    }
    fn write(queue: &wgpu::Queue, texture: &wgpu::Texture, color: [u8; 4]) {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &color.repeat(8),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: Some(2),
            },
            wgpu::Extent3d {
                width: 4,
                height: 2,
                depth_or_array_layers: 1,
            },
        );
    }
    fn runtime_frame<'q>(
        device: &WgpuDevice,
        queue: &'q WgpuQueue,
        source: &wgpu::Texture,
    ) -> (
        RuntimePreviewFrame<'q>,
        TextureId,
        prism_render_driver::TextureViewId,
    ) {
        let feature = FeatureId(994);
        let key = ResourceKey::of(feature, 0);
        let catalog = FeatureCatalog::new(
            table(vec![FeatureDefinition::subsystem(
                feature,
                RenderDomain::Surface,
                ServiceSet::EMPTY,
                table(vec![FeatureVariant {
                    id: VariantId(1),
                    rank: 0,
                    min_quality: RenderQualityTier::Low,
                    required_caps: CapabilitySet::EMPTY,
                    requires_services_extra: ServiceSet::EMPTY,
                    shader_permutation: None,
                    passes: table(vec![PassTemplate {
                        id: PassKey(1),
                        queue: QueueClass::Transfer,
                        depends_on: &[],
                        accesses: table(vec![ResourceUse {
                            key,
                            access: AccessKind::TransferRead,
                            scope: ResourceScope::Whole,
                            frame_lag: None,
                            input: ResourceInput::Initial,
                        }]),
                    }]),
                }]),
            )]),
            table(vec![key]),
        )
        .unwrap();
        let roots = FrozenRoots::from_build_profile(&catalog, table(vec![feature]), &[]).unwrap();
        let selected = FeatureSelection::resolve(
            &catalog,
            &roots,
            CapabilitySet::WEBGPU_BASELINE,
            RenderQualityTier::Low,
        )
        .unwrap();
        let template = ResourceTemplate {
            key,
            lifetime: ResourceLifetime::Imported,
            alignment: 256,
            layout: ResourceLayout::Texture {
                extent: [4, 2, 2],
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                mip_levels: 2,
                samples: 1,
                usage: TextureUsages::COPY_SRC
                    | TextureUsages::COPY_DST
                    | TextureUsages::RENDER_ATTACHMENT,
            },
        };
        let id = device.register_texture(source);
        let view = device.register_texture_view(&source.create_view(&Default::default()));
        let graph = ResourceTemplates::new(&catalog, &[template])
            .unwrap()
            .compile(
                &selected,
                73,
                &[FrameResourceBinding {
                    key,
                    frame: 73,
                    version: 0,
                    physical: PhysicalResource::Texture(id),
                    layout: template.layout,
                    alignment: 256,
                }],
                &[],
                GraphLimits::default(),
            )
            .unwrap()
            .prepare_runtime(
                Extent3d::new_2d(4, 2),
                &[RuntimeImport::Texture {
                    resource: prism_render_graph::frame_graph::ResourceId(0),
                    imported: ImportedTexture {
                        texture: id,
                        default_view: view,
                        entry_state: TextureState::undefined(),
                        exit_state: TextureState::undefined(),
                        mip_levels: 2,
                        array_layers: 2,
                    },
                }],
                vec![RuntimePassBinding::new(PassKey(1), |_| {})],
            )
            .unwrap();
        (
            RuntimePreviewFrame::record(
                graph,
                device,
                queue,
                GraphCaptureInputs::default(),
                GraphCaptureLimits::default(),
            )
            .unwrap(),
            id,
            view,
        )
    }

    #[test]
    fn actual_runtime_submissions_share_admission_and_cancelled_drainage_across_frames() {
        let instance = WgpuInstance::new();
        let (device, queue) = instance.request_default_hardware_device().unwrap();
        eprintln!(
            "REAL GPU runtime UI ledger {:?}",
            instance.default_adapter_evidence()
        );
        let source = texture(device.wgpu_device());
        write(queue.wgpu_queue(), &source, [255, 0, 0, 255]);
        let mut registrations = Vec::new();
        let mut c = FrameGraphPreviewController::new(FrameGraphPreviewLimits {
            max_requests: 2,
            max_staging_bytes: 1024,
            ..Default::default()
        })
        .unwrap();
        let limits = TexturePreviewLimits {
            max_in_flight: 1,
            max_bytes_per_texture: 512,
            max_total_bytes: 512,
            max_pixels: 64,
        };
        let mut requests = Vec::new();
        for _ in 0..2 {
            let (frame, id, view) = runtime_frame(&device, &queue, &source);
            registrations.push((id, view));
            let binding = frame.binding(0, 0).unwrap();
            c.select(binding.clone(), 0, 0).unwrap();
            let reservation = c.reserve(limits).unwrap();
            let submission = frame
                .submit(binding, 0, 0, reservation.capture_limits())
                .unwrap();
            let request = c
                .bind_submission(&reservation, submission)
                .unwrap_or_else(|error| panic!("bind: {:?}", error.0));
            assert_eq!(c.abandon(&reservation), Err(Error::InvalidState));
            requests.push(request);
        }
        assert_eq!(c.occupied_requests(), 2);
        assert_eq!(c.reserved_staging_bytes(), 1024);
        let (frame, id, view) = runtime_frame(&device, &queue, &source);
        registrations.push((id, view));
        let third_binding = frame.binding(0, 0).unwrap();
        assert_eq!(
            third_binding.report().frame(),
            requests[0].binding().report().frame()
        );
        assert!(!Arc::ptr_eq(
            third_binding.report(),
            requests[0].binding().report()
        ));
        c.select(third_binding.clone(), 0, 0).unwrap();
        assert!(matches!(c.reserve(limits), Err(Error::Capacity)));
        // A fabricated completion cannot retire an owned actual submission.
        assert_eq!(
            c.publish(
                &requests[0],
                TexturePreviewResult {
                    handle: requests[0].handle(),
                    preview: Err(TexturePreviewError::GpuMap),
                }
            ),
            Err(Error::InvalidState)
        );
        c.cancel_submission(&requests[0]).unwrap();
        assert_eq!(c.occupied_requests(), 2);
        assert_eq!(c.reserved_staging_bytes(), 1024);
        assert!(
            matches!(c.reserve(limits), Err(Error::Capacity)),
            "cancel is not completion"
        );
        device
            .wgpu_device()
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(10)),
            })
            .unwrap();
        let (cancelled, outcome) = c.poll_submission(&requests[0]).unwrap().unwrap();
        assert_eq!(outcome, Ok(()));
        assert_eq!(cancelled.occupied_slots(), 0);
        assert_eq!(cancelled.allocated_bytes(), 0);
        assert_eq!(c.occupied_requests(), 1);
        assert_eq!(c.reserved_staging_bytes(), 512);
        assert!(matches!(
            c.poll_submission(&requests[0]),
            Err(Error::StaleRequest)
        ));
        // Old uncancelled results drain their own charge but cannot publish.
        let (_, outcome) = c.poll_submission(&requests[1]).unwrap().unwrap();
        assert_eq!(outcome, Err(Error::StaleRequest));
        assert!(c.image().is_none());
        let reservation = c.reserve(limits).unwrap();
        let submission = frame
            .submit(third_binding, 0, 0, reservation.capture_limits())
            .unwrap();
        let request = c
            .bind_submission(&reservation, submission)
            .unwrap_or_else(|error| panic!("bind: {:?}", error.0));
        device
            .wgpu_device()
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(10)),
            })
            .unwrap();
        let (_, outcome) = c.poll_submission(&request).unwrap().unwrap();
        assert_eq!(outcome, Ok(()));
        assert_eq!(c.image().unwrap().rgba8(), [255, 0, 0, 255].repeat(8));
        assert_eq!(c.occupied_requests(), 0);
        assert_eq!(c.reserved_staging_bytes(), 0);

        // Submit before a selection change, bind after it: owned quarantine.
        let (frame, id, view) = runtime_frame(&device, &queue, &source);
        registrations.push((id, view));
        let binding = frame.binding(0, 0).unwrap();
        c.select(binding.clone(), 0, 0).unwrap();
        let reservation = c.reserve(limits).unwrap();
        let submission = frame
            .submit(binding, 0, 0, reservation.capture_limits())
            .unwrap();
        c.clear();
        let request = c
            .bind_submission(&reservation, submission)
            .unwrap_or_else(|error| panic!("stale bind quarantine: {:?}", error.0));
        assert_eq!(c.occupied_requests(), 1);
        device
            .wgpu_device()
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(10)),
            })
            .unwrap();
        let (_, outcome) = c.poll_submission(&request).unwrap().unwrap();
        assert_eq!(outcome, Ok(()));
        assert_eq!(c.state(), State::Empty);
        assert!(c.image().is_none());
        assert_eq!(c.occupied_requests(), 0);
        for (id, view) in registrations {
            device.release_texture_view(view);
            device.release_texture(id);
        }
    }

    #[test]
    fn actual_runtime_admission_retry_and_binding_rejections_preserve_ownership() {
        let instance = WgpuInstance::new();
        let (device, queue) = instance.request_default_hardware_device().unwrap();
        let source = texture(device.wgpu_device());
        write(queue.wgpu_queue(), &source, [255, 0, 0, 255]);
        let limits = TexturePreviewLimits {
            max_in_flight: 1,
            max_bytes_per_texture: 512,
            max_total_bytes: 512,
            max_pixels: 64,
        };
        let mut c = FrameGraphPreviewController::default();
        let (frame, id, view) = runtime_frame(&device, &queue, &source);
        let binding = frame.binding(0, 0).unwrap();
        c.select(binding.clone(), 0, 0).unwrap();
        let reservation = c
            .reserve(TexturePreviewLimits {
                max_bytes_per_texture: 256,
                max_total_bytes: 256,
                ..limits
            })
            .unwrap();
        let failure = match frame.submit(binding.clone(), 0, 0, reservation.capture_limits()) {
            Ok(_) => panic!("staging ceiling must reject before submission"),
            Err(failure) => failure,
        };
        assert!(matches!(
            failure.error,
            prism_editor_profiler::runtime_preview::RuntimePreviewError::Texture(
                TexturePreviewError::AtCapacity
            )
        ));
        c.abandon(&reservation).unwrap();
        assert_eq!(c.reserved_staging_bytes(), 0);
        let reservation = c.reserve(limits).unwrap();
        let submission = failure
            .frame
            .submit(binding, 0, 0, reservation.capture_limits())
            .unwrap();
        let mut foreign = FrameGraphPreviewController::default();
        let (error, submission) = *foreign
            .bind_submission(&reservation, submission)
            .unwrap_err();
        assert_eq!(error, Error::StaleRequest);
        assert_eq!(
            submission.occupied_slots(),
            1,
            "rejection returns live ownership"
        );
        // Same numeric frame and subresource from a distinct real recording
        // cannot be bound through the original admission receipt.
        let (other_frame, other_id, other_view) = runtime_frame(&device, &queue, &source);
        let other_binding = other_frame.binding(0, 0).unwrap();
        assert_eq!(
            other_binding.report().frame(),
            reservation.binding().report().frame()
        );
        assert!(!Arc::ptr_eq(
            other_binding.report(),
            reservation.binding().report()
        ));
        let other_submission = other_frame
            .submit(other_binding, 0, 0, reservation.capture_limits())
            .unwrap();
        let (error, mut other_submission) = *c
            .bind_submission(&reservation, other_submission)
            .unwrap_err();
        assert_eq!(error, Error::StaleRequest);
        assert_eq!(c.occupied_requests(), 1);
        assert_eq!(c.reserved_staging_bytes(), 512);
        other_submission.cancel().unwrap();
        device
            .wgpu_device()
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(10)),
            })
            .unwrap();
        assert!(other_submission.poll().unwrap().is_none());
        assert_eq!(other_submission.allocated_bytes(), 0);
        device.release_texture_view(other_view);
        device.release_texture(other_id);
        let request = c
            .bind_submission(&reservation, submission)
            .unwrap_or_else(|error| panic!("retry: {:?}", error.0));
        c.cancel_submission(&request).unwrap();
        assert_eq!(c.quarantined_requests(), 1);
        device
            .wgpu_device()
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(10)),
            })
            .unwrap();
        let (_, outcome) = c.poll_submission(&request).unwrap().unwrap();
        assert_eq!(outcome, Ok(()));
        assert_eq!(c.quarantined_requests(), 0);
        device.release_texture_view(view);
        device.release_texture(id);

        for (mip, layer) in [(1, 0), (0, 1)] {
            let (frame, id, view) = runtime_frame(&device, &queue, &source);
            let binding = frame.binding(0, 0).unwrap();
            c.select(binding.clone(), 0, 0).unwrap();
            let reservation = c.reserve(limits).unwrap();
            let submission = frame
                .submit(binding, mip, layer, reservation.capture_limits())
                .unwrap();
            let (error, mut submission) = *c.bind_submission(&reservation, submission).unwrap_err();
            assert_eq!(error, Error::StaleRequest, "exact subresource at bind time");
            assert_eq!(
                c.occupied_requests(),
                1,
                "rejection cannot erase reservation"
            );
            submission.cancel().unwrap();
            device
                .wgpu_device()
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(Duration::from_secs(10)),
                })
                .unwrap();
            assert!(submission.poll().unwrap().is_none());
            assert_eq!(submission.allocated_bytes(), 0);
            c.abandon(&reservation).unwrap();
            assert_eq!(c.occupied_requests(), 0);
            device.release_texture_view(view);
            device.release_texture(id);
        }
    }

    #[test]
    fn actual_canvas_and_display_controls_update_resident_compositor_pixels() {
        let (device, queue) = gpu();
        let report = report();
        let source = texture(&device);
        let row = [64, 0, 0, 255, 64, 0, 0, 255, 0, 128, 0, 255, 0, 128, 0, 255];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &row.repeat(2),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: Some(2),
            },
            wgpu::Extent3d {
                width: 4,
                height: 2,
                depth_or_array_layers: 1,
            },
        );
        let mut producer =
            TexturePreviewProducer::new(&device, &queue, TexturePreviewLimits::default()).unwrap();
        let mut c = FrameGraphPreviewController::default();
        c.select(binding(&report), 0, 0).unwrap();
        let request = c.begin(&mut producer).unwrap();
        copy_request(&mut producer, &request, &source);
        let result = complete(&mut producer, &device, &request);
        c.publish(&request, result).unwrap();
        let initial = c.build();
        let mut renderer = ImageRenderer::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            ImageLimits {
                max_images: 2,
                max_texture_bytes: 64,
                max_image_edge: 4,
                max_quads: 1,
            },
        )
        .unwrap();
        let mut resident = None;
        let (rect, baseline) =
            paint_preview(&device, &queue, &mut renderer, &initial, &mut resident);
        let red = painted_pixel(&baseline, rect[0], rect[1]);
        let green = painted_pixel(&baseline, rect[0] + 3, rect[1]);
        assert!(red[0] > 0 && red[1] == 0);
        assert!(green[0] == 0 && green[1] > 0);
        let geometry = renderer.geometry_uploads();
        paint_preview(&device, &queue, &mut renderer, &initial, &mut resident);
        assert_eq!(
            renderer.geometry_uploads(),
            geometry,
            "idle frame retains preparation"
        );
        c.handle_event(&initial, "frame-graph:preview:zoom-in", &UiEvent::Activate)
            .unwrap();
        let zoomed = c.build();
        c.pan_by(&zoomed, [2., 0.]).unwrap();
        let moved = c.build();
        assert!(Arc::ptr_eq(
            initial.image().unwrap(),
            moved.image().unwrap()
        ));
        let (_, panned) = paint_preview(&device, &queue, &mut renderer, &moved, &mut resident);
        assert_eq!(
            painted_pixel(&panned, rect[0] + 3, rect[1]),
            red,
            "pan and zoom move real texels"
        );
        assert_eq!(
            painted_pixel(&panned, rect[0] + 4, rect[1]),
            [0, 0, 0, 255],
            "canvas clips magnified pixels"
        );
        assert!(renderer.geometry_uploads() > geometry);
        assert_eq!(
            renderer.usage(),
            (1, 32),
            "geometry does not reupload texture"
        );
        let handle = resident.as_ref().unwrap().1.clone();
        let viewport = [10., 20., 4., 2.];
        let quad = moved
            .image_quad(handle.clone(), viewport, [11., 20., 3., 2.], 2.)
            .unwrap();
        assert_eq!(quad.rect, [20., 38., 16., 8.]);
        assert_eq!(quad.clip, [22., 40., 6., 4.]);
        assert_eq!(
            moved
                .image_quad(handle.clone(), viewport, [0., 0., 0., 0.], 1.)
                .unwrap()
                .clip[2..],
            [0., 0.]
        );
        assert!(matches!(
            moved.image_quad(handle.clone(), viewport, viewport, f32::NAN),
            Err(Error::InvalidTransform)
        ));
        assert!(matches!(
            moved.image_quad(handle, [0., 0., f32::INFINITY, 2.], viewport, 1.),
            Err(Error::InvalidTransform)
        ));
        c.handle_event(&moved, "frame-graph:preview:fit", &UiEvent::Activate)
            .unwrap();
        let fitted = c.build();
        c.handle_event(&fitted, "frame-graph:preview:red", &UiEvent::Activate)
            .unwrap();
        let channel = c.build();
        assert!(Arc::ptr_eq(
            initial.image().unwrap().source(),
            channel.image().unwrap().source()
        ));
        assert!(!Arc::ptr_eq(
            initial.image().unwrap(),
            channel.image().unwrap()
        ));
        let (_, filtered) = paint_preview(&device, &queue, &mut renderer, &channel, &mut resident);
        assert_eq!(
            painted_pixel(&filtered, rect[0] + 3, rect[1]),
            [0, 0, 0, 255],
            "channel replaces resident pixels"
        );
        assert!(Arc::ptr_eq(
            &resident.as_ref().unwrap().0,
            channel.image().unwrap()
        ));
        c.handle_event(&channel, "frame-graph:preview:color", &UiEvent::Activate)
            .unwrap();
        let color = c.build();
        c.handle_event(&color, "frame-graph:preview:ev-up", &UiEvent::Activate)
            .unwrap();
        let exposed = c.build();
        let (_, brighter) = paint_preview(&device, &queue, &mut renderer, &exposed, &mut resident);
        let brighter_red = painted_pixel(&brighter, rect[0], rect[1]);
        assert!(brighter_red[0] > red[0], "exposure changes actual output");
        c.handle_event(&exposed, "frame-graph:preview:reinhard", &UiEvent::Activate)
            .unwrap();
        let toned = c.build();
        let (_, mapped) = paint_preview(&device, &queue, &mut renderer, &toned, &mut resident);
        let mapped_red = painted_pixel(&mapped, rect[0], rect[1]);
        assert!(mapped_red[0] > 0 && mapped_red[0] < brighter_red[0]);
        c.handle_event(&toned, "frame-graph:preview:red", &UiEvent::Activate)
            .unwrap();
        let scalar = c.build();
        c.handle_event(
            &scalar,
            "frame-graph:preview:range-byte",
            &UiEvent::Activate,
        )
        .unwrap();
        let ranged = c.build();
        let (_, ranged_pixels) =
            paint_preview(&device, &queue, &mut renderer, &ranged, &mut resident);
        assert!(painted_pixel(&ranged_pixels, rect[0], rect[1])[0] < mapped_red[0]);
        assert_eq!(
            renderer.usage(),
            (1, 32),
            "replacements retire old resident handles"
        );

        let mut tight = ImageRenderer::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            ImageLimits {
                max_images: 1,
                max_texture_bytes: 32,
                max_image_edge: 4,
                max_quads: 1,
            },
        )
        .unwrap();
        let mut old = None;
        initial.sync_image(&mut tight, &mut old).unwrap();
        assert!(matches!(
            ranged.sync_image(&mut tight, &mut old),
            Err(prism_editor_viewport::image::ImageError::Capacity)
        ));
        assert!(Arc::ptr_eq(
            &old.as_ref().unwrap().0,
            initial.image().unwrap()
        ));
        assert_eq!(
            tight.usage(),
            (1, 32),
            "failed upload preserves prior residency"
        );
        c.clear();
        assert!(c
            .build()
            .sync_image(&mut renderer, &mut resident)
            .unwrap()
            .is_none());
        assert!(c
            .build()
            .sync_image(&mut tight, &mut old)
            .unwrap()
            .is_none());
        assert_eq!(renderer.usage(), (0, 0));
        assert_eq!(tight.usage(), (0, 0));
    }

    #[test]
    fn actual_async_gpu_pixels_reach_loom_and_shared_image_compositor_with_exact_fences() {
        let (device, queue) = gpu();
        let report = report();
        let mut producer = TexturePreviewProducer::new(
            &device,
            &queue,
            TexturePreviewLimits {
                max_in_flight: 2,
                max_bytes_per_texture: 4096,
                max_total_bytes: 8192,
                max_pixels: 64,
            },
        )
        .unwrap();
        let source = texture(&device);
        write(&queue, &source, [255, 0, 0, 255]);
        let mut panel = FrameGraphPanelController::default();
        panel.publish(Some(report.clone())).unwrap();
        panel
            .apply(FrameGraphPanelAction::Preview {
                pass: 0,
                resource: 0,
            })
            .unwrap();
        let request = panel.begin_preview(&mut producer).unwrap();
        assert!(matches!(
            panel.begin_preview(&mut producer),
            Err(Error::InvalidState)
        ));
        copy_request(&mut producer, &request, &source);
        let result = complete(&mut producer, &device, &request);
        panel.publish_preview(&request, result).unwrap();
        let view = panel.build();
        let preview = view.preview().unwrap();
        let image = preview.image().unwrap();
        assert_eq!(image.rgba8(), [255, 0, 0, 255].repeat(8));
        assert_eq!(image.source().pixel(3, 1), Some([1., 0., 0., 1.]));
        assert!(image.source().binding().matches(&report, 0, 0));
        let rect = layout(preview.element())[image.visual_key()];
        assert_eq!([rect.size.width, rect.size.height], [4., 2.]);
        assert!(rect.top().is_finite() && rect.top() >= 0.);

        // The actual uploaded source is composed at the real Loom image anchor.
        let mut renderer = ImageRenderer::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            ImageLimits {
                max_images: 1,
                max_texture_bytes: 32,
                max_image_edge: 4,
                max_quads: 1,
            },
        )
        .unwrap();
        let handle = image.upload(&mut renderer).unwrap();
        let extent = [800, 512];
        renderer
            .prepare(
                extent,
                &[ImageQuad {
                    image: handle,
                    rect: [rect.left(), rect.top(), rect.size.width, rect.size.height],
                    clip: [0., 0., 800., 512.],
                    opacity: 1.,
                }],
            )
            .unwrap();
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("real image composite target"),
            size: wgpu::Extent3d {
                width: 800,
                height: 512,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let stride = 3328; // 800*4 rounded up to 256 bytes.
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: stride * 512,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let target_view = target.create_view(&Default::default());
            let attachments = [Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })];
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &attachments,
                ..Default::default()
            });
        }
        renderer.encode(&mut encoder, &target).unwrap();
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride as u32),
                    rows_per_image: Some(512),
                },
            },
            target.size(),
        );
        let submission = queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                tx.send(result).unwrap();
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(10)),
            })
            .unwrap();
        rx.recv_timeout(Duration::from_secs(10)).unwrap().unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap();
        let at = ((rect.top() as u64 + 1) * stride + (rect.left() as u64 + 1) * 4) as usize;
        assert_eq!(
            &bytes[at..at + 4],
            &[255, 0, 0, 255],
            "real GPU image pixels at Loom anchor"
        );
        assert_eq!(&bytes[0..4], &[0, 0, 0, 255]);
        drop(bytes);
        readback.unmap();
        assert_eq!(renderer.usage(), (1, 32));

        // Display controls publish transformed real pixels, preserving source values.
        panel
            .handle_preview_event(&view, "frame-graph:preview:green", &UiEvent::Activate)
            .unwrap();
        let changed = panel.build();
        let changed_image = changed.preview().unwrap().image().unwrap();
        assert!(!Arc::ptr_eq(image, changed_image));
        assert_eq!(changed_image.rgba8(), [0, 0, 0, 255].repeat(8));
        assert!(Arc::ptr_eq(image.source(), changed_image.source()));

        // An equal frame number in another Arc must reject a completed real result.
        let request = panel.begin_preview(&mut producer).unwrap();
        copy_request(&mut producer, &request, &source);
        let result = complete(&mut producer, &device, &request);
        let replacement = Arc::new((*report).clone());
        assert_eq!(replacement.frame(), report.frame());
        panel.publish(Some(replacement)).unwrap();
        assert_eq!(
            panel.publish_preview(&request, result),
            Err(Error::StaleRequest)
        );
        assert!(panel.preview().image().is_none());

        // Same Arc and pair reselected also invalidate old asynchronous work.
        let mut slot = FrameGraphPreviewController::default();
        slot.select(binding(&report), 0, 0).unwrap();
        let request = slot.begin(&mut producer).unwrap();
        copy_request(&mut producer, &request, &source);
        let result = complete(&mut producer, &device, &request);
        slot.select(binding(&report), 0, 0).unwrap();
        assert_eq!(slot.publish(&request, result), Err(Error::StaleRequest));
        let request = slot.begin(&mut producer).unwrap();
        slot.cancel(&mut producer, &request).unwrap();
        assert_eq!(producer.occupied_slots(), 0);
        assert_eq!(slot.state(), State::Selected);
        assert_eq!(
            slot.publish(
                &request,
                TexturePreviewResult {
                    handle: request.handle(),
                    preview: Err(TexturePreviewError::GpuMap)
                }
            ),
            Err(Error::StaleRequest)
        );
    }

    #[test]
    fn actual_gpu_failure_capacity_and_subresource_fences_preserve_valid_pixels() {
        let (device, queue) = gpu();
        let report = report();
        let mut producer =
            TexturePreviewProducer::new(&device, &queue, TexturePreviewLimits::default()).unwrap();
        let source = texture(&device);
        write(&queue, &source, [255, 0, 0, 255]);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &source,
                mip_level: 1,
                origin: wgpu::Origin3d { x: 0, y: 0, z: 1 },
                aspect: wgpu::TextureAspect::All,
            },
            &[0, 255, 0, 255, 0, 255, 0, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let mut slot = FrameGraphPreviewController::default();
        slot.select(binding(&report), 0, 0).unwrap();
        let request = slot.begin(&mut producer).unwrap();
        copy_request(&mut producer, &request, &source);
        let result = complete(&mut producer, &device, &request);
        slot.publish(&request, result).unwrap();
        let image = slot.image().unwrap().clone();

        let request = slot.begin(&mut producer).unwrap();
        let other = producer.begin(binding(&report)).unwrap();
        assert_eq!(
            slot.publish(
                &request,
                TexturePreviewResult {
                    handle: other,
                    preview: Err(TexturePreviewError::GpuMap),
                }
            ),
            Err(Error::StaleRequest)
        );
        assert_eq!(slot.state(), State::Pending);
        producer.cancel(other).unwrap();
        producer.cancel(request.handle()).unwrap();
        assert_eq!(
            slot.publish(
                &request,
                TexturePreviewResult {
                    handle: request.handle(),
                    preview: Err(TexturePreviewError::GpuMap),
                }
            ),
            Err(Error::Capture(TexturePreviewError::GpuMap))
        );
        assert_eq!(slot.state(), State::Failed(TexturePreviewError::GpuMap));
        assert!(Arc::ptr_eq(slot.image().unwrap(), &image));
        assert_eq!(
            slot.publish(
                &request,
                TexturePreviewResult {
                    handle: request.handle(),
                    preview: Err(TexturePreviewError::GpuMap),
                }
            ),
            Err(Error::StaleRequest)
        );

        // A genuine result for the right handle but wrong subresource is rejected.
        let request = slot.begin(&mut producer).unwrap();
        producer
            .copy_texture(request.handle(), &source, 1, 1)
            .unwrap();
        let result = complete(&mut producer, &device, &request);
        assert_eq!(slot.publish(&request, result), Err(Error::StaleRequest));
        assert!(Arc::ptr_eq(slot.image().unwrap(), &image));
        slot.clear();

        // Native bytes plus RGBA bytes exceed this limit only at publication.
        let mut tight = FrameGraphPreviewController::new(FrameGraphPreviewLimits {
            max_bytes: 32,
            ..Default::default()
        })
        .unwrap();
        tight.select(binding(&report), 0, 0).unwrap();
        let request = tight.begin(&mut producer).unwrap();
        copy_request(&mut producer, &request, &source);
        let result = complete(&mut producer, &device, &request);
        assert_eq!(tight.publish(&request, result), Err(Error::Capacity));
        assert_eq!(
            tight.state(),
            State::Failed(TexturePreviewError::AtCapacity)
        );
        assert!(tight.image().is_none());
        // Retry a smaller, actual mip/layer; the failed slot is not stuck Pending.
        tight.select(binding(&report), 1, 1).unwrap();
        assert_eq!(tight.subresource(), Some([1, 1]));
        // An external manual producer owns this handle; UI tracks it without allocating
        // another producer/encoder or weakening exact report/subresource checks.
        let reservation = tight.reserve(TexturePreviewLimits::default()).unwrap();
        let external = producer.begin(binding(&report)).unwrap();
        assert!(matches!(
            tight.track_capture(
                &reservation,
                &binding(&Arc::new((*report).clone())),
                external,
                1,
                1,
            ),
            Err(Error::StaleRequest)
        ));
        assert!(matches!(
            tight.track_capture(&reservation, &binding(&report), external, 0, 1,),
            Err(Error::StaleRequest)
        ));
        let request = tight
            .track_capture(&reservation, &binding(&report), external, 1, 1)
            .unwrap();
        copy_request(&mut producer, &request, &source);
        let result = complete(&mut producer, &device, &request);
        tight.publish(&request, result).unwrap();
        let image = tight.image().unwrap();
        assert_eq!((image.source().width(), image.source().height()), (2, 1));
        assert_eq!((image.source().mip(), image.source().layer()), (1, 1));
        assert_eq!(image.rgba8(), [0, 255, 0, 255].repeat(2));

        // Cancellation after submit quarantines the map until polling releases it.
        let request = tight.begin(&mut producer).unwrap();
        copy_request(&mut producer, &request, &source);
        let submission = producer.submit(request.handle()).unwrap();
        tight.cancel(&mut producer, &request).unwrap();
        assert_eq!(tight.state(), State::Ready);
        assert_eq!(producer.occupied_slots(), 1);
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(10)),
            })
            .unwrap();
        assert!(producer.poll().unwrap().is_empty());
        assert_eq!(producer.occupied_slots(), 0);
        assert_eq!(producer.allocated_bytes(), 0);
        assert!(tight.reap_cancelled(&producer, &request).unwrap());
        let reservation = tight.reserve(TexturePreviewLimits::default()).unwrap();
        let external = producer.begin(binding(&report)).unwrap();
        let request = tight
            .track_capture(&reservation, &binding(&report), external, 1, 1)
            .unwrap();
        producer.cancel(external).unwrap();
        tight.finish_cancel(&request).unwrap();
        assert_eq!(tight.state(), State::Ready);
        assert_eq!(tight.finish_cancel(&request), Err(Error::StaleRequest));
        assert!(tight.reap_cancelled(&producer, &request).unwrap());
        assert_eq!(tight.occupied_requests(), 0);
    }
}
