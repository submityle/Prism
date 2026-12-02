use prism_image::{ImageMipChain, MipGenerationSettings, TextureSemantic};
use prism_render_architecture::texture_streaming::TexturePageKey;
use std::collections::BTreeSet;

mod samplers {
    use super::*;
    include!("native_bound_layer_samplers.rs");
}

mod fallback {
    use super::*;
    include!("native_bound_layer_fallback.rs");
}

fn patterned_image(row: usize, width: u32, height: u32, edited: bool) -> Image {
    let mut bytes = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let texel = if row % 2 == 0 {
                let red = (32 + 191 * x / (width - 1).max(1)) as u8;
                let green = (32 + 191 * y / (height - 1).max(1)) as u8;
                [
                    if edited { 255 - red } else { red },
                    green,
                    (48 + ((x * 3 + y * 5 + row as u32 * 7) % 11) * 15) as u8,
                    255,
                ]
            } else {
                [
                    (96 + 64 * x / (width - 1).max(1)) as u8,
                    (96 + 64 * y / (height - 1).max(1)) as u8,
                    245,
                    if SEMANTICS[row] == 11 {
                        (4 + (x + y) % 8) as u8
                    } else {
                        240
                    },
                ]
            };
            bytes.extend(texel);
        }
    }
    let chain = ImageMipChain::generate(
        width,
        height,
        &bytes,
        MipGenerationSettings {
            semantic: if row % 2 == 0 {
                TextureSemantic::ColorSrgb
            } else {
                TextureSemantic::NormalMap
            },
            ..Default::default()
        },
    )
    .unwrap();
    Image::from_mip_chain(
        &chain,
        rhi::TextureFormat::Rgba8Unorm,
        rhi::SamplerDescriptor {
            min_filter: rhi::FilterMode::Linear,
            mag_filter: rhi::FilterMode::Linear,
            ..Default::default()
        },
    )
    .unwrap()
}

fn mip_for_image(image: &Image, footprint: f32) -> u32 {
    let lod = (footprint * image.extent().width.max(image.extent().height) as f32)
        .max(1.0)
        .log2();
    samplers::image_mip_pair(image, lod).0
}

/// Independent ordinary bilinear interpolation in source mip coordinates. The
/// default Native atlas clamps source edges and samples a single selected mip.
fn sample_image_mip(image: &Image, semantic: u32, mip: u32, uv: [f32; 2]) -> [f32; 4] {
    let mip = mip.min(image.mip_level_count() - 1);
    let extent = image.mip_extent(mip).unwrap();
    let bytes = image.mip_data(mip).unwrap();
    let x = uv[0].clamp(0.0, 1.0) * extent.width as f32 - 0.5;
    let y = uv[1].clamp(0.0, 1.0) * extent.height as f32 - 0.5;
    let tx = x - x.floor();
    let ty = y - y.floor();
    let fetch = |dx: i32, dy: i32| {
        let ix = (x.floor() as i32 + dx).clamp(0, extent.width as i32 - 1) as usize;
        let iy = (y.floor() as i32 + dy).clamp(0, extent.height as i32 - 1) as usize;
        samplers::image_texel_to_linear(
            semantic,
            core::array::from_fn::<_, 4, _>(|i| {
                f32::from(bytes[(iy * extent.width as usize + ix) * 4 + i]) / 255.0
            }),
        )
    };
    let a = fetch(0, 0);
    let b = fetch(1, 0);
    let c = fetch(0, 1);
    let d = fetch(1, 1);
    samplers::image_texel_from_linear(
        semantic,
        core::array::from_fn(|i| {
            (a[i] * (1.0 - tx) + b[i] * tx) * (1.0 - ty) + (c[i] * (1.0 - tx) + d[i] * tx) * ty
        }),
    )
}

struct MipProvider<'a> {
    response: &'a MaterialRuntimeResponse,
    images: &'a [Image; 6],
    force_tail: bool,
}

impl LayeredSurfaceProvider for MipProvider<'_> {
    fn terminal(
        &self,
        schema: ClosureSchemaId,
        hash: u64,
        context: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        let gradients = context.uv_footprint?;
        let footprint = gradients
            .into_iter()
            .map(|g| (g[0] * g[0] + g[1] * g[1]).sqrt())
            .fold(0.0f32, f32::max);
        sampled_layer_terminal(self.response, schema, hash, context, |row| {
            let image = &self.images[row];
            Some(if self.force_tail {
                sample_image_mip(
                    image,
                    self.response.record.textures[row].semantic,
                    image.mip_level_count() - 1,
                    context.uv,
                )
            } else {
                samplers::image_sample(
                    image,
                    self.response.record.textures[row].semantic,
                    footprint,
                    context.uv,
                )
            })
        })
    }
    fn parameter_blend(
        &self,
        _: &OpticalProgram,
        _: OpticalNodeId,
        _: Option<&DirectionalParameterBlock>,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        None
    }
}

fn expected_pages(
    images: &[Image; 6],
    slots: &[prism_render_app::BindlessSlot; 6],
    width: u32,
    height: u32,
) -> BTreeSet<TexturePageKey> {
    expected_pages_transformed(images, slots, width, height, [1.0; 2], [0.0; 2])
}

fn expected_pages_transformed(
    images: &[Image; 6],
    slots: &[prism_render_app::BindlessSlot; 6],
    width: u32,
    height: u32,
    scale: [f32; 2],
    bias: [f32; 2],
) -> BTreeSet<TexturePageKey> {
    let gradients = [
        [2.0 * scale[0] / width as f32, 0.0],
        [0.0, -2.0 * scale[1] / height as f32],
    ];
    let footprint = gradients
        .into_iter()
        .map(|g| (g[0] * g[0] + g[1] * g[1]).sqrt())
        .fold(0.0f32, f32::max);
    let mut pages = BTreeSet::new();
    for row in 0..images.len() {
        for y in height / 4..height * 3 / 4 {
            for x in width / 4..width * 3 / 4 {
                let u = (2.0 * (x as f32 + 0.5) / width as f32 - 0.5) * scale[0] + bias[0];
                let v = (1.5 - 2.0 * (y as f32 + 0.5) / height as f32) * scale[1] + bias[1];
                pages.extend(samplers::image_sample_pages_grad(
                    &images[row],
                    slots[row].index,
                    footprint,
                    [u, v],
                    gradients,
                    8,
                ));
            }
        }
    }
    pages
}

fn settle_refined_pages(app: &mut App, images: &[Image; 6], ids: &[AssetId<Image>; 6]) {
    settle_refined_pages_transformed(app, images, ids, [1.0; 2], [0.0; 2]);
}

fn settle_refined_pages_transformed(
    app: &mut App,
    images: &[Image; 6],
    ids: &[AssetId<Image>; 6],
    scale: [f32; 2],
    bias: [f32; 2],
) {
    // Only real frame submissions may produce demand. The harness never calls
    // scheduler.set_feedback or injects an atlas/source/page-table publication.
    for _ in 0..40 {
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue()
            .gate
            .take_pipelines();
        app.sub_app_mut(RenderApp)
            .unwrap()
            .world
            .insert_resource(RenderFrameStats::default());
        app.update();
        drain_frame(app);
        let render = app.get_sub_app(RenderApp).unwrap();
        let materials = render.world.resource::<RenderMaterials>();
        let slots = ids.map(|id| materials.texture_slot(id));
        if slots.iter().any(Option::is_none) {
            continue;
        }
        let slots = slots.map(Option::unwrap);
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime();
        let Some(key) = render
            .world
            .resource::<SurfaceViewTargets<WgpuDevice>>()
            .iter(runtime)
            .next()
            .map(|(key, _)| key)
        else {
            continue;
        };
        let wanted = expected_pages_transformed(images, &slots, key.width, key.height, scale, bias);
        let scheduler = render.world.resource::<NativeVtScheduler>();
        let owner = render
            .world
            .resource::<prism_render_app::NativeMaterialVt<WgpuDevice>>();
        let stats = render.world.resource::<RenderFrameStats>();
        if scheduler.is_ready()
            && stats.frames_submitted == 1
            && stats.draws_queued == 1
            && stats.draws_recorded == 1
            && stats.frames_failed == 0
            && owner.active_residency().is_some_and(|residency| {
                wanted
                    .iter()
                    .all(|page| residency.pages.iter().any(|(resident, _)| resident == page))
            })
        {
            // Prepare publishes before Queue. This actual submitted frame
            // consumed the authenticated active mapping, not a desired plan.
            // A further frame can legitimately expire old feedback and begin
            // another upload, so it is not evidence for these pixels.
            return;
        }
    }
    panic!(
        "default Native frame never refined its real texture demand: {:?}; feedback: {:?}",
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<NativeVtScheduler>()
            .plan(),
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<prism_render_app::NativeVtFeedbackStatus>()
    );
}

#[test]
fn native_main_world_layer_mips_refine_from_real_feedback_and_filter_rectangular_images() {
    for swapped in [false, true] {
        let Some((gate, instance)) = require_adapter() else {
            return;
        };
        let mut app = App::new();
        app.add_plugins(PrismRenderPlugin::with_config(
            instance,
            RenderAppConfig::new(rhi::Extent3d::new_2d(8, 8)).with_material_virtual_texture(
                NativeVtConfig {
                    page_size: 8,
                    gutter_px: 1,
                    tiles_per_row: 8,
                    atlas_layers: 2,
                    max_entries: 128,
                    format: MaterialVtFormat::Rgba8Unorm,
                },
            ),
        ));
        app.add_plugins(PrismVisibilityPlugin);
        let mut images: [Image; 6] = core::array::from_fn(|row| {
            let (width, height) = [(20, 12), (12, 36), (36, 20)][row / 2];
            patterned_image(row, width, height, false)
        });
        let mut arena = Assets::new();
        let ids = core::array::from_fn(|row| arena.insert(images[row].clone()).id());
        app.world_mut().insert_resource(arena);
        let response = textured_asset_with_images(swapped, &images);
        let tables = table_for_response(&response);
        let fixture =
            scene_fixture_with_record(&mut app, tables.clone(), DynamicChannels::NONE, |_| {
                response.record.clone()
            });
        app.world_mut()
            .resource_mut::<PrismRenderScene>()
            .publish_material_runtime_response_with_textures(
                response.clone(),
                DynamicChannels::NONE,
                tables,
                ids.iter()
                    .zip(SEMANTICS)
                    .map(|(&id, semantic)| (semantic, TextureRequest::Image(id)))
                    .collect(),
            )
            .unwrap();
        gate.release(
            &app.get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .queue()
                .inner,
        );
        let mut prior_slots = None;
        let mut prior_feedback_pipeline = None;
        let execution_epoch = app.world().resource::<PrismRenderScene>().execution_epoch();
        for (width, height) in [(8, 8), (16, 12), (32, 32)] {
            app.world_mut()
                .resource_mut::<prism_render_app::RenderIntent>()
                .viewport = prism_render_app::RenderViewport::new(width, height);
            app.world_mut()
                .get_mut::<PrismCamera>(fixture.camera)
                .unwrap()
                .viewport = [0, 0, width, height];
            settle_refined_pages(&mut app, &images, &ids);
            let actual = texture_readback_with_provider(
                &app,
                &response,
                &MipProvider {
                    response: &response,
                    images: &images,
                    force_tail: false,
                },
                &format!("refined swap={swapped} {width}x{height}"),
            );
            let tail = reference_pixels_with_provider(
                &response,
                width,
                height,
                &MipProvider {
                    response: &response,
                    images: &images,
                    force_tail: true,
                },
            );
            assert!(
                actual
                    .iter()
                    .zip(tail)
                    .any(|(a, b)| (0..15).any(|lane| (a[lane] - b[lane]).abs() > 0.005)),
                "a pinned-tail-only image must not pass the detail acceptance"
            );
            let render = app.get_sub_app(RenderApp).unwrap();
            let slots = ids.map(|id| {
                render
                    .world
                    .resource::<RenderMaterials>()
                    .texture_slot(id)
                    .unwrap()
            });
            if let Some(previous) = prior_slots {
                assert_eq!(slots, previous);
            }
            prior_slots = Some(slots);
            gate.take_pipelines();
            app.update();
            drain_frame(&app);
            let pipelines = gate.take_pipelines();
            // The final dispatch belongs to the feedback graph. Its pipeline
            // survives resize; the output display transform has its own
            // target-dependent cache and can legitimately change on resize.
            let feedback_pipeline = *pipelines.last().unwrap();
            assert!(matches!(feedback_pipeline, SubmittedPipeline::Compute(_)));
            if let Some(previous) = prior_feedback_pipeline {
                assert_eq!(
                    feedback_pipeline, previous,
                    "feedback resize reuses its executable"
                );
            }
            prior_feedback_pipeline = Some(feedback_pipeline);
            let before = app
                .get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<prism_render_app::NativeVtFeedbackStatus>()
                .clone();
            assert_eq!(before.supported, Some(true));
            assert!(before.completed > 0 && before.requests > 0);
            assert_eq!(before.errors, 0, "{before:?}");
            app.update();
            drain_frame(&app);
            assert_eq!(
                gate.take_pipelines(),
                pipelines,
                "quiet frames preserve every submitted pipeline"
            );
            let after = app
                .get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<prism_render_app::NativeVtFeedbackStatus>();
            assert_eq!(
                after.allocations, before.allocations,
                "quiet frames reuse GPU buffers and bind groups"
            );
            assert!(after.reuses > before.reuses);
            assert_eq!(
                app.world().resource::<PrismRenderScene>().execution_epoch(),
                execution_epoch
            );
        }
        images[0] = patterned_image(0, 28, 20, true);
        *app.world_mut()
            .resource_mut::<Assets<Image>>()
            .get_mut(ids[0])
            .unwrap() = images[0].clone();
        settle_refined_pages(&mut app, &images, &ids);
        texture_readback_with_provider(
            &app,
            &response,
            &MipProvider {
                response: &response,
                images: &images,
                force_tail: false,
            },
            "hot replacement mip geometry",
        );
        let render = app.get_sub_app(RenderApp).unwrap();
        let slots = ids.map(|id| {
            render
                .world
                .resource::<RenderMaterials>()
                .texture_slot(id)
                .unwrap()
        });
        assert_eq!(Some(slots), prior_slots);
        // Readback may finish physically before Prism's creator-queue proof.
        // That must not authorize reuse of the draw or feedback allocations.
        gate.block();
        app.update();
        let render = app.get_sub_app(RenderApp).unwrap();
        let execution = render.world.resource::<NativeFrameExecution>();
        assert_eq!(execution.phase(), NativeFramePhase::Submitted);
        assert_eq!(
            execution.graph_count(),
            2,
            "main and feedback are real native graphs"
        );
        let before = render
            .world
            .resource::<prism_render_app::NativeVtFeedbackStatus>()
            .clone();
        let (key, target) = target_snapshot(&app);
        render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue()
            .inner
            .read_texture_rgba16f(target.texture(), key.width, key.height)
            .unwrap();
        app.update();
        let render = app.get_sub_app(RenderApp).unwrap();
        assert_eq!(
            render.world.resource::<NativeFrameExecution>().phase(),
            NativeFramePhase::Failed
        );
        let stopped = render.world.resource::<NativeFrameExecution>();
        assert_eq!(stopped.submissions(), 0);
        assert_eq!(
            stopped.failure(),
            Some("native graph submission failed: CompletionUnconfirmed")
        );
        assert_eq!(
            render
                .world
                .resource::<prism_render_app::SurfaceViewQueues>()
                .error(),
            Some(prism_render_app::SurfaceViewQueueError::ExecutionFailed)
        );
        let blocked = render
            .world
            .resource::<prism_render_app::NativeVtFeedbackStatus>();
        assert_eq!(blocked.submissions, before.submissions);
        assert_eq!(blocked.allocations, before.allocations);
        assert_eq!(blocked.reuses, before.reuses);
        gate.release(
            &render
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .queue()
                .inner,
        );
        drain_frame(&app);
        settle_refined_pages(&mut app, &images, &ids);
        texture_readback_with_provider(
            &app,
            &response,
            &MipProvider {
                response: &response,
                images: &images,
                force_tail: false,
            },
            "feedback completion proof recovery",
        );
        // Extreme real UV minification must still address the actual source
        // tail. Its requested LOD exceeds every source's largest legal mip.
        let mesh_id = app
            .world()
            .resource::<Assets<Mesh>>()
            .iter()
            .next()
            .unwrap()
            .0;
        let current = app.world().resource::<Assets<Mesh>>().get(mesh_id).unwrap();
        let mut replacement = Mesh::new(current.primitive_topology());
        for (attribute, values) in current.attributes() {
            let values = if attribute.shader_location == 2 {
                VertexAttributeValues::Float32x2(vec![
                    [0.0, 0.0],
                    [32.0, 0.0],
                    [32.0, 32.0],
                    [0.0, 32.0],
                ])
            } else {
                values.clone()
            };
            replacement
                .insert_attribute(attribute.clone(), values)
                .unwrap();
        }
        replacement.with_indices(current.indices().unwrap().clone());
        replacement.with_submeshes(current.submeshes().to_vec());
        *app.world_mut()
            .resource_mut::<Assets<Mesh>>()
            .get_mut(mesh_id)
            .unwrap() = replacement;
        settle_textures(&mut app);
        texture_readback_with_provider(
            &app,
            &response,
            &MipProvider {
                response: &response,
                images: &images,
                force_tail: true,
            },
            "extreme UV minification clamps to the real tail",
        );
    }
}
