use std::cell::Cell;

#[test]
fn native_main_world_nonlayered_vt_samples_authored_color() {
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
                tiles_per_row: 4,
                atlas_layers: 1,
                max_entries: 16,
                format: MaterialVtFormat::Rgba8Unorm,
            },
        ),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    let image = patterned_image(0, 21, 13, false);
    let mut images = Assets::new();
    let image_id = images.insert(image.clone()).id();
    app.world_mut().insert_resource(images);
    let document = parse_materialx(r#"<materialx><nodegraph name="surface">
        <image name="color" type="color3" file="color.png"/>
        <open_pbr_surface name="surface"><input name="base_color" type="color3" nodename="color"/></open_pbr_surface>
        </nodegraph></materialx>"#).unwrap();
    let mut artifact = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("surface", "surface"),
        [MaterialVtAuthoringBinding {
            graph: "surface".into(),
            node: "color".into(),
            semantic: 0,
            bindless_index: 90,
            generation: 7,
            sampler_index: 90,
            source: MaterialVtSourceSnapshot::new(
                MaterialVtSourceDescriptor::new(
                    900,
                    21,
                    13,
                    1,
                    8,
                    image.mip_level_count() as u8,
                    MaterialVtFormat::Rgba8Unorm,
                )
                .unwrap(),
                (0..image.mip_level_count())
                    .flat_map(|mip| image.mip_data(mip).unwrap().iter().copied())
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        }],
    )
    .unwrap();
    artifact.plan = ShadingPlan::single_builtin(BuiltinProgram::Unlit);
    let response = artifact
        .compile_runtime_response(SceneMaterialHandle::new(1, 1), 1)
        .unwrap();
    assert!(response.optical_program.is_none());
    let tables = MaterialExecutionTables::builtin();
    scene_fixture_with_record(&mut app, tables.clone(), DynamicChannels::NONE, |_| {
        response.record.clone()
    });
    app.world_mut()
        .resource_mut::<PrismRenderScene>()
        .publish_material_runtime_response_with_textures(
            response.clone(),
            DynamicChannels::NONE,
            tables,
            vec![(0, TextureRequest::Image(image_id))],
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
    for _ in 0..16 {
        app.sub_app_mut(RenderApp)
            .unwrap()
            .world
            .insert_resource(RenderFrameStats::default());
        app.update();
        drain_frame(&app);
    }
    let (key, target) = target_snapshot(&app);
    let render = app.get_sub_app(RenderApp).unwrap();
    let scheduler = render.world.resource::<NativeVtScheduler>();
    assert!(scheduler.is_ready());
    let plan = scheduler.plan().unwrap();
    assert!(plan.stats.satisfied_demand > 0);
    let slot = render
        .world
        .resource::<RenderMaterials>()
        .texture_slot(image_id)
        .unwrap();
    let queue = render
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime()
        .queue();
    let actual = response_readback(queue, target);
    let hdr = queue
        .read_texture_rgba16f(target.texture(), key.width, key.height)
        .unwrap();
    let ids = queue
        .inner
        .read_texture_r32uint(target.surface_id_texture(), key.width, key.height)
        .unwrap();
    let requested_mip = mip_for_image(&image, 2.0 / key.width.min(key.height) as f32);
    let mut covered = 0;
    for y in 0..key.height {
        for x in 0..key.width {
            let index = (y * key.width + x) as usize;
            let inside = x >= key.width / 4
                && x < key.width * 3 / 4
                && y >= key.height / 4
                && y < key.height * 3 / 4;
            let mut expected = [0.0; 16];
            if inside {
                covered += 1;
                assert_eq!(ids[index], response.record.handle.index);
                let uv = [
                    2.0 * (x as f32 + 0.5) / key.width as f32 - 0.5,
                    1.5 - 2.0 * (y as f32 + 0.5) / key.height as f32,
                ];
                let mip = (requested_mip..image.mip_level_count())
                    .find(|&mip| {
                        let extent = image.mip_extent(mip).unwrap();
                        let page = TexturePageKey {
                            texture: slot.index,
                            layer: 0,
                            mip: mip as u8,
                            x: ((uv[0] * extent.width as f32 / 8.0).floor() as u32)
                                .min((extent.width - 1) / 8) as u16,
                            y: ((uv[1] * extent.height as f32 / 8.0).floor() as u32)
                                .min((extent.height - 1) / 8) as u16,
                        };
                        plan.residency
                            .pages
                            .iter()
                            .any(|(resident, _)| *resident == page)
                    })
                    .unwrap();
                let sampled = fold_material_texel(
                    0,
                    sample_image_mip(&image, 0, mip, uv),
                    response.record.surface.normal_scale,
                    sampled_material_defaults(&MaterialModulationParams {
                        base_color: response.record.surface.base_color,
                        ..Default::default()
                    }),
                );
                expected[0..3].copy_from_slice(&sampled.base_color);
                expected[15] = 1.0;
            }
            for lane in 0..16 {
                assert!(
                    (actual[index][lane] - expected[lane]).abs() <= 0.003,
                    "ordinary source-backed VT pixel {index} lane {lane}: {} != {}",
                    actual[index][lane],
                    expected[lane]
                );
            }
            for lane in 0..4 {
                let value = if lane == 3 {
                    expected[15]
                } else {
                    expected[lane]
                };
                assert!(
                    (hdr[index][lane] - value).abs() <= 0.004,
                    "ordinary source-backed VT HDR pixel {index} lane {lane}: {} != {value}",
                    hdr[index][lane]
                );
            }
        }
    }
    assert_eq!(covered, 16);
}

struct ResidentMipProvider<'a> {
    response: &'a MaterialRuntimeResponse,
    images: &'a [Image; 6],
    slots: [prism_render_app::BindlessSlot; 6],
    pages: BTreeSet<TexturePageKey>,
    page_size: u32,
    coarse_spatial_samples: Cell<usize>,
    shifted_address_errors: Cell<usize>,
}

impl LayeredSurfaceProvider for ResidentMipProvider<'_> {
    fn terminal(
        &self,
        schema: ClosureSchemaId,
        hash: u64,
        context: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        let footprint = context
            .uv_footprint?
            .into_iter()
            .map(|g| (g[0] * g[0] + g[1] * g[1]).sqrt())
            .fold(0.0f32, f32::max);
        sampled_layer_terminal(self.response, schema, hash, context, |row| {
            let image = &self.images[row];
            let finest = mip_for_image(image, footprint).min(image.mip_level_count() - 1);
            let uv = context.uv.map(|v| v.clamp(0.0, 1.0));
            let key = |mip| {
                let size = image.mip_extent(mip).unwrap();
                TexturePageKey {
                    texture: self.slots[row].index,
                    layer: 0,
                    mip: mip as u8,
                    x: ((uv[0] * size.width as f32 / self.page_size as f32).floor() as u32)
                        .min((size.width - 1) / self.page_size) as u16,
                    y: ((uv[1] * size.height as f32 / self.page_size as f32).floor() as u32)
                        .min((size.height - 1) / self.page_size) as u16,
                }
            };
            let mip =
                (finest..image.mip_level_count()).find(|&mip| self.pages.contains(&key(mip)))?;
            let extent = image.mip_extent(mip).unwrap();
            if mip > finest && extent.width.max(extent.height) > 1 {
                self.coarse_spatial_samples
                    .set(self.coarse_spatial_samples.get() + 1);
                let fine = key(finest);
                let coarse = key(mip);
                let fine_extent = image.mip_extent(finest).unwrap();
                let delta = mip - finest;
                let fine_texel = [
                    uv[0] * fine_extent.width as f32,
                    uv[1] * fine_extent.height as f32,
                ];
                let old_texel = fine_texel.map(|v| v * 2.0f32.powi(-(delta as i32)));
                let desired_texel = [uv[0] * extent.width as f32, uv[1] * extent.height as f32];
                if fine.x.checked_shr(delta).unwrap_or(0) != coarse.x
                    || fine.y.checked_shr(delta).unwrap_or(0) != coarse.y
                    || (0..2).any(|axis| (old_texel[axis] - desired_texel[axis]).abs() > 0.02)
                {
                    self.shifted_address_errors
                        .set(self.shifted_address_errors.get() + 1);
                }
            }
            Some(sample_image_mip(
                image,
                self.response.record.textures[row].semantic,
                mip,
                context.uv,
            ))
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

#[test]
fn native_main_world_npot_budgeted_fallback_preserves_source_coordinates() {
    for page_size in [1, 8] {
        for swapped in [false, true] {
            let Some((gate, instance)) = require_adapter() else {
                return;
            };
            let mut app = App::new();
            app.add_plugins(PrismRenderPlugin::with_config(
                instance,
                RenderAppConfig::new(rhi::Extent3d::new_2d(32, 32)).with_material_virtual_texture(
                    NativeVtConfig {
                        page_size,
                        gutter_px: 1,
                        tiles_per_row: 4,
                        atlas_layers: 1,
                        max_entries: 12,
                        format: MaterialVtFormat::Rgba8Unorm,
                    },
                ),
            ));
            app.add_plugins(PrismVisibilityPlugin);
            let images: [Image; 6] = core::array::from_fn(|row| {
                let (w, h) = [(21, 13), (13, 37), (37, 21)][row / 2];
                patterned_image(row, w, h, false)
            });
            let mut assets = Assets::new();
            let ids =
                core::array::from_fn::<_, 6, _>(|row| assets.insert(images[row].clone()).id());
            app.world_mut().insert_resource(assets);
            let response = textured_asset_with_images(swapped, &images);
            let tables = table_for_response(&response);
            let fixture =
                scene_fixture_with_record(&mut app, tables.clone(), DynamicChannels::NONE, |_| {
                    response.record.clone()
                });
            app.world_mut()
                .get_mut::<PrismCamera>(fixture.camera)
                .unwrap()
                .viewport = [0, 0, 32, 32];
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
            let mut admitted = false;
            for _ in 0..40 {
                app.sub_app_mut(RenderApp)
                    .unwrap()
                    .world
                    .insert_resource(RenderFrameStats::default());
                app.update();
                drain_frame(&app);
                let render = app.get_sub_app(RenderApp).unwrap();
                let scheduler = render.world.resource::<NativeVtScheduler>();
                let feedback = render
                    .world
                    .resource::<prism_render_app::NativeVtFeedbackStatus>();
                if scheduler.is_ready()
                    && feedback.completed > 0
                    && scheduler.plan().is_some_and(|plan| {
                        plan.stats.admitted_sources == 6
                            && plan.stats.detail_pages > 0
                            && !plan.unmet_demand.is_empty()
                    })
                {
                    admitted = true;
                    break;
                }
            }
            assert!(
                admitted,
                "budgeted default frames must reach a real coarse publication"
            );
            let render = app.get_sub_app(RenderApp).unwrap();
            let plan = render.world.resource::<NativeVtScheduler>().plan().unwrap();
            assert!(
                plan.rejected_sources.is_empty(),
                "legal NPOT sources must not be rejected"
            );
            assert_eq!(plan.stats.tail_pages, 6);
            assert!(plan.residency.pages.len() <= 12);
            let provider = ResidentMipProvider {
                response: &response,
                images: &images,
                slots: ids.map(|id| {
                    render
                        .world
                        .resource::<RenderMaterials>()
                        .texture_slot(id)
                        .unwrap()
                }),
                pages: plan.residency.pages.iter().map(|(page, _)| *page).collect(),
                page_size,
                coarse_spatial_samples: Cell::new(0),
                shifted_address_errors: Cell::new(0),
            };
            texture_readback_with_provider(
                &app,
                &response,
                &provider,
                &format!("NPOT budgeted fallback page={page_size} swapped={swapped}"),
            );
            assert!(
                provider.coarse_spatial_samples.get() > 0,
                "a constant 1x1 tail cannot prove spatial fallback"
            );
            assert!(
                provider.shifted_address_errors.get() > 0,
                "the oracle must exercise addresses the old shift would misplace"
            );
            assert_eq!(
                render
                    .world
                    .resource::<prism_render_app::NativeVtFeedbackStatus>()
                    .errors,
                0
            );
        }
    }
}
