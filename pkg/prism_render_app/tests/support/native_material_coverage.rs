// Main-world publication, default raster/identity/composite and actual readback.
// No seeded GBuffer, replacement recorder, or injected material/texture rows.

#[test]
fn native_main_world_masked_and_dissolve_coverage_control_surface_identity() {
    use prism_render_material::MaterialRenderClass::{Masked, MaskedTwoSided, Opaque};
    for class in [Masked, MaskedTwoSided, Opaque] {
        let Some((gate, instance)) = require_adapter() else {
            return;
        };
        let mut app = App::new();
        app.add_plugins(PrismRenderPlugin::with_config(
            instance,
            RenderAppConfig::new(rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT)),
        ));
        app.add_plugins(PrismVisibilityPlugin);
        let tables = MaterialExecutionTables::builtin();
        let fixture =
            scene_fixture_with_record(&mut app, tables.clone(), DynamicChannels::NONE, |handle| {
                let mut record = fallback_material_record(handle, 1);
                record.render_class = class;
                record.response_plan = ShadingPlan::single_builtin(BuiltinProgram::Unlit);
                record.surface.base_color = [0.6, 0.2, 0.8, 1.0];
                record
            });
        let queue = &app
            .get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue()
            .inner;
        gate.release(queue);
        app.update();
        assert!(app
            .get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .wait_idle());
        app.update();
        let mut pipelines = None;
        assert!(app
            .get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .wait_idle());
        // Include the exact cutoff, multiplied opacity, procedural partial cut,
        // fully dissolved zero-cutoff geometry, and identity restoration.
        for (alpha, opacity, cutoff, dissolve) in [
            (0.49, 1.0, 0.5, 0.0),
            (0.5, 1.0, 0.5, 0.0),
            (0.8, 0.5, 0.5, 0.0),
            (1.0, 1.0, 0.5, 0.25),
            (1.0, 1.0, 0.5, 0.65),
            (1.0, 1.0, 0.0, 1.0),
            (1.0, 1.0, 0.5, 0.0),
        ] {
            let mut record = app
                .world()
                .resource::<PrismRenderScene>()
                .material_records()
                .find(|record| record.handle == fixture.material)
                .unwrap()
                .clone();
            record.revision += 1;
            record.surface.base_color[3] = alpha;
            record.surface.geometry_opacity = opacity;
            record.surface.alpha_cutoff = cutoff;
            app.world_mut()
                .resource_mut::<PrismRenderScene>()
                .publish_material_bundle(
                    record,
                    DynamicChannels {
                        dissolve,
                        ..DynamicChannels::NONE
                    },
                    tables.clone(),
                )
                .unwrap();
            gate.take_pipelines();
            app.update();
            assert!(app
                .get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .wait_idle());
            let (key, target) = target_snapshot(&app);
            let render = app.get_sub_app(RenderApp).unwrap();
            let queue = render
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .queue();
            let normals = queue
                .read_texture_rgba16f(target.normal_texture(), key.width, key.height)
                .unwrap();
            let hdr = queue
                .read_texture_rgba16f(target.texture(), key.width, key.height)
                .unwrap();
            let ids = queue
                .inner
                .read_texture_r32uint(target.surface_id_texture(), key.width, key.height)
                .unwrap();
            let responses = response_readback(queue, target);
            let submitted = gate.take_pipelines();
            assert!(!submitted.is_empty(), "no submitted frame for {class:?}, alpha={alpha}, opacity={opacity}, dissolve={dissolve}: {:?}; {:?}",
                render.world.resource::<RenderFrameStats>(), render.world.resource::<NativeFrameExecution>());
            if let Some(previous) = &pipelines {
                assert_eq!(
                    &submitted, previous,
                    "coverage edits must reuse submitted pipelines"
                );
            } else {
                pipelines = Some(submitted);
            }
            for y in 0..key.height {
                for x in 0..key.width {
                    let index = (y * key.width + x) as usize;
                    let in_mesh = x >= key.width / 4
                        && x < key.width * 3 / 4
                        && y >= key.height / 4
                        && y < key.height * 3 / 4;
                    let uv = [
                        2.0 * (x as f32 + 0.5) / key.width as f32 - 0.5,
                        1.5 - 2.0 * (y as f32 + 0.5) / key.height as f32,
                    ];
                    let coverage = prism_render_shading::evaluate_material_coverage(
                        class, alpha, opacity, 1.0, cutoff, dissolve, uv,
                    )
                    .unwrap()
                    .coverage;
                    if in_mesh && coverage > 0.0 {
                        assert_eq!(normals[index][3], 1.0, "covered {class:?} {x},{y}");
                        assert_eq!(ids[index], fixture.material.index);
                        for (c, expected) in [0.6, 0.2, 0.8].into_iter().enumerate() {
                            assert!((hdr[index][c] - expected).abs() <= 0.004);
                            assert!((responses[index][c] - expected).abs() <= 0.003);
                        }
                        assert_eq!(responses[index][15], 1.0);
                    } else {
                        assert_eq!(
                            normals[index], [0.0; 4],
                            "hole {class:?} alpha={alpha} dissolve={dissolve} {x},{y}"
                        );
                        // The ID attachment clears to zero; normal alpha is
                        // the authoritative occupancy bit, not an ID sentinel.
                        assert_eq!(ids[index], 0);
                        assert_eq!(&hdr[index][..3], &[0.0; 3]);
                        assert_eq!(responses[index], [0.0; 16]);
                    }
                }
            }
        }
    }
}

#[test]
fn native_main_world_masked_image_alpha_updates_actual_holes() {
    use prism_image::{Image, ImageMipChain, MipGenerationSettings, TextureSemantic};
    use prism_render_app::{NativeVtConfig, TextureRequest};
    use prism_render_material::{
        MaterialRenderClass, MaterialVtFormat, MaterialVtSourceDescriptor, MaterialVtSourceSnapshot,
    };
    use prism_render_material_authoring::MaterialVtAuthoringBinding;
    let Some((gate, instance)) = require_adapter() else {
        return;
    };
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        instance,
        RenderAppConfig::new(rhi::Extent3d::new_2d(8, 8)).with_material_virtual_texture(
            NativeVtConfig {
                page_size: 4,
                gutter_px: 1,
                tiles_per_row: 2,
                atlas_layers: 1,
                max_entries: 4,
                format: MaterialVtFormat::Rgba8Unorm,
            },
        ),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    let make_image = |edited: bool| {
        let bytes: Vec<u8> = (0..16)
            .flat_map(|i| {
                let high = ((i % 4 + i / 4) % 2 == 0) != edited;
                [128, 64, 192, if high { 204 } else { 51 }]
            })
            .collect();
        let chain = ImageMipChain::generate(
            4,
            4,
            &bytes,
            MipGenerationSettings {
                semantic: TextureSemantic::ColorLinear,
                ..Default::default()
            },
        )
        .unwrap();
        Image::from_mip_chain(
            &chain,
            rhi::TextureFormat::Rgba8Unorm,
            rhi::SamplerDescriptor::default(),
        )
        .unwrap()
    };
    let image = make_image(false);
    let mut images = Assets::new();
    let id = images.insert(image.clone()).id();
    app.world_mut().insert_resource(images);
    let document = parse_materialx(r#"<materialx><nodegraph name="surface">
        <image name="color" type="color3" file="coverage.png"/>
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
                    4,
                    4,
                    1,
                    4,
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
    let mut response = artifact
        .compile_runtime_response(SceneMaterialHandle::new(1, 1), 1)
        .unwrap();
    response.record.render_class = MaterialRenderClass::Masked;
    response.record.surface.base_color = [1.0; 4];
    response.record.surface.alpha_cutoff = 0.5;
    let tables = MaterialExecutionTables::builtin();
    let fixture =
        scene_fixture_with_record(&mut app, tables.clone(), DynamicChannels::NONE, |_| {
            response.record.clone()
        });
    app.world_mut()
        .resource_mut::<PrismRenderScene>()
        .publish_material_runtime_response_with_textures(
            response,
            DynamicChannels::NONE,
            tables,
            vec![(0, TextureRequest::Image(id))],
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
    let mut prior = None;
    for edited in [false, true] {
        if edited {
            *app.world_mut()
                .resource_mut::<Assets<Image>>()
                .get_mut(id)
                .unwrap() = make_image(true);
        }
        let mut ready_before = false;
        let mut settled = false;
        for _ in 0..40 {
            app.update();
            assert!(app
                .get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .wait_idle());
            let render = app.get_sub_app(RenderApp).unwrap();
            let materials = render.world.resource::<RenderMaterials>();
            let slot = materials.texture_slot(id);
            let scheduler = render
                .world
                .resource::<prism_render_app::NativeVtScheduler>();
            let ready = scheduler.is_ready()
                && slot.is_some_and(|slot| {
                    scheduler.plan().is_some_and(|plan| {
                        plan.residency
                            .pages
                            .iter()
                            .any(|(page, _)| page.texture == slot.index && page.mip == 0)
                            || plan.residency.portable.contains(&slot.index)
                    })
                });
            if ready_before
                && ready
                && render.world.resource::<NativeFrameExecution>().submissions() > 0
            {
                settled = true;
                break;
            }
            ready_before = ready;
        }
        assert!(
            settled,
            "real fine page and a consuming normal frame must complete"
        );
        let (key, target) = target_snapshot(&app);
        let render = app.get_sub_app(RenderApp).unwrap();
        let queue = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue();
        let normals = queue
            .read_texture_rgba16f(target.normal_texture(), key.width, key.height)
            .unwrap();
        let ids = queue
            .inner
            .read_texture_r32uint(target.surface_id_texture(), key.width, key.height)
            .unwrap();
        let hdr = queue
            .read_texture_rgba16f(target.texture(), key.width, key.height)
            .unwrap();
        let albedo = queue
            .read_texture_rgba8(target.albedo_texture(), key.width, key.height)
            .unwrap();
        let surface_data = queue
            .read_texture_rgba16f(target.surface_data_texture(), key.width, key.height)
            .unwrap();
        let material = render
            .world
            .resource::<RenderMaterials>()
            .registry()
            .record_at(fixture.material.index)
            .unwrap();
        assert_eq!(material.render_class, MaterialRenderClass::Masked);
        assert_eq!(material.textures.len(), 1);
        let mut survivors = 0;
        for y in 2..6 {
            for x in 2..6 {
                let index = (y * 8 + x) as usize;
                let high = (((x - 2 + 5 - y) % 2) == 0) != edited;
                assert_eq!(
                    normals[index][3],
                    f32::from(u8::from(high)),
                    "sampled image alpha {x},{y} edit={edited}, albedo={:?}, data={:?}, row={:?}, plan={:?}",
                    &albedo[index * 4..index * 4 + 4], surface_data[index], material.textures[0],
                    render.world.resource::<prism_render_app::NativeVtScheduler>().plan()
                );
                if high {
                    survivors += 1;
                    assert_eq!(ids[index], fixture.material.index);
                    for (c, encoded) in [128.0_f32 / 255.0, 64.0 / 255.0, 192.0 / 255.0]
                        .into_iter()
                        .enumerate()
                    {
                        let expected = ((encoded + 0.055) / 1.055).powf(2.4);
                        assert!((hdr[index][c] - expected).abs() <= 0.004);
                    }
                } else {
                    assert_eq!(&hdr[index][..3], &[0.0; 3]);
                }
            }
        }
        assert_eq!(survivors, 8);
        if let Some(old) = prior {
            assert_ne!(
                normals, old,
                "same Image identity hot update must move the actual holes"
            );
        }
        prior = Some(normals);
    }
}
