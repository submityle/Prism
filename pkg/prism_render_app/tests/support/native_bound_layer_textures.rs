use prism_image::Image;
use prism_render_app::{
    NativeVtConfig, NativeVtScheduler, NativeVtSourceStatus, NativeVtSources, TextureRequest,
};
use prism_render_material::{
    MaterialVtFormat, MaterialVtSourceDescriptor, MaterialVtSourceSnapshot,
};
use prism_render_material_authoring::MaterialVtAuthoringBinding;
use prism_render_shading::{
    apply_tangent_space_normal, fold_material_texel, sampled_material_defaults,
    MaterialModulationParams, TangentBasis,
};

const TEXELS: [[u8; 4]; 6] = [
    [224, 128, 64, 255],
    [170, 128, 245, 20],
    [72, 198, 228, 255],
    [108, 176, 245, 210],
    [180, 92, 204, 255],
    [142, 98, 249, 35],
];
const SEMANTICS: [u32; 6] = [0, 11, 0, 3, 0, 11];

fn source_image(texel: [u8; 4]) -> Image {
    Image::new(
        rhi::Extent3d::new_2d(1, 1),
        rhi::TextureFormat::Rgba8Unorm,
        texel.to_vec(),
    )
    .unwrap()
}

fn textured_asset(swapped: bool) -> MaterialRuntimeResponse {
    textured_asset_with_images(swapped, &core::array::from_fn(|i| source_image(TEXELS[i])))
}

fn textured_asset_with_images(swapped: bool, images: &[Image; 6]) -> MaterialRuntimeResponse {
    let (mut artifact, terminals) = layered_asset(swapped);
    let document = parse_materialx(
        r#"<materialx><nodegraph name="surface">
        <image name="a_color" type="color3" file="a.png"/>
        <image name="a_normal" type="vector3" file="an.png"/>
        <image name="b_color" type="color3" file="b.png"/>
        <image name="b_normal" type="vector3" file="bn.png"/>
        <image name="c_color" type="color3" file="c.png"/>
        <image name="c_normal" type="vector3" file="cn.png"/>
        <open_pbr_surface name="surface">
          <input name="base_color" type="color3" nodename="a_color"/>
        </open_pbr_surface>
        </nodegraph></materialx>"#,
    )
    .unwrap();
    let bindings = [
        "a_color", "a_normal", "b_color", "b_normal", "c_color", "c_normal",
    ]
    .into_iter()
    .enumerate()
    .map(|(index, node)| MaterialVtAuthoringBinding {
        graph: "surface".into(),
        node: node.into(),
        semantic: SEMANTICS[index],
        // Authoring addresses intentionally differ from runtime allocations.
        bindless_index: 90 + index as u32,
        generation: 7,
        sampler_index: 90,
        source: MaterialVtSourceSnapshot::new(
            MaterialVtSourceDescriptor::new(
                900 + index as u32,
                images[index].extent().width,
                images[index].extent().height,
                1,
                8,
                images[index].mip_level_count() as u8,
                MaterialVtFormat::Rgba8Unorm,
            )
            .unwrap(),
            (0..images[index].mip_level_count())
                .flat_map(|mip| images[index].mip_data(mip).unwrap().iter().copied())
                .collect::<Vec<_>>(),
        )
        .unwrap(),
    });
    artifact.textures = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("surface", "surface"),
        bindings,
    )
    .unwrap()
    .textures;
    let mut response = artifact
        .compile_runtime_response_with_bound_directional_resolver(
            SceneMaterialHandle::new(1, 1),
            1,
            &|schema: ClosureSchemaId, hash: u64| {
                (schema == ClosureSchemaId::new(71))
                    .then(|| terminals.get(hash.checked_sub(1)? as usize).copied())
                    .flatten()
            },
        )
        .unwrap();
    response
        .bind_layer_texture_partition(0, &[2, 2, 2])
        .unwrap();
    response
}

struct TexturedProvider<'a> {
    response: &'a MaterialRuntimeResponse,
    texels: &'a [[u8; 4]; 6],
}

impl LayeredSurfaceProvider for TexturedProvider<'_> {
    fn terminal(
        &self,
        schema: ClosureSchemaId,
        hash: u64,
        context: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        sampled_layer_terminal(self.response, schema, hash, context, |row| {
            Some(self.texels[row].map(|v| f32::from(v) / 255.0))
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

fn sampled_layer_terminal(
    response: &MaterialRuntimeResponse,
    schema: ClosureSchemaId,
    hash: u64,
    context: &LayeredShadingContext,
    mut sample: impl FnMut(usize) -> Option<[f32; 4]>,
) -> Option<LayeredTerminal> {
    let program = response.optical_program.as_ref()?;
    let block = response.record.optical_parameters.as_ref()?;
    let mut terminal = AssetProvider { program, block }.terminal(schema, hash, context)?;
    let index = block.layout().slots().iter().position(|slot| {
            program.nodes().iter().any(|node| node.id == slot.node && matches!(node.op,
                OpticalOp::SurfaceClosure { schema: s, content_hash: h } if s == schema && h == hash))
        })?;
    let parameters = block.terminals()[index].parameters;
    let mut sampled = sampled_material_defaults(&MaterialModulationParams {
        base_color: parameters.base_color,
        normal_scale: parameters.normal_scale,
        ..Default::default()
    });
    let range = block.texture_ranges()[index];
    for row in range.start as usize..(range.start + range.count) as usize {
        sampled = fold_material_texel(
            response.record.textures[row].semantic,
            sample(row)?,
            parameters.normal_scale,
            sampled,
        );
        if !sampled.texture_contract_valid {
            return None;
        }
    }
    let normalize = |v: [f32; 3]| {
        let length = v.iter().map(|v| v * v).sum::<f32>().sqrt();
        v.map(|v| v / length)
    };
    let normal = normalize(terminal.normal);
    let dot = (0..3).map(|i| normal[i] * terminal.tangent[i]).sum::<f32>();
    let tangent = normalize(core::array::from_fn(|i| {
        terminal.tangent[i] - normal[i] * dot
    }));
    let bitangent = [
        normal[1] * tangent[2] - normal[2] * tangent[1],
        normal[2] * tangent[0] - normal[0] * tangent[2],
        normal[0] * tangent[1] - normal[1] * tangent[0],
    ];
    terminal.surface.base_color = sampled.base_color;
    terminal.surface.geometry_opacity = prism_render_material::directional_codegen::terminal_geometry_coverage(
        parameters.geometry_opacity, sampled.base_alpha,
    ).ok()?;
    terminal.surface.normal_variance = sampled.offline_normal_variance;
    terminal.normal = apply_tangent_space_normal(
        TangentBasis {
            tangent,
            bitangent,
            degenerate: false,
        },
        normal,
        sampled.normal_tangent,
    );
    terminal.tangent = tangent;
    Some(terminal)
}

fn drain_frame(app: &App) {
    assert!(app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime()
        .wait_idle());
}

fn settle_textures(app: &mut App) {
    // Source extraction follows main-world publication; upload then needs an
    // actual queue completion before the next frame may consume the VT slice.
    for _ in 0..5 {
        app.sub_app_mut(RenderApp)
            .unwrap()
            .world
            .insert_resource(RenderFrameStats::default());
        app.update();
        drain_frame(app);
    }
}

fn reject_unavailable_texture_frames(app: &mut App) {
    for _ in 0..5 {
        app.sub_app_mut(RenderApp)
            .unwrap()
            .world
            .insert_resource(RenderFrameStats::default());
        app.update();
        drain_frame(app);
        let render = app.get_sub_app(RenderApp).unwrap();
        assert!(!render.world.resource::<NativeVtScheduler>().is_ready());
        assert_eq!(
            render.world.resource::<RenderFrameStats>().draws_recorded,
            0,
            "source revocation must reject every frame, including the first"
        );
    }
}

fn texture_readback(
    app: &App,
    response: &MaterialRuntimeResponse,
    texels: &[[u8; 4]; 6],
    label: &str,
) -> Vec<[f32; 16]> {
    texture_readback_with_provider(app, response, &TexturedProvider { response, texels }, label)
}

fn texture_readback_with_provider(
    app: &App,
    response: &MaterialRuntimeResponse,
    provider: &impl LayeredSurfaceProvider,
    label: &str,
) -> Vec<[f32; 16]> {
    let (key, target) = target_snapshot(app);
    let render = app.get_sub_app(RenderApp).unwrap();
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(
        (stats.draws_queued, stats.draws_recorded),
        (1, 1),
        "{label}: {stats:?}"
    );
    assert!(
        render.world.resource::<NativeVtScheduler>().is_ready(),
        "{label}: {:?}",
        render.world.resource::<NativeVtScheduler>().plan()
    );
    let queue = render
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime()
        .queue();
    let hdr = queue
        .read_texture_rgba16f(target.texture(), key.width, key.height)
        .unwrap();
    let actual = response_readback(queue, target);
    let ids = queue
        .inner
        .read_texture_r32uint(target.surface_id_texture(), key.width, key.height)
        .unwrap();
    let expected = reference_pixels_with_provider(response, key.width, key.height, provider);
    let mut covered = 0;
    for (index, (gpu, cpu)) in actual.iter().zip(&expected).enumerate() {
        let x = index as u32 % key.width;
        let y = index as u32 / key.width;
        if x >= key.width / 4
            && x < key.width * 3 / 4
            && y >= key.height / 4
            && y < key.height * 3 / 4
        {
            covered += 1;
            assert_eq!(ids[index], response.record.handle.index);
        }
        for lane in 0..16 {
            assert!(
                (gpu[lane] - cpu[lane]).abs() <= 0.003,
                "{label}: pixel {index} lane {lane}: GPU {} CPU {}",
                gpu[lane],
                cpu[lane]
            );
        }
        for lane in 0..4 {
            let expected = if lane == 3 {
                cpu[15]
            } else {
                cpu[lane] + cpu[9 + lane] + cpu[12 + lane]
            };
            assert!(
                (hdr[index][lane] - expected).abs() <= 0.004,
                "{label}: HDR pixel {index} lane {lane}: GPU {} CPU {expected}",
                hdr[index][lane]
            );
        }
    }
    assert_eq!(covered, (key.width / 2 * (key.height / 2)) as usize);
    actual
}

mod mips {
    use super::*;
    include!("native_bound_layer_mips.rs");
}

#[test]
fn native_main_world_layer_images_stream_update_and_recover_without_rebinding() {
    for swapped in [false, true] {
        let Some((gate, instance)) = require_adapter() else {
            return;
        };
        let mut app = App::new();
        app.add_plugins(PrismRenderPlugin::with_config(
            instance,
            RenderAppConfig::new(rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT))
                .with_material_virtual_texture(NativeVtConfig {
                    page_size: 8,
                    gutter_px: 1,
                    tiles_per_row: 4,
                    atlas_layers: 2,
                    max_entries: 32,
                    format: MaterialVtFormat::Rgba8Unorm,
                }),
        ));
        app.add_plugins(PrismVisibilityPlugin);
        let mut images = Assets::new();
        let mut ids: [AssetId<Image>; 6] =
            core::array::from_fn(|i| images.insert(source_image(TEXELS[i])).id());
        app.world_mut().insert_resource(images);
        let mut response = textured_asset(swapped);
        let tables = table_for_response(&response);
        let fixture =
            scene_fixture_with_record(&mut app, tables.clone(), DynamicChannels::NONE, |_| {
                response.record.clone()
            });
        let publish =
            |app: &mut App, response: MaterialRuntimeResponse, ids: &[AssetId<Image>; 6]| {
                app.world_mut()
                    .resource_mut::<PrismRenderScene>()
                    .publish_material_runtime_response_with_textures(
                        response,
                        DynamicChannels::NONE,
                        tables.clone(),
                        ids.iter()
                            .zip(SEMANTICS)
                            .map(|(&id, semantic)| (semantic, TextureRequest::Image(id)))
                            .collect(),
                    )
                    .unwrap();
            };
        publish(&mut app, response.clone(), &ids);
        gate.release(
            &app.get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .queue()
                .inner,
        );
        settle_textures(&mut app);
        let mut texels = TEXELS;
        let mut previous = texture_readback(&app, &response, &texels, "initial");
        let render = app.get_sub_app(RenderApp).unwrap();
        assert_eq!(
            render
                .world
                .resource::<NativeVtSourceStatus>()
                .requested_images(),
            6
        );
        assert!(render
            .world
            .resource::<NativeVtSourceStatus>()
            .issues()
            .is_empty());
        let slots = ids.map(|id| {
            render
                .world
                .resource::<RenderMaterials>()
                .texture_slot(id)
                .unwrap()
        });
        let source_revision = render
            .world
            .resource::<NativeVtSources>()
            .get(slots[0].index)
            .unwrap()
            .revision();
        let execution_epoch = app.world().resource::<PrismRenderScene>().execution_epoch();
        gate.take_pipelines();
        app.update();
        drain_frame(&app);
        let pipelines = gate.take_pipelines();
        for step in 0..10 {
            let row = match step {
                0..=2 => step * 2,
                3..=5 => (step - 3) * 2 + 1,
                6 => 1,
                7 => 5,
                8 => 3,
                _ => 0,
            };
            match step {
                0..=2 => texels[row] = [32, 232, 116, 255],
                3..=5 => texels[row] = [178, 98, 244, texels[row][3]],
                6..=7 => texels[row][3] = 0,
                8 => texels[row][3] = 7,
                _ => {
                    response = edit_response(&response, 3, swapped);
                    publish(&mut app, response.clone(), &ids);
                }
            }
            if step < 9 {
                *app.world_mut()
                    .resource_mut::<Assets<Image>>()
                    .get_mut(ids[row])
                    .unwrap() = source_image(texels[row]);
            }
            settle_textures(&mut app);
            let actual = texture_readback(
                &app,
                &response,
                &texels,
                &format!("swap={swapped}, step={step}"),
            );
            if step != 8 {
                assert!(
                    actual
                        .iter()
                        .zip(&previous)
                        .any(|(a, b)| (0..15).any(|i| (a[i] - b[i]).abs() > 1e-5)),
                    "swap={swapped} step={step} must change the image"
                );
            } else {
                assert!(
                    actual
                        .iter()
                        .zip(&previous)
                        .all(|(a, b)| (0..16).all(|i| (a[i] - b[i]).abs() <= 1e-6)),
                    "ordinary normal alpha must not become roughness variance"
                );
            }
            previous = actual;
            let render = app.get_sub_app(RenderApp).unwrap();
            let materials = render.world.resource::<RenderMaterials>();
            assert_eq!(ids.map(|id| materials.texture_slot(id).unwrap()), slots);
            assert_eq!(
                materials
                    .registry()
                    .record_at(fixture.material.index)
                    .unwrap()
                    .revision,
                response.record.revision
            );
            assert_eq!(
                app.world().resource::<PrismRenderScene>().execution_epoch(),
                execution_epoch
            );
            gate.take_pipelines();
            app.update();
            drain_frame(&app);
            assert_eq!(
                gate.take_pipelines(),
                pipelines,
                "texture/numeric updates must reuse pipelines"
            );
        }
        let render = app.get_sub_app(RenderApp).unwrap();
        assert!(
            render
                .world
                .resource::<NativeVtSources>()
                .get(slots[0].index)
                .unwrap()
                .revision()
                > source_revision
        );
        // Invalid hot replacement revokes the old immutable source; replacing
        // that same asset again must recover without touching material authoring.
        *app.world_mut()
            .resource_mut::<Assets<Image>>()
            .get_mut(ids[0])
            .unwrap() = Image::new(
            rhi::Extent3d::new_2d(1, 1),
            rhi::TextureFormat::Rgba32Float,
            vec![0; 16],
        )
        .unwrap();
        reject_unavailable_texture_frames(&mut app);
        let render = app.get_sub_app(RenderApp).unwrap();
        assert!(render
            .world
            .resource::<NativeVtSources>()
            .get(slots[0].index)
            .is_none());
        assert!(render
            .world
            .resource::<NativeVtSourceStatus>()
            .issues()
            .contains_key(&ids[0]));
        assert!(!render.world.resource::<NativeVtScheduler>().is_ready());
        assert_eq!(
            render.world.resource::<RenderFrameStats>().draws_recorded,
            0,
            "an invalid source must not submit a stale textured frame"
        );
        *app.world_mut()
            .resource_mut::<Assets<Image>>()
            .get_mut(ids[0])
            .unwrap() = source_image(texels[0]);
        settle_textures(&mut app);
        texture_readback(&app, &response, &texels, "recovered");
        assert!(app
            .get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<NativeVtSourceStatus>()
            .issues()
            .is_empty());
        let removed = ids[0];
        assert!(app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .remove(removed)
            .is_some());
        reject_unavailable_texture_frames(&mut app);
        let render = app.get_sub_app(RenderApp).unwrap();
        assert!(render
            .world
            .resource::<NativeVtSources>()
            .get(slots[0].index)
            .is_none());
        assert!(!render.world.resource::<NativeVtScheduler>().is_ready());
        assert_eq!(
            render.world.resource::<RenderFrameStats>().draws_recorded,
            0
        );
        texels[0] = [241, 186, 33, 255];
        ids[0] = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .insert(source_image(texels[0]))
            .id();
        response.record.revision += 1;
        publish(&mut app, response.clone(), &ids);
        settle_textures(&mut app);
        texture_readback(&app, &response, &texels, "replaced asset identity");
        let render = app.get_sub_app(RenderApp).unwrap();
        let materials = render.world.resource::<RenderMaterials>();
        assert!(materials.texture_slot(removed).is_none());
        let replacement = materials.texture_slot(ids[0]).unwrap();
        assert_eq!(replacement.index, slots[0].index);
        assert_ne!(replacement.generation, slots[0].generation);
        for index in 1..ids.len() {
            assert_eq!(materials.texture_slot(ids[index]), Some(slots[index]));
        }
        assert_eq!(
            render
                .world
                .resource::<NativeVtSources>()
                .get(replacement.index)
                .unwrap()
                .image(),
            ids[0]
        );
        assert!(render
            .world
            .resource::<NativeVtSourceStatus>()
            .issues()
            .is_empty());
    }
}
