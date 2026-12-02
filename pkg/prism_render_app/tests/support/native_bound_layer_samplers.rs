pub(super) fn image_mip_pair(image: &Image, lod: f32) -> (u32, Option<u32>, f32, bool) {
    let policy = image.sampler();
    let last = image.mip_level_count() - 1;
    let sampler_lod = lod.clamp(policy.lod_min_clamp, policy.lod_max_clamp);
    let level = sampler_lod.clamp(0.0, last as f32);
    let linear = if sampler_lod <= 0.0 {
        policy.mag_filter
    } else {
        policy.min_filter
    } == rhi::FilterMode::Linear;
    if policy.mipmap_filter == rhi::FilterMode::Nearest {
        return (level.round() as u32, None, 0.0, linear);
    }
    let fine = level.floor() as u32;
    let fraction = level - fine as f32;
    (
        fine,
        (fraction > 0.0 && fine < last).then_some(fine + 1),
        fraction,
        linear,
    )
}

fn addressed_index(index: i32, size: u32, mode: rhi::AddressMode) -> Option<usize> {
    let size = size as i32;
    match mode {
        rhi::AddressMode::ClampToEdge => Some(index.clamp(0, size - 1) as usize),
        rhi::AddressMode::Repeat => Some(index.rem_euclid(size) as usize),
        rhi::AddressMode::MirrorRepeat => {
            let value = index.rem_euclid(2 * size);
            Some(if value < size {
                value
            } else {
                2 * size - value - 1
            } as usize)
        }
        rhi::AddressMode::ClampToBorder => (index >= 0 && index < size).then_some(index as usize),
    }
}

fn sample_locations(
    image: &Image,
    mip: u32,
    uv: [f32; 2],
    linear: bool,
) -> (Vec<[i32; 2]>, [f32; 2]) {
    let size = image.mip_extent(mip).unwrap();
    let position = [uv[0] * size.width as f32, uv[1] * size.height as f32];
    if !linear {
        return (vec![position.map(|value| value.floor() as i32)], [0.0; 2]);
    }
    let low = position.map(|value| (value - 0.5).floor() as i32);
    (
        vec![
            low,
            [low[0] + 1, low[1]],
            [low[0], low[1] + 1],
            [low[0] + 1, low[1] + 1],
        ],
        core::array::from_fn(|axis| position[axis] - 0.5 - low[axis] as f32),
    )
}

// Image::from_mip_chain retains bytes/format but discards the chain semantic.
// These fixtures upload encoded RGBA8 UNORM for both color and data, so take
// the authoritative semantic from the material row rather than guessing from
// Image::format() or the texel values. Keep this oracle independent of WESL.
pub(super) fn image_texel_to_linear(semantic: u32, texel: [f32; 4]) -> [f32; 4] {
    if !matches!(semantic, 0 | 1 | 13 | 20 | 22 | 33 | 38) {
        return texel;
    }
    core::array::from_fn(|lane| {
        let value = f64::from(texel[lane]);
        if lane == 3 {
            texel[lane]
        } else if value <= 0.04045 {
            (value / 12.92) as f32
        } else {
            ((value + 0.055) / 1.055).powf(2.4) as f32
        }
    })
}

pub(super) fn image_texel_from_linear(semantic: u32, texel: [f32; 4]) -> [f32; 4] {
    if !matches!(semantic, 0 | 1 | 13 | 20 | 22 | 33 | 38) {
        return texel;
    }
    core::array::from_fn(|lane| {
        let value = f64::from(texel[lane]);
        if lane == 3 {
            texel[lane]
        } else if value <= 0.0031308 {
            (value * 12.92) as f32
        } else {
            (1.055 * value.powf(1.0 / 2.4) - 0.055) as f32
        }
    })
}

fn image_sample_level(
    image: &Image,
    semantic: u32,
    mip: u32,
    uv: [f32; 2],
    linear: bool,
) -> [f32; 4] {
    let extent = image.mip_extent(mip).unwrap();
    let bytes = image.mip_data(mip).unwrap();
    let sampler = image.sampler();
    let (locations, weight) = sample_locations(image, mip, uv, linear);
    let fetch = |position: [i32; 2]| {
        let x = addressed_index(position[0], extent.width, sampler.address_mode_u);
        let y = addressed_index(position[1], extent.height, sampler.address_mode_v);
        match (x, y) {
            (Some(x), Some(y)) => core::array::from_fn(|lane| {
                bytes[(y * extent.width as usize + x) * 4 + lane] as f32 / 255.0
            }),
            _ => match sampler.border_color.unwrap_or_default() {
                rhi::SamplerBorderColor::TransparentBlack => [0.0; 4],
                rhi::SamplerBorderColor::OpaqueBlack => [0.0, 0.0, 0.0, 1.0],
                rhi::SamplerBorderColor::OpaqueWhite => [1.0; 4],
            },
        }
    };
    if !linear {
        return fetch(locations[0]);
    }
    let values: Vec<_> = locations
        .into_iter()
        .map(|location| image_texel_to_linear(semantic, fetch(location)))
        .collect();
    let filtered = core::array::from_fn(|lane| {
        let top = values[0][lane] * (1.0 - weight[0]) + values[1][lane] * weight[0];
        let bottom = values[2][lane] * (1.0 - weight[0]) + values[3][lane] * weight[0];
        top * (1.0 - weight[1]) + bottom * weight[1]
    });
    image_texel_from_linear(semantic, filtered)
}

pub(super) fn image_sample(image: &Image, semantic: u32, footprint: f32, uv: [f32; 2]) -> [f32; 4] {
    let lod = (footprint * image.extent().width.max(image.extent().height) as f32)
        .max(1.0)
        .log2();
    image_sample_lod(image, semantic, lod, uv)
}

fn image_sample_lod(image: &Image, semantic: u32, lod: f32, uv: [f32; 2]) -> [f32; 4] {
    let (fine, coarse, weight, linear) = image_mip_pair(image, lod);
    let first = image_sample_level(image, semantic, fine, uv, linear);
    let Some(coarse) = coarse else {
        return first;
    };
    let first = image_texel_to_linear(semantic, first);
    let second = image_texel_to_linear(
        semantic,
        image_sample_level(image, semantic, coarse, uv, linear),
    );
    image_texel_from_linear(
        semantic,
        core::array::from_fn(|lane| first[lane] * (1.0 - weight) + second[lane] * weight),
    )
}

pub(super) fn image_sample_pages(
    image: &Image,
    texture: u32,
    footprint: f32,
    uv: [f32; 2],
    page_size: u32,
) -> BTreeSet<TexturePageKey> {
    let lod = (footprint * image.extent().width.max(image.extent().height) as f32)
        .max(1.0)
        .log2();
    image_sample_pages_lod(image, texture, lod, uv, page_size)
}

fn image_sample_pages_lod(
    image: &Image,
    texture: u32,
    lod: f32,
    uv: [f32; 2],
    page_size: u32,
) -> BTreeSet<TexturePageKey> {
    let (fine, coarse, _, linear) = image_mip_pair(image, lod);
    let mut pages = BTreeSet::new();
    for mip in core::iter::once(fine).chain(coarse) {
        let extent = image.mip_extent(mip).unwrap();
        let (locations, _) = sample_locations(image, mip, uv, linear);
        for position in locations {
            let x = addressed_index(position[0], extent.width, image.sampler().address_mode_u);
            let y = addressed_index(position[1], extent.height, image.sampler().address_mode_v);
            if let (Some(x), Some(y)) = (x, y) {
                pages.insert(TexturePageKey {
                    texture,
                    layer: 0,
                    mip: mip as u8,
                    x: (x as u32 / page_size) as u16,
                    y: (y as u32 / page_size) as u16,
                });
            }
        }
    }
    pages
}

fn image_with_sampler(image: &Image, sampler: rhi::SamplerDescriptor) -> Image {
    let settings = MipGenerationSettings::default();
    let levels = (0..image.mip_level_count())
        .map(|mip| {
            let extent = image.mip_extent(mip).unwrap();
            prism_image::ImageMipLevel::new(
                extent.width,
                extent.height,
                image.mip_data(mip).unwrap().to_vec(),
            )
            .unwrap()
        })
        .collect();
    let chain = ImageMipChain::from_levels(
        levels,
        TextureSemantic::ColorLinear,
        prism_image::AlphaCoveragePolicy::Preserve,
        settings,
    )
    .unwrap();
    Image::from_mip_chain(&chain, image.format(), sampler).unwrap()
}

struct SamplerProvider<'a> {
    response: &'a MaterialRuntimeResponse,
    images: &'a [Image; 6],
    scale: [f32; 2],
    bias: [f32; 2],
}
impl LayeredSurfaceProvider for SamplerProvider<'_> {
    fn terminal(
        &self,
        schema: ClosureSchemaId,
        hash: u64,
        context: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        let uv = core::array::from_fn(|axis| context.uv[axis] * self.scale[axis] + self.bias[axis]);
        // The reference context describes the fixture's untransformed UVs.
        // Apply the same mesh UV transform to both signed derivatives; a
        // scalar length cannot recover their direction or rectangular density.
        let source_gradients = context.uv_footprint?;
        let gradients =
            source_gradients.map(|g| core::array::from_fn(|axis| g[axis] * self.scale[axis]));
        let footprint = source_gradients
            .into_iter()
            .map(|g| {
                (g[0].powi(2) * self.scale[0].powi(2) + g[1].powi(2) * self.scale[1].powi(2)).sqrt()
            })
            .fold(0.0f32, f32::max);
        sampled_layer_terminal(self.response, schema, hash, context, |row| {
            Some(image_sample_grad(
                &self.images[row],
                self.response.record.textures[row].semantic,
                footprint,
                uv,
                gradients,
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

include!("native_bound_layer_anisotropy.rs");

fn update_mesh_uv(app: &mut App, scale: [f32; 2], bias: [f32; 2]) {
    let mesh_id = app
        .world()
        .resource::<Assets<Mesh>>()
        .iter()
        .next()
        .unwrap()
        .0;
    let source = app.world().resource::<Assets<Mesh>>().get(mesh_id).unwrap();
    let mut mesh = Mesh::new(rhi::PrimitiveTopology::TriangleList);
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for (attribute, values) in source.attributes() {
        let values = if attribute.shader_location == 2 {
            VertexAttributeValues::Float32x2(
                uvs.map(|uv| core::array::from_fn(|axis| uv[axis] * scale[axis] + bias[axis]))
                    .to_vec(),
            )
        } else {
            values.clone()
        };
        mesh.insert_attribute(attribute.clone(), values).unwrap();
    }
    mesh.with_indices(source.indices().unwrap().clone());
    mesh.with_submeshes(source.submeshes().to_vec());
    *app.world_mut()
        .resource_mut::<Assets<Mesh>>()
        .get_mut(mesh_id)
        .unwrap() = mesh;
}

#[test]
fn native_main_world_sampler_policies_filter_wrap_and_update_without_recompiling() {
    let Some((gate, instance)) = require_adapter() else {
        return;
    };
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        instance,
        RenderAppConfig::new(rhi::Extent3d::new_2d(32, 32)).with_material_virtual_texture(
            NativeVtConfig {
                page_size: 8,
                gutter_px: 1,
                tiles_per_row: 8,
                atlas_layers: 4,
                max_entries: 256,
                format: MaterialVtFormat::Rgba8Unorm,
            },
        ),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    // Observe the normal producer with COPY_SRC; no test writes material rows.
    {
        let render = app.sub_app_mut(RenderApp).unwrap();
        let device = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .device_handle();
        let previous = render
            .world
            .resource::<MaterialParameterBuffers>()
            .snapshot()
            .unwrap();
        let observable = MaterialParameterBuffers::new_owned(
            device,
            previous.header_capacity(),
            previous.parameter_capacity_words(),
            previous.texture_capacity_rows(),
            rhi::BufferUsages::COPY_SRC,
        );
        render.world.insert_resource(observable);
    }
    let originals: [Image; 6] = core::array::from_fn(|row| {
        let (w, h) = [(20, 12), (12, 36), (36, 20)][row / 2];
        patterned_image(row, w, h, false)
    });
    let mut images = originals.clone();
    let mut assets = Assets::new();
    let ids = core::array::from_fn(|row| assets.insert(images[row].clone()).id());
    app.world_mut().insert_resource(assets);
    let response = textured_asset_with_images(false, &images);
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
    let linear = rhi::SamplerDescriptor {
        mag_filter: rhi::FilterMode::Linear,
        min_filter: rhi::FilterMode::Linear,
        ..Default::default()
    };
    let trilinear = rhi::SamplerDescriptor {
        mipmap_filter: rhi::FilterMode::Linear,
        ..linear.clone()
    };
    let cases = [
        (
            "nearest",
            rhi::SamplerDescriptor::default(),
            [1.0; 2],
            [0.0; 2],
        ),
        ("linear", linear.clone(), [1.0; 2], [0.0; 2]),
        ("trilinear", trilinear.clone(), [1.0; 2], [0.0; 2]),
        (
            "repeat",
            rhi::SamplerDescriptor {
                address_mode_u: rhi::AddressMode::Repeat,
                address_mode_v: rhi::AddressMode::Repeat,
                ..trilinear.clone()
            },
            [2.0; 2],
            [-0.75; 2],
        ),
        (
            "mirror",
            rhi::SamplerDescriptor {
                address_mode_u: rhi::AddressMode::MirrorRepeat,
                address_mode_v: rhi::AddressMode::MirrorRepeat,
                ..trilinear.clone()
            },
            [2.0; 2],
            [-0.75; 2],
        ),
        (
            "border",
            rhi::SamplerDescriptor {
                address_mode_u: rhi::AddressMode::ClampToBorder,
                address_mode_v: rhi::AddressMode::ClampToBorder,
                border_color: Some(rhi::SamplerBorderColor::TransparentBlack),
                ..trilinear.clone()
            },
            [2.0; 2],
            [-0.75; 2],
        ),
        (
            "white-border",
            rhi::SamplerDescriptor {
                address_mode_u: rhi::AddressMode::ClampToBorder,
                address_mode_v: rhi::AddressMode::ClampToBorder,
                border_color: Some(rhi::SamplerBorderColor::OpaqueWhite),
                ..trilinear.clone()
            },
            [2.0; 2],
            [-0.75; 2],
        ),
        (
            "mixed-border",
            rhi::SamplerDescriptor {
                address_mode_u: rhi::AddressMode::Repeat,
                address_mode_v: rhi::AddressMode::ClampToBorder,
                border_color: Some(rhi::SamplerBorderColor::OpaqueBlack),
                ..trilinear.clone()
            },
            [2.0; 2],
            [-0.75; 2],
        ),
        (
            "lod-clamp",
            rhi::SamplerDescriptor {
                lod_min_clamp: 2.25,
                lod_max_clamp: 2.75,
                ..trilinear
            },
            [1.0; 2],
            [0.0; 2],
        ),
        (
            "magnification",
            rhi::SamplerDescriptor {
                min_filter: rhi::FilterMode::Nearest,
                mag_filter: rhi::FilterMode::Linear,
                ..Default::default()
            },
            [0.125; 2],
            [0.25; 2],
        ),
        (
            "minimum-clamp-selects-minification",
            rhi::SamplerDescriptor {
                min_filter: rhi::FilterMode::Linear,
                mag_filter: rhi::FilterMode::Nearest,
                lod_min_clamp: 2.25,
                lod_max_clamp: 2.75,
                ..Default::default()
            },
            [0.125; 2],
            [0.25; 2],
        ),
        (
            "maximum-zero-selects-magnification",
            rhi::SamplerDescriptor {
                min_filter: rhi::FilterMode::Linear,
                mag_filter: rhi::FilterMode::Nearest,
                lod_max_clamp: 0.0,
                ..Default::default()
            },
            [1.0; 2],
            [0.0; 2],
        ),
    ];
    let mut pipelines = None;
    let mut prior_pixels: Vec<[f32; 16]> = Vec::new();
    let mut prior_slots = None;
    let mut pinned_rows = None;
    let execution_epoch = app.world().resource::<PrismRenderScene>().execution_epoch();
    for (label, sampler, scale, bias) in cases {
        for row in 0..6 {
            images[row] = image_with_sampler(&originals[row], sampler.clone());
            *app.world_mut()
                .resource_mut::<Assets<Image>>()
                .get_mut(ids[row])
                .unwrap() = images[row].clone();
        }
        update_mesh_uv(&mut app, scale, bias);
        settle_refined_pages_transformed(&mut app, &images, &ids, scale, bias);
        let pixels = texture_readback_with_provider(
            &app,
            &response,
            &SamplerProvider {
                response: &response,
                images: &images,
                scale,
                bias,
            },
            label,
        );
        if label == "linear" || label == "trilinear" {
            assert!(
                pixels
                    .iter()
                    .zip(&prior_pixels)
                    .any(|(a, b)| (0..15).any(|lane| (a[lane] - b[lane]).abs() > 0.0005)),
                "{label} must visibly differ from the preceding filter"
            );
        }
        prior_pixels = pixels;
        let render = app.get_sub_app(RenderApp).unwrap();
        let materials = render.world.resource::<RenderMaterials>();
        let slots = ids.map(|id| materials.texture_slot(id).unwrap());
        let buffers = render.world.resource::<MaterialParameterBuffers>();
        let live = buffers.snapshot().unwrap();
        let queue = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue();
        if label == "nearest" {
            let byte_count = u64::from(buffers.used_texture_rows())
                * size_of::<prism_render_material::GpuMaterialTexture>() as u64;
            let bytes = queue
                .inner
                .read_buffer(live.textures(), byte_count)
                .unwrap();
            pinned_rows = Some((live, bytes));
        } else {
            let (pinned, bytes) = pinned_rows.as_ref().unwrap();
            assert_ne!(
                live.textures(),
                pinned.textures(),
                "policy updates must separate externally retained GPU rows"
            );
            assert_eq!(
                &queue
                    .inner
                    .read_buffer(pinned.textures(), bytes.len() as u64)
                    .unwrap(),
                bytes,
                "sampler hot reload must not rewrite an older frame's policy words"
            );
        }
        if let Some(previous) = prior_slots {
            assert_eq!(slots, previous, "sampler-only updates preserve image slots");
        }
        prior_slots = Some(slots);
        let current = gate.take_pipelines();
        assert!(
            !current.is_empty(),
            "{label}: accepted frame submits pipelines"
        );
        if let Some(previous) = &pipelines {
            assert_eq!(
                &current, previous,
                "sampler-only updates do not recompile executable code"
            );
        }
        pipelines = Some(current);
        assert_eq!(
            app.world().resource::<PrismRenderScene>().execution_epoch(),
            execution_epoch
        );
    }
    let invalid = image_with_sampler(
        &originals[0],
        rhi::SamplerDescriptor {
            lod_min_clamp: f32::NAN,
            ..Default::default()
        },
    );
    *app.world_mut()
        .resource_mut::<Assets<Image>>()
        .get_mut(ids[0])
        .unwrap() = invalid;
    reject_unavailable_texture_frames(&mut app);
    assert!(matches!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<NativeVtSourceStatus>()
            .issues()
            .get(&ids[0]),
        Some(prism_render_app::NativeVtSourceIssue::Invalid(
            prism_render_app::NativeVtError::InvalidSampler
        ))
    ));
    images[0] = image_with_sampler(&originals[0], linear);
    *app.world_mut()
        .resource_mut::<Assets<Image>>()
        .get_mut(ids[0])
        .unwrap() = images[0].clone();
    update_mesh_uv(&mut app, [1.0; 2], [0.0; 2]);
    settle_refined_pages(&mut app, &images, &ids);
    texture_readback_with_provider(
        &app,
        &response,
        &SamplerProvider {
            response: &response,
            images: &images,
            scale: [1.0; 2],
            bias: [0.0; 2],
        },
        "recovered sampler after typed rejection",
    );
}

#[test]
fn native_main_world_sampler_only_updates_reuse_completed_atlas_without_texture_uploads() {
    use prism_render_app::NativeMaterialVt;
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
                tiles_per_row: 4,
                atlas_layers: 1,
                max_entries: 16,
                format: MaterialVtFormat::Rgba8Unorm,
            },
        ),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    let originals: [Image; 6] = core::array::from_fn(|row| source_image(TEXELS[row]));
    let mut images = originals.clone();
    let mut assets = Assets::new();
    let ids: [AssetId<Image>; 6] =
        core::array::from_fn(|row| assets.insert(images[row].clone()).id());
    app.world_mut().insert_resource(assets);
    let response = textured_asset_with_images(false, &images);
    let tables = table_for_response(&response);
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
    settle_textures(&mut app);
    let (pinned_atlas, slots, old_sources, mut publication) = {
        let render = app.get_sub_app(RenderApp).unwrap();
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime();
        let owner = render.world.resource::<NativeMaterialVt<WgpuDevice>>();
        let materials = render.world.resource::<RenderMaterials>();
        let slots = ids.map(|id| materials.texture_slot(id).unwrap());
        let sources = render.world.resource::<NativeVtSources>();
        (
            owner.active_binding(runtime).unwrap().unwrap(),
            slots,
            slots.map(|slot| Arc::clone(sources.get(slot.index).unwrap())),
            owner.publication_generation(),
        )
    };
    let atlas = pinned_atlas.atlas_import().texture;
    let initial_writes = gate.take_texture_writes();
    assert!(initial_writes
        .iter()
        .any(|(write, _)| write.texture == atlas));
    let execution_epoch = app.world().resource::<PrismRenderScene>().execution_epoch();
    let mut previous_pixels = None;
    for policy in [
        rhi::SamplerDescriptor {
            min_filter: rhi::FilterMode::Linear,
            mag_filter: rhi::FilterMode::Linear,
            ..Default::default()
        },
        rhi::SamplerDescriptor {
            address_mode_u: rhi::AddressMode::Repeat,
            address_mode_v: rhi::AddressMode::MirrorRepeat,
            min_filter: rhi::FilterMode::Linear,
            mag_filter: rhi::FilterMode::Linear,
            mipmap_filter: rhi::FilterMode::Linear,
            lod_min_clamp: 0.25,
            lod_max_clamp: 2.5,
            ..Default::default()
        },
        rhi::SamplerDescriptor {
            min_filter: rhi::FilterMode::Linear,
            mag_filter: rhi::FilterMode::Linear,
            mipmap_filter: rhi::FilterMode::Linear,
            anisotropy_clamp: 2,
            ..Default::default()
        },
        rhi::SamplerDescriptor {
            address_mode_u: rhi::AddressMode::MirrorRepeat,
            address_mode_v: rhi::AddressMode::Repeat,
            min_filter: rhi::FilterMode::Linear,
            mag_filter: rhi::FilterMode::Linear,
            mipmap_filter: rhi::FilterMode::Linear,
            anisotropy_clamp: 16,
            lod_min_clamp: 0.25,
            lod_max_clamp: 2.5,
            ..Default::default()
        },
        rhi::SamplerDescriptor::default(),
    ] {
        for row in 0..6 {
            images[row] = image_with_sampler(&originals[row], policy.clone());
            *app.world_mut()
                .resource_mut::<Assets<Image>>()
                .get_mut(ids[row])
                .unwrap() = images[row].clone();
        }
        settle_textures(&mut app);
        let writes = gate.take_texture_writes();
        // Generic GPU Image preparation still uploads its one-texel images.
        // VT writes are padded 6x6 tiles, including the inactive atlas slice.
        assert!(
            writes.iter().all(|(write, _)| {
                write.texture != atlas && write.size.width == 1 && write.size.height == 1
            }),
            "sampler-only edits must not upload either atlas: {writes:?}"
        );
        let render = app.get_sub_app(RenderApp).unwrap();
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime();
        let owner = render.world.resource::<NativeMaterialVt<WgpuDevice>>();
        let active = owner.active_binding(runtime).unwrap().unwrap();
        assert_eq!(active.atlas_import().texture, atlas);
        assert_eq!(active.page_table(), pinned_atlas.page_table());
        assert!(owner.publication_generation() > publication);
        publication = owner.publication_generation();
        assert!(!owner.has_pending_upload());
        assert!(render.world.resource::<NativeVtScheduler>().is_ready());
        let materials = render.world.resource::<RenderMaterials>();
        assert_eq!(ids.map(|id| materials.texture_slot(id).unwrap()), slots);
        let record = materials
            .registry()
            .record_at(response.record.handle.index)
            .unwrap();
        assert_eq!(record.textures.len(), slots.len());
        let sources = render.world.resource::<NativeVtSources>();
        for (row, slot) in record.textures.iter().zip(slots) {
            let current = sources.get(slot.index).unwrap();
            assert_eq!(row.sampler_policy(), current.sampler_policy());
        }
        let pixels = texture_readback_with_provider(
            &app,
            &response,
            &SamplerProvider {
                response: &response,
                images: &images,
                scale: [1.0; 2],
                bias: [0.0; 2],
            },
            "sampler metadata reuses actual completed atlas",
        );
        if let Some(previous) = &previous_pixels {
            assert_eq!(
                &pixels, previous,
                "constant one-texel sources keep identical radiance"
            );
        }
        previous_pixels = Some(pixels);
        assert_eq!(
            app.world().resource::<PrismRenderScene>().execution_epoch(),
            execution_epoch
        );
    }
    for source in old_sources {
        assert_eq!(
            source.sampler_policy(),
            prism_render_material::MaterialSamplerPolicy::DEFAULT
        );
    }
    // A real texel edit must not take the metadata-only path, even though the
    // asset ID, dimensions, sampler and residency keys are unchanged.
    images[0] = source_image([32, 240, 80, 255]);
    *app.world_mut()
        .resource_mut::<Assets<Image>>()
        .get_mut(ids[0])
        .unwrap() = images[0].clone();
    settle_textures(&mut app);
    let writes = gate.take_texture_writes();
    assert!(
        writes
            .iter()
            .any(|(write, _)| write.size.width == 6 && write.size.height == 6),
        "changed texels require a real padded atlas upload: {writes:?}"
    );
    let edited = texture_readback_with_provider(
        &app,
        &response,
        &SamplerProvider {
            response: &response,
            images: &images,
            scale: [1.0; 2],
            bias: [0.0; 2],
        },
        "actual texel update leaves sampler-only fast path",
    );
    assert_ne!(Some(edited), previous_pixels);
}
