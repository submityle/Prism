use prism_render_material::{anisotropic_taps, AnisoTaps, RayDifferential};

/// Use the existing CPU differential implementation as the independent oracle.
/// Dimensions are source texels, not atlas dimensions; gradients come from the
/// reference shading context after the real mesh UV transform.
fn image_gradient_taps(image: &Image, uv: [f32; 2], gradients: [[f32; 2]; 2]) -> AnisoTaps {
    let differential = RayDifferential::new(gradients[0], gradients[1]);
    let extent = image.extent();
    let mip = differential.anisotropic_mip(
        extent.width,
        extent.height,
        (image.mip_level_count() - 1) as f32,
        f32::from(image.sampler().anisotropy_clamp),
    );
    anisotropic_taps(
        uv,
        differential.major_axis_uv(extent.width, extent.height),
        &mip,
    )
}

pub(super) fn image_sample_grad(
    image: &Image,
    semantic: u32,
    scalar_footprint: f32,
    uv: [f32; 2],
    gradients: [[f32; 2]; 2],
) -> [f32; 4] {
    // cap1 is the established scalar-LOD contract, even on rectangular images.
    // Do not silently replace it with RayDifferential::isotropic_mip.
    if image.sampler().anisotropy_clamp == 1 {
        return image_sample(image, semantic, scalar_footprint, uv);
    }
    let taps = image_gradient_taps(image, uv, gradients);
    // Accumulate the independent reference in f64. A normalized mean of
    // legal alpha=1 texels must remain exactly one, including 3/11-tap plans.
    let mut sum = [0.0_f64; 4];
    for &tap_uv in taps.uvs() {
        let texel = image_texel_to_linear(
            semantic,
            image_sample_lod(image, semantic, taps.lod(), tap_uv),
        );
        for lane in 0..4 {
            sum[lane] += f64::from(texel[lane]);
        }
    }
    image_texel_from_linear(
        semantic,
        sum.map(|value| (value / taps.len() as f64) as f32),
    )
}

pub(super) fn image_sample_pages_grad(
    image: &Image,
    texture: u32,
    scalar_footprint: f32,
    uv: [f32; 2],
    gradients: [[f32; 2]; 2],
    page_size: u32,
) -> BTreeSet<TexturePageKey> {
    if image.sampler().anisotropy_clamp == 1 {
        return image_sample_pages(image, texture, scalar_footprint, uv, page_size);
    }
    let taps = image_gradient_taps(image, uv, gradients);
    taps.uvs()
        .iter()
        .flat_map(|&tap_uv| {
            // Each tap uses the actual Image policy, including both trilinear
            // mips, all addressed bilinear neighbours and border rejection.
            image_sample_pages_lod(image, texture, taps.lod(), tap_uv, page_size)
        })
        .collect()
}

#[test]
fn native_sampler_gradient_cpu_oracle_keeps_cap_one_scalar_contract() {
    let source = patterned_image(0, 20, 12, false);
    for (footprint, uv, gradients) in [
        (0.5, [-0.1, 1.05], [[0.0, 0.03125], [-0.5, 0.0]]),
        (0.0625, [0.3, 0.7], [[0.0625, 0.0], [0.0, -0.001]]),
        (0.0, [0.1, 0.9], [[0.0; 2]; 2]),
    ] {
        assert_eq!(
            image_sample_grad(&source, SEMANTICS[0], footprint, uv, gradients),
            image_sample(&source, SEMANTICS[0], footprint, uv)
        );
        assert_eq!(
            image_sample_pages_grad(&source, 7, footprint, uv, gradients, 8),
            image_sample_pages(&source, 7, footprint, uv, 8)
        );
    }
}

#[test]
fn native_sampler_cpu_oracle_filters_color_before_fold_and_keeps_alpha_linear() {
    let chain = ImageMipChain::from_levels(
        vec![
            prism_image::ImageMipLevel::new(
                2,
                2,
                vec![
                    0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255,
                ],
            )
            .unwrap(),
            prism_image::ImageMipLevel::new(1, 1, vec![255; 4]).unwrap(),
        ],
        TextureSemantic::ColorSrgb,
        prism_image::AlphaCoveragePolicy::Preserve,
        MipGenerationSettings::default(),
    )
    .unwrap();
    for cap in [1, 2] {
        let image = Image::from_mip_chain(
            &chain,
            rhi::TextureFormat::Rgba8Unorm,
            rhi::SamplerDescriptor {
                min_filter: rhi::FilterMode::Linear,
                mag_filter: rhi::FilterMode::Linear,
                mipmap_filter: rhi::FilterMode::Linear,
                anisotropy_clamp: cap,
                ..Default::default()
            },
        )
        .unwrap();
        for semantic in [0, 1, 13, 20, 22, 33, 38, 2, 3, 7, 11, 14, 24] {
            let samples = [
                image_sample_level(&image, semantic, 0, [0.5; 2], true),
                image_sample_lod(&image, semantic, 0.5, [0.25; 2]),
                image_sample_grad(&image, semantic, 0.0, [0.5; 2], [[1.0, 0.0], [0.0; 2]]),
            ];
            for sample in samples {
                let decoded = image_texel_to_linear(semantic, sample);
                for value in decoded {
                    assert!(
                        (value - 0.5).abs() < 1.0e-6,
                        "semantic {semantic}, cap {cap}: {sample:?}"
                    );
                }
                // Data and normals stay at the arithmetic encoded value;
                // colors return sRGB(0.5) for the existing CPU fold contract.
                let expected = if matches!(semantic, 0 | 1 | 13 | 20 | 22 | 33 | 38) {
                    0.7353569
                } else {
                    0.5
                };
                assert!((sample[0] - expected).abs() < 1.0e-6);
                assert_eq!(sample[3], 0.5);
            }
        }
    }
}

#[test]
fn native_sampler_gradient_cpu_oracle_uses_texel_axes_and_all_requested_taps() {
    let source = patterned_image(0, 8, 32, false);
    let sampler = rhi::SamplerDescriptor {
        min_filter: rhi::FilterMode::Linear,
        mag_filter: rhi::FilterMode::Linear,
        mipmap_filter: rhi::FilterMode::Linear,
        anisotropy_clamp: 16,
        ..Default::default()
    };
    let image = image_with_sampler(&source, sampler.clone());
    // dx is longer in UV units, but dy is longer in source texels (2 vs 4).
    let taps = image_gradient_taps(&image, [0.5; 2], [[0.25, 0.0], [0.0, -0.125]]);
    assert_eq!(taps.len(), 2);
    assert_eq!(taps.uvs(), &[[0.5, 0.53125], [0.5, 0.46875]]);
    assert_eq!(taps.lod(), 1.0);
    for cap in [2, 4, 8, 16] {
        let image = image_with_sampler(
            &source,
            rhi::SamplerDescriptor {
                anisotropy_clamp: cap,
                ..sampler.clone()
            },
        );
        let taps = image_gradient_taps(&image, [0.5; 2], [[0.5, 0.0], [0.0, -0.00390625]]);
        // The minor axis is magnified (1/8 texel), so its effective width is
        // one texel and this four-texel major axis needs at most four taps.
        assert_eq!(taps.len(), usize::from(cap.min(4)));
        assert_eq!(taps.weight() * taps.len() as f32, 1.0);
    }
}

#[test]
fn native_sampler_gradient_cpu_oracle_collects_dual_mips_and_wrapped_neighbours() {
    let source = patterned_image(0, 32, 16, false);
    for (mode, fine_x) in [
        (rhi::AddressMode::Repeat, vec![0, 1]),
        (rhi::AddressMode::MirrorRepeat, vec![1]),
    ] {
        let image = image_with_sampler(
            &source,
            rhi::SamplerDescriptor {
                min_filter: rhi::FilterMode::Linear,
                mag_filter: rhi::FilterMode::Linear,
                mipmap_filter: rhi::FilterMode::Linear,
                address_mode_u: mode,
                anisotropy_clamp: 8,
                ..Default::default()
            },
        );
        let gradients = [[0.75, 0.0], [0.0, -0.125]];
        let taps = image_gradient_taps(&image, [1.0, 0.5], gradients);
        assert_eq!(taps.len(), 8);
        assert!(taps.lod() > 1.0 && taps.lod() < 2.0);
        let mut expected: BTreeSet<_> = fine_x
            .into_iter()
            .map(|x| TexturePageKey {
                texture: 7,
                layer: 0,
                mip: 1,
                x,
                y: 0,
            })
            .collect();
        expected.insert(TexturePageKey {
            texture: 7,
            layer: 0,
            mip: 2,
            x: 0,
            y: 0,
        });
        assert_eq!(
            image_sample_pages_grad(&image, 7, 0.75, [1.0, 0.5], gradients, 8),
            expected
        );
    }
}

fn assert_native_gradient_planes(app: &App, scale: [f32; 2], label: &str) {
    let (key, target) = target_snapshot(app);
    let queue = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime()
        .queue();
    let gradients = queue
        .read_texture_rgba16f(target.surface_material_a_texture(), key.width, key.height)
        .unwrap();
    let data = queue
        .read_texture_rgba16f(target.surface_data_texture(), key.width, key.height)
        .unwrap();
    let dx = 2.0 * scale[0] / key.width as f32;
    let dy = -2.0 * scale[1] / key.height as f32;
    for y in key.height / 4..key.height * 3 / 4 {
        for x in key.width / 4..key.width * 3 / 4 {
            let index = (y * key.width + x) as usize;
            // All transforms use exact binary fractions representable in the
            // existing RGBA16 plane; these compare actual producer bytes.
            assert_eq!(
                gradients[index],
                [dx, 0.0, 0.0, dy],
                "{label}: pixel {index} must publish signed UV gradients"
            );
            assert_eq!(
                data[index][3],
                dx.abs().max(dy.abs()),
                "{label}: preserve scalar footprint"
            );
        }
    }
}

#[test]
fn native_main_world_anisotropic_samplers_match_cpu_differentials_and_hot_reload() {
    run_native_anisotropic_samplers(MaterialVtFormat::Rgba8Unorm);
}

#[test]
fn native_main_world_srgb_sources_use_raw_atlas_and_linear_light_filtering() {
    run_native_anisotropic_samplers(MaterialVtFormat::Rgba8Srgb);
}

fn run_native_anisotropic_samplers(format: MaterialVtFormat) {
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
                atlas_layers: 4,
                max_entries: 256,
                format,
            },
        ),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    let originals: [Image; 6] = core::array::from_fn(|row| {
        let (width, height) = [(20, 12), (12, 36), (36, 20)][row / 2];
        let image = patterned_image(row, width, height, false);
        if format == MaterialVtFormat::Rgba8Unorm {
            return image;
        }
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
            if row % 2 == 0 {
                TextureSemantic::ColorSrgb
            } else {
                TextureSemantic::NormalMap
            },
            prism_image::AlphaCoveragePolicy::Preserve,
            MipGenerationSettings::default(),
        )
        .unwrap();
        Image::from_mip_chain(
            &chain,
            rhi::TextureFormat::Rgba8UnormSrgb,
            image.sampler().clone(),
        )
        .unwrap()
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
        .viewport = [0, 0, 8, 8];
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
    let execution_epoch = app.world().resource::<PrismRenderScene>().execution_epoch();
    let mut prior_slots = None;
    let mut pipelines = None;
    // 64 pixels, six rows, max 16 taps: with the bounded 4096-record
    // feedback buffer every pixel/row lane can be visited within 12 captures.
    // The unchanged 40-frame settling bound includes normal completion and
    // publication. No residency is injected into the production owner.
    for mode in [rhi::AddressMode::Repeat, rhi::AddressMode::MirrorRepeat] {
        for (axis, scale, bias) in [
            ("x", [2.0, 0.0625], [-0.75, 0.46875]),
            ("y", [0.0625, 2.0], [0.46875, -0.75]),
        ] {
            let mut isotropic = None;
            let mut visible_anisotropy = false;
            for (cap, min_lod, max_lod) in [
                (1, 0.0, 32.0),
                (2, 0.0, 32.0),
                (4, 0.0, 32.0),
                (8, 0.0, 32.0),
                (16, 0.0, 32.0),
                (8, 1.25, 1.75),
                (16, 0.0, 0.0),
            ] {
                let label = format!("{mode:?} major-{axis} cap{cap} LOD {min_lod}..{max_lod}");
                for row in 0..6 {
                    images[row] = image_with_sampler(
                        &originals[row],
                        rhi::SamplerDescriptor {
                            mag_filter: rhi::FilterMode::Linear,
                            min_filter: rhi::FilterMode::Linear,
                            mipmap_filter: rhi::FilterMode::Linear,
                            address_mode_u: mode,
                            address_mode_v: mode,
                            anisotropy_clamp: cap,
                            lod_min_clamp: min_lod,
                            lod_max_clamp: max_lod,
                            ..Default::default()
                        },
                    );
                    *app.world_mut()
                        .resource_mut::<Assets<Image>>()
                        .get_mut(ids[row])
                        .unwrap() = images[row].clone();
                }
                update_mesh_uv(&mut app, scale, bias);
                settle_refined_pages_transformed(&mut app, &images, &ids, scale, bias);
                assert_native_gradient_planes(&app, scale, &label);
                let pixels = texture_readback_with_provider(
                    &app,
                    &response,
                    &SamplerProvider {
                        response: &response,
                        images: &images,
                        scale,
                        bias,
                    },
                    &label,
                );
                if cap == 1 {
                    isotropic = Some(pixels);
                } else if min_lod == 0.0 && max_lod == 32.0 {
                    let baseline: &Vec<[f32; 16]> = isotropic.as_ref().unwrap();
                    visible_anisotropy |= pixels
                        .iter()
                        .zip(baseline)
                        .any(|(a, b)| (0..15).any(|lane| (a[lane] - b[lane]).abs() > 0.0005));
                }
                let materials = app
                    .get_sub_app(RenderApp)
                    .unwrap()
                    .world
                    .resource::<RenderMaterials>();
                let slots = ids.map(|id| materials.texture_slot(id).unwrap());
                if let Some(previous) = prior_slots {
                    assert_eq!(
                        slots, previous,
                        "{label}: numeric/policy updates preserve slots"
                    );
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
                        "{label}: gradient and policy edits preserve pipelines"
                    );
                }
                pipelines = Some(current);
                assert_eq!(
                    app.world().resource::<PrismRenderScene>().execution_epoch(),
                    execution_epoch
                );
            }
            assert!(visible_anisotropy, "{mode:?} major-{axis}: actual Native radiance must distinguish anisotropic and scalar sampling");
        }
    }
}
