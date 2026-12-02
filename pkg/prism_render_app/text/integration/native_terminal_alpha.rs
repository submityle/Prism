// Real authoring publication and default Native graph: static and bound layer
// terminals must agree on fractional alpha, while RGB stays unpremultiplied.
// The CPU oracle uses the documented single-transmission model, not a PT image.

#[test]
fn native_main_world_static_and_bound_terminal_alpha_agree() {
    let mut static_images = Vec::new();
    for bound in [false, true] {
        let Some((gate, instance)) = require_adapter() else {
            return;
        };
        let mut app = App::new();
        app.add_plugins(PrismRenderPlugin::with_config(
            instance,
            RenderAppConfig::new(rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT)),
        ));
        app.add_plugins(PrismVisibilityPlugin);
        let (artifact, initial) = layered_asset(false);
        let compile = |terminals, revision| {
            let resolver = OpenPbrAssetResolver(terminals);
            if bound {
                artifact
                    .compile_runtime_response_with_bound_directional_resolver(
                        SceneMaterialHandle::new(1, 1),
                        revision,
                        &resolver,
                    )
                    .unwrap()
            } else {
                artifact
                    .compile_runtime_response_with_directional_resolver(
                        SceneMaterialHandle::new(1, 1),
                        revision,
                        &resolver,
                    )
                    .unwrap()
            }
        };
        let first = compile(initial, 1);
        let fixture = scene_fixture_with_record(
            &mut app,
            table_for_response(&first),
            DynamicChannels::NONE,
            |_| first.record.clone(),
        );
        let cases = [
            (1.0, 1.0),
            (0.5, 0.25),
            (0.5, 0.5),
            (0.75, 0.8),
            (0.0, 0.5),
            (1.0, 0.0),
        ];
        let mut opaque_radiance = None::<Vec<[f32; 16]>>;
        for (step, (opacity, alpha)) in cases.into_iter().enumerate() {
            let mut terminals = initial;
            terminals[0].parameters.geometry_opacity = opacity;
            terminals[0].parameters.base_color[3] = alpha;
            let response = compile(terminals, step as u64 + 2);
            let tables = table_for_response(&response);
            // A CPU-only bound clone supplies the identical leaf values for
            // static reference evaluation. It is never uploaded as GPU data.
            let mut reference = response.clone();
            if !bound {
                let cpu = artifact
                    .compile_runtime_response_with_bound_directional_resolver(
                        response.record.handle,
                        step as u64 + 2,
                        &OpenPbrAssetResolver(terminals),
                    )
                    .unwrap();
                reference.record.optical_parameters = cpu.record.optical_parameters;
            }
            app.world_mut()
                .resource_mut::<PrismRenderScene>()
                .publish_material_runtime_response(response, DynamicChannels::NONE, tables)
                .unwrap();
            {
                let render = app.get_sub_app(RenderApp).unwrap();
                let queue = render
                    .world
                    .resource::<RenderRuntimeResource<DelayedInstance>>()
                    .runtime()
                    .queue();
                gate.release(&queue.inner);
            }
            app.update();
            assert!(app
                .get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .wait_idle());
            app.update();
            let (key, target) = target_snapshot(&app);
            let render = app.get_sub_app(RenderApp).unwrap();
            let runtime = render
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime();
            assert!(runtime.wait_idle());
            let queue = runtime.queue();
            let actual = response_readback(queue, target);
            let hdr = queue
                .read_texture_rgba16f(target.texture(), key.width, key.height)
                .unwrap();
            let ids = queue
                .inner
                .read_texture_r32uint(target.surface_id_texture(), key.width, key.height)
                .unwrap();
            let mut expected = reference_pixels(&reference, key.width, key.height);
            for pixel in &mut expected {
                // The composite suppresses a valid zero-coverage response.
                if pixel[15] == 0.0 {
                    *pixel = [0.0; 16];
                }
            }
            let mut covered = 0;
            for (index, (gpu, cpu)) in actual.iter().zip(&expected).enumerate() {
                if cpu[15] > 0.0 {
                    covered += 1;
                    assert_eq!(ids[index], fixture.material.index);
                    assert!((gpu[15] - opacity * alpha).abs() < 1e-6);
                    if let Some(baseline) = &opaque_radiance {
                        for lane in 0..15 {
                            assert!((gpu[lane]-baseline[index][lane]).abs()<=0.003,
                                "alpha must not premultiply layer radiance: bound={bound}, step={step}, pixel={index}, lane={lane}");
                        }
                    }
                }
                for lane in 0..16 {
                    assert!(
                        (gpu[lane] - cpu[lane]).abs() <= 0.003,
                        "bound={bound}, step={step}, pixel={index}, lane={lane}: GPU {} CPU {}",
                        gpu[lane],
                        cpu[lane]
                    );
                }
                for lane in 0..4 {
                    let value = if lane == 3 {
                        cpu[15]
                    } else {
                        cpu[lane] + cpu[9 + lane] + cpu[12 + lane]
                    };
                    assert!(
                        (hdr[index][lane] - value).abs() <= 0.004,
                        "HDR bound={bound}, step={step}, pixel={index}, lane={lane}"
                    );
                }
            }
            assert_eq!(covered, if opacity * alpha > 0.0 { 16 } else { 0 });
            if step == 0 {
                opaque_radiance = Some(actual.clone());
            }
            if bound {
                let baseline: &Vec<[f32; 16]> = &static_images[step];
                for (a, b) in actual.iter().zip(baseline) {
                    for lane in 0..16 {
                        assert!((a[lane] - b[lane]).abs() <= 0.003);
                    }
                }
            } else {
                static_images.push(actual);
            }
        }
    }
}
