use super::*;

fn transparent() -> LayeredTerminal {
    terminal(
        SurfaceSample {
            base_weight: 0.0,
            specular_weight: 0.0,
            ..Default::default()
        },
        [1.0; 3],
    )
}

// Independent f64 Snell/Fresnel and measure conversion; no production transport
// helper is used to derive expected directions, power or radiance factors.
fn reference(w: [f32; 3], eta: f64, sigma: [f32; 3], depth: f32) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let ci = f64::from(w[2]);
    let ct = (1.0 - (1.0 - ci * ci) / (eta * eta)).sqrt();
    let rs = (ci - eta * ct) / (ci + eta * ct);
    let rp = (eta * ci - ct) / (eta * ci + ct);
    let power = core::array::from_fn::<_, 3, _>(|i| {
        (1.0 - 0.5 * (rs * rs + rp * rp)) * (-f64::from(sigma[i]) * f64::from(depth) / ct).exp()
    });
    (
        [w[0] / eta as f32, w[1] / eta as f32, ct as f32],
        power.map(|v| (v / (eta * eta)) as f32),
        power.map(|v| (v * ci / ct) as f32),
    )
}

// Independent f64 replica of the bounded internal-return factor and its
// geometric-series gain. The pair of 8-point rules below mirrors the
// critical-angle split documented on the production helper.
fn interface_beam_reference(cosine: f64, eta: f64) -> f64 {
    let c = cosine.min(1.0);
    let sin2 = (1.0 - c * c) / (eta * eta);
    if sin2 >= 1.0 {
        return 0.0;
    }
    let ct = (1.0 - sin2).sqrt();
    let rs = (c - eta * ct) / (c + eta * ct);
    let rp = (eta * c - ct) / (eta * c + ct);
    1.0 - 0.5 * (rs * rs + rp * rp)
}
fn internal_return_reference(eta: f64, sigma: [f32; 3], depth: f32) -> [f64; 3] {
    const STEPS: usize = 8;
    let mut result = [0.0f64; 3];
    let attenuation = |channel: usize, cosine: f64| -> f64 {
        let d = f64::from(sigma[channel]) * f64::from(depth);
        if d <= 0.0 {
            1.0
        } else {
            (-2.0 * d / cosine.max(1.0e-6)).exp()
        }
    };
    if eta > 1.0 {
        let critical = (1.0 - 1.0 / (eta * eta)).max(0.0).sqrt();
        let weight = critical * critical / STEPS as f64;
        for step in 0..STEPS {
            let v = (step as f64 + 0.5) / STEPS as f64;
            let cosine = critical * v.sqrt();
            for channel in 0..3 {
                result[channel] += weight * attenuation(channel, cosine);
            }
        }
    }
    let lower = (1.0 - eta * eta).max(0.0);
    for step in 0..STEPS {
        let u = lower + (1.0 - lower) * ((step as f64 + 0.5) / STEPS as f64);
        let cosine = (1.0 - (1.0 - u) / (eta * eta)).max(0.0).sqrt();
        let reflectance = 1.0 - interface_beam_reference(cosine.max(1.0e-6), 1.0 / eta);
        let weight = (1.0 - lower) / (STEPS as f64 * eta * eta);
        for channel in 0..3 {
            result[channel] += reflectance * weight * attenuation(channel, cosine);
        }
    }
    result.map(|value| value.clamp(0.0, 0.999))
}
fn internal_return_gain(albedo: [f32; 3], factor: [f64; 3]) -> [f64; 3] {
    core::array::from_fn(|channel| {
        1.0 / (1.0 - f64::from(albedo[channel]) * factor[channel]).max(1.0e-3)
    })
}

#[test]
fn smooth_interface_preserves_snell_and_separate_measures() {
    for eta in [0.85f32, 1.0, 1.5, 2.4] {
        let w = [0.6, 0.0, 0.8];
        let sigma = [0.1, 0.3, 0.7];
        let depth = 0.4;
        let mapping = map_interface(w, [0.0, 0.0, 1.0], eta, sigma, 0.0, depth, 1.0, None).unwrap();
        let (direction, exit, entry) = reference(w, f64::from(eta), sigma, depth);
        assert!(mapping.open);
        near(mapping.direction, direction);
        near(mul_scalar(mapping.beam, mapping.inverse_eta_sq), exit);
        near(mul_scalar(mapping.beam, mapping.angular_ratio), entry);
        assert!((dot(mapping.direction, mapping.direction) - 1.0).abs() < 2e-6);
    }
    assert!(
        !map_interface(
            [0.8, 0.0, 0.6],
            [0.0, 0.0, 1.0],
            0.5,
            [0.0; 3],
            0.0,
            0.0,
            1.0,
            None
        )
        .unwrap()
        .open
    );
}

#[test]
fn substrate_direct_and_emission_use_refracted_frames_and_radiance() {
    let sigma = [0.1, 0.3, 0.7];
    let depth = 0.4;
    let eta = 1.5;
    let program = layer(sigma, depth, eta);
    let bottom = terminal(
        SurfaceSample {
            base_color: [0.2, 0.5, 0.8],
            specular_weight: 0.0,
            emissive: [0.3, 0.7, 1.2],
            ..Default::default()
        },
        [0.0; 3],
    );
    let provider = provider(transparent(), bottom);
    let mut ctx = context();
    ctx.frame.view = [0.6, 0.0, 0.8];
    let l = DirectLightSample {
        direction: [0.0, 0.6, 0.8],
        illuminance: [2.0, 3.0, 4.0],
        visibility: 0.7,
    };
    let (v, exit, _) = reference(ctx.frame.view, f64::from(eta), sigma, depth);
    let (wi, _, entry) = reference(l.direction, f64::from(eta), sigma, depth);
    let frame = ShadingFrame {
        view: v,
        ..ctx.frame
    };
    let baseline = evaluate_principled_direct_channels(
        bottom.surface,
        frame,
        DirectLightSample { direction: wi, ..l },
    );
    let factor = internal_return_reference(f64::from(eta), sigma, depth);
    let gain = internal_return_gain(
        [
            bottom.surface.base_color[0] * bottom.surface.base_weight,
            bottom.surface.base_color[1] * bottom.surface.base_weight,
            bottom.surface.base_color[2] * bottom.surface.base_weight,
        ],
        factor,
    );
    let single_pass = mul(mul(exit, entry), baseline.direct);
    let expected =
        core::array::from_fn(|channel| (f64::from(single_pass[channel]) * gain[channel]) as f32);
    let mut workspace = program.workspace();
    program.prepare(&mut workspace, &provider, &ctx).unwrap();
    let actual = program
        .evaluate_direct(&mut workspace, l, &ShadingQuality::High.budget())
        .unwrap();
    near(actual.direct, expected);
    let emission = program
        .emission(&mut workspace, &ShadingQuality::High.budget())
        .unwrap();
    near(emission.emission, mul(exit, bottom.surface.emissive));
    let old = evaluate_principled_direct_channels(bottom.surface, ctx.frame, l).direct;
    assert!(
        (actual.direct[1] - old[1]).abs() > 0.01,
        "the old unbent, unscaled response is observably different"
    );
}

#[test]
fn shared_substrate_under_two_interfaces_has_independent_contexts() {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let bottom = b.surface_with_content_hash(schema, 2).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let a = b.interface(1.0, 1.2).unwrap();
    let z = b.interface(1.0, 1.8).unwrap();
    let x = b.layer(top, bottom, a, medium).unwrap();
    let y = b.layer(top, bottom, z, medium).unwrap();
    let w = b.scalar(0.35).unwrap();
    let root = b.mix(x, y, w).unwrap();
    let program =
        CompiledLayeredResponse::compile(b.finish(root, Default::default()).unwrap()).unwrap();
    let bottom = terminal(
        SurfaceSample {
            metallic: 1.0,
            perceptual_roughness: 0.18,
            base_color: [0.2, 0.5, 0.8],
            ..Default::default()
        },
        [0.0; 3],
    );
    let provider = provider(transparent(), bottom);
    let mut ctx = context();
    ctx.frame.view = [0.6, 0.0, 0.8];
    let l = DirectLightSample {
        direction: [-0.6, 0.0, 0.8],
        ..light()
    };
    let a = eval(&layer([0.0; 3], 0.0, 1.2), &provider, &ctx, l);
    let z = eval(&layer([0.0; 3], 0.0, 1.8), &provider, &ctx, l);
    let mixed = eval(&program, &provider, &ctx, l);
    near(mixed.direct, mix3(a.direct, z.direct, 0.35));
    assert!((a.direct[0] - z.direct[0]).abs() > 1e-4);
}

#[test]
fn aligned_smooth_substrate_obeys_reciprocity_and_single_pass_furnace_bound() {
    let eta = 1.5f32;
    let program = layer([0.0; 3], 0.0, eta);
    let albedo = [0.2, 0.5, 0.8];
    let provider = provider(
        transparent(),
        terminal(
            SurfaceSample {
                base_color: albedo,
                specular_weight: 0.0,
                ..Default::default()
            },
            [0.0; 3],
        ),
    );
    let mut a = context();
    a.frame.view = [0.6, 0.0, 0.8];
    let b = DirectLightSample {
        direction: [0.0, 0.8, 0.6],
        ..light()
    };
    let forward = eval(&program, &provider, &a, b);
    let mut reverse = a;
    reverse.frame.view = b.direction;
    let backward = eval(
        &program,
        &provider,
        &reverse,
        DirectLightSample {
            direction: a.frame.view,
            ..b
        },
    );
    near(
        mul_scalar(forward.direct, 1.0 / b.direction[2]),
        mul_scalar(backward.direct, 1.0 / a.frame.view[2]),
    );
    let factor = internal_return_reference(f64::from(eta), [0.0; 3], 0.0);
    let gain = internal_return_gain(albedo, factor);
    let mut workspace = program.workspace();
    program
        .prepare(&mut workspace, &provider, &context())
        .unwrap();
    let mut integral = [0.0f64; 3];
    let mut oracle = [0.0f64; 3];
    let (_, exit, _) = reference([0.0, 0.0, 1.0], f64::from(eta), [0.0; 3], 0.0);
    for i in 0..512 {
        let ci = (i as f64 + 0.5) / 512.0;
        let wi = [(1.0 - ci * ci).sqrt() as f32, 0.0, ci as f32];
        let output = program
            .evaluate_direct(
                &mut workspace,
                DirectLightSample {
                    direction: wi,
                    ..light()
                },
                &ShadingQuality::High.budget(),
            )
            .unwrap();
        let ct = (1.0 - (1.0 - ci * ci) / f64::from(eta * eta)).sqrt();
        let rs = (ci - f64::from(eta) * ct) / (ci + f64::from(eta) * ct);
        let rp = (f64::from(eta) * ci - ct) / (f64::from(eta) * ci + ct);
        let ti = 1.0 - 0.5 * (rs * rs + rp * rp);
        for c in 0..3 {
            integral[c] += f64::from(output.direct[c]) * 2.0 * core::f64::consts::PI / 512.0;
            oracle[c] += f64::from(albedo[c] * exit[c]) * ti * ci * 2.0 / 512.0 * gain[c];
        }
    }
    for c in 0..3 {
        assert!(
            (integral[c] - oracle[c]).abs() < 2e-5,
            "{integral:?} vs {oracle:?}"
        );
        // The bounded series is the analytic sum of every internal return at
        // this view angle; the numeric quadrature must neither lose nor
        // duplicate one round trip.
        assert!(
            integral[c] <= f64::from(albedo[c] * exit[c]) * gain[c] + 2e-5,
            "{integral:?} escaped the series bound for channel {c}"
        );
        assert!(integral[c] <= 1.0);
    }
}

#[test]
fn nested_interfaces_compose_outgoing_radiance_and_budget_failures_are_explicit() {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 1).unwrap();
    let bottom = b.surface_with_content_hash(schema, 2).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let a = b.interface(1.0, 1.2).unwrap();
    let z = b.interface(1.0, 1.5).unwrap();
    let inner = b.layer(top, bottom, z, medium).unwrap();
    let root = b.layer(top, inner, a, medium).unwrap();
    let admitted = b.finish(root, Default::default()).unwrap();
    assert!(matches!(
        CompiledLayeredResponse::compile_with_transport_budget(admitted.clone(), 1),
        Err(LayeredEvaluationError::TransportBudgetExceeded)
    ));
    let program = CompiledLayeredResponse::compile(admitted).unwrap();
    let emitter = terminal(
        SurfaceSample {
            emissive: [0.2, 0.5, 0.8],
            base_weight: 0.0,
            specular_weight: 0.0,
            ..Default::default()
        },
        [0.0; 3],
    );
    let provider = provider(transparent(), emitter);
    let mut ctx = context();
    ctx.frame.view = [0.6, 0.0, 0.8];
    let (v, first, _) = reference(ctx.frame.view, f64::from(1.2f32), [0.0; 3], 0.0);
    let (_, second, _) = reference(v, 1.5, [0.0; 3], 0.0);
    let mut workspace = program.workspace();
    program.prepare(&mut workspace, &provider, &ctx).unwrap();
    let output = program
        .emission(&mut workspace, &ShadingQuality::High.budget())
        .unwrap();
    near(
        output.emission,
        mul(mul(first, second), emitter.surface.emissive),
    );
}

#[test]
fn nonlinear_rough_static_fallback_cost_is_budgeted_and_deterministic() {
    use prism_render_material::directional_transport::{
        linear_layer_stack, MAX_EXPANDED_SCOPES, MAX_LEAF_BRANCHES, MAX_STATIC_EXPANDED_NODES,
    };

    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top_a = b.surface_with_content_hash(schema, 1).unwrap();
    let bottom_a = b.surface_with_content_hash(schema, 2).unwrap();
    let top_b = b.surface_with_content_hash(schema, 3).unwrap();
    let bottom_b = b.surface_with_content_hash(schema, 4).unwrap();
    let interface_a = b.rough_interface(1.0, 1.5, 0.45).unwrap();
    let interface_b = b.rough_interface(1.5, 1.0, 0.65).unwrap();
    let medium_a = b.medium([0.1, 0.2, 0.3], 0.25).unwrap();
    let medium_b = b.medium([0.05, 0.1, 0.2], 0.15).unwrap();
    let layer_a = b.layer(top_a, bottom_a, interface_a, medium_a).unwrap();
    let layer_b = b.layer(top_b, bottom_b, interface_b, medium_b).unwrap();
    let weight = b.scalar(0.35).unwrap();
    let root = b.mix(layer_a, layer_b, weight).unwrap();
    let admitted = b.finish(root, Default::default()).unwrap();
    assert!(
        linear_layer_stack(&admitted).is_none(),
        "mixed rough layers must use the general-DAG static fallback"
    );
    let reference_plan = DirectionalTransportPlan::compile(&admitted, 64 * 1024).unwrap();
    let compiled = CompiledLayeredResponse::compile(admitted.clone()).unwrap();
    assert_eq!(compiled.program().root(), admitted.root());
    let cost = compiled.transport_cost();
    assert_eq!(
        cost.operations, 7,
        "four layers/terminals, two layers and one mix"
    );
    assert!(cost.operations <= admitted.nodes().len());
    assert_eq!(cost.transport_nodes, reference_plan.nodes.len());
    assert_eq!(cost.transport_scopes, reference_plan.scopes.len());
    assert_eq!(
        cost.terminal_evaluations,
        reference_plan
            .nodes
            .iter()
            .filter(|node| matches!(node.op, TransportOp::Terminal))
            .count()
    );
    let mut path_branches = vec![1u64; reference_plan.scopes.len()];
    for (index, scope) in reference_plan.scopes.iter().enumerate().skip(1) {
        path_branches[index] = path_branches[scope.parent] * scope.branch_count as u64;
    }
    assert_eq!(
        cost.leaf_branches,
        path_branches.iter().copied().max().unwrap()
    );
    assert!(
        cost.leaf_branches > 1,
        "rough branches must expand the static path"
    );
    assert!(cost.transport_nodes <= MAX_STATIC_EXPANDED_NODES);
    assert!(cost.transport_scopes <= MAX_EXPANDED_SCOPES);
    assert!(cost.leaf_branches <= MAX_LEAF_BRANCHES);
    assert!(cost.terminal_evaluations > 0);
    assert!(cost.terminal_evaluations <= cost.transport_nodes);

    // The structural budget is enforced before evaluation work begins.
    assert!(matches!(
        CompiledLayeredResponse::compile_with_transport_budget(admitted.clone(), 0),
        Err(LayeredEvaluationError::TransportBudgetExceeded)
    ));
    let exact = CompiledLayeredResponse::compile_with_transport_budget(admitted.clone(), 64 * 1024)
        .unwrap();
    assert_eq!(exact.transport_cost(), cost);
    let compiled_again = CompiledLayeredResponse::compile(admitted).unwrap();
    assert_eq!(compiled_again.transport_cost(), cost);

    let provider = Provider {
        terminals: vec![
            (1, transparent()),
            (2, transparent()),
            (3, transparent()),
            (4, transparent()),
        ],
    };
    let ctx = context();
    let budget = ShadingQuality::High.budget();
    let mut workspace = compiled.workspace();
    compiled.prepare(&mut workspace, &provider, &ctx).unwrap();
    let first = compiled
        .evaluate_direct(&mut workspace, light(), &budget)
        .unwrap();
    let second = compiled
        .evaluate_direct(&mut workspace, light(), &budget)
        .unwrap();
    assert_eq!(first, second, "repeated evaluation must be deterministic");
    for channel in [first.direct, first.transmission, first.emission] {
        assert!(channel
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0));
    }
    assert!(first.alpha.is_finite() && first.alpha >= 0.0);

    // Deterministic work count is the primary gate; the wall clock only
    // catches an order-of-magnitude regression and stays deliberately loose.
    let iterations = 256usize;
    let started = std::time::Instant::now();
    for _ in 0..iterations {
        let output = compiled
            .evaluate_direct(&mut workspace, light(), &budget)
            .unwrap();
        assert_eq!(output, first);
    }
    let elapsed = started.elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "{iterations} evaluations took {elapsed:?}"
    );
    eprintln!(
        "[layered-dag-cost] operations={} transport_nodes={} transport_scopes={} terminal_evaluations={} leaf_branches={} iterations={iterations} per_eval_nodes={} elapsed_ms={:.3}",
        cost.operations,
        cost.transport_nodes,
        cost.transport_scopes,
        cost.terminal_evaluations,
        cost.leaf_branches,
        iterations * cost.terminal_evaluations,
        elapsed.as_secs_f64() * 1000.0,
    );
}
