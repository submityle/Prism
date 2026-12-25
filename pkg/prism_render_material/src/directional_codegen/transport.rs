//! Directional transport emission. Linear layer stacks with rough interfaces
//! are emitted as runtime GGX loops; other graphs retain the bounded static
//! expansion fallback. Sampling remains once per source terminal.
use super::*;
use crate::directional_transport::{
    linear_layer_stack, DirectionalTransportPlan, LinearLayerStack, TransportOp,
};

pub(super) fn emit_transport(
    out: &mut String,
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
    plan: &DirectionalTransportPlan,
) -> Result<(), OpticalCodegenError> {
    if let Some(stack) = linear_layer_stack(program) {
        if stack.layers.iter().any(|layer| program.is_rough_capable(layer.interface)) {
            return emit_linear_transport(out, program, indices, plan, &stack);
        }
    }
    emit_static_albedo(out, program, indices)?;
    out.push_str("let layer_sv0=layer_view; let layer_sopen0=true;\n");
    // Hoist the per-layer tangent frame and GGX alpha out of every expanded
    // branch scope. Every branch of one layer shares the same macro normal and
    // runtime roughness read, so this shrinks WGSL and repeated arithmetic.
    let mut prelude_layers = alloc::collections::BTreeSet::new();
    for scope in plan.scopes.iter().skip(1) {
        if scope.branch_count > 1 {
            prelude_layers.insert(scope.layer.unwrap());
        }
    }
    for layer_index in prelude_layers {
        let OpticalOp::Layer {
            top,
            interface,
            ..
        } = program.nodes()[layer_index].op
        else {
            unreachable!()
        };
        let (n, j) = (indices[&top], indices[&interface]);
        out.push_str(&format!(
            "let layer_mt{layer_index}=normalize(cross(select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(1.0,0.0,0.0),abs(layer_n{n}.z)>=0.999),layer_n{n})); let layer_mb{layer_index}=cross(layer_n{n},layer_mt{layer_index}); let layer_ma{layer_index}=max(layer_rough{j}*layer_rough{j},1.0e-4); let layer_md{layer_index}=layer_ma{layer_index}*layer_ma{layer_index}-1.0;\n"
        ));
    }
    for (s, scope) in plan.scopes.iter().enumerate().skip(1) {
        let p = scope.parent;
        let OpticalOp::Layer {
            top,
            interface,
            medium,
            ..
        } = program.nodes()[scope.layer.unwrap()].op
        else {
            unreachable!()
        };
        let (n, j, m) = (indices[&top], indices[&interface], indices[&medium]);
        if scope.branch_count <= 1 {
            out.push_str(&format!("let layer_vm{s}=prism_layer_map_interface(layer_sv{p},layer_n{n},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_vm{s}.valid) {{return layer_invalid;}} let layer_sv{s}=layer_vm{s}.direction; let layer_so{s}=layer_vm{s}.beam*layer_vm{s}.inverse_eta_sq; let layer_sopen{s}=layer_sopen{p} && layer_vm{s}.open;\n"));
        } else {
            let lobe = crate::rough_transport::ggx_lobe_sampling(scope.branch, scope.branch_count);
            let layer_index = scope.layer.unwrap();
            out.push_str(&format!(
                "var layer_hn{s}=layer_n{n}; if(layer_rough{j}>0.0) {{ if(layer_rough{j}>1.0e-6) {{ let layer_ct{s}=sqrt({:?}/(1.0+layer_md{layer_index}*{:?})); let layer_st{s}=sqrt(max(0.0,1.0-layer_ct{s}*layer_ct{s})); let layer_l{s}=vec3<f32>(layer_st{s}*{:?},layer_st{s}*{:?},layer_ct{s}); layer_hn{s}=normalize(layer_mt{layer_index}*layer_l{s}.x+layer_mb{layer_index}*layer_l{s}.y+layer_n{n}*layer_l{s}.z); }} }} let layer_vm{s}=prism_layer_map_interface(layer_sv{p},layer_hn{s},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_vm{s}.valid) {{return layer_invalid;}} let layer_sv{s}=layer_vm{s}.direction; let layer_so{s}={:?}*(layer_vm{s}.beam*layer_vm{s}.inverse_eta_sq); let layer_bw{s}={:?}; let layer_sopen{s}=layer_sopen{p} && layer_vm{s}.open;\n",
                1.0 - lobe.u1,
                lobe.u1,
                lobe.cos_phi,
                lobe.sin_phi,
                scope.lobe_weight,
                scope.lobe_weight
            ));
        }
        check(out)?;
    }
    for (i, node) in plan.nodes.iter().enumerate() {
        let n = node.source;
        let s = node.scope;
        match node.op {
            TransportOp::Terminal => out.push_str(&format!("var layer_cf{i}=layer_f{n}; layer_cf{i}.view=layer_sv{s}; let layer_cp{i}=prism_layer_prepare(layer_s{n},layer_cf{i}); let layer_ce{i}=select(vec3<f32>(0.0),layer_s{n}.emissive,layer_sopen{s}); let layer_co{i}=layer_beam{n};\n")),
            TransportOp::Mix {a,b} => {
                let OpticalOp::Mix {weight,..}=program.nodes()[n].op else {unreachable!()};let w=indices[&weight];
                out.push_str(&format!("let layer_ce{i}=mix(layer_ce{a},layer_ce{b},layer_w{w}); let layer_co{i}=mix(layer_co{a},layer_co{b},layer_w{w});\n"));
            },
            TransportOp::Coverage {input:a} => out.push_str(&format!("let layer_ce{i}=layer_ce{a}; let layer_co{i}=layer_co{a};\n")),
            TransportOp::Layer {top:a,bottom:b,bottom_scope:s,previous} => {
                match previous {
                    None => out.push_str(&format!("let layer_cx{i}=layer_co{a}*layer_so{s}; let layer_ce{i}=layer_ce{a}+layer_cx{i}*layer_ce{b}; let layer_co{i}=layer_cx{i}*layer_co{b};\n")),
                    Some(prev) => out.push_str(&format!("let layer_cx{i}=layer_co{a}*layer_so{s}; let layer_ce{i}=layer_ce{prev}+layer_cx{i}*layer_ce{b}; let layer_co{i}=layer_co{prev}+layer_cx{i}*layer_co{b};\n")),
                }
            },
        }
        check(out)?;
    }
    out.push_str("var layer_direct=vec3<f32>(0.0); var layer_transmission=vec3<f32>(0.0);\nfor(var layer_li=0u; layer_li<min(lighting.directional_count+lighting.punctual_count,2048u); layer_li+=1u) {\nlet layer_light=registered_light(lighting,layer_li); if(layer_light.valid == 0.0) {continue;}\nlet layer_sl0=layer_light; let layer_slopen0=true;\n");
    for (s, scope) in plan.scopes.iter().enumerate().skip(1) {
        let p = scope.parent;
        let OpticalOp::Layer {
            top,
            interface,
            medium,
            ..
        } = program.nodes()[scope.layer.unwrap()].op
        else {
            unreachable!()
        };
        let (n, j, m) = (indices[&top], indices[&interface], indices[&medium]);
        if scope.branch_count <= 1 {
            out.push_str(&format!("let layer_lm{s}=prism_layer_map_interface(layer_sl{p}.direction,layer_n{n},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_lm{s}.valid) {{return layer_invalid;}} var layer_sl{s}=layer_sl{p}; layer_sl{s}.direction=layer_lm{s}.direction; let layer_si{s}=layer_lm{s}.beam*(min(dot(layer_sl{p}.direction,layer_n{n}),1.0)/max(dot(layer_lm{s}.direction,layer_n{n}),1.0e-4)); let layer_slopen{s}=layer_slopen{p} && layer_lm{s}.open;\n"));
        } else {
            let lobe = crate::rough_transport::ggx_lobe_sampling(scope.branch, scope.branch_count);
            let layer_index = scope.layer.unwrap();
            out.push_str(&format!(
                "var layer_hln{s}=layer_n{n}; if(layer_rough{j}>0.0) {{ if(layer_rough{j}>1.0e-6) {{ let layer_lct{s}=sqrt({:?}/(1.0+layer_md{layer_index}*{:?})); let layer_lst{s}=sqrt(max(0.0,1.0-layer_lct{s}*layer_lct{s})); let layer_ll{s}=vec3<f32>(layer_lst{s}*{:?},layer_lst{s}*{:?},layer_lct{s}); layer_hln{s}=normalize(layer_mt{layer_index}*layer_ll{s}.x+layer_mb{layer_index}*layer_ll{s}.y+layer_n{n}*layer_ll{s}.z); }} }} let layer_lm{s}=prism_layer_map_interface(layer_sl{p}.direction,layer_hln{s},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_lm{s}.valid) {{return layer_invalid;}} var layer_sl{s}=layer_sl{p}; layer_sl{s}.direction=layer_lm{s}.direction; let layer_si{s}=layer_lm{s}.beam*(min(dot(layer_sl{p}.direction,layer_n{n}),1.0)/max(dot(layer_lm{s}.direction,layer_n{n}),1.0e-4)); let layer_slopen{s}=layer_slopen{p} && layer_lm{s}.open;\n",
                1.0 - lobe.u1,
                lobe.u1,
                lobe.cos_phi,
                lobe.sin_phi
            ));
        }
        check(out)?;
    }
    for (i, node) in plan.nodes.iter().enumerate() {
        let n = node.source;
        let s = node.scope;
        match node.op {
            TransportOp::Terminal => out.push_str(&format!("let layer_cr{i}=prism_layer_direct(layer_cp{i},layer_sl{s},layer_geometry_normal); let layer_cd{i}=select(vec3<f32>(0.0),layer_cr{i}.direct,layer_sopen{s} && layer_slopen{s}); let layer_ct{i}=select(vec3<f32>(0.0),layer_cr{i}.transmission,layer_sopen{s} && layer_slopen{s}); let layer_cb{i}=layer_beam{n};\n")),
            TransportOp::Mix {a,b} => {
                let OpticalOp::Mix {weight,..}=program.nodes()[n].op else {unreachable!()};let w=indices[&weight];
                out.push_str(&format!("let layer_cd{i}=mix(layer_cd{a},layer_cd{b},layer_w{w}); let layer_ct{i}=mix(layer_ct{a},layer_ct{b},layer_w{w}); let layer_cb{i}=mix(layer_cb{a},layer_cb{b},layer_w{w});\n"));
            },
            TransportOp::Coverage {input:a} => out.push_str(&format!("let layer_cd{i}=layer_cd{a}; let layer_ct{i}=layer_ct{a}; let layer_cb{i}=layer_cb{a};\n")),
            TransportOp::Layer {top:a,bottom:b,bottom_scope:s,previous} => {
                let rough = plan.scopes[s].branch_count > 1;
                let OpticalOp::Layer { top, interface, .. } = program.nodes()[n].op else { unreachable!() };
                let (n_top, j) = (indices[&top], indices[&interface]);
                let pscope = node.scope;
                if rough {
                    emit_layer_geometry(
                        out,
                        i,
                        j,
                        &format!("layer_n{n_top}"),
                        &format!("layer_sv{pscope}"),
                        &format!("layer_sl{pscope}.direction"),
                    );
                    emit_reflection_lobe(
                        out,
                        i,
                        &format!("layer_n{n_top}"),
                        &format!("layer_sv{pscope}"),
                        &format!("layer_sl{pscope}"),
                        j,
                        &format!("layer_sopen{pscope} && layer_slopen{pscope}"),
                    );
                }
                let crt = if rough {
                    format!("layer_cin{i}*layer_cx{i}*layer_gain{n}*layer_gs{i}")
                } else {
                    format!("layer_cin{i}*layer_cx{i}*layer_gain{n}")
                };
                let beam_branch = |prev: Option<usize>| -> String {
                    let base = match prev {
                        Some(prev) => format!("layer_cb{prev}+"),
                        None => String::new(),
                    };
                    if rough {
                        format!("{base}layer_bw{s}*layer_cin{i}*layer_cb{b}")
                    } else {
                        format!("{base}layer_cin{i}*layer_cb{b}")
                    }
                };
                let cd = match previous {
                    Some(prev) => format!("layer_cd{prev}+{crt}*layer_cd{b}"),
                    // A rough interface owns one continuous reflection lobe,
                    // not one per branch: add it once (branch zero) so the
                    // branch weight is applied exactly once through the
                    // selected normal context.
                    None if rough && plan.scopes[s].branch == 0 => format!(
                        "layer_cd{a}+{crt}*layer_cd{b}+layer_beam{n_top}*layer_beam{n_top}*layer_sl{pscope}.illuminance*(layer_rr{i}*layer_sl{pscope}.visibility)"
                    ),
                    None => format!("layer_cd{a}+{crt}*layer_cd{b}"),
                };
                let ct = match previous {
                    Some(prev) => format!("layer_ct{prev}+{crt}*layer_ct{b}"),
                    None => format!("layer_ct{a}+{crt}*layer_ct{b}"),
                };
                let cb = beam_branch(previous);
                out.push_str(&format!("let layer_cin{i}=layer_cb{a}*layer_si{s}; let layer_cd{i}={cd}; let layer_ct{i}={ct}; let layer_cb{i}={cb};\n"));
            },
        }
        check(out)?;
    }
    Ok(())
}

/// One resolved linear-stack layer used by the loop emitter.
struct LoopLayer {
    top: usize,
    interface: usize,
    medium: usize,
    rough: bool,
}

fn loop_layers(
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
    stack: &LinearLayerStack,
) -> alloc::vec::Vec<LoopLayer> {
    stack
        .layers
        .iter()
        .map(|layer| LoopLayer {
            top: indices[&layer.top],
            interface: indices[&layer.interface],
            medium: indices[&layer.medium],
            rough: program.is_rough_capable(layer.interface),
        })
        .collect()
}

/// Emit a linear layer stack with runtime loops instead of expanding one WGSL
/// scope per GGX path. The loop nesting is bounded by the stack depth at
/// compile time, while the eight lobe samples are selected at runtime from
/// compile-time sampling constants (so sampling matches CPU bit-for-bit).
fn emit_linear_transport(
    out: &mut String,
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
    plan: &DirectionalTransportPlan,
    stack: &LinearLayerStack,
) -> Result<(), OpticalCodegenError> {
    let layers = loop_layers(program, indices, stack);
    let substrate = indices[&stack.substrate];
    let depth = layers.len();
    let weight = 1.0f32 / crate::rough_transport::ROUGH_LOBE_COUNT as f32;

    out.push_str("let layer_sv0=layer_view; let layer_sopen0=true;\n");
    // The lobe sample coordinates depend only on the fixed count, so bake the
    // exact `ggx_lobe_sampling` values into arrays and index by branch.
    let lobe_count = crate::rough_transport::ROUGH_LOBE_COUNT;
    let samples: alloc::vec::Vec<_> = (0..lobe_count)
        .map(|index| crate::rough_transport::ggx_lobe_sampling(index, lobe_count))
        .collect();
    let values = |select: fn(&crate::rough_transport::GgxLobeSampling) -> f32| -> String {
        samples
            .iter()
            .map(|sample| format!("{:?}", select(sample)))
            .collect::<alloc::vec::Vec<_>>()
            .join(",")
    };
    out.push_str(&format!(
        "let layer_lobe_u1=array<f32,{lobe_count}>({});\nlet layer_lobe_cos=array<f32,{lobe_count}>({});\nlet layer_lobe_sin=array<f32,{lobe_count}>({});\n",
        values(|sample| sample.u1),
        values(|sample| sample.cos_phi),
        values(|sample| sample.sin_phi),
    ));
    // Per-layer tangent frame and GGX alpha, shared by every runtime branch.
    for (l, layer) in layers.iter().enumerate() {
        let k = l + 1;
        if layer.rough {
            let (n, j) = (layer.top, layer.interface);
            out.push_str(&format!(
                "let layer_mt{k}=normalize(cross(select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(1.0,0.0,0.0),abs(layer_n{n}.z)>=0.999),layer_n{n})); let layer_mb{k}=cross(layer_n{n},layer_mt{k}); let layer_ma{k}=max(layer_rough{j}*layer_rough{j},1.0e-4); let layer_md{k}=layer_ma{k}*layer_ma{k}-1.0; let layer_bw{k}={weight:?};\n"
            ));
        }
    }
    // Albedo chain from the substrate upward: each layer's series gain and
    // albedo depend only on its own parameters and the bottom subtree albedo.
    out.push_str(&format!(
        "let layer_alb{} = clamp(layer_s{substrate}.base_color*clamp(layer_s{substrate}.base_weight,0.0,1.0),vec3<f32>(0.0),vec3<f32>(1.0));\n",
        depth + 1
    ));
    for k in (1..=depth).rev() {
        let layer = &layers[k - 1];
        emit_layer_albedo(
            out,
            k,
            layer.interface,
            layer.medium,
            &format!("layer_alb{}", k + 1),
        );
    }
    // View-side-only pass: emission and beam_out/coverage accumulation. It
    // mirrors the CPU `None`-light evaluation and is independent of lights.
    for (l, layer) in layers.iter().enumerate() {
        let k = l + 1;
        let n = layer.top;
        let j = layer.interface;
        let m = layer.medium;
        let count = if layer.rough {
            crate::rough_transport::ROUGH_LOBE_COUNT
        } else {
            1
        };
        out.push_str(&format!(
            "let layer_co_t{k}=layer_beam{n};\nlet layer_ce_t{k}=select(vec3<f32>(0.0),layer_s{n}.emissive,layer_sopen{l});\nvar layer_ce_l{k}=layer_ce_t{k};\nvar layer_co_l{k}=vec3<f32>(0.0);\nfor(var layer_b{k}=0u; layer_b{k}<{count}u; layer_b{k}+=1u) {{\n"
        ));
        if layer.rough {
            out.push_str(&format!(
                "let layer_u1{k}=layer_lobe_u1[layer_b{k}]; let layer_cphi{k}=layer_lobe_cos[layer_b{k}]; let layer_sphi{k}=layer_lobe_sin[layer_b{k}];\nvar layer_hn{k}=layer_n{n};\nif(layer_rough{j}>0.0) {{ if(layer_rough{j}>1.0e-6) {{ let layer_theta{k}=sqrt((1.0-layer_u1{k})/(1.0+layer_md{k}*layer_u1{k})); let layer_stheta{k}=sqrt(max(0.0,1.0-layer_theta{k}*layer_theta{k})); let layer_loc{k}=vec3<f32>(layer_stheta{k}*layer_cphi{k},layer_stheta{k}*layer_sphi{k},layer_theta{k}); layer_hn{k}=normalize(layer_mt{k}*layer_loc{k}.x+layer_mb{k}*layer_loc{k}.y+layer_n{n}*layer_loc{k}.z); }} }}\nlet layer_vm{k}=prism_layer_map_interface(layer_sv{l},layer_hn{k},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_vm{k}.valid) {{return layer_invalid;}} let layer_sv{k}=layer_vm{k}.direction; let layer_so{k}=layer_bw{k}*(layer_vm{k}.beam*layer_vm{k}.inverse_eta_sq); let layer_sopen{k}=layer_sopen{l} && layer_vm{k}.open;\n"
            ));
        } else {
            out.push_str(&format!(
                "let layer_vm{k}=prism_layer_map_interface(layer_sv{l},layer_n{n},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_vm{k}.valid) {{return layer_invalid;}} let layer_sv{k}=layer_vm{k}.direction; let layer_so{k}=layer_vm{k}.beam*layer_vm{k}.inverse_eta_sq; let layer_sopen{k}=layer_sopen{l} && layer_vm{k}.open;\n"
            ));
        }
        if l + 1 == depth {
            out.push_str(&format!(
                "let layer_ce_sub=select(vec3<f32>(0.0),layer_s{substrate}.emissive,layer_sopen{k});\nlet layer_co_sub=layer_beam{substrate};\nlet layer_cx{k}=layer_co_t{k}*layer_so{k};\nlayer_ce_l{k}=layer_ce_l{k}+layer_cx{k}*layer_ce_sub;\nlayer_co_l{k}=layer_co_l{k}+layer_cx{k}*layer_co_sub;\n"
            ));
        }
        check(out)?;
    }
    for k in (1..=depth).rev() {
        out.push_str("}\n");
        if k > 1 {
            let parent = k - 1;
            out.push_str(&format!(
                "let layer_cx{parent}=layer_co_t{parent}*layer_so{parent};\nlayer_ce_l{parent}=layer_ce_l{parent}+layer_cx{parent}*layer_ce_l{k};\nlayer_co_l{parent}=layer_co_l{parent}+layer_cx{parent}*layer_co_l{k};\n"
            ));
        }
        check(out)?;
    }
    let root = plan.root;
    out.push_str(&format!(
        "let layer_ce{root}=layer_ce_l1; let layer_co{root}=layer_co_l1;\n"
    ));

    out.push_str("var layer_direct=vec3<f32>(0.0); var layer_transmission=vec3<f32>(0.0);\nfor(var layer_li=0u; layer_li<min(lighting.directional_count+lighting.punctual_count,2048u); layer_li+=1u) {\nlet layer_light=registered_light(lighting,layer_li); if(layer_light.valid == 0.0) {continue;}\nlet layer_lsl0=layer_light; let layer_lslopen0=true;\n");

    // Combined view/light pass: one nested loop per layer. The same branch
    // index selects the view ray and light ray at each level, matching the
    // expanded scopes that CPU evaluation uses.
    for (l, layer) in layers.iter().enumerate() {
        let k = l + 1;
        let n = layer.top;
        let j = layer.interface;
        let m = layer.medium;
        let count = if layer.rough {
            crate::rough_transport::ROUGH_LOBE_COUNT
        } else {
            1
        };
        let parent_view = if k == 1 {
            "layer_sv0".to_string()
        } else {
            format!("layer_l_sv{}", k - 1)
        };
        let parent_view_open = if k == 1 {
            "layer_sopen0".to_string()
        } else {
            format!("layer_l_sopen{}", k - 1)
        };
        let parent_light = if k == 1 {
            "layer_lsl0".to_string()
        } else {
            format!("layer_l_sl{}", k - 1)
        };
        let parent_light_open = if k == 1 {
            "layer_lslopen0".to_string()
        } else {
            format!("layer_l_slopen{}", k - 1)
        };
        out.push_str(&format!(
            "var layer_l_cf{k}=layer_f{n}; layer_l_cf{k}.view={parent_view};\nlet layer_l_cp{k}=prism_layer_prepare(layer_s{n},layer_l_cf{k});\nlet layer_l_cr{k}=prism_layer_direct(layer_l_cp{k},{parent_light},layer_geometry_normal);\nlet layer_l_cd{k}=select(vec3<f32>(0.0),layer_l_cr{k}.direct,{parent_view_open} && {parent_light_open});\nlet layer_l_ct{k}=select(vec3<f32>(0.0),layer_l_cr{k}.transmission,{parent_view_open} && {parent_light_open});\nlet layer_l_cb{k}=layer_beam{n};\nvar layer_l_dir{k}=layer_l_cd{k};\nvar layer_l_tr{k}=layer_l_ct{k};\nvar layer_l_bi{k}=vec3<f32>(0.0);\n"
        ));
        if layer.rough {
            emit_layer_geometry(
                out,
                k,
                j,
                &format!("layer_n{n}"),
                &parent_view,
                &format!("{parent_light}.direction"),
            );
            emit_reflection_lobe(
                out,
                k,
                &format!("layer_n{n}"),
                &parent_view,
                &parent_light,
                j,
                &format!("{parent_view_open} && {parent_light_open}"),
            );
            out.push_str(&format!(
                "layer_l_dir{k}=layer_l_dir{k}+layer_beam{n}*layer_beam{n}*layer_light.illuminance*(layer_rr{k}*layer_light.visibility);\n"
            ));
        }
        out.push_str(&format!(
            "for(var layer_lb{k}=0u; layer_lb{k}<{count}u; layer_lb{k}+=1u) {{\n"
        ));
        if layer.rough {
            out.push_str(&format!(
                "let layer_l_u{k}=layer_lobe_u1[layer_lb{k}]; let layer_l_c{k}=layer_lobe_cos[layer_lb{k}]; let layer_l_s{k}=layer_lobe_sin[layer_lb{k}];\nvar layer_l_hn{k}=layer_n{n};\nvar layer_hln{k}=layer_n{n};\nif(layer_rough{j}>0.0) {{ if(layer_rough{j}>1.0e-6) {{ let layer_l_theta{k}=sqrt((1.0-layer_l_u{k})/(1.0+layer_md{k}*layer_l_u{k})); let layer_l_stheta{k}=sqrt(max(0.0,1.0-layer_l_theta{k}*layer_l_theta{k})); let layer_l_loc{k}=vec3<f32>(layer_l_stheta{k}*layer_l_c{k},layer_l_stheta{k}*layer_l_s{k},layer_l_theta{k}); let layer_l_lnorm=normalize(layer_mt{k}*layer_l_loc{k}.x+layer_mb{k}*layer_l_loc{k}.y+layer_n{n}*layer_l_loc{k}.z); layer_l_hn{k}=layer_l_lnorm; layer_hln{k}=layer_l_lnorm; }} }}\nlet layer_l_vm{k}=prism_layer_map_interface({parent_view},layer_l_hn{k},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_l_vm{k}.valid) {{return layer_invalid;}} let layer_l_sv{k}=layer_l_vm{k}.direction; let layer_l_so{k}=layer_bw{k}*(layer_l_vm{k}.beam*layer_l_vm{k}.inverse_eta_sq); let layer_l_sopen{k}={parent_view_open} && layer_l_vm{k}.open;\nlet layer_l_lm{k}=prism_layer_map_interface({parent_light}.direction,layer_hln{k},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_l_lm{k}.valid) {{return layer_invalid;}} var layer_l_sl{k}={parent_light}; layer_l_sl{k}.direction=layer_l_lm{k}.direction; let layer_l_si{k}=layer_l_lm{k}.beam*(min(dot({parent_light}.direction,layer_n{n}),1.0)/max(dot(layer_l_lm{k}.direction,layer_n{n}),1.0e-4)); let layer_l_slopen{k}={parent_light_open} && layer_l_lm{k}.open;\n"
            ));
        } else {
            out.push_str(&format!(
                "let layer_l_vm{k}=prism_layer_map_interface({parent_view},layer_n{n},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_l_vm{k}.valid) {{return layer_invalid;}} let layer_l_sv{k}=layer_l_vm{k}.direction; let layer_l_so{k}=layer_l_vm{k}.beam*layer_l_vm{k}.inverse_eta_sq; let layer_l_sopen{k}={parent_view_open} && layer_l_vm{k}.open;\nlet layer_l_lm{k}=prism_layer_map_interface({parent_light}.direction,layer_n{n},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_l_lm{k}.valid) {{return layer_invalid;}} var layer_l_sl{k}={parent_light}; layer_l_sl{k}.direction=layer_l_lm{k}.direction; let layer_l_si{k}=layer_l_lm{k}.beam*(min(dot({parent_light}.direction,layer_n{n}),1.0)/max(dot(layer_l_lm{k}.direction,layer_n{n}),1.0e-4)); let layer_l_slopen{k}={parent_light_open} && layer_l_lm{k}.open;\n"
            ));
        }
        if l + 1 == depth {
            let beam_term = if layer.rough {
                format!("layer_bw{k}*layer_l_cin{k}*layer_beam_sub")
            } else {
                format!("layer_l_cin{k}*layer_beam_sub")
            };
            let round_trip = if layer.rough {
                format!("layer_l_cx{k}*layer_l_cin{k}*layer_gain{k}*layer_gs{k}")
            } else {
                format!("layer_l_cx{k}*layer_l_cin{k}*layer_gain{k}")
            };
            out.push_str(&format!(
                "var layer_l_cf_sub=layer_f{substrate}; layer_l_cf_sub.view=layer_l_sv{k};\nlet layer_l_cp_sub=prism_layer_prepare(layer_s{substrate},layer_l_cf_sub);\nlet layer_l_cr_sub=prism_layer_direct(layer_l_cp_sub,layer_l_sl{k},layer_geometry_normal);\nlet layer_l_cd_sub=select(vec3<f32>(0.0),layer_l_cr_sub.direct,layer_l_sopen{k} && layer_l_slopen{k});\nlet layer_l_ct_sub=select(vec3<f32>(0.0),layer_l_cr_sub.transmission,layer_l_sopen{k} && layer_l_slopen{k});\nlet layer_beam_sub=layer_beam{substrate};\nlet layer_l_cx{k}=layer_l_cb{k}*layer_l_so{k};\nlet layer_l_cin{k}=layer_l_cb{k}*layer_l_si{k};\nlet layer_l_rt{k}={round_trip};\nlayer_l_dir{k}=layer_l_dir{k}+layer_l_rt{k}*layer_l_cd_sub;\nlayer_l_tr{k}=layer_l_tr{k}+layer_l_rt{k}*layer_l_ct_sub;\nlayer_l_bi{k}=layer_l_bi{k}+{beam_term};\n"
            ));
        }
        check(out)?;
    }
    for k in (1..=depth).rev() {
        out.push_str("}\n");
        if k > 1 {
            let parent = k - 1;
            let beam_term = if layers[parent - 1].rough {
                format!("layer_bw{parent}*layer_l_cin{parent}*layer_l_bi{k}")
            } else {
                format!("layer_l_cin{parent}*layer_l_bi{k}")
            };
            let round_trip = if layers[parent - 1].rough {
                format!("layer_l_cx{parent}*layer_l_cin{parent}*layer_gain{parent}*layer_gs{parent}")
            } else {
                format!("layer_l_cx{parent}*layer_l_cin{parent}*layer_gain{parent}")
            };
            out.push_str(&format!(
                "let layer_l_cx{parent}=layer_l_cb{parent}*layer_l_so{parent};\nlet layer_l_cin{parent}=layer_l_cb{parent}*layer_l_si{parent};\nlet layer_l_rt{parent}={round_trip};\nlayer_l_dir{parent}=layer_l_dir{parent}+layer_l_rt{parent}*layer_l_dir{k};\nlayer_l_tr{parent}=layer_l_tr{parent}+layer_l_rt{parent}*layer_l_tr{k};\nlayer_l_bi{parent}=layer_l_bi{parent}+{beam_term};\n"
            ));
        }
        check(out)?;
    }
    out.push_str(&format!(
        "let layer_cd{root}=layer_l_dir1; let layer_ct{root}=layer_l_tr1;\n"
    ));
    Ok(())
}

/// Emit the scope-independent layer albedo chain once per optical node for the
/// static fallback. Expansion duplicates a source node across branch scopes,
/// but the albedo, internal-return factor and series gain depend only on the
/// layer parameters and the bottom subtree, never on the view/light frames.
fn emit_static_albedo(
    out: &mut String,
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
) -> Result<(), OpticalCodegenError> {
    for node in program.nodes() {
        let i = indices[&node.id];
        match node.op {
            OpticalOp::SurfaceClosure { .. } | OpticalOp::ParameterBlend { .. } => {
                out.push_str(&format!(
                    "let layer_alb{i}=clamp(layer_s{i}.base_color*clamp(layer_s{i}.base_weight,0.0,1.0),vec3<f32>(0.0),vec3<f32>(1.0));\n"
                ));
            }
            OpticalOp::Mix { a, b, weight } => {
                let (a, b, w) = (indices[&a], indices[&b], indices[&weight]);
                out.push_str(&format!(
                    "let layer_alb{i}=mix(layer_alb{a},layer_alb{b},layer_w{w});\n"
                ));
            }
            OpticalOp::Coverage { surface, .. } => {
                let input = indices[&surface];
                out.push_str(&format!("let layer_alb{i}=layer_alb{input};\n"));
            }
            OpticalOp::Layer {
                bottom,
                interface,
                medium,
                ..
            } => {
                let (b, j, m) = (indices[&bottom], indices[&interface], indices[&medium]);
                emit_layer_albedo(out, i, j, m, &format!("layer_alb{b}"));
            }
            _ => {}
        }
        check(out)?;
    }
    Ok(())
}

/// Internal return factor E and the bounded geometric-series gain
/// `1 / (1 - albedo * E)` of one layer, followed by the layer albedo.
///
/// The integral uses the same 8 + 8 midpoint substitution quadrature as the
/// CPU evaluator (`prism_render_shading::layered`): a TIR part on the critical
/// cosine and a non-TIR part in `u = cos^2(exterior)` so `2 c dc = du / eta^2`.
fn emit_layer_albedo(
    out: &mut String,
    id: usize,
    interface: usize,
    medium: usize,
    bottom: &str,
) {
    out.push_str(&format!(
        "let layer_e2_{id}=layer_eta{interface}*layer_eta{interface};let layer_lw{id}=max(0.0,1.0-layer_e2_{id});let layer_cr{id}=sqrt(max(0.0,1.0-1.0/layer_e2_{id}));var layer_ef{id}=vec3<f32>(0.0);for(var layer_q{id}=0u;layer_q{id}<8u;layer_q{id}+=1u){{let layer_x{id}=layer_cr{id}*sqrt((f32(layer_q{id})+0.5)*0.125);layer_ef{id}=layer_ef{id}+exp(-2.0*layer_abs{medium}*layer_thickness{medium}/max(layer_x{id},1.0e-6))*(layer_cr{id}*layer_cr{id}*0.125);}}for(var layer_p{id}=0u;layer_p{id}<8u;layer_p{id}+=1u){{let layer_y{id}=sqrt(max(0.0,1.0-(1.0-(layer_lw{id}+(1.0-layer_lw{id})*(f32(layer_p{id})+0.5)*0.125))/layer_e2_{id}));layer_ef{id}=layer_ef{id}+(1.0-prism_layer_interface_beam(max(layer_y{id},1.0e-6),1.0/layer_eta{interface},vec3<f32>(0.0),0.0).x)*exp(-2.0*layer_abs{medium}*layer_thickness{medium}/max(layer_y{id},1.0e-6))*((1.0-layer_lw{id})/(8.0*layer_e2_{id}));}}let layer_gain{id}=vec3<f32>(1.0)/max(vec3<f32>(1.0)-clamp({bottom},vec3<f32>(0.0),vec3<f32>(1.0))*clamp(layer_ef{id},vec3<f32>(0.0),vec3<f32>(0.999)),vec3<f32>(1.0e-3));let layer_alb{id}=clamp(vec3<f32>(clamp(1.0-prism_layer_interface_beam(1.0,layer_eta{interface},vec3<f32>(0.0),0.0).x,0.0,1.0))+prism_layer_interface_beam(1.0,layer_eta{interface},layer_abs{medium},layer_thickness{medium})*{bottom}*layer_gain{id},vec3<f32>(0.0),vec3<f32>(1.0));"
    ));
}

/// Height-correlated Smith geometry term of one rough interface exposed at the
/// parent scope's macro normal. It is symmetric in (view, light) and equals 1
/// for `roughness == 0`, matching the CPU evaluator's `smith_g2`.
fn emit_layer_geometry(
    out: &mut String,
    id: usize,
    interface: usize,
    normal: &str,
    view: &str,
    light: &str,
) {
    out.push_str(&format!(
        "let layer_ac{id}=clamp(layer_rough{interface},0.0,1.0);let layer_ac2_{id}=layer_ac{id}*layer_ac{id};let layer_vc{id}=clamp(dot({view},{normal}),0.0,1.0);let layer_lc{id}=clamp(dot({light},{normal}),0.0,1.0);let layer_lv{id}=select(0.5*(sqrt(1.0+layer_ac2_{id}*layer_ac2_{id}*max(0.0,1.0-layer_vc{id}*layer_vc{id})/max(layer_vc{id}*layer_vc{id},1.0e-12))-1.0),1.0e6,layer_vc{id}<=1.0e-6);let layer_ll{id}=select(0.5*(sqrt(1.0+layer_ac2_{id}*layer_ac2_{id}*max(0.0,1.0-layer_lc{id}*layer_lc{id})/max(layer_lc{id}*layer_lc{id},1.0e-12))-1.0),1.0e6,layer_lc{id}<=1.0e-6);let layer_gs{id}=select(1.0,select(0.0,1.0/(1.0+layer_lv{id}+layer_ll{id}),layer_vc{id}>0.0 && layer_lc{id}>0.0),layer_rough{interface}>0.0);"
    ));
}

/// Continuous dielectric GGX reflection lobe on the macro normal: two
/// polarization Fresnel at the half vector, GGX NDF, Smith masking/shadowing
/// and the `1 / (4 cos_i cos_o)` geometry factor. Emits `layer_rr{id}` as the
/// response `f * cos(light, n)` including the open/backface/roughness guards.
fn emit_reflection_lobe(
    out: &mut String,
    id: usize,
    normal: &str,
    view: &str,
    light: &str,
    interface: usize,
    open: &str,
) {
    out.push_str(&format!(
        "let layer_rn{id}={normal};let layer_rv{id}={view};let layer_rl{id}={light}.direction;let layer_rci{id}=dot(layer_rl{id},layer_rn{id});let layer_rco{id}=dot(layer_rv{id},layer_rn{id});let layer_rsi{id}=layer_rv{id}+layer_rl{id};let layer_rh{id}=select(layer_rn{id},normalize(layer_rsi{id}),dot(layer_rsi{id},layer_rsi{id})>1.0e-12);let layer_rnh{id}=dot(layer_rn{id},layer_rh{id});let layer_rvh{id}=dot(layer_rv{id},layer_rh{id});let layer_rga{id}=max(layer_rough{interface}*layer_rough{interface},1.0e-4);let layer_rg2_{id}=layer_rga{id}*layer_rga{id};let layer_rc{id}=clamp(layer_rnh{id},0.0,1.0);let layer_rden{id}=layer_rc{id}*layer_rc{id}*(layer_rg2_{id}-1.0)+1.0;let layer_rd{id}=layer_rg2_{id}/max(3.14159274*layer_rden{id}*layer_rden{id},1.0e-8);let layer_rch{id}=clamp(layer_rvh{id},0.0,1.0);let layer_rst{id}=(1.0-layer_rch{id}*layer_rch{id})/(layer_eta{interface}*layer_eta{interface});let layer_rct{id}=sqrt(max(0.0,1.0-layer_rst{id}));let layer_rrs{id}=(layer_rch{id}-layer_eta{interface}*layer_rct{id})/max(layer_rch{id}+layer_eta{interface}*layer_rct{id},1.0e-6);let layer_rrp{id}=(layer_eta{interface}*layer_rch{id}-layer_rct{id})/max(layer_eta{interface}*layer_rch{id}+layer_rct{id},1.0e-6);let layer_rF{id}=select(1.0,0.5*(layer_rrs{id}*layer_rrs{id}+layer_rrp{id}*layer_rrp{id}),layer_rst{id}<1.0);let layer_rr{id}=select(0.0,layer_rd{id}*(1.0/(1.0+layer_lv{id}+layer_ll{id}))*layer_rF{id}*layer_rci{id}/max(4.0*max(layer_rci{id},1.0e-6)*max(layer_rco{id},1.0e-6),1.0e-8),layer_rci{id}>0.0 && layer_rco{id}>0.0 && layer_rnh{id}>0.0 && layer_rvh{id}>0.0 && layer_rough{interface}>1.0e-6 && ({open}) && dot(layer_rl{id},layer_geometry_normal)>0.0 && dot(layer_rv{id},layer_geometry_normal)>0.0);"
    ));
}

fn check(source: &str) -> Result<(), OpticalCodegenError> {
    if source.len() > 64 * 1024 {
        Err(OpticalCodegenError::SourceTooLarge)
    } else {
        Ok(())
    }
}
