//! Static directional contexts; sampling remains once per source terminal.
use super::*;
use crate::directional_transport::{DirectionalTransportPlan, TransportOp};

pub(super) fn emit_transport(
    out: &mut String,
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
    plan: &DirectionalTransportPlan,
) -> Result<(), OpticalCodegenError> {
    out.push_str("let layer_sv0=layer_view; let layer_sopen0=true;\n");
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
        out.push_str(&format!("let layer_vm{s}=prism_layer_map_interface(layer_sv{p},layer_n{n},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_vm{s}.valid) {{return layer_invalid;}} let layer_sv{s}=layer_vm{s}.direction; let layer_so{s}=layer_vm{s}.beam*layer_vm{s}.inverse_eta_sq; let layer_sopen{s}=layer_sopen{p} && layer_vm{s}.open;\n"));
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
            TransportOp::Layer {top:a,bottom:b,bottom_scope:s} => out.push_str(&format!("let layer_cx{i}=layer_co{a}*layer_so{s}; let layer_ce{i}=layer_ce{a}+layer_cx{i}*layer_ce{b}; let layer_co{i}=layer_cx{i}*layer_co{b};\n")),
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
        out.push_str(&format!("let layer_lm{s}=prism_layer_map_interface(layer_sl{p}.direction,layer_n{n},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_lm{s}.valid) {{return layer_invalid;}} var layer_sl{s}=layer_sl{p}; layer_sl{s}.direction=layer_lm{s}.direction; let layer_si{s}=layer_lm{s}.beam*layer_lm{s}.angular_ratio; let layer_slopen{s}=layer_slopen{p} && layer_lm{s}.open;\n"));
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
            TransportOp::Layer {top:a,bottom:b,bottom_scope:s} => out.push_str(&format!("let layer_cin{i}=layer_cb{a}*layer_si{s}; let layer_crt{i}=layer_cin{i}*layer_cx{i}; let layer_cd{i}=layer_cd{a}+layer_crt{i}*layer_cd{b}; let layer_ct{i}=layer_ct{a}+layer_crt{i}*layer_ct{b}; let layer_cb{i}=layer_cin{i}*layer_cb{b};\n")),
        }
        check(out)?;
    }
    Ok(())
}
fn check(source: &str) -> Result<(), OpticalCodegenError> {
    if source.len() > 64 * 1024 {
        Err(OpticalCodegenError::SourceTooLarge)
    } else {
        Ok(())
    }
}
