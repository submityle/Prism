//! Directional transport emission. Linear layer stacks with rough interfaces
//! are emitted as runtime GGX loops; other graphs retain the bounded static
//! expansion fallback. Sampling remains once per source terminal.
use super::*;
use std::collections::BTreeSet;
use crate::directional_transport::{
    linear_layer_stack, DirectionalTransportPlan, LinearLayerStack, TransportOp,
};

/// One optical layer resolved for the generated per-layer optics loop.
struct OpticsLayer {
    top: usize,
    interface: usize,
    medium: usize,
    /// Node whose lobe descriptor (specular/roughness) describes this layer.
    bottom: usize,
    rough_capable: bool,
}

pub(super) fn emit_transport(
    out: &mut String,
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
    plan: &DirectionalTransportPlan,
) -> Result<(), OpticalCodegenError> {
    let start = out.len();
    let result = if let Some(stack) = linear_layer_stack(program) {
        if stack.layers.iter().any(|layer| program.is_rough_capable(layer.interface)) {
            emit_linear_transport(out, program, indices, plan, &stack)
        } else {
            emit_static_transport(out, program, indices, plan)
        }
    } else {
        emit_static_transport(out, program, indices, plan)
    };
    result?;
    // WGSL does not require whitespace around operators or punctuation; only
    // adjacent identifier/number tokens need a separator. Keep the space
    // after `;` for readable statement boundaries. This trims roughly a
    // kilobyte per rough layer from the bound source budget without changing
    // any emitted expression.
    let tail = out.split_off(start);
    let mut compact = String::with_capacity(tail.len());
    let bytes = tail.as_bytes();
    for (index, &byte) in bytes.iter().enumerate() {
        if byte == b' ' {
            let prev = index.checked_sub(1).and_then(|i| bytes.get(i)).copied();
            let next = bytes.get(index + 1).copied();
            let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
            if let (Some(prev), Some(next)) = (prev, next) {
                if word(prev) && word(next) {
                    compact.push(' ');
                }
            }
        } else {
            compact.push(byte as char);
        }
    }
    out.push_str(&compact);
    Ok(())
}

/// Interface nodes whose outer side faces the declared exterior medium.
///
/// The walk starts at the response root and deliberately does not descend into
/// a layer's `bottom`: everything below a crossed interface is inside the
/// stack. A `Mix` of layers therefore reports each branch's topmost interface,
/// which is exactly the set whose outside medium must be the exterior one.
pub fn exterior_facing_interfaces(program: &OpticalProgram) -> BTreeSet<OpticalNodeId> {
    let nodes = program.nodes();
    let mut facing = BTreeSet::new();
    let mut pending = alloc::vec![program.root()];
    while let Some(id) = pending.pop() {
        let Some(node) = nodes.iter().find(|node| node.id == id) else {
            continue;
        };
        match node.op {
            OpticalOp::Layer {
                top, interface, ..
            } => {
                facing.insert(interface);
                pending.push(top);
            }
            OpticalOp::Mix { a, b, .. } | OpticalOp::ParameterBlend { a, b, .. } => {
                pending.extend([a, b]);
            }
            OpticalOp::Coverage { surface, .. } => pending.push(surface),
            _ => {}
        }
    }
    facing
}

/// Emits the per-program exterior medium constants.
///
/// The values are compile-time constants of the generated entry point: the
/// exterior medium is authored once per program, so it never needs a parameter
/// word. The exit-path Beer term is emitted only when the exterior medium
/// actually absorbs, which keeps a declared vacuum identical to no declaration.
pub(super) fn emit_exterior_medium(out: &mut String, exterior: ExteriorMedium) {
    out.push_str(&format!(
        "let layer_ext_ior={:?}; let layer_ext_abs={}; let layer_ext_thickness={:?};\n",
        exterior.ior(),
        v3(exterior.absorption()),
        exterior.thickness()
    ));
    if exterior.has_absorption() {
        out.push_str(
            "let layer_ext_beam=prism_layer_exterior_beam(layer_ext_abs,layer_ext_thickness);\n",
        );
    }
}

/// Bakes the exact `ggx_lobe_sampling` coordinates of the eight GGX samples.
fn emit_lobe_sample_arrays(out: &mut String) {
    let lobe_count = crate::rough_transport::ROUGH_LOBE_COUNT;
    let samples: Vec<_> = (0..lobe_count)
        .map(|index| crate::rough_transport::ggx_lobe_sampling(index, lobe_count))
        .collect();
    let values = |select: fn(&crate::rough_transport::GgxLobeSampling) -> f32| -> String {
        samples
            .iter()
            .map(|sample| format!("{:?}", select(sample)))
            .collect::<Vec<_>>()
            .join(",")
    };
    out.push_str(&format!(
        "let layer_lobe_u1=array<f32,{lobe_count}>({});\nlet layer_lobe_cos=array<f32,{lobe_count}>({});\nlet layer_lobe_sin=array<f32,{lobe_count}>({});\n",
        values(|sample| sample.u1),
        values(|sample| sample.cos_phi),
        values(|sample| sample.sin_phi),
    ));
}

/// Emits the CPU `layer_optics` computation for every resolved layer: the
/// hemisphere return/escape quadrature (TIR + non-TIR 8-point substitutions)
/// and the 16-node internal-return profile. Reflectance is `interface_beam`
/// for smooth interfaces and the 8-sample GGX internal reflection integral
/// for rough interfaces (`roughness > 1e-6`).
fn emit_optics_block(out: &mut String, layers: &[OpticsLayer], any_rough: bool) {
    let count = layers.len();
    let join = |values: Vec<String>| values.join(",");
    let n_list = join(layers.iter().map(|l| format!("layer_n{}", l.top)).collect());
    let e_list = join(layers.iter().map(|l| format!("layer_eta{}", l.interface)).collect());
    let r_list = join(
        layers
            .iter()
            .map(|l| {
                if l.rough_capable {
                    format!("layer_rough{}", l.interface)
                } else {
                    "0.0".to_string()
                }
            })
            .collect(),
    );
    let a_list = join(layers.iter().map(|l| format!("layer_abs{}", l.medium)).collect());
    let t_list = join(layers.iter().map(|l| format!("layer_thickness{}", l.medium)).collect());
    out.push_str(&format!(
        "let layer_ol_n=array<vec3<f32>,{count}>({n_list});\nlet layer_ol_e=array<f32,{count}>({e_list});\nlet layer_ol_r=array<f32,{count}>({r_list});\nlet layer_ol_a=array<vec3<f32>,{count}>({a_list});\nlet layer_ol_t=array<f32,{count}>({t_list});\nvar layer_ol_p=array<vec3<f32>,64>();\nvar layer_ol_rf=array<vec3<f32>,{count}>();\nvar layer_ol_esc=array<vec3<f32>,{count}>();\nvar layer_ol_df=array<f32,{count}>();\nfor(var layer_oi=0u; layer_oi<{count}u; layer_oi+=1u) {{\n",
    ));
    out.push_str("let layer_on=layer_ol_n[layer_oi]; let layer_oe=layer_ol_e[layer_oi]; let layer_or=layer_ol_r[layer_oi]; let layer_oa=layer_ol_a[layer_oi]; let layer_ot=layer_ol_t[layer_oi];\nif(!(layer_oe>0.0) || !prism_optical_finite(layer_oe)) { continue; }\n");
    out.push_str("let layer_otg=normalize(cross(select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(1.0,0.0,0.0),abs(layer_on.z)>=0.9),layer_on));\n");
    if any_rough {
        out.push_str("let layer_omt=normalize(cross(select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(1.0,0.0,0.0),abs(layer_on.z)>=0.999),layer_on)); let layer_omb=cross(layer_on,layer_omt);\nlet layer_osa=clamp(layer_or,0.0,1.0); let layer_osa2=layer_osa*layer_osa; let layer_oma=max(layer_osa2,1.0e-4); let layer_omd=layer_oma*layer_oma-1.0;\n");
    }
    out.push_str("var layer_ol_e0=0.0; var layer_ol_rfv=vec3<f32>(0.0); var layer_ol_escv=vec3<f32>(0.0);\nfor(var layer_qi=0u; layer_qi<32u; layer_qi+=1u) {\nlet layer_q2=layer_qi & 15u; let layer_qfirst=layer_q2<8u; let layer_qprof=layer_qi>=16u; let layer_qf=(f32(layer_q2 & 7u)+0.5)*0.125;\nlet layer_qcrit=sqrt(max(0.0,1.0-1.0/(layer_oe*layer_oe))); let layer_qlow=max(0.0,1.0-layer_oe*layer_oe);\nlet layer_qcq=select(sqrt(max(0.0,1.0-(1.0-(layer_qlow+(1.0-layer_qlow)*layer_qf))/(layer_oe*layer_oe))),layer_qcrit*sqrt(layer_qf),layer_qfirst && !layer_qprof);\nlet layer_qc=select(layer_qcq,(f32(layer_q2)+0.5)*0.0625,layer_qprof);\nlet layer_qw=select(select((1.0-layer_qlow)/(8.0*layer_oe*layer_oe),select(0.0,layer_qcrit*layer_qcrit*0.125,layer_oe>1.0),layer_qfirst),0.0,layer_qprof);\nlet layer_qd=layer_oa*layer_ot;\nlet layer_qat1=select(vec3<f32>(1.0),exp(-layer_qd/max(layer_qc,1.0e-6)),layer_qd>vec3<f32>(0.0));\nlet layer_qat2=select(vec3<f32>(1.0),exp(-2.0*layer_qd/max(layer_qc,1.0e-6)),layer_qd>vec3<f32>(0.0));\n");
    out.push_str(&reflectance_wgsl("layer_qc", "q", any_rough));
    out.push_str("if(layer_qprof) { layer_ol_p[layer_oi*16u+layer_q2]=vec3<f32>(layer_refq)*layer_qat2; } else { layer_ol_e0=layer_ol_e0+layer_qw*layer_refq; layer_ol_rfv=layer_ol_rfv+vec3<f32>(layer_qw*layer_refq)*layer_qat2; layer_ol_escv=layer_ol_escv+vec3<f32>(layer_qw*(1.0-layer_refq))*layer_qat1; }\n}\n");
    out.push_str("layer_ol_rf[layer_oi]=clamp(layer_ol_rfv,vec3<f32>(0.0),vec3<f32>(0.999));\nlayer_ol_esc[layer_oi]=clamp(layer_ol_escv,vec3<f32>(0.0),vec3<f32>(1.0));\nlayer_ol_df[layer_oi]=clamp(1.0-layer_oe*layer_oe*(1.0-layer_ol_e0),0.0,1.0);\n}\n");
}

/// CPU `layer_optics` reflectance closure. The rough path is the 8-sample
/// internal GGX reflection integral (Smith G2, dielectric Fresnel at the
/// perturbed half vector, `cos_h / (cos_i cos_nh)`); the smooth path is
/// `1 - interface_beam(max(cos, 1e-6), 1/eta)`.
fn reflectance_wgsl(cos: &str, tag: &str, rough: bool) -> String {
    let smooth = format!(
        "let layer_rc{tag}=({cos}); layer_ref{tag}=clamp(1.0-prism_layer_interface_beam(max(layer_rc{tag},1.0e-6),1.0/layer_oe,vec3<f32>(0.0),0.0).x,0.0,1.0);"
    );
    if !rough {
        return format!("var layer_ref{tag}=0.0; {{ {smooth} }}\n");
    }
    format!(
"var layer_ref{tag}=0.0;
if(layer_or>1.0e-6) {{
  let layer_rc{tag}=({cos});
  if(layer_rc{tag}>1.0e-6) {{
    let layer_ri{tag}=layer_otg*sqrt(max(0.0,1.0-layer_rc{tag}*layer_rc{tag}))+layer_on*layer_rc{tag};
    var layer_rs{tag}=0.0;
    for(var layer_os{tag}=0u; layer_os{tag}<8u; layer_os{tag}+=1u) {{
      let layer_ou{tag}=layer_lobe_u1[layer_os{tag}]; let layer_oc{tag}=layer_lobe_cos[layer_os{tag}]; let layer_osp{tag}=layer_lobe_sin[layer_os{tag}];
      let layer_oth{tag}=sqrt((1.0-layer_ou{tag})/(1.0+layer_omd*layer_ou{tag})); let layer_ost{tag}=sqrt(max(0.0,1.0-layer_oth{tag}*layer_oth{tag}));
      let layer_oh{tag}=normalize(layer_omt*layer_ost{tag}*layer_oc{tag}+layer_omb*layer_ost{tag}*layer_osp{tag}+layer_on*layer_oth{tag});
      let layer_ch{tag}=dot(layer_ri{tag},layer_oh{tag}); let layer_cnh{tag}=dot(layer_on,layer_oh{tag});
      if(layer_ch{tag}>1.0e-6 && layer_cnh{tag}>1.0e-6) {{
        let layer_cl{tag}=2.0*layer_ch{tag}*layer_cnh{tag}-layer_rc{tag};
        if(layer_cl{tag}>1.0e-6) {{
          let layer_fr{tag}=clamp(1.0-prism_layer_interface_beam(min(layer_ch{tag},1.0),1.0/layer_oe,vec3<f32>(0.0),0.0).x,0.0,1.0);
          let layer_s1{tag}=clamp(layer_rc{tag},0.0,1.0); let layer_s2{tag}=clamp(min(layer_cl{tag},1.0),0.0,1.0);
          let layer_g{tag}=1.0/(1.0+0.5*(sqrt(1.0+layer_osa2*layer_osa2*(1.0-layer_s1{tag}*layer_s1{tag})/(layer_s1{tag}*layer_s1{tag}))-1.0)+0.5*(sqrt(1.0+layer_osa2*layer_osa2*(1.0-layer_s2{tag}*layer_s2{tag})/(layer_s2{tag}*layer_s2{tag}))-1.0));
          let layer_tm{tag}=layer_fr{tag}*layer_g{tag}*(layer_ch{tag}/(layer_rc{tag}*layer_cnh{tag}));
          if(prism_optical_finite(layer_tm{tag}) && layer_tm{tag}>0.0) {{ layer_rs{tag}=layer_rs{tag}+layer_tm{tag}; }}
        }}
      }}
    }}
    layer_ref{tag}=clamp(layer_rs{tag}/8.0,0.0,1.0);
  }}
}} else {{ {smooth} }}
"
    )
}

/// Emits the 16-node internal-return lobe table of every layer:
/// `lobe_average(profile, (node+0.5)/16, bottom_descriptor.roughness)` with the
/// fixed 8 quantile x 8 azimuth samples, Smith geometry weighting and linear
/// profile interpolation, clamped to [0, 1].
fn emit_lobe_table(out: &mut String, count: usize, roughness: &[String]) {
    out.push_str(&format!(
        "let layer_ol_br=array<f32,{count}>({});\nvar layer_lobe_tab=array<vec3<f32>,64>();\nfor(var layer_ti=0u; layer_ti<{count}u; layer_ti+=1u) {{ prism_layer_lobe_table(&layer_ol_p,&layer_lobe_tab,layer_ti*16u,layer_ol_br[layer_ti]); }}\n",
        roughness.join(","),
    ));
}

/// CPU `lobe_return`: linear interpolation in the 16-node lobe table, guarded
/// by `cosine > 1e-6` and finite cosine/roughness.
fn lobe_return_wgsl(tag: &str, base: &str, cosine: &str, rough: &str) -> String {
    format!("let {tag}=prism_layer_lobe_return(&layer_lobe_tab,{base},{cosine},{rough});\n")
}

fn emit_static_transport(
    out: &mut String,
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
    plan: &DirectionalTransportPlan,
) -> Result<(), OpticalCodegenError> {
    let mut layers = Vec::new();
    let mut layer_slots = BTreeMap::new();
    for node in program.nodes() {
        if let OpticalOp::Layer {
            top,
            bottom,
            interface,
            medium,
        } = node.op
        {
            let i = indices[&node.id];
            layer_slots.insert(i, layers.len());
            layers.push(OpticsLayer {
                top: indices[&top],
                interface: indices[&interface],
                medium: indices[&medium],
                bottom: indices[&bottom],
                rough_capable: program.is_rough_capable(interface),
            });
        }
    }
    let any_rough = layers.iter().any(|layer| layer.rough_capable);
    if any_rough {
        emit_lobe_sample_arrays(out);
    }
    if !layers.is_empty() {
        emit_optics_block(out, &layers, any_rough);
        emit_static_descriptors(out, program, indices)?;
        let roughness: Vec<String> = layers
            .iter()
            .map(|layer| format!("layer_dr{}", layer.bottom))
            .collect();
        emit_lobe_table(out, layers.len(), &roughness);
    }
    emit_static_albedo(out, program, indices, &layer_slots)?;
    out.push_str("let layer_sv0=layer_view; let layer_sopen0=true;\n");
    // Hoist the per-layer tangent frame and GGX alpha out of every expanded
    // branch scope. Every branch of one layer shares the same macro normal and
    // runtime roughness read, so this shrinks WGSL and repeated arithmetic.
    let mut prelude_layers = BTreeSet::new();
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
            "let layer_mt{layer_index}=normalize(cross(select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(1.0,0.0,0.0),abs(layer_n{n}.z)>=0.999),layer_n{n})); let layer_mb{layer_index}=cross(layer_n{n},layer_mt{layer_index}); let layer_ma{layer_index}=max(clamp(layer_rough{j},0.0,1.0)*clamp(layer_rough{j},0.0,1.0),1.0e-4); let layer_md{layer_index}=layer_ma{layer_index}*layer_ma{layer_index}-1.0;\n"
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
        // A rough-capable interface can be allocated a single macro-normal
        // lobe by the static DAG fallback. Its branch weight still uses the
        // runtime roughness for Smith geometry, matching the CPU evaluator;
        // smooth interfaces have no `layer_rough` input and use zero.
        let roughness = if program.is_rough_capable(interface) {
            format!("layer_rough{j}")
        } else {
            "0.0".to_string()
        };
        if scope.branch_count <= 1 {
            out.push_str(&format!("let layer_vm{s}=prism_layer_map_interface(layer_sv{p},layer_n{n},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_vm{s}.valid) {{return layer_invalid;}} let layer_sv{s}=layer_vm{s}.direction;\n"));
            out.push_str(&format!("let layer_wv{s}=prism_layer_branch_weight(layer_sv{p},layer_n{n},layer_n{n},layer_vm{s},layer_eta{j},{roughness},layer_abs{m},layer_thickness{m},true); let layer_so{s}=layer_wv{s}.xyz; let layer_sopen{s}=layer_sopen{p} && layer_wv{s}.w>0.5;\n"));
        } else {
            let lobe = crate::rough_transport::ggx_lobe_sampling(scope.branch, scope.branch_count);
            let layer_index = scope.layer.unwrap();
            out.push_str(&format!(
                "var layer_hn{s}=layer_n{n}; if(layer_rough{j}>0.0) {{ if(layer_rough{j}>1.0e-6) {{ let layer_ct{s}=sqrt({:?}/(1.0+layer_md{layer_index}*{:?})); let layer_st{s}=sqrt(max(0.0,1.0-layer_ct{s}*layer_ct{s})); let layer_l{s}=vec3<f32>(layer_st{s}*{:?},layer_st{s}*{:?},layer_ct{s}); layer_hn{s}=normalize(layer_mt{layer_index}*layer_l{s}.x+layer_mb{layer_index}*layer_l{s}.y+layer_n{n}*layer_l{s}.z); }} }} let layer_vm{s}=prism_layer_map_interface(layer_sv{p},layer_hn{s},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_vm{s}.valid) {{return layer_invalid;}} let layer_sv{s}=layer_vm{s}.direction; let layer_bw{s}={:?};\n",
                1.0 - lobe.u1,
                lobe.u1,
                lobe.cos_phi,
                lobe.sin_phi,
                scope.lobe_weight
            ));
            out.push_str(&format!("let layer_wv{s}=prism_layer_branch_weight(layer_sv{p},layer_n{n},layer_hn{s},layer_vm{s},layer_eta{j},layer_rough{j},layer_abs{m},layer_thickness{m},true); let layer_so{s}=layer_bw{s}*layer_wv{s}.xyz; let layer_sopen{s}=layer_sopen{p} && layer_wv{s}.w>0.5;\n"));
        }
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
        let roughness = if program.is_rough_capable(interface) {
            format!("layer_rough{j}")
        } else {
            "0.0".to_string()
        };
        if scope.branch_count <= 1 {
            out.push_str(&format!("let layer_lm{s}=prism_layer_map_interface(layer_sl{p}.direction,layer_n{n},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_lm{s}.valid) {{return layer_invalid;}} var layer_sl{s}=layer_sl{p}; layer_sl{s}.direction=layer_lm{s}.direction;\n"));
            out.push_str(&format!("let layer_wl{s}=prism_layer_branch_weight(layer_sl{p}.direction,layer_n{n},layer_n{n},layer_lm{s},layer_eta{j},{roughness},layer_abs{m},layer_thickness{m},false); let layer_si{s}=layer_wl{s}.xyz; let layer_slopen{s}=layer_slopen{p} && layer_wl{s}.w>0.5;\n"));
        } else {
            let lobe = crate::rough_transport::ggx_lobe_sampling(scope.branch, scope.branch_count);
            let layer_index = scope.layer.unwrap();
            out.push_str(&format!(
                "var layer_hln{s}=layer_n{n}; if(layer_rough{j}>0.0) {{ if(layer_rough{j}>1.0e-6) {{ let layer_lct{s}=sqrt({:?}/(1.0+layer_md{layer_index}*{:?})); let layer_lst{s}=sqrt(max(0.0,1.0-layer_lct{s}*layer_lct{s})); let layer_ll{s}=vec3<f32>(layer_lst{s}*{:?},layer_lst{s}*{:?},layer_lct{s}); layer_hln{s}=normalize(layer_mt{layer_index}*layer_ll{s}.x+layer_mb{layer_index}*layer_ll{s}.y+layer_n{n}*layer_ll{s}.z); }} }} let layer_lm{s}=prism_layer_map_interface(layer_sl{p}.direction,layer_hln{s},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_lm{s}.valid) {{return layer_invalid;}} var layer_sl{s}=layer_sl{p}; layer_sl{s}.direction=layer_lm{s}.direction;\n",
                1.0 - lobe.u1,
                lobe.u1,
                lobe.cos_phi,
                lobe.sin_phi
            ));
            out.push_str(&format!("let layer_wl{s}=prism_layer_branch_weight(layer_sl{p}.direction,layer_n{n},layer_hln{s},layer_lm{s},layer_eta{j},layer_rough{j},layer_abs{m},layer_thickness{m},false); let layer_si{s}=layer_wl{s}.xyz; let layer_slopen{s}=layer_slopen{p} && layer_wl{s}.w>0.5;\n"));
        }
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
                let branched = plan.scopes[s].branch_count > 1;
                let OpticalOp::Layer { top, interface, bottom: layer_bottom, .. } = program.nodes()[n].op else { unreachable!() };
                let rough = program.is_rough_capable(interface);
                let (n_top, j, b_node) = (indices[&top], indices[&interface], indices[&layer_bottom]);
                let pscope = node.scope;
                let slot = layer_slots[&n];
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
                let spec = format!("clamp(layer_ds{b_node},0.0,1.0)");
                out.push_str(&lobe_return_wgsl(
                    &format!("layer_vlb{i}"),
                    &format!("{}u", slot * 16),
                    &format!("dot(layer_sv{s},layer_n{n_top})"),
                    &format!("layer_dr{b_node}"),
                ));
                out.push_str(&lobe_return_wgsl(
                    &format!("layer_llb{i}"),
                    &format!("{}u", slot * 16),
                    &format!("dot(layer_sl{s}.direction,layer_n{n_top})"),
                    &format!("layer_dr{b_node}"),
                ));
                let eff = format!("layer_ol_rf[{slot}]*(1.0-{spec})+min(layer_vlb{i},layer_llb{i})*{spec}");
                out.push_str(&format!("let layer_lg{i}=vec3<f32>(1.0)/max(vec3<f32>(1.0)-clamp(layer_alb{b_node},vec3<f32>(0.0),vec3<f32>(1.0))*clamp({eff},vec3<f32>(0.0),vec3<f32>(0.999)),vec3<f32>(1.0e-3));\n"));
                let crt = format!("layer_cin{i}*layer_cx{i}*layer_lg{i}");
                let beam_branch = |prev: Option<usize>| -> String {
                    let base = match prev {
                        Some(prev) => format!("layer_cb{prev}+"),
                        None => String::new(),
                    };
                    if branched {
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
    }
    Ok(())
}

/// Descriptors of the layer subtree: terminal specular (metallic) and
/// perceptual roughness, linearly blended by Mix, passed through by Coverage
/// and by Layer (the bottom subtree descriptor).
fn emit_static_descriptors(
    out: &mut String,
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
) -> Result<(), OpticalCodegenError> {
    for node in program.nodes() {
        let i = indices[&node.id];
        match node.op {
            OpticalOp::SurfaceClosure { .. } | OpticalOp::ParameterBlend { .. } => out.push_str(&format!(
                "let layer_ds{i}=clamp(layer_s{i}.metallic,0.0,1.0); let layer_dr{i}=clamp(layer_s{i}.perceptual_roughness,0.0,1.0);\n"
            )),
            OpticalOp::Mix { a, b, weight } => {
                let (a, b, w) = (indices[&a], indices[&b], indices[&weight]);
                out.push_str(&format!(
                    "let layer_ds{i}=mix(layer_ds{a},layer_ds{b},layer_w{w}); let layer_dr{i}=mix(layer_dr{a},layer_dr{b},layer_w{w});\n"
                ));
            }
            OpticalOp::Coverage { surface, .. } => {
                let input = indices[&surface];
                out.push_str(&format!("let layer_ds{i}=layer_ds{input}; let layer_dr{i}=layer_dr{input};\n"));
            }
            OpticalOp::Layer { bottom, .. } => {
                let b = indices[&bottom];
                out.push_str(&format!("let layer_ds{i}=layer_ds{b}; let layer_dr{i}=layer_dr{b};\n"));
            }
            _ => {}
        }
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
) -> Vec<LoopLayer> {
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
    emit_lobe_sample_arrays(out);
    // Per-layer tangent frame and GGX alpha, shared by every runtime branch.
    for (l, layer) in layers.iter().enumerate() {
        let k = l + 1;
        if layer.rough {
            let (n, j) = (layer.top, layer.interface);
            out.push_str(&format!(
                "let layer_mt{k}=normalize(cross(select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(1.0,0.0,0.0),abs(layer_n{n}.z)>=0.999),layer_n{n})); let layer_mb{k}=cross(layer_n{n},layer_mt{k}); let layer_ma{k}=max(clamp(layer_rough{j},0.0,1.0)*clamp(layer_rough{j},0.0,1.0),1.0e-4); let layer_md{k}=layer_ma{k}*layer_ma{k}-1.0; let layer_bw{k}={weight:?};\n"
            ));
        }
    }
    let optics_layers: Vec<OpticsLayer> = layers
        .iter()
        .enumerate()
        .map(|(l, layer)| OpticsLayer {
            top: layer.top,
            interface: layer.interface,
            medium: layer.medium,
            bottom: if l + 1 < depth { layers[l + 1].top } else { substrate },
            rough_capable: layer.rough,
        })
        .collect();
    emit_optics_block(out, &optics_layers, true);
    // Bottom-subtree descriptors of each layer. A Layer descriptor is the
    // descriptor of its bottom subtree, so every layer in a pure linear stack
    // resolves to the substrate terminal descriptor.
    for k in 1..=depth {
        out.push_str(&format!(
            "let layer_spec{k}=clamp(layer_s{substrate}.metallic,0.0,1.0); let layer_br{k}=clamp(layer_s{substrate}.perceptual_roughness,0.0,1.0);\n"
        ));
    }
    let roughness: Vec<String> = (1..=depth).map(|k| format!("layer_br{k}")).collect();
    emit_lobe_table(out, depth, &roughness);
    // Albedo chain from the substrate upward: each layer's series gain and
    // albedo depend only on its own optics and the bottom subtree albedo.
    out.push_str(&format!(
        "let layer_alb{} = clamp(layer_s{substrate}.base_color*clamp(layer_s{substrate}.base_weight,0.0,1.0),vec3<f32>(0.0),vec3<f32>(1.0));\n",
        depth + 1
    ));
    for k in (1..=depth).rev() {
        let layer = &layers[k - 1];
        let j = layer.interface;
        let slot = k - 1;
        out.push_str(&format!(
            "let layer_gain{k}=vec3<f32>(1.0)/max(vec3<f32>(1.0)-clamp(layer_alb{},vec3<f32>(0.0),vec3<f32>(1.0))*clamp(layer_ol_rf[{slot}],vec3<f32>(0.0),vec3<f32>(0.999)),vec3<f32>(1.0e-3));\nlet layer_alb{k}=clamp(vec3<f32>(layer_ol_df[{slot}])+vec3<f32>(layer_eta{j}*layer_eta{j})*layer_ol_esc[{slot}]*layer_ol_esc[{slot}]*layer_alb{}*layer_gain{k},vec3<f32>(0.0),vec3<f32>(1.0));\n",
            k + 1,
            k + 1
        ));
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
                "let layer_u1{k}=layer_lobe_u1[layer_b{k}]; let layer_cphi{k}=layer_lobe_cos[layer_b{k}]; let layer_sphi{k}=layer_lobe_sin[layer_b{k}];\nvar layer_hn{k}=layer_n{n};\nif(layer_rough{j}>0.0) {{ if(layer_rough{j}>1.0e-6) {{ let layer_theta{k}=sqrt((1.0-layer_u1{k})/(1.0+layer_md{k}*layer_u1{k})); let layer_stheta{k}=sqrt(max(0.0,1.0-layer_theta{k}*layer_theta{k})); let layer_loc{k}=vec3<f32>(layer_stheta{k}*layer_cphi{k},layer_stheta{k}*layer_sphi{k},layer_theta{k}); layer_hn{k}=normalize(layer_mt{k}*layer_loc{k}.x+layer_mb{k}*layer_loc{k}.y+layer_n{n}*layer_loc{k}.z); }} }}\nlet layer_vm{k}=prism_layer_map_interface(layer_sv{l},layer_hn{k},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_vm{k}.valid) {{return layer_invalid;}} let layer_sv{k}=layer_vm{k}.direction;\n"
            ));
            out.push_str(&format!("let layer_wv{k}=prism_layer_branch_weight(layer_sv{l},layer_n{n},layer_hn{k},layer_vm{k},layer_eta{j},layer_rough{j},layer_abs{m},layer_thickness{m},true); let layer_so{k}=layer_bw{k}*layer_wv{k}.xyz; let layer_sopen{k}=layer_sopen{l} && layer_wv{k}.w>0.5;\n"));
        } else {
            out.push_str(&format!(
                "let layer_vm{k}=prism_layer_map_interface(layer_sv{l},layer_n{n},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_vm{k}.valid) {{return layer_invalid;}} let layer_sv{k}=layer_vm{k}.direction;\n"
            ));
            out.push_str(&format!("let layer_wv{k}=prism_layer_branch_weight(layer_sv{l},layer_n{n},layer_n{n},layer_vm{k},layer_eta{j},0.0,layer_abs{m},layer_thickness{m},true); let layer_so{k}=layer_wv{k}.xyz; let layer_sopen{k}=layer_sopen{l} && layer_wv{k}.w>0.5;\n"));
        }
        if l + 1 == depth {
            out.push_str(&format!(
                "let layer_ce_sub=select(vec3<f32>(0.0),layer_s{substrate}.emissive,layer_sopen{k});\nlet layer_co_sub=layer_beam{substrate};\nlet layer_cx{k}=layer_co_t{k}*layer_so{k};\nlayer_ce_l{k}=layer_ce_l{k}+layer_cx{k}*layer_ce_sub;\nlayer_co_l{k}=layer_co_l{k}+layer_cx{k}*layer_co_sub;\n"
            ));
        }
    }
    for k in (1..=depth).rev() {
        out.push_str("}\n");
        if k > 1 {
            let parent = k - 1;
            out.push_str(&format!(
                "let layer_cx{parent}=layer_co_t{parent}*layer_so{parent};\nlayer_ce_l{parent}=layer_ce_l{parent}+layer_cx{parent}*layer_ce_l{k};\nlayer_co_l{parent}=layer_co_l{parent}+layer_cx{parent}*layer_co_l{k};\n"
            ));
        }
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
                "let layer_l_u{k}=layer_lobe_u1[layer_lb{k}]; let layer_l_c{k}=layer_lobe_cos[layer_lb{k}]; let layer_l_s{k}=layer_lobe_sin[layer_lb{k}];\nvar layer_l_hn{k}=layer_n{n};\nvar layer_hln{k}=layer_n{n};\nif(layer_rough{j}>0.0) {{ if(layer_rough{j}>1.0e-6) {{ let layer_l_theta{k}=sqrt((1.0-layer_l_u{k})/(1.0+layer_md{k}*layer_l_u{k})); let layer_l_stheta{k}=sqrt(max(0.0,1.0-layer_l_theta{k}*layer_l_theta{k})); let layer_l_loc{k}=vec3<f32>(layer_l_stheta{k}*layer_l_c{k},layer_l_stheta{k}*layer_l_s{k},layer_l_theta{k}); let layer_l_lnorm=normalize(layer_mt{k}*layer_l_loc{k}.x+layer_mb{k}*layer_l_loc{k}.y+layer_n{n}*layer_l_loc{k}.z); layer_l_hn{k}=layer_l_lnorm; layer_hln{k}=layer_l_lnorm; }} }}\nlet layer_l_vm{k}=prism_layer_map_interface({parent_view},layer_l_hn{k},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_l_vm{k}.valid) {{return layer_invalid;}} let layer_l_sv{k}=layer_l_vm{k}.direction;\nlet layer_l_lm{k}=prism_layer_map_interface({parent_light}.direction,layer_hln{k},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_l_lm{k}.valid) {{return layer_invalid;}} var layer_l_sl{k}={parent_light}; layer_l_sl{k}.direction=layer_l_lm{k}.direction;\n"
            ));
            out.push_str(&format!("let layer_l_wv{k}=prism_layer_branch_weight({parent_view},layer_n{n},layer_l_hn{k},layer_l_vm{k},layer_eta{j},layer_rough{j},layer_abs{m},layer_thickness{m},true); let layer_l_wl{k}=prism_layer_branch_weight({parent_light}.direction,layer_n{n},layer_hln{k},layer_l_lm{k},layer_eta{j},layer_rough{j},layer_abs{m},layer_thickness{m},false); let layer_l_so{k}=layer_bw{k}*layer_l_wv{k}.xyz; let layer_l_si{k}=layer_l_wl{k}.xyz; let layer_l_sopen{k}={parent_view_open} && layer_l_wv{k}.w>0.5; let layer_l_slopen{k}={parent_light_open} && layer_l_wl{k}.w>0.5;\n"));
        } else {
            out.push_str(&format!(
                "let layer_l_vm{k}=prism_layer_map_interface({parent_view},layer_n{n},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_l_vm{k}.valid) {{return layer_invalid;}} let layer_l_sv{k}=layer_l_vm{k}.direction;\nlet layer_l_lm{k}=prism_layer_map_interface({parent_light}.direction,layer_n{n},layer_eta{j},layer_abs{m},layer_thickness{m}); if(!layer_l_lm{k}.valid) {{return layer_invalid;}} var layer_l_sl{k}={parent_light}; layer_l_sl{k}.direction=layer_l_lm{k}.direction;\n"
            ));
            out.push_str(&format!("let layer_l_wv{k}=prism_layer_branch_weight({parent_view},layer_n{n},layer_n{n},layer_l_vm{k},layer_eta{j},0.0,layer_abs{m},layer_thickness{m},true); let layer_l_wl{k}=prism_layer_branch_weight({parent_light}.direction,layer_n{n},layer_n{n},layer_l_lm{k},layer_eta{j},0.0,layer_abs{m},layer_thickness{m},false); let layer_l_so{k}=layer_l_wv{k}.xyz; let layer_l_si{k}=layer_l_wl{k}.xyz; let layer_l_sopen{k}={parent_view_open} && layer_l_wv{k}.w>0.5; let layer_l_slopen{k}={parent_light_open} && layer_l_wl{k}.w>0.5;\n"));
        }
        // Effective internal return of the layer for this branch: the view
        // and light lobe returns are interpolated from the layer's lobe table
        // and combined by the bottom subtree's specular descriptor. Albedo
        // uses the plain return factor; the light-side round trip uses this
        // effective value.
        out.push_str(&lobe_return_wgsl(
            &format!("layer_l_vlb{k}"),
            &format!("{}u", (k - 1) * 16),
            &format!("dot(layer_l_sv{k},layer_n{n})"),
            &format!("layer_br{k}"),
        ));
        out.push_str(&lobe_return_wgsl(
            &format!("layer_l_llb{k}"),
            &format!("{}u", (k - 1) * 16),
            &format!("dot(layer_l_sl{k}.direction,layer_n{n})"),
            &format!("layer_br{k}"),
        ));
        out.push_str(&format!(
            "let layer_l_eff{k}=layer_ol_rf[{}]*(1.0-layer_spec{k})+min(layer_l_vlb{k},layer_l_llb{k})*layer_spec{k};\nlet layer_l_gain{k}=vec3<f32>(1.0)/max(vec3<f32>(1.0)-clamp(layer_alb{},vec3<f32>(0.0),vec3<f32>(1.0))*clamp(layer_l_eff{k},vec3<f32>(0.0),vec3<f32>(0.999)),vec3<f32>(1.0e-3));\n",
            k - 1,
            k + 1
        ));
        if l + 1 == depth {
            let beam_term = if layer.rough {
                format!("layer_bw{k}*layer_l_cin{k}*layer_beam_sub")
            } else {
                format!("layer_l_cin{k}*layer_beam_sub")
            };
            let round_trip = format!("layer_l_cx{k}*layer_l_cin{k}*layer_l_gain{k}");
            out.push_str(&format!(
                "var layer_l_cf_sub=layer_f{substrate}; layer_l_cf_sub.view=layer_l_sv{k};\nlet layer_l_cp_sub=prism_layer_prepare(layer_s{substrate},layer_l_cf_sub);\nlet layer_l_cr_sub=prism_layer_direct(layer_l_cp_sub,layer_l_sl{k},layer_geometry_normal);\nlet layer_l_cd_sub=select(vec3<f32>(0.0),layer_l_cr_sub.direct,layer_l_sopen{k} && layer_l_slopen{k});\nlet layer_l_ct_sub=select(vec3<f32>(0.0),layer_l_cr_sub.transmission,layer_l_sopen{k} && layer_l_slopen{k});\nlet layer_beam_sub=layer_beam{substrate};\nlet layer_l_cx{k}=layer_l_cb{k}*layer_l_so{k};\nlet layer_l_cin{k}=layer_l_cb{k}*layer_l_si{k};\nlet layer_l_rt{k}={round_trip};\nlayer_l_dir{k}=layer_l_dir{k}+layer_l_rt{k}*layer_l_cd_sub;\nlayer_l_tr{k}=layer_l_tr{k}+layer_l_rt{k}*layer_l_ct_sub;\nlayer_l_bi{k}=layer_l_bi{k}+{beam_term};\n"
            ));
        }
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
            let round_trip = format!("layer_l_cx{parent}*layer_l_cin{parent}*layer_l_gain{parent}");
            out.push_str(&format!(
                "let layer_l_cx{parent}=layer_l_cb{parent}*layer_l_so{parent};\nlet layer_l_cin{parent}=layer_l_cb{parent}*layer_l_si{parent};\nlet layer_l_rt{parent}={round_trip};\nlayer_l_dir{parent}=layer_l_dir{parent}+layer_l_rt{parent}*layer_l_dir{k};\nlayer_l_tr{parent}=layer_l_tr{parent}+layer_l_rt{parent}*layer_l_tr{k};\nlayer_l_bi{parent}=layer_l_bi{parent}+{beam_term};\n"
            ));
        }
    }
    out.push_str(&format!(
        "let layer_cd{root}=layer_l_dir1; let layer_ct{root}=layer_l_tr1;\n"
    ));
    Ok(())
}

/// Emit the scope-independent layer albedo chain once per optical node for the
/// static fallback. Expansion duplicates a source node across branch scopes,
/// but the albedo and series gain depend only on the layer optics and the
/// bottom subtree albedo, never on the view/light frames.
fn emit_static_albedo(
    out: &mut String,
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
    layer_slots: &BTreeMap<usize, usize>,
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
                ..
            } => {
                let (b, j) = (indices[&bottom], indices[&interface]);
                let slot = layer_slots[&i];
                out.push_str(&format!(
                    "let layer_gain{i}=vec3<f32>(1.0)/max(vec3<f32>(1.0)-clamp(layer_alb{b},vec3<f32>(0.0),vec3<f32>(1.0))*clamp(layer_ol_rf[{slot}],vec3<f32>(0.0),vec3<f32>(0.999)),vec3<f32>(1.0e-3));\nlet layer_alb{i}=clamp(vec3<f32>(layer_ol_df[{slot}])+vec3<f32>(layer_eta{j}*layer_eta{j})*layer_ol_esc[{slot}]*layer_ol_esc[{slot}]*layer_alb{b}*layer_gain{i},vec3<f32>(0.0),vec3<f32>(1.0));\n"
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Height-correlated Smith geometry factors of one rough interface exposed at
/// the parent scope's macro normal. It is symmetric in (view, light) and equals
/// 1 for `roughness == 0`, matching the CPU evaluator's `smith_g2`.
fn emit_layer_geometry(
    out: &mut String,
    id: usize,
    interface: usize,
    normal: &str,
    view: &str,
    light: &str,
) {
    out.push_str(&format!(
        "let layer_ac{id}=clamp(layer_rough{interface},0.0,1.0);let layer_ac2_{id}=layer_ac{id}*layer_ac{id};let layer_vc{id}=clamp(dot({view},{normal}),0.0,1.0);let layer_lc{id}=clamp(dot({light},{normal}),0.0,1.0);let layer_lv{id}=select(0.5*(sqrt(1.0+layer_ac2_{id}*layer_ac2_{id}*max(0.0,1.0-layer_vc{id}*layer_vc{id})/max(layer_vc{id}*layer_vc{id},1.0e-12))-1.0),1.0e6,layer_vc{id}<=1.0e-6);let layer_ll{id}=select(0.5*(sqrt(1.0+layer_ac2_{id}*layer_ac2_{id}*max(0.0,1.0-layer_lc{id}*layer_lc{id})/max(layer_lc{id}*layer_lc{id},1.0e-12))-1.0),1.0e6,layer_lc{id}<=1.0e-6);"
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
