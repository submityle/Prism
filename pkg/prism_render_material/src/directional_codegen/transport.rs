//! Directional transport emission.
//!
//! Every `Layer` node is emitted as a runtime loop over the GGX lobe branches
//! of its interface, so one WGSL body is emitted per layer occurrence instead
//! of one body per expanded `(source, scope)` pair. Nesting mirrors the optical
//! graph: a layer's bottom subtree is emitted inside that layer's branch loop
//! and accumulated across branches, exactly like the CPU evaluator walks the
//! expanded scopes of the transport plan. Generated size therefore grows with
//! the number of nested layer occurrences and shared subtrees, never with the
//! product of the rough branch counts. Runtime cost is the CPU's expanded scope
//! count, which the plan still exposes (`scopes`, `nodes`, and
//! `LayeredTransportCost`) for budgeting.
use super::*;
use crate::directional_transport::DirectionalTransportPlan;
use crate::optical::{InterfaceAnisotropy, InterfaceGlint, InterfaceSheen};
use std::collections::BTreeSet;

/// One optical layer resolved for the generated per-layer optics loop.
struct OpticsLayer {
    top: usize,
    interface: usize,
    medium: usize,
    rough_capable: bool,
    /// Whether this layer's interface carries a thin dielectric film.
    film: bool,
    /// Whether this layer's medium carries a non-zero scattering coefficient.
    scattering: bool,
}

pub(super) fn emit_transport_with(
    out: &mut String,
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
    plan: &DirectionalTransportPlan,
    options: DirectionalCodegenOptions,
) -> Result<(), OpticalCodegenError> {
    let start = out.len();
    let result = emit_dag_transport(out, program, indices, plan, options);
    result?;
    // WGSL does not require whitespace around operators or punctuation; only
    // adjacent identifier/number tokens need a separator. Keep the space
    // after `;` for readable statement boundaries. This trims roughly a
    // kilobyte per rough layer from the bound source budget without changing
    // any emitted expression.
    let tail = out.split_off(start);
    out.push_str(&compact_wgsl(&tail));
    Ok(())
}

/// Removes whitespace that WGSL does not require: only adjacent identifier or
/// number tokens need a separator, so spaces around operators and punctuation
/// are dropped while newlines are kept so diagnostics stay line accurate.
pub(super) fn compact_wgsl(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut compact = String::with_capacity(source.len());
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
    compact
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
            OpticalOp::Layer { top, interface, .. } => {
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
    // A smooth film makes the interface reflectance chromatic, so the whole
    // quadrature has to carry three channels: the diffuse reflectance, the
    // internal-return profile and the albedo chain are all tinted by the Airy
    // response. A film-free stack keeps the scalar text (and therefore its
    // bytes) exactly; a filmed stack pays for the per-channel copies.
    let chromatic = layers.iter().any(|l| l.film);
    // A filmed interface that is also rough cannot use the Airy response
    // directly: the quadrature integrates the internal GGX reflection, so the
    // film can only tint that scalar integral by its Airy/bare ratio at the
    // macro cosine. The extra flag array (and the three-way select below) is
    // emitted only when such an interface exists, so smooth-filmed and
    // film-free stacks keep their historic text.
    let any_rough_film = layers.iter().any(|l| l.film && l.rough_capable);
    let join = |values: Vec<String>| values.join(",");
    let n_list = join(layers.iter().map(|l| format!("layer_n{}", l.top)).collect());
    let e_list = join(
        layers
            .iter()
            .map(|l| format!("layer_eta{}", l.interface))
            .collect(),
    );
    let r_list = join(
        layers
            .iter()
            .map(|l| {
                if l.rough_capable {
                    format!("layer_fr{}", l.interface)
                } else {
                    "0.0".to_string()
                }
            })
            .collect(),
    );
    let a_list = join(
        layers
            .iter()
            .map(|l| format!("layer_abs{}", l.medium))
            .collect(),
    );
    let t_list = join(
        layers
            .iter()
            .map(|l| format!("layer_thickness{}", l.medium))
            .collect(),
    );
    // A scattering stack needs the extra per-layer scattering register and the
    // collapsed single-scatter Beer term; an absorption-only stack keeps the
    // historic array set, body text and therefore bytes exactly.
    let any_scatter = layers.iter().any(|l| l.scattering);
    if any_scatter {
        let s_list = join(
            layers
                .iter()
                .map(|l| {
                    if l.scattering {
                        format!("layer_sct{}", l.medium)
                    } else {
                        "0.0".to_string()
                    }
                })
                .collect(),
        );
        out.push_str(&format!(
            "let layer_ol_s=array<f32,{count}>({s_list});\n"
        ));
    }
    if chromatic {
        let fin = join(
            layers
                .iter()
                .map(|l| {
                    if l.film {
                        format!("layer_film_in{}", l.interface)
                    } else {
                        "1.0".to_string()
                    }
                })
                .collect(),
        );
        let fior = join(
            layers
                .iter()
                .map(|l| {
                    if l.film {
                        format!("layer_film_ior{}", l.interface)
                    } else {
                        "1.0".to_string()
                    }
                })
                .collect(),
        );
        let fnm = join(
            layers
                .iter()
                .map(|l| {
                    if l.film {
                        format!("layer_film_nm{}", l.interface)
                    } else {
                        "0.0".to_string()
                    }
                })
                .collect(),
        );
        let flag = join(
            layers
                .iter()
                .map(|l| {
                    if l.film && !l.rough_capable {
                        "1.0".to_string()
                    } else {
                        "0.0".to_string()
                    }
                })
                .collect(),
        );
        out.push_str(&format!(
            "let layer_ofin=array<f32,{count}>({fin});\nlet layer_ofior=array<f32,{count}>({fior});\nlet layer_ofnm=array<f32,{count}>({fnm});\nlet layer_olf=array<f32,{count}>({flag});\n"
        ));
        if any_rough_film {
            let tint = join(
                layers
                    .iter()
                    .map(|l| {
                        if l.film && l.rough_capable {
                            "1.0".to_string()
                        } else {
                            "0.0".to_string()
                        }
                    })
                    .collect(),
            );
            out.push_str(&format!("let layer_oft=array<f32,{count}>({tint});\n"));
        }
    }
    let df_type = if chromatic { "vec3<f32>" } else { "f32" };
    out.push_str(&format!(
        "let layer_ol_n=array<vec3<f32>,{count}>({n_list});\nlet layer_ol_e=array<f32,{count}>({e_list});\nlet layer_ol_r=array<f32,{count}>({r_list});\nlet layer_ol_a=array<vec3<f32>,{count}>({a_list});\nlet layer_ol_t=array<f32,{count}>({t_list});\nvar layer_ol_p=array<vec3<f32>,64>();\nvar layer_ol_rf=array<vec3<f32>,{count}>();\nvar layer_ol_esc=array<vec3<f32>,{count}>();\nvar layer_ol_df=array<{df_type},{count}>();\nfor(var layer_oi=0u; layer_oi<{count}u; layer_oi+=1u) {{\n",
    ));
    out.push_str("let layer_on=layer_ol_n[layer_oi]; let layer_oe=layer_ol_e[layer_oi]; let layer_or=layer_ol_r[layer_oi]; let layer_oa=layer_ol_a[layer_oi]; let layer_ot=layer_ol_t[layer_oi];");
    if any_scatter {
        out.push_str(" let layer_os=layer_ol_s[layer_oi];");
    }
    out.push_str("\nif(!(layer_oe>0.0) || !prism_optical_finite(layer_oe)) { continue; }\n");
    out.push_str("let layer_otg=normalize(cross(select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(1.0,0.0,0.0),abs(layer_on.z)>=0.9),layer_on));\n");
    if any_rough {
        out.push_str("let layer_omt=normalize(cross(select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(1.0,0.0,0.0),abs(layer_on.z)>=0.999),layer_on)); let layer_omb=cross(layer_on,layer_omt);\nlet layer_osa=clamp(layer_or,0.0,1.0); let layer_osa2=layer_osa*layer_osa; let layer_oma=max(layer_osa2,1.0e-4); let layer_omd=layer_oma*layer_oma-1.0;\n");
    }
    let e0_decl = if chromatic { "vec3<f32>(0.0)" } else { "0.0" };
    out.push_str("var layer_ol_e0=");
    out.push_str(e0_decl);
    out.push_str("; var layer_ol_rfv=vec3<f32>(0.0); var layer_ol_escv=vec3<f32>(0.0);\nfor(var layer_qi=0u; layer_qi<32u; layer_qi+=1u) {\nlet layer_q2=layer_qi & 15u; let layer_qfirst=layer_q2<8u; let layer_qprof=layer_qi>=16u; let layer_qf=(f32(layer_q2 & 7u)+0.5)*0.125;\nlet layer_qcrit=sqrt(max(0.0,1.0-1.0/(layer_oe*layer_oe))); let layer_qlow=max(0.0,1.0-layer_oe*layer_oe);\nlet layer_qcq=select(sqrt(max(0.0,1.0-(1.0-(layer_qlow+(1.0-layer_qlow)*layer_qf))/(layer_oe*layer_oe))),layer_qcrit*sqrt(layer_qf),layer_qfirst && !layer_qprof);\nlet layer_qc=select(layer_qcq,(f32(layer_q2)+0.5)*0.0625,layer_qprof);\nlet layer_qw=select(select((1.0-layer_qlow)/(8.0*layer_oe*layer_oe),select(0.0,layer_qcrit*layer_qcrit*0.125,layer_oe>1.0),layer_qfirst),0.0,layer_qprof);\n");
    if any_scatter {
        // Two-flux slab: `qat1`/`qat2` are the transmitted share over one and
        // two passes and `qar` is the slab reflectance that folds the beam back
        // into the interface, so the two outlets below are divided by
        // `1 - qar * refq` (a geometric series in "slab back-scatter times
        // interface reflectance"). Skipping that series drops the internal
        // multiple reflection and makes a high-albedo slab under-escape.
        out.push_str("let layer_qd=(layer_oa+vec3<f32>(layer_os))*layer_ot;\nlet layer_qat1=prism_layer_medium_beam(layer_oa,layer_os,layer_ot,layer_qc);\nlet layer_qat2=prism_layer_medium_beam_twice(layer_oa,layer_os,layer_ot,layer_qc);\nlet layer_qar=prism_layer_medium_two_flux(layer_oa,layer_os,layer_ot,layer_qc,false).y;\n");
    } else {
        out.push_str("let layer_qd=layer_oa*layer_ot;\nlet layer_qat1=select(vec3<f32>(1.0),exp(-layer_qd/max(layer_qc,1.0e-6)),layer_qd>vec3<f32>(0.0));\nlet layer_qat2=select(vec3<f32>(1.0),exp(-2.0*layer_qd/max(layer_qc,1.0e-6)),layer_qd>vec3<f32>(0.0));\n");
    }
    out.push_str(&reflectance_wgsl("layer_qc", "q", any_rough));
    if chromatic {
        // The Airy reflectance of the film on this interface, seen from inside
        // the layer (`layer_oe` is the relative index, `layer_film_in` the
        // absolute incident index), replaces the scalar Fresnel inside the
        // quadrature. The layer flag is `1.0` only for a smooth filmed
        // interface; a rough filmed interface has no closed-form per-channel
        // integral and keeps the scalar value broadcast to three channels.
        if any_rough_film {
            // `layer_ort` is the Airy/bare ratio at the macro cosine. It is only
            // applied while the bare interface actually transmits; beyond the
            // critical angle the interface is a mirror and the film cannot tint
            // it. A zero-thickness film yields ratio == 1 exactly.
            out.push_str("let layer_orfq=prism_layer_film_reflectance(layer_oe*layer_ofin[layer_oi],layer_ofin[layer_oi],layer_ofior[layer_oi],layer_ofnm[layer_oi],layer_qc);\nlet layer_orb=clamp(1.0-prism_layer_interface_beam(max(layer_qc,1.0e-6),1.0/layer_oe,vec3<f32>(0.0),0.0).x,0.0,1.0);\nlet layer_ort=clamp(layer_orfq/max(vec3<f32>(layer_orb),vec3<f32>(1.0e-6)),vec3<f32>(0.0),vec3<f32>(8.0));\nlet layer_orq=select(select(vec3<f32>(layer_refq),vec3<f32>(layer_refq)*layer_ort,layer_oft[layer_oi]>0.5 && layer_orb>0.02),layer_orfq,layer_olf[layer_oi]>0.5);\n");
        } else {
            out.push_str("let layer_orfq=prism_layer_film_reflectance(layer_oe*layer_ofin[layer_oi],layer_ofin[layer_oi],layer_ofior[layer_oi],layer_ofnm[layer_oi],layer_qc);\nlet layer_orq=select(vec3<f32>(layer_refq),layer_orfq,layer_olf[layer_oi]>0.5);\n");
        }
    }
    if any_scatter {
        if chromatic {
            out.push_str("let layer_qser=max(vec3<f32>(1.0)-min(layer_qar*layer_orq,vec3<f32>(0.999)),vec3<f32>(1.0e-3));\n");
        } else {
            out.push_str("let layer_qser=max(1.0-min(layer_qar*layer_refq,0.999),1.0e-3);\n");
        }
    }
    let series = if any_scatter { "/layer_qser" } else { "" };
    if chromatic {
        out.push_str(&format!("if(layer_qprof) {{ layer_ol_p[layer_oi*16u+layer_q2]=layer_orq*layer_qat2{series}; }} else {{ layer_ol_e0=layer_ol_e0+layer_qw*layer_orq; layer_ol_rfv=layer_ol_rfv+layer_qw*layer_orq*layer_qat2{series}; layer_ol_escv=layer_ol_escv+layer_qw*(vec3<f32>(1.0)-layer_orq)*layer_qat1{series}; }}\n}}\n"));
    } else {
        out.push_str(&format!("if(layer_qprof) {{ layer_ol_p[layer_oi*16u+layer_q2]=vec3<f32>(layer_refq)*layer_qat2{series}; }} else {{ layer_ol_e0=layer_ol_e0+layer_qw*layer_refq; layer_ol_rfv=layer_ol_rfv+vec3<f32>(layer_qw*layer_refq)*layer_qat2{series}; layer_ol_escv=layer_ol_escv+vec3<f32>(layer_qw*(1.0-layer_refq))*layer_qat1{series}; }}\n}}\n"));
    }
    if chromatic {
        out.push_str("layer_ol_rf[layer_oi]=clamp(layer_ol_rfv,vec3<f32>(0.0),vec3<f32>(0.999));\nlayer_ol_esc[layer_oi]=clamp(layer_ol_escv,vec3<f32>(0.0),vec3<f32>(1.0));\nlayer_ol_df[layer_oi]=clamp(vec3<f32>(1.0)-vec3<f32>(layer_oe*layer_oe)*(vec3<f32>(1.0)-layer_ol_e0),vec3<f32>(0.0),vec3<f32>(1.0));\n}\n");
    } else {
        out.push_str("layer_ol_rf[layer_oi]=clamp(layer_ol_rfv,vec3<f32>(0.0),vec3<f32>(0.999));\nlayer_ol_esc[layer_oi]=clamp(layer_ol_escv,vec3<f32>(0.0),vec3<f32>(1.0));\nlayer_ol_df[layer_oi]=clamp(1.0-layer_oe*layer_oe*(1.0-layer_ol_e0),0.0,1.0);\n}\n");
    }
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

/// Resolved layer facts for the data-driven emitter.
#[derive(Clone)]
struct LayerInfo {
    /// Program index of the `Layer` node. It owns the hoisted tangent frame.
    node: usize,
    top: usize,
    interface: usize,
    medium: usize,
    /// Program index of the bottom subtree root; owns the lobe descriptor.
    bottom: usize,
    rough_capable: bool,
    /// Runtime GGX lobe branches of the interface: the CPU reference's lobe
    /// allocation for it (`plan.interface_lobes`, one of `1`, `2`, `4`, `8`),
    /// and one for a smooth interface.
    branches: usize,
    /// Compile-time GGX anisotropy of the interface. An isotropic interface
    /// emits exactly the isotropic body, so existing programs keep their bytes.
    anisotropy: InterfaceAnisotropy,
    /// The interface carries a thin dielectric film. A filmed interface swaps
    /// its Fresnel beam, branch weights and reflection lobe for the per-channel
    /// Airy helpers; every film-free interface keeps the legacy bytes.
    film: bool,
    /// Compile-time two-scale glint mixture of the interface. `None` for a
    /// glint-free interface, which is the exact identity and therefore keeps the
    /// legacy bytes: a glinted interface is the only one that pays for the
    /// narrowed second sub-lobe.
    glint: Option<InterfaceGlint>,
    /// Compile-time fibre ("cloth sheen") lobe of the interface. `None` for a
    /// sheen-free interface, which is the exact identity and therefore keeps the
    /// legacy bytes: only a sheen-carrying interface pays for the extra lobe.
    /// It is added to the GGX or glint lobe of the same interface, so a stack
    /// that enables both keeps both, each scaled by its own weight.
    sheen: Option<InterfaceSheen>,
    /// The layer's medium carries a single-scattering coefficient. A scattering
    /// medium swaps the `absorption, thickness` argument pair for
    /// `absorption, scattering, thickness` and the absorption-only helpers for
    /// their `_scatter` siblings; a purely absorbing medium (the historic case)
    /// keeps the legacy bytes.
    scattering: bool,
}

/// View-side value of one `(source, scope)` transport node: emission and the
/// outgoing beam attenuated by every crossed interface of the path.
#[derive(Clone)]
struct ViewValue {
    emission: String,
    outgoing: String,
}

/// Light-side value of one `(source, scope)` transport node.
#[derive(Clone)]
struct LightValue {
    direct: String,
    transmission: String,
    beam: String,
}

/// Program index of every optical node id.
#[cfg(test)]
fn program_indices(program: &OpticalProgram) -> BTreeMap<OpticalNodeId, usize> {
    program
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, node)| (node.id, i))
        .collect()
}

/// Resolves every `Layer` node of `program` for the emitter: the branch count
/// the transport plan allocates to its interface, plus the immutable interface
/// metadata the emitted body depends on.
fn resolve_layers(
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
    plan: &DirectionalTransportPlan,
) -> Vec<LayerInfo> {
    let mut layers = Vec::new();
    for node in program.nodes() {
        if let OpticalOp::Layer {
            top,
            bottom,
            interface,
            medium,
        } = node.op
        {
            let i = indices[&node.id];
            let rough_capable = program.is_rough_capable(interface);
            // The loop trip count is the plan's lobe allocation, not a fixed
            // eight: the CPU reference walks `plan.interface_lobes[interface]`
            // branches of that interface and weights each by `1 / count`, so a
            // GPU loop with a different trip count integrates a different
            // quadrature of the same surface. A general DAG budgets nonlinear
            // interfaces down to 1/2/4 lobes by one uniform halving step over
            // every interface (`MAX_EXPANDED_SCOPES`,
            // `MAX_STATIC_EXPANDED_NODES`); a linear stack keeps all eight. The
            // fallback only covers a `Layer` node the plan never reached (it is
            // unreachable from the root, so its emitted body is dead), and it
            // keeps the full quadrature rather than silently dropping lobes.
            // A smooth interface is crossed once, which is also what
            // `interface_lobes` holds for it (no entry, count one).
            let branches = if rough_capable {
                plan.interface_lobes
                    .get(&interface)
                    .copied()
                    .unwrap_or(crate::rough_transport::ROUGH_LOBE_COUNT)
            } else {
                1
            };
            // Only rough-capable interfaces can carry anisotropy (the optical
            // IR rejects it otherwise), so a smooth interface is isotropic.
            let anisotropy = if rough_capable {
                program.interface_anisotropy_or_isotropic(interface)
            } else {
                InterfaceAnisotropy::ISOTROPIC
            };
            // A film is immutable program metadata, so one boolean decides the
            // emitted helper family for every occurrence of this interface.
            let film = program.interface_film(interface).is_some();
            // Glint is the same kind of immutable metadata, and only a
            // rough-capable interface can carry it. The identity mixture is
            // filtered out so its emitted body stays byte-identical.
            let glint = if rough_capable {
                program
                    .interface_glint(interface)
                    .filter(|glint| !glint.is_identity())
            } else {
                None
            };
            // Sheen is the same kind of immutable metadata, and the identity
            // (`weight == 0`) is filtered out so its emitted body stays
            // byte-identical to the sheen-free one.
            let sheen = if rough_capable {
                program
                    .interface_sheen(interface)
                    .filter(|sheen| !sheen.is_identity())
            } else {
                None
            };
            // Scattering is immutable medium metadata, filtered down to the
            // non-zero entries by the optical IR, so one boolean decides the
            // emitted helper family for every occurrence of this medium.
            let medium_index = indices[&medium];
            let scattering = program
                .medium_scattering(program.nodes()[medium_index].id)
                .is_some();
            layers.push(LayerInfo {
                node: i,
                top: indices[&top],
                interface: indices[&interface],
                medium: medium_index,
                bottom: indices[&bottom],
                rough_capable,
                branches,
                anisotropy,
                film,
                glint,
                sheen,
                scattering,
            });
        }
    }
    layers
}

/// GGX branch count the emitter uses for every rough-capable interface of
/// `program`, keyed by interface node.
///
/// This is the GPU side of the CPU reference's [`DirectionalTransportPlan::
/// interface_lobes`] allocation and it is what the emitted `layer_b*` and
/// `layer_lb*` loops iterate: an interface missing from the plan (a `Layer`
/// node unreachable from the root) keeps the full quadrature. A linear layer
/// stack reports eight lobes for every rough interface on both sides.
#[cfg(test)]
pub(crate) fn emitted_interface_branches(
    program: &OpticalProgram,
    plan: &DirectionalTransportPlan,
) -> BTreeMap<OpticalNodeId, usize> {
    let indices = program_indices(program);
    let mut branches = BTreeMap::new();
    for layer in resolve_layers(program, &indices, plan) {
        if layer.rough_capable {
            branches.insert(program.nodes()[layer.interface].id, layer.branches);
        }
    }
    branches
}

/// Emits the transport as a data-driven program.
///
/// A `Layer` node becomes one runtime loop over the `interface_lobes` branches
/// of its interface, so all branches of a layer share one WGSL body. The
/// bottom subtree is emitted inside that loop and accumulated afterwards,
/// which is exactly the CPU evaluator's walk over the expanded scopes. Per
/// `(source, scope)` values are memoized so a shared DAG child is emitted once
/// per scope.
///
/// Cost model: generated size is linear in the number of layer occurrences
/// times their nested subtrees; runtime work is the plan's expanded scope and
/// node count (still reported through `DirectionalTransportPlan` and
/// `LayeredTransportCost`).
fn emit_dag_transport(
    out: &mut String,
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
    plan: &DirectionalTransportPlan,
    options: DirectionalCodegenOptions,
) -> Result<(), OpticalCodegenError> {
    let layers = resolve_layers(program, indices, plan);
    let mut layer_of = BTreeMap::new();
    for (slot, layer) in layers.iter().enumerate() {
        layer_of.insert(layer.node, slot);
    }
    let any_rough = layers.iter().any(|layer| layer.rough_capable);
    if any_rough {
        // The lobe sample coordinates depend only on the fixed count, so bake
        // the exact `ggx_lobe_sampling` values and index them at runtime.
        emit_lobe_sample_arrays(out);
    }
    let layer_slots: BTreeMap<usize, usize> = layers
        .iter()
        .enumerate()
        .map(|(slot, layer)| (layer.node, slot))
        .collect();
    if !layers.is_empty() {
        let optics: Vec<OpticsLayer> = layers
            .iter()
            .map(|layer| OpticsLayer {
                top: layer.top,
                interface: layer.interface,
                medium: layer.medium,
                rough_capable: layer.rough_capable,
                film: layer.film,
                scattering: layer.scattering,
            })
            .collect();
        emit_optics_block(out, &optics, any_rough);
        emit_static_descriptors(out, program, indices)?;
        let roughness: Vec<String> = layers
            .iter()
            .map(|layer| format!("layer_dr{}", layer.bottom))
            .collect();
        emit_lobe_table(out, layers.len(), &roughness);
    }
    emit_static_albedo(
        out,
        program,
        indices,
        &layer_slots,
        layers.iter().any(|layer| layer.film),
    )?;
    // Every branch of one layer shares the macro normal and the runtime
    // roughness read, so the tangent frame and GGX alpha are hoisted out of
    // the branch loop.
    for layer in layers.iter().filter(|layer| layer.branches > 1) {
        let (n, j, node) = (layer.top, layer.interface, layer.node);
        out.push_str(&format!(
            "let layer_mt{node}=normalize(cross(select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(1.0,0.0,0.0),abs(layer_n{n}.z)>=0.999),layer_n{n})); let layer_mb{node}=cross(layer_n{n},layer_mt{node}); let layer_ma{node}=max(prism_layer_filtered_alpha_sq(layer_rough{j},layer_var{j}),1.0e-4); let layer_md{node}=layer_ma{node}*layer_ma{node}-1.0;\n"
        ));
        // The two GGX alphas of an anisotropic interface are the filtered alpha
        // split by the anisotropy aspect ratio, so the variance filter keeps
        // widening the lobe exactly like it does for the isotropic body. The
        // aspect ratio and the frame rotation are compile-time constants and are
        // baked as literals: no runtime trig, no extra uniform.
        if !layer.anisotropy.is_isotropic() {
            let aspect = crate::rough_transport::anisotropy_aspect(layer.anisotropy.anisotropy);
            out.push_str(&format!(
                "let layer_oas{node}={aspect:?};let layer_oax{node}=max(layer_ma{node}/layer_oas{node},1.0e-3);let layer_oay{node}=max(layer_ma{node}*layer_oas{node},1.0e-3);\n"
            ));
            if layer.anisotropy.rotation != 0.0 {
                out.push_str(&format!(
                    "let layer_ocr{node}={:?};let layer_osr{node}={:?};\n",
                    layer.anisotropy.rotation.cos(),
                    layer.anisotropy.rotation.sin()
                ));
            }
        }
        // A glinted interface narrows a fraction of its micro-surface to
        // `alpha * scale`. The narrowed alpha, its `alpha^2 - 1` lobe parameter
        // and the mixture roughness are compile-time scalings of the filtered
        // alpha, so they are hoisted here and only `select`ed per branch; the
        // isolated glint sub-lobe carries no variance filter of its own, which
        // is the one deliberate approximation of the emitted form.
        //
        // `layer_gr` is the *mixture* roughness the shared energy integrals
        // see. The per-branch lobe table splits its eight samples between the
        // two sub-lobes, so a branch-local weight would scale the same
        // interface by two different energies depending on the branch index;
        // the reference evaluator collapses the mixture to
        // `sqrt((1 - d) * alpha + d * alpha * scale)` for exactly the
        // integrals (`branch_weight_roughness`) and lights the lobe itself from
        // the two-scale convex combination, and this register is that same
        // scalar.
        if let Some(glint) = layer.glint {
            let scale = glint.scale;
            let base = 1.0 - glint.density;
            let narrowed = glint.density;
            out.push_str(&format!(
                "let layer_ga{node}=max(layer_ma{node}*{scale:?},1.0e-4);let layer_gd{node}=layer_ga{node}*layer_ga{node}-1.0;let layer_gr{node}=sqrt({base:?}*layer_ma{node}+{narrowed:?}*layer_ga{node});\n"
            ));
            if !layer.anisotropy.is_isotropic() {
                let aspect = crate::rough_transport::anisotropy_aspect(layer.anisotropy.anisotropy);
                out.push_str(&format!(
                    "let layer_gax{node}=max(layer_ma{node}*{scale:?}/{aspect:?},1.0e-3);let layer_gay{node}=max(layer_ma{node}*{scale:?}*{aspect:?},1.0e-3);\n"
                ));
            }
        }
    }
    let root_source = indices[&program.root()];
    out.push_str("let layer_sv0=layer_view; let layer_sopen0=true;\n");
    // The spectral sampler's wavelengths and CIE-to-linear-sRGB weights are
    // compile-time constants of the shader, not parameters: bake them once per
    // body (never per interface) so a spectral stack pays four registers in
    // total. A three-channel or film-free program emits nothing here.
    if options.film_spectrum.is_spectral() && layers.iter().any(|layer| layer.film) {
        emit_spectral_film_registers(out);
    }
    let mut emitter = DagEmitter {
        spectrum: options.film_spectrum,
        program,
        indices,
        layers,
        layer_of,
        next_node: 1,
        next_scope: 1,
        root: plan.root,
        view_memo: BTreeMap::new(),
        light_memo: BTreeMap::new(),
    };
    emitter.emit_view(out, 0, root_source, Some(plan.root));
    out.push_str("var layer_direct=vec3<f32>(0.0); var layer_transmission=vec3<f32>(0.0);\nfor(var layer_li=0u; layer_li<min(lighting.directional_count+lighting.punctual_count,2048u); layer_li+=1u) {\nlet layer_light=registered_light(lighting,layer_li); if(layer_light.valid == 0.0) {continue;}\nlet layer_lsl0=layer_light; let layer_lslopen0=true;\n");
    // The light pass repeats the graph with light-side registers; scope and
    // node ids restart so both passes agree on their suffixes.
    emitter.next_node = 1;
    emitter.next_scope = 1;
    emitter.emit_light(out, 0, root_source, Some(plan.root));
    Ok(())
}

/// Recursive, memoizing emitter over the optical graph.
///
/// Scope ids name the crossed-interface scopes of the transport plan: scope 0
/// is the exterior scope and every layer occurrence allocates one child scope
/// for its bottom subtree, mirroring `DirectionalTransportPlan::compile`. Node
/// ids name one emitted value of a `(source, scope)` pair; the root pair is
/// forced to the plan's root node index so the entry point can read it back.
struct DagEmitter<'a> {
    /// How filmed interfaces evaluate their Airy response. Every film-free
    /// interface, and every filmed interface in the default mode, keeps the
    /// recorded three-channel bytes.
    spectrum: crate::spectral::FilmSpectrum,
    program: &'a OpticalProgram,
    indices: &'a BTreeMap<OpticalNodeId, usize>,
    layers: Vec<LayerInfo>,
    layer_of: BTreeMap<usize, usize>,
    next_node: usize,
    next_scope: usize,
    root: usize,
    view_memo: BTreeMap<(usize, usize), ViewValue>,
    light_memo: BTreeMap<(usize, usize), LightValue>,
}

impl<'a> DagEmitter<'a> {
    fn node_id(&mut self) -> usize {
        while self.next_node == self.root {
            self.next_node += 1;
        }
        let id = self.next_node;
        self.next_node += 1;
        id
    }

    fn scope_id(&mut self) -> usize {
        let id = self.next_scope;
        self.next_scope += 1;
        id
    }

    /// WGSL mapping helper of one interface: the film family when the interface
    /// carries a film, and the spectral film family when the body was compiled
    /// in spectral mode.
    fn map_helper(&self, film: bool, scattering: bool) -> &'static str {
        match (film, self.spectrum.is_spectral(), scattering) {
            (false, _, false) => "prism_layer_map_interface",
            (false, _, true) => "prism_layer_map_interface_scatter",
            (true, false, false) => "prism_layer_map_interface_film",
            (true, true, false) => "prism_layer_map_interface_film_spectral",
            (true, false, true) => "prism_layer_map_interface_film_scatter",
            (true, true, true) => "prism_layer_map_interface_film_spectral_scatter",
        }
    }

    /// WGSL branch-weight helper of one interface, mirroring [`Self::map_helper`].
    fn weight_helper(&self, film: bool, scattering: bool) -> &'static str {
        match (film, self.spectrum.is_spectral(), scattering) {
            (false, _, false) => "prism_layer_branch_weight",
            (false, _, true) => "prism_layer_branch_weight_scatter",
            (true, false, false) => "prism_layer_branch_weight_film",
            (true, true, false) => "prism_layer_branch_weight_film_spectral",
            (true, false, true) => "prism_layer_branch_weight_film_scatter",
            (true, true, true) => "prism_layer_branch_weight_film_spectral_scatter",
        }
    }

    /// Emitted medium argument list of one layer: `absorption, scattering,
    /// thickness` for a scattering medium and `absorption, thickness` for a
    /// purely absorbing one, which is what keeps every absorption-only stack
    /// byte-identical.
    fn medium_args(&self, layer: &LayerInfo) -> String {
        let m = layer.medium;
        if layer.scattering {
            format!("layer_abs{m},layer_sct{m},layer_thickness{m}")
        } else {
            format!("layer_abs{m},layer_thickness{m}")
        }
    }

    /// Extra arguments of the film helpers: the interface's absolute incident
    /// index and baked film literals, plus the baked spectral registers in
    /// spectral mode. Empty for a film-free interface, which is what keeps
    /// every film-free stack byte-identical.
    fn film_extra(&self, film: bool, interface: usize) -> String {
        if !film {
            return String::new();
        }
        if self.spectrum.is_spectral() {
            format!(
                ",layer_film_in{interface},layer_film_ior{interface},layer_film_nm{interface},layer_film_wl,layer_film_wr,layer_film_wg,layer_film_wb"
            )
        } else {
            format!(",layer_film_in{interface},layer_film_ior{interface},layer_film_nm{interface}")
        }
    }

    /// View-side parent scope direction. Scope 0 is the exterior view ray.
    fn view_ray(&self, scope: usize) -> String {
        format!("layer_sv{scope}")
    }

    fn view_open(&self, scope: usize) -> String {
        format!("layer_sopen{scope}")
    }

    /// Light-side parent scope direction. Scope 0 is the registered light.
    fn light_view(&self, scope: usize) -> String {
        if scope == 0 {
            "layer_sv0".to_string()
        } else {
            format!("layer_l_sv{scope}")
        }
    }

    fn light_view_open(&self, scope: usize) -> String {
        if scope == 0 {
            "layer_sopen0".to_string()
        } else {
            format!("layer_l_sopen{scope}")
        }
    }

    fn light_ray(&self, scope: usize) -> String {
        if scope == 0 {
            "layer_lsl0".to_string()
        } else {
            format!("layer_l_sl{scope}")
        }
    }

    fn light_ray_open(&self, scope: usize) -> String {
        if scope == 0 {
            "layer_lslopen0".to_string()
        } else {
            format!("layer_l_slopen{scope}")
        }
    }

    /// Weight of one branch: the plan's `lobe_weight`, once per crossed
    /// interface. View rays carry it (`layer_so`), light rays do not (`layer_si`).
    fn branch_weight_name(&self, child: usize) -> String {
        format!("layer_bw{child}")
    }

    /// WGSL expression for the radial coordinate of one branch of `layer`.
    ///
    /// The baked `layer_lobe_u1` table holds the CPU `ggx_lobe_sampling`
    /// coordinates of the full eight-lobe quadrature, so an interface the
    /// transport plan gives all eight lobes reads it directly and keeps the
    /// exact bytes of the linear stack. An interface the plan budgets down to
    /// `1`, `2` or `4` lobes recomputes the CPU's `(index + 0.5) / count`
    /// midpoint instead: the reference walks that strided quadrature, and a
    /// table read would sample eight midpoints while the reference only visits
    /// the first few. Every supported count is a power of two, so the division
    /// is exact and agrees with the CPU bit for bit.
    fn lobe_u1(&self, layer: &LayerInfo, branch: &str) -> String {
        if layer.branches == crate::rough_transport::ROUGH_LOBE_COUNT {
            format!("layer_lobe_u1[{branch}]")
        } else {
            format!("((f32({branch})+0.5)/{:?})", layer.branches as f32)
        }
    }

    fn emit_view(
        &mut self,
        out: &mut String,
        scope: usize,
        source: usize,
        forced: Option<usize>,
    ) -> ViewValue {
        if forced.is_none() {
            if let Some(value) = self.view_memo.get(&(source, scope)) {
                return value.clone();
            }
        }
        let id = forced.unwrap_or_else(|| self.node_id());
        let op = &self.program.nodes()[source].op;
        let value = match op {
            OpticalOp::SurfaceClosure { .. } | OpticalOp::ParameterBlend { .. } => {
                // The view pass only needs emission and the outgoing beam: the
                // prepared BSDF is a light-side input, so the single `prepare`
                // per terminal lives in the light pass (HEAD emitted it once
                // per terminal as well, never twice).
                out.push_str(&format!("let layer_ce{id}=select(vec3<f32>(0.0),layer_s{source}.emissive,{}); let layer_co{id}=layer_beam{source};\n", self.view_open(scope)));
                ViewValue {
                    emission: format!("layer_ce{id}"),
                    outgoing: format!("layer_co{id}"),
                }
            }
            OpticalOp::Mix { a, b, weight } => {
                let (a, b, w) = (self.indices[&a], self.indices[&b], self.indices[&weight]);
                let left = self.emit_view(out, scope, a, None);
                let right = self.emit_view(out, scope, b, None);
                out.push_str(&format!(
                    "let layer_ce{id}=mix({}, {}, layer_w{w}); let layer_co{id}=mix({}, {}, layer_w{w});\n",
                    left.emission, right.emission, left.outgoing, right.outgoing
                ));
                ViewValue {
                    emission: format!("layer_ce{id}"),
                    outgoing: format!("layer_co{id}"),
                }
            }
            OpticalOp::Coverage { surface, .. } => {
                let input = self.indices[&surface];
                let inner = self.emit_view(out, scope, input, None);
                if forced.is_some() {
                    out.push_str(&format!(
                        "let layer_ce{id}={}; let layer_co{id}={};\n",
                        inner.emission, inner.outgoing
                    ));
                    ViewValue {
                        emission: format!("layer_ce{id}"),
                        outgoing: format!("layer_co{id}"),
                    }
                } else {
                    self.view_memo.insert((source, scope), inner.clone());
                    return inner;
                }
            }
            OpticalOp::Layer { top, bottom, .. } => {
                let (top_source, bottom_source) = (self.indices[&top], self.indices[&bottom]);
                let top_value = self.emit_view(out, scope, top_source, None);
                let layer = self.layers[self.layer_of[&source]].clone();
                let child = self.scope_id();
                let branched = layer.branches > 1;
                if branched {
                    out.push_str(&format!(
                        "let layer_bw{child}={:?};\nvar layer_ce{id}={};\nvar layer_co{id}=vec3<f32>(0.0);\nfor(var layer_b{child}=0u; layer_b{child}<{}u; layer_b{child}+=1u) {{\n",
                        1.0f32 / layer.branches as f32,
                        top_value.emission,
                        layer.branches
                    ));
                }
                self.emit_view_scope(out, scope, child, &layer);
                let bottom_value = self.emit_view(out, child, bottom_source, None);
                if branched {
                    out.push_str(&format!(
                        "let layer_cx{id}={}*layer_so{child};\nlayer_ce{id}=layer_ce{id}+layer_cx{id}*{};\nlayer_co{id}=layer_co{id}+layer_cx{id}*{};\n}}\n",
                        top_value.outgoing, bottom_value.emission, bottom_value.outgoing
                    ));
                } else {
                    out.push_str(&format!(
                        "let layer_cx{id}={}*layer_so{child};\nlet layer_ce{id}={}+layer_cx{id}*{};\nlet layer_co{id}=layer_cx{id}*{};\n",
                        top_value.outgoing,
                        top_value.emission,
                        bottom_value.emission,
                        bottom_value.outgoing
                    ));
                }
                ViewValue {
                    emission: format!("layer_ce{id}"),
                    outgoing: format!("layer_co{id}"),
                }
            }
            _ => unreachable!("transport node is a surface, mix, coverage or layer"),
        };
        self.view_memo.insert((source, scope), value.clone());
        value
    }

    /// Crosses one interface for the view ray: builds the branch normal (macro
    /// normal for smooth interfaces, GGX-perturbed per branch otherwise), maps
    /// the parent direction and applies the branch weight exactly once.
    /// Local half-vector of one anisotropic GGX lobe branch, expressed in the
    /// interface tangent frame. The lobe coordinate is stretched by the two
    /// alphas before it is normalised, which is the anisotropic sampler of
    /// `rough_transport::InterfaceAnisotropyGgx::lobe_normal`; `u1 == 1/2` stays
    /// the pole and an isotropic interface never reaches this code at all.
    ///
    /// `ax`/`ay` name the two alphas to stretch by: the authored ones for a
    /// plain interface, a per-branch `select` of the authored and the narrowed
    /// ones for a glinted interface.
    fn aniso_lobe_local(
        &self,
        layer: &LayerInfo,
        local: &str,
        u1: &str,
        cos_phi: &str,
        sin_phi: &str,
        ax: &str,
        ay: &str,
    ) -> String {
        let node = layer.node;
        let (x, y) = if layer.anisotropy.rotation == 0.0 {
            (
                format!("{local}_lx*{local}_li"),
                format!("{local}_ly*{local}_li"),
            )
        } else {
            (
                format!("({local}_lx*layer_ocr{node}-{local}_ly*layer_osr{node})*{local}_li"),
                format!("({local}_lx*layer_osr{node}+{local}_ly*layer_ocr{node})*{local}_li"),
            )
        };
        format!(
            "let {local}_st=sqrt({u1}/(1.0-{u1}));let {local}_lx={ax}*{local}_st*{cos_phi};let {local}_ly={ay}*{local}_st*{sin_phi};let {local}_li=1.0/sqrt(1.0+{local}_lx*{local}_lx+{local}_ly*{local}_ly);let {local}=vec3<f32>({x},{y},{local}_li);"
        )
    }

    fn emit_view_scope(
        &mut self,
        out: &mut String,
        parent: usize,
        child: usize,
        layer: &LayerInfo,
    ) {
        let (n, j, _m) = (layer.top, layer.interface, layer.medium);
        let medium = self.medium_args(layer);
        let parent_ray = self.view_ray(parent);
        let parent_open = self.view_open(parent);
        let roughness = if layer.rough_capable {
            format!("layer_fr{j}")
        } else {
            "0.0".to_string()
        };
        // A filmed interface swaps the Fresnel mapping/weight for the Airy
        // family and passes the interface's absolute incident index plus the
        // baked film literals; the film-free names and empty extra arguments keep
        // every existing stack byte-identical, and the spectral family only
        // appears when the body was compiled in spectral mode.
        let map = self.map_helper(layer.film, layer.scattering);
        let weight = self.weight_helper(layer.film, layer.scattering);
        let extra = self.film_extra(layer.film, j);
        if layer.branches <= 1 {
            out.push_str(&format!("let layer_vm{child}={map}({parent_ray},layer_n{n},layer_eta{j},{medium}{extra}); if(!layer_vm{child}.valid) {{return iv;}} let layer_sv{child}=layer_vm{child}.direction;\n"));
            out.push_str(&format!("let layer_wv{child}={weight}({parent_ray},layer_n{n},layer_n{n},layer_vm{child},layer_eta{j},{roughness},{medium},true{extra}); let layer_so{child}=layer_wv{child}.xyz; let layer_sopen{child}={parent_open} && layer_wv{child}.w>0.5;\n"));
        } else {
            let node = layer.node;
            let local = format!("layer_loc{child}");
            // A glinted interface splits its quadrature branches between the
            // authored lobe and the narrowed glint lobe. The split is a
            // stratified decision on the branch index, the same rule as the CPU
            // `InterfaceGlintGgx::samples_glint`: a branch takes the glint lobe
            // when `(index + 0.5) / count` falls below the density, so exactly
            // `floor(density * count)` ascending branches do, no RNG and no
            // per-dispatch state is involved, and every branch still uses its own
            // baked quadrature coordinate. That keeps the sampler deterministic
            // while preserving the stratum coverage of the fixed lobe table; the
            // energy half of the unbiasedness argument is the convex combination
            // inside the continuous reflection lobe.
            if let Some(glint) = layer.glint {
                let inv_branches = 1.0 / layer.branches as f64;
                out.push_str(&format!(
                    "let layer_gt{child}=((f32(layer_b{child})+0.5)*{inv_branches:?})<{density:?};let layer_sm{child}=select(layer_md{node},layer_gd{node},layer_gt{child});",
                    density = glint.density
                ));
                if !layer.anisotropy.is_isotropic() {
                    out.push_str(&format!(
                        "let layer_sax{child}=select(layer_oax{node},layer_gax{node},layer_gt{child});let layer_say{child}=select(layer_oay{node},layer_gay{node},layer_gt{child});"
                    ));
                }
                out.push('\n');
            }
            let lobe = if layer.anisotropy.is_isotropic() {
                let md = if layer.glint.is_some() {
                    format!("layer_sm{child}")
                } else {
                    format!("layer_md{node}")
                };
                format!("let layer_theta{child}=sqrt((1.0-layer_u1{child})/(1.0+{md}*layer_u1{child})); let layer_stheta{child}=sqrt(max(0.0,1.0-layer_theta{child}*layer_theta{child})); let {local}=vec3<f32>(layer_stheta{child}*layer_cphi{child},layer_stheta{child}*layer_sphi{child},layer_theta{child});")
            } else {
                let (ax, ay) = if layer.glint.is_some() {
                    (format!("layer_sax{child}"), format!("layer_say{child}"))
                } else {
                    (format!("layer_oax{node}"), format!("layer_oay{node}"))
                };
                self.aniso_lobe_local(
                    layer,
                    &local,
                    &format!("layer_u1{child}"),
                    &format!("layer_cphi{child}"),
                    &format!("layer_sphi{child}"),
                    &ax,
                    &ay,
                )
            };
            // The branch weight does *not* integrate the sub-lobe the branch
            // sampled: a glinted interface passes the mixture roughness the
            // reference evaluator's shared integrals use, so the sub-lobe split
            // stays a quadrature decision inside one interface. Letting it
            // rescale the branch energy would make the same interface transmit
            // two different amounts depending on the branch index.
            let weight_roughness = if layer.glint.is_some() {
                format!("layer_gr{node}")
            } else {
                format!("layer_fr{j}")
            };
            // The plan's lobe count decides the strided radial coordinate; the
            // azimuth table stays the shared bit-reversed sequence.
            let u1 = self.lobe_u1(&layer, &format!("layer_b{child}"));
            out.push_str(&format!("let layer_u1{child}={u1}; let layer_cphi{child}=layer_lobe_cos[layer_b{child}]; let layer_sphi{child}=layer_lobe_sin[layer_b{child}];\nvar layer_hn{child}=layer_n{n}; if(layer_fr{j}>1.0e-6) {{ {lobe} layer_hn{child}=normalize(layer_mt{node}*layer_loc{child}.x+layer_mb{node}*layer_loc{child}.y+layer_n{n}*layer_loc{child}.z); }}\n"));
            out.push_str(&format!("let layer_vm{child}={map}({parent_ray},layer_hn{child},layer_eta{j},{medium}{extra}); if(!layer_vm{child}.valid) {{return iv;}} let layer_sv{child}=layer_vm{child}.direction;\n"));
            out.push_str(&format!("let layer_wv{child}={weight}({parent_ray},layer_n{n},layer_hn{child},layer_vm{child},layer_eta{j},{weight_roughness},{medium},true{extra}); let layer_so{child}={}*layer_wv{child}.xyz; let layer_sopen{child}={parent_open} && layer_wv{child}.w>0.5;\n", self.branch_weight_name(child)));
        }
    }

    fn emit_light(
        &mut self,
        out: &mut String,
        scope: usize,
        source: usize,
        forced: Option<usize>,
    ) -> LightValue {
        if forced.is_none() {
            if let Some(value) = self.light_memo.get(&(source, scope)) {
                return value.clone();
            }
        }
        let id = forced.unwrap_or_else(|| self.node_id());
        let op = &self.program.nodes()[source].op;
        let value = match op {
            OpticalOp::SurfaceClosure { .. } | OpticalOp::ParameterBlend { .. } => {
                let (view, view_open) = (self.light_view(scope), self.light_view_open(scope));
                let (ray, ray_open) = (self.light_ray(scope), self.light_ray_open(scope));
                // The one `prepare` per terminal lives here: the view pass only
                // needs emission and the beam, so a parameter-only graph still
                // prepares exactly once instead of once per pass.
                out.push_str(&format!("var layer_cf{id}=layer_f{source}; layer_cf{id}.view={view};\nlet layer_cp{id}=prism_layer_prepare(layer_s{source},layer_cf{id});\nlet layer_cr{id}=prism_layer_direct(layer_cp{id},{ray},layer_geometry_normal);\nlet layer_cd{id}=select(vec3<f32>(0.0),layer_cr{id}.direct,{view_open} && {ray_open});\nlet layer_ct{id}=select(vec3<f32>(0.0),layer_cr{id}.transmission,{view_open} && {ray_open});\nlet layer_cb{id}=layer_beam{source};\n"));
                LightValue {
                    direct: format!("layer_cd{id}"),
                    transmission: format!("layer_ct{id}"),
                    beam: format!("layer_cb{id}"),
                }
            }
            OpticalOp::Mix { a, b, weight } => {
                let (a, b, w) = (self.indices[&a], self.indices[&b], self.indices[&weight]);
                let left = self.emit_light(out, scope, a, None);
                let right = self.emit_light(out, scope, b, None);
                out.push_str(&format!(
                    "let layer_cd{id}=mix({}, {}, layer_w{w}); let layer_ct{id}=mix({}, {}, layer_w{w}); let layer_cb{id}=mix({}, {}, layer_w{w});\n",
                    left.direct, right.direct, left.transmission, right.transmission, left.beam, right.beam
                ));
                LightValue {
                    direct: format!("layer_cd{id}"),
                    transmission: format!("layer_ct{id}"),
                    beam: format!("layer_cb{id}"),
                }
            }
            OpticalOp::Coverage { surface, .. } => {
                let input = self.indices[&surface];
                let inner = self.emit_light(out, scope, input, None);
                if forced.is_some() {
                    out.push_str(&format!(
                        "let layer_cd{id}={}; let layer_ct{id}={}; let layer_cb{id}={};\n",
                        inner.direct, inner.transmission, inner.beam
                    ));
                    LightValue {
                        direct: format!("layer_cd{id}"),
                        transmission: format!("layer_ct{id}"),
                        beam: format!("layer_cb{id}"),
                    }
                } else {
                    self.light_memo.insert((source, scope), inner.clone());
                    return inner;
                }
            }
            OpticalOp::Layer { top, bottom, .. } => {
                let (top_source, bottom_source) = (self.indices[&top], self.indices[&bottom]);
                let top_value = self.emit_light(out, scope, top_source, None);
                let slot = self.layer_of[&source];
                let layer = self.layers[slot].clone();
                let child = self.scope_id();
                let branched = layer.branches > 1;
                // The continuous reflection lobe is evaluated once per layer at
                // the parent scope's frames: it is not per branch, and only the
                // first branch carries it (weighted once, like the CPU pass).
                if layer.rough_capable {
                    let normal = format!("layer_n{}", layer.top);
                    let parent_view = self.light_view(scope);
                    let parent_ray = self.light_ray(scope);
                    let open = format!(
                        "{} && {}",
                        self.light_view_open(scope),
                        self.light_ray_open(scope)
                    );
                    if let Some(glint) = layer.glint {
                        // A glinted interface replaces its single GGX lobe by the
                        // two-scale mixture: both sub-lobes share the sampled half
                        // vector and the Fresnel beam, only their alphas differ.
                        emit_glint_reflection_lobe(
                            out,
                            id,
                            &normal,
                            &parent_view,
                            &parent_ray,
                            layer.interface,
                            &open,
                            layer.anisotropy,
                            layer.film,
                            glint,
                            self.spectrum,
                        );
                    } else if layer.anisotropy.is_isotropic() {
                        emit_layer_geometry(
                            out,
                            id,
                            layer.interface,
                            &normal,
                            &parent_view,
                            &format!("{parent_ray}.direction"),
                        );
                        emit_reflection_lobe(
                            out,
                            id,
                            &normal,
                            &parent_view,
                            &parent_ray,
                            layer.interface,
                            &open,
                            layer.film,
                            self.spectrum,
                        );
                    } else {
                        // The anisotropic tail evaluates both Smith lambdas on
                        // the anisotropy axes, so the isotropic geometry block
                        // (`layer_lv`/`layer_ll`) is neither needed nor emitted.
                        emit_anisotropic_reflection_lobe(
                            out,
                            id,
                            &normal,
                            &parent_view,
                            &parent_ray,
                            layer.interface,
                            &open,
                            layer.anisotropy,
                            layer.film,
                            self.spectrum,
                        );
                    }
                    // The fibre lobe is added *after* the mirror lobe, once per
                    // interface per view/light pair, and never replaces it: a
                    // cloth interface is a dielectric mirror plus a fibre
                    // scatterer. It reuses the half vector, the two cosines and
                    // the tangent-frame registers every branch above already
                    // emitted, so it costs one call plus one register. A
                    // `weight == 0` interface never reaches this block, which is
                    // what keeps sheen-free bodies byte-identical.
                    if let Some(sheen) = layer.sheen {
                        let sheen_lobe = format!(
                            "prism_layer_sheen_lobe(layer_rco{id},layer_rci{id},layer_rnh{id},{:?},{:?})",
                            sheen.roughness, sheen.weight
                        );
                        // A filmed interface carries a per-channel lobe, so the
                        // achromatic fibre term is broadcast to match it.
                        let sheen_value = if layer.film {
                            format!("vec3<f32>({sheen_lobe})")
                        } else {
                            sheen_lobe
                        };
                        out.push_str(&format!("let layer_fibre{id}={sheen_value};\n"));
                    }
                }
                let top_beam = top_value.beam.clone();
                // Medium back-scatter: the second outlet of a scattering layer's
                // medium (its two-flux reflectance, added by the CPU pass on the
                // same mount point). One register per scattering layer, folded
                // into the reflection sum below. A non-scattering layer emits
                // nothing, which is what keeps scattering-free bodies
                // byte-identical.
                let medium_reflection = if layer.scattering {
                    out.push_str(&format!(
                        "let layer_mrefl{id}=prism_layer_medium_reflection(layer_n{}, {}, {}.direction, layer_eta{}, layer_abs{}, layer_sct{}, layer_thickness{});\n",
                        layer.top,
                        self.light_view(scope),
                        self.light_ray(scope),
                        layer.interface,
                        layer.medium,
                        layer.medium,
                        layer.medium
                    ));
                    Some(format!("layer_mrefl{id}"))
                } else {
                    None
                };
                if branched {
                    // The branch accumulator starts empty: the top response is
                    // added once per branch through `layer_l_cin`/`layer_l_rt`,
                    // never as a seed (HEAD weighted the top exactly once).
                    out.push_str(&format!(
                        "let layer_bw{child}={:?};\nvar layer_cd{id}={};\nvar layer_ct{id}={};\nvar layer_cb{id}=vec3<f32>(0.0);\nfor(var layer_lb{child}=0u; layer_lb{child}<{}u; layer_lb{child}+=1u) {{\n",
                        1.0f32 / layer.branches as f32,
                        top_value.direct,
                        top_value.transmission,
                        layer.branches
                    ));
                }
                self.emit_light_scope(out, scope, child, &layer);
                let bottom_value = self.emit_light(out, child, bottom_source, None);
                let (b_direct, b_transmission, b_beam) = (
                    bottom_value.direct.clone(),
                    bottom_value.transmission.clone(),
                    bottom_value.beam.clone(),
                );
                let spec = format!("clamp(layer_ds{},0.0,1.0)", layer.bottom);
                // Lobe returns, the effective return and the series gain are one
                // value per crossed interface, so they are keyed by the child
                // scope (the interface index), not by the transport node.
                out.push_str(&lobe_return_wgsl(
                    &format!("layer_l_vlb{child}"),
                    &format!("{}u", slot * 16),
                    &format!("dot({},layer_n{})", self.light_view(child), layer.top),
                    &format!("layer_dr{}", layer.bottom),
                ));
                out.push_str(&lobe_return_wgsl(
                    &format!("layer_l_llb{child}"),
                    &format!("{}u", slot * 16),
                    &format!(
                        "dot({}.direction,layer_n{})",
                        self.light_ray(child),
                        layer.top
                    ),
                    &format!("layer_dr{}", layer.bottom),
                ));
                out.push_str(&format!(
                    "let layer_l_eff{child}=layer_ol_rf[{slot}]*(1.0-{spec})+min(layer_l_vlb{child},layer_l_llb{child})*{spec};\nlet layer_l_gain{child}=vec3<f32>(1.0)/max(vec3<f32>(1.0)-clamp(layer_alb{},vec3<f32>(0.0),vec3<f32>(1.0))*clamp(layer_l_eff{child},vec3<f32>(0.0),vec3<f32>(0.999)),vec3<f32>(1.0e-3));\n",
                    layer.bottom
                ));
                // A sheen-carrying interface adds its fibre lobe to the mirror
                // response here, and a scattering medium adds its back-scatter
                // lobe; anything else keeps the exact legacy expression (no
                // extra register, no extra bytes). With one term this
                // reproduces the historical token stream verbatim
                // (`(layer_rr{id}*layer_light.visibility)`) and with two the
                // historical sheen sum (`((layer_rr{id}+layer_fibre{id})*
                // layer_light.visibility)`), so a scattering-free body is
                // byte-identical.
                // Terms are tagged with their width: a filmed interface makes
                // the mirror lobe per channel, and the medium lobe is per
                // channel by construction, so a scattering *or* filmed layer
                // sums `vec3<f32>` and every scalar term has to be broadcast to
                // match. A stack with neither stays scalar and byte-identical.
                let mut reflection_terms: Vec<(String, bool)> = Vec::new();
                if layer.rough_capable {
                    reflection_terms.push((
                        match layer.sheen {
                            Some(_) => format!("layer_rr{id}+layer_fibre{id}"),
                            None => format!("layer_rr{id}"),
                        },
                        layer.film,
                    ));
                }
                if let Some(medium) = &medium_reflection {
                    reflection_terms.push((medium.clone(), true));
                }
                let wide = reflection_terms.iter().any(|(_, is_vector)| *is_vector);
                let rendered: Vec<String> = reflection_terms
                    .iter()
                    .map(|(term, is_vector)| {
                        if wide && !*is_vector {
                            format!("vec3<f32>({term})")
                        } else {
                            term.clone()
                        }
                    })
                    .collect();
                let reflection = match rendered.len() {
                    0 => None,
                    1 => Some(format!(
                        "layer_beam{top}*layer_beam{top}*layer_light.illuminance*({}*layer_light.visibility)",
                        rendered[0],
                        top = layer.top
                    )),
                    _ => Some(format!(
                        "layer_beam{top}*layer_beam{top}*layer_light.illuminance*(({})*layer_light.visibility)",
                        rendered.join("+"),
                        top = layer.top
                    )),
                };
                let cd_reflection = |branch_gate: Option<&str>| -> String {
                    match (&reflection, branch_gate) {
                        (Some(reflection), Some(gate)) => {
                            format!("+select(vec3<f32>(0.0),{reflection},{gate}==0u)")
                        }
                        (Some(reflection), None) => format!("+{reflection}"),
                        (None, _) => String::new(),
                    }
                };
                if branched {
                    let gate = format!("layer_lb{child}");
                    out.push_str(&format!(
                        "let layer_l_cin{id}={top_beam}*layer_l_si{child};\nlet layer_l_cx{id}={top_beam}*layer_l_so{child};\nlet layer_l_rt{id}=layer_l_cin{id}*layer_l_cx{id}*layer_l_gain{child};\nlayer_cd{id}=layer_cd{id}+layer_l_rt{id}*{b_direct}{};\nlayer_ct{id}=layer_ct{id}+layer_l_rt{id}*{b_transmission};\nlayer_cb{id}=layer_cb{id}+{}*layer_l_cin{id}*{b_beam};\n}}\n",
                        cd_reflection(Some(&gate)),
                        self.branch_weight_name(child)
                    ));
                } else {
                    out.push_str(&format!(
                        "let layer_l_cin{id}={top_beam}*layer_l_si{child};\nlet layer_l_cx{id}={top_beam}*layer_l_so{child};\nlet layer_l_rt{id}=layer_l_cin{id}*layer_l_cx{id}*layer_l_gain{child};\nlet layer_cd{id}={}+layer_l_rt{id}*{b_direct}{};\nlet layer_ct{id}={}+layer_l_rt{id}*{b_transmission};\nlet layer_cb{id}=layer_l_cin{id}*{b_beam};\n",
                        top_value.direct,
                        cd_reflection(None),
                        top_value.transmission,
                    ));
                }
                LightValue {
                    direct: format!("layer_cd{id}"),
                    transmission: format!("layer_ct{id}"),
                    beam: format!("layer_cb{id}"),
                }
            }
            _ => unreachable!("transport node is a surface, mix, coverage or layer"),
        };
        self.light_memo.insert((source, scope), value.clone());
        value
    }

    /// Crosses one interface for the light ray. The view mapping is recomputed
    /// because the view-pass registers live in another loop body; the light
    /// branch weight only scales the internal round trip, never the exit beam.
    fn emit_light_scope(
        &mut self,
        out: &mut String,
        parent: usize,
        child: usize,
        layer: &LayerInfo,
    ) {
        let (n, j, _m) = (layer.top, layer.interface, layer.medium);
        let medium = self.medium_args(layer);
        let parent_view = self.light_view(parent);
        let parent_view_open = self.light_view_open(parent);
        let parent_ray = self.light_ray(parent);
        let parent_ray_open = self.light_ray_open(parent);
        let roughness = if layer.rough_capable {
            format!("layer_fr{j}")
        } else {
            "0.0".to_string()
        };
        let view_weight_roughness = if layer.branches <= 1 {
            roughness.clone()
        } else if layer.glint.is_some() {
            // The glint mixture's shared-integral roughness, exactly like the
            // view pass: the sub-lobe split decides *where* a branch samples,
            // never how much energy the interface transmits.
            let node = layer.node;
            format!("layer_gr{node}")
        } else {
            format!("layer_fr{j}")
        };
        // Exactly like the view pass: the film helper family and its extra
        // absolute-index/film arguments replace the Fresnel ones only when the
        // interface actually carries a film.
        let map = self.map_helper(layer.film, layer.scattering);
        let weight = self.weight_helper(layer.film, layer.scattering);
        let extra = self.film_extra(layer.film, j);
        if layer.branches <= 1 {
            out.push_str(&format!("let layer_l_vm{child}={map}({parent_view},layer_n{n},layer_eta{j},{medium}{extra}); if(!layer_l_vm{child}.valid) {{return iv;}} let layer_l_sv{child}=layer_l_vm{child}.direction;\nlet layer_l_lm{child}={map}({parent_ray}.direction,layer_n{n},layer_eta{j},{medium}{extra}); if(!layer_l_lm{child}.valid) {{return iv;}} var layer_l_sl{child}={parent_ray}; layer_l_sl{child}.direction=layer_l_lm{child}.direction;\n"));
            out.push_str(&format!("let layer_l_wv{child}={weight}({parent_view},layer_n{n},layer_n{n},layer_l_vm{child},layer_eta{j},{roughness},{medium},true{extra}); let layer_l_wl{child}={weight}({parent_ray}.direction,layer_n{n},layer_n{n},layer_l_lm{child},layer_eta{j},{roughness},{medium},false{extra}); let layer_l_so{child}=layer_l_wv{child}.xyz; let layer_l_si{child}=layer_l_wl{child}.xyz; let layer_l_sopen{child}={parent_view_open} && layer_l_wv{child}.w>0.5; let layer_l_slopen{child}={parent_ray_open} && layer_l_wl{child}.w>0.5;\n"));
        } else {
            let node = layer.node;
            let local = format!("layer_l_loc{child}");
            // Same stratified sub-lobe split as the view pass, keyed off the
            // light branch index so view and light agree per branch.
            if let Some(glint) = layer.glint {
                let inv_branches = 1.0 / layer.branches as f64;
                out.push_str(&format!(
                    "let layer_l_gt{child}=((f32(layer_lb{child})+0.5)*{inv_branches:?})<{density:?};let layer_l_sm{child}=select(layer_md{node},layer_gd{node},layer_l_gt{child});",
                    density = glint.density
                ));
                if !layer.anisotropy.is_isotropic() {
                    out.push_str(&format!(
                        "let layer_l_sax{child}=select(layer_oax{node},layer_gax{node},layer_l_gt{child});let layer_l_say{child}=select(layer_oay{node},layer_gay{node},layer_l_gt{child});"
                    ));
                }
                out.push('\n');
            }
            let lobe = if layer.anisotropy.is_isotropic() {
                let md = if layer.glint.is_some() {
                    format!("layer_l_sm{child}")
                } else {
                    format!("layer_md{node}")
                };
                format!("let layer_l_theta{child}=sqrt((1.0-layer_l_u{child})/(1.0+{md}*layer_l_u{child})); let layer_l_stheta{child}=sqrt(max(0.0,1.0-layer_l_theta{child}*layer_l_theta{child})); let {local}=vec3<f32>(layer_l_stheta{child}*layer_l_c{child},layer_l_stheta{child}*layer_l_s{child},layer_l_theta{child});")
            } else {
                let (ax, ay) = if layer.glint.is_some() {
                    (format!("layer_l_sax{child}"), format!("layer_l_say{child}"))
                } else {
                    (format!("layer_oax{node}"), format!("layer_oay{node}"))
                };
                self.aniso_lobe_local(
                    layer,
                    &local,
                    &format!("layer_l_u{child}"),
                    &format!("layer_l_c{child}"),
                    &format!("layer_l_s{child}"),
                    &ax,
                    &ay,
                )
            };
            // Same strided radial coordinate as the view pass, so a view and a
            // light branch with the same index sample the same half vector.
            let u1 = self.lobe_u1(layer, &format!("layer_lb{child}"));
            out.push_str(&format!("let layer_l_u{child}={u1}; let layer_l_c{child}=layer_lobe_cos[layer_lb{child}]; let layer_l_s{child}=layer_lobe_sin[layer_lb{child}];\nvar layer_l_hn{child}=layer_n{n}; var layer_hln{child}=layer_n{n};\nif(layer_fr{j}>1.0e-6) {{ {lobe} let layer_l_hnorm{child}=normalize(layer_mt{node}*layer_l_loc{child}.x+layer_mb{node}*layer_l_loc{child}.y+layer_n{n}*layer_l_loc{child}.z); layer_l_hn{child}=layer_l_hnorm{child}; layer_hln{child}=layer_l_hnorm{child}; }}\n"));
            out.push_str(&format!("let layer_l_vm{child}={map}({parent_view},layer_l_hn{child},layer_eta{j},{medium}{extra}); if(!layer_l_vm{child}.valid) {{return iv;}} let layer_l_sv{child}=layer_l_vm{child}.direction;\nlet layer_l_lm{child}={map}({parent_ray}.direction,layer_hln{child},layer_eta{j},{medium}{extra}); if(!layer_l_lm{child}.valid) {{return iv;}} var layer_l_sl{child}={parent_ray}; layer_l_sl{child}.direction=layer_l_lm{child}.direction;\n"));
            out.push_str(&format!("let layer_l_wv{child}={weight}({parent_view},layer_n{n},layer_l_hn{child},layer_l_vm{child},layer_eta{j},{view_weight_roughness},{medium},true{extra}); let layer_l_wl{child}={weight}({parent_ray}.direction,layer_n{n},layer_hln{child},layer_l_lm{child},layer_eta{j},{view_weight_roughness},{medium},false{extra}); let layer_l_so{child}={}*layer_l_wv{child}.xyz; let layer_l_si{child}=layer_l_wl{child}.xyz; let layer_l_sopen{child}={parent_view_open} && layer_l_wv{child}.w>0.5; let layer_l_slopen{child}={parent_ray_open} && layer_l_wl{child}.w>0.5;\n", self.branch_weight_name(child)));
        }
    }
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

/// Emit the scope-independent layer albedo chain once per optical node for the
/// runtime transport. Nesting duplicates a source node across branch scopes,
/// but the albedo and series gain depend only on the layer optics and the
/// bottom subtree albedo, never on the view/light frames.
fn emit_static_albedo(
    out: &mut String,
    program: &OpticalProgram,
    indices: &BTreeMap<OpticalNodeId, usize>,
    layer_slots: &BTreeMap<usize, usize>,
    chromatic: bool,
) -> Result<(), OpticalCodegenError> {
    // A filmed stack stores the diffuse reflectance per channel; a film-free
    // stack keeps the scalar array and the historic text.
    let df = |slot: usize| {
        if chromatic {
            format!("layer_ol_df[{slot}]")
        } else {
            format!("vec3<f32>(layer_ol_df[{slot}])")
        }
    };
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
                bottom, interface, ..
            } => {
                let (b, j) = (indices[&bottom], indices[&interface]);
                let slot = layer_slots[&i];
                let df = df(slot);
                out.push_str(&format!(
                    "let layer_gain{i}=vec3<f32>(1.0)/max(vec3<f32>(1.0)-clamp(layer_alb{b},vec3<f32>(0.0),vec3<f32>(1.0))*clamp(layer_ol_rf[{slot}],vec3<f32>(0.0),vec3<f32>(0.999)),vec3<f32>(1.0e-3));\nlet layer_alb{i}=clamp({df}+vec3<f32>(layer_eta{j}*layer_eta{j})*layer_ol_esc[{slot}]*layer_ol_esc[{slot}]*layer_alb{b}*layer_gain{i},vec3<f32>(0.0),vec3<f32>(1.0));\n"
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
        "let layer_ac{id}=clamp(layer_fr{interface},0.0,1.0);let layer_ac2_{id}=layer_ac{id}*layer_ac{id};let layer_vc{id}=clamp(dot({view},{normal}),0.0,1.0);let layer_lc{id}=clamp(dot({light},{normal}),0.0,1.0);let layer_lv{id}=select(0.5*(sqrt(1.0+layer_ac2_{id}*layer_ac2_{id}*max(0.0,1.0-layer_vc{id}*layer_vc{id})/max(layer_vc{id}*layer_vc{id},1.0e-12))-1.0),1.0e6,layer_vc{id}<=1.0e-6);let layer_ll{id}=select(0.5*(sqrt(1.0+layer_ac2_{id}*layer_ac2_{id}*max(0.0,1.0-layer_lc{id}*layer_lc{id})/max(layer_lc{id}*layer_lc{id},1.0e-12))-1.0),1.0e6,layer_lc{id}<=1.0e-6);"
    ));
}

/// Bakes the spectral film sampler into four `vec4<f32>` registers.
///
/// The representative wavelengths and their CIE-1931-to-linear-sRGB weights are
/// compile-time data ([`crate::spectral::SPECTRAL_FILM_WAVELENGTHS_NM`] and
/// [`crate::spectral::SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB`]), so they are emitted
/// as literals once per body instead of costing uniforms or one literal per
/// interface. Only spectral bodies of filmed stacks reach here.
fn emit_spectral_film_registers(out: &mut String) {
    let register = |values: [f32; 4]| {
        format!(
            "vec4<f32>({:?},{:?},{:?},{:?})",
            values[0], values[1], values[2], values[3]
        )
    };
    let weights = crate::spectral::SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB;
    out.push_str(&format!(
        "let layer_film_wl={};let layer_film_wr={};let layer_film_wg={};let layer_film_wb={};\n",
        register(crate::spectral::SPECTRAL_FILM_WAVELENGTHS_NM),
        register(weights[0]),
        register(weights[1]),
        register(weights[2])
    ));
}

/// Scalar dielectric Fresnel at the half vector: the film-free reflectance of
/// one reflection lobe, an `s`/`p` average that reports total reflection at
/// grazing and beyond the critical angle.
fn emit_scalar_fresnel(out: &mut String, id: usize, interface: usize) {
    out.push_str(&format!(
        "let layer_rch{id}=clamp(layer_rvh{id},0.0,1.0);let layer_rst{id}=(1.0-layer_rch{id}*layer_rch{id})/(layer_eta{interface}*layer_eta{interface});let layer_rct{id}=sqrt(max(0.0,1.0-layer_rst{id}));let layer_rrs{id}=(layer_rch{id}-layer_eta{interface}*layer_rct{id})/max(layer_rch{id}+layer_eta{interface}*layer_rct{id},1.0e-6);let layer_rrp{id}=(layer_eta{interface}*layer_rch{id}-layer_rct{id})/max(layer_eta{interface}*layer_rch{id}+layer_rct{id},1.0e-6);let layer_rF{id}=select(1.0,0.5*(layer_rrs{id}*layer_rrs{id}+layer_rrp{id}*layer_rrp{id}),layer_rst{id}<1.0);"
    ));
}

/// Per-channel Airy reflectance at the half vector: the replacement for
/// `layer_rF{id}` when the interface carries a film. It reads the same
/// absolute-incident-index and film registers as the film branch weights, so a
/// film is described in exactly one place. In spectral mode the reflectance
/// comes from the baked-wavelength sampler instead, which costs four extra
/// register arguments and leaves the three-channel call byte-identical.
fn emit_film_fresnel(
    out: &mut String,
    id: usize,
    interface: usize,
    spectrum: crate::spectral::FilmSpectrum,
) {
    if spectrum.is_spectral() {
        out.push_str(&format!(
            "let layer_rF{id}=prism_layer_film_reflectance_spectral(layer_film_in{interface},layer_eta{interface}*layer_film_in{interface},layer_film_ior{interface},layer_film_nm{interface},layer_rvh{id},layer_film_wl,layer_film_wr,layer_film_wg,layer_film_wb);"
        ));
        return;
    }
    out.push_str(&format!(
        "let layer_rF{id}=prism_layer_film_reflectance(layer_film_in{interface},layer_eta{interface}*layer_film_in{interface},layer_film_ior{interface},layer_film_nm{interface},layer_rvh{id});"
    ));
}

/// Shared open-path guards of a reflection lobe: both directions above the
/// geometry normal, a front-facing half vector and a non-degenerate lobe.
fn reflection_guard(id: usize, interface: usize, open: &str) -> String {
    format!("layer_rci{id}>0.0 && layer_rco{id}>0.0 && layer_rnh{id}>0.0 && layer_rvh{id}>0.0 && layer_fr{interface}>1.0e-6 && ({open}) && dot(layer_rl{id},layer_geometry_normal)>0.0 && dot(layer_rv{id},layer_geometry_normal)>0.0")
}

/// Anisotropic twin of `emit_reflection_lobe`. The two alphas are the same
/// filtered interface roughness split by the anisotropy aspect ratio, the half
/// vector and both directions are projected on the interface tangent frame and
/// rotated onto the anisotropy axes, and the anisotropic NDF plus the
/// height-correlated Smith term are evaluated there. Both reduce to the
/// isotropic expressions when `alpha_t == alpha_b`, so the two emitted forms
/// agree; an isotropic interface never reaches this function and keeps the
/// isotropic bytes. A filmed interface swaps the scalar Fresnel for the
/// per-channel Airy reflectance exactly like the isotropic body.
///
/// The NDF is the standard Trowbridge-Reitz form of
/// `rough_transport::InterfaceAnisotropyGgx::ndf`,
///
/// ```text
/// D = 1 / (pi * alpha_t * alpha_b * ((h.t/alpha_t)^2 + (h.b/alpha_b)^2 + h.n^2)^2)
/// ```
///
/// so the emitted `layer_rad` is the bracketed term only and the `alpha_t *
/// alpha_b` prefactor stays outside it: with `alpha_t == alpha_b == alpha` the
/// body collapses to `alpha^2 / (pi * rden^2)`, the `layer_rd` of
/// [`emit_reflection_lobe`], not to a lobe that is `1 / alpha^2` too dark.
fn emit_anisotropic_reflection_lobe(
    out: &mut String,
    id: usize,
    normal: &str,
    view: &str,
    light: &str,
    interface: usize,
    open: &str,
    anisotropy: InterfaceAnisotropy,
    film: bool,
    spectrum: crate::spectral::FilmSpectrum,
) {
    out.push_str(&format!(
        "let layer_rn{id}={normal};let layer_rv{id}={view};let layer_rl{id}={light}.direction;let layer_rci{id}=dot(layer_rl{id},layer_rn{id});let layer_rco{id}=dot(layer_rv{id},layer_rn{id});let layer_rsi{id}=layer_rv{id}+layer_rl{id};let layer_rh{id}=select(layer_rn{id},normalize(layer_rsi{id}),dot(layer_rsi{id},layer_rsi{id})>1.0e-12);let layer_rnh{id}=dot(layer_rn{id},layer_rh{id});let layer_rvh{id}=dot(layer_rv{id},layer_rh{id});"
    ));
    if film {
        emit_film_fresnel(out, id, interface, spectrum);
    } else {
        emit_scalar_fresnel(out, id, interface);
    }
    // Filtered alpha split by the aspect ratio, floored exactly like the CPU
    // `rough_transport::anisotropy_to_alpha`.
    let aspect = crate::rough_transport::anisotropy_aspect(anisotropy.anisotropy);
    out.push_str(&format!(
        "let layer_rq{id}=max(layer_fr{interface}*layer_fr{interface},1.0e-4);let layer_rat{id}=max(layer_rq{id}/{aspect:?},1.0e-3);let layer_rab{id}=max(layer_rq{id}*{aspect:?},1.0e-3);"
    ));
    out.push_str(&format!(
        "let layer_rt{id}=normalize(cross(select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(1.0,0.0,0.0),abs(layer_rn{id}.z)>=0.999),layer_rn{id}));let layer_rb{id}=cross(layer_rn{id},layer_rt{id});"
    ));
    out.push_str(&format!(
        "let layer_rhx{id}=dot(layer_rh{id},layer_rt{id});let layer_rhy{id}=dot(layer_rh{id},layer_rb{id});let layer_rvx{id}=dot(layer_rv{id},layer_rt{id});let layer_rvy{id}=dot(layer_rv{id},layer_rb{id});let layer_rlx{id}=dot(layer_rl{id},layer_rt{id});let layer_rly{id}=dot(layer_rl{id},layer_rb{id});"
    ));
    // Projected local coordinates rotated by `-rotation` onto the anisotropy
    // axes: the identity when the frame is not rotated.
    let (cos, sin) = (anisotropy.rotation.cos(), anisotropy.rotation.sin());
    let axes = |vector: &str| -> (String, String) {
        if anisotropy.rotation == 0.0 {
            (format!("{vector}x{id}"), format!("{vector}y{id}"))
        } else {
            (
                format!("({vector}x{id}*{cos:?}+{vector}y{id}*{sin:?})"),
                format!("({vector}y{id}*{cos:?}-{vector}x{id}*{sin:?})"),
            )
        }
    };
    let (hx, hy) = axes("layer_rh");
    let (vx, vy) = axes("layer_rv");
    let (lx, ly) = axes("layer_rl");
    let slope = |along: &str, across: &str| {
        format!(
            "((layer_rat{id}*{along})*(layer_rat{id}*{along})+(layer_rab{id}*{across})*(layer_rab{id}*{across}))"
        )
    };
    out.push_str(&format!(
        "let layer_ran{id}=clamp(layer_rnh{id},0.0,1.0);let layer_rad{id}=layer_rat{id}*layer_rab{id}*(({hx}/layer_rat{id})*({hx}/layer_rat{id})+({hy}/layer_rab{id})*({hy}/layer_rab{id})+layer_ran{id}*layer_ran{id});let layer_rd{id}=layer_rat{id}*layer_rab{id}/max(3.14159274*layer_rad{id}*layer_rad{id},1.0e-8);"
    ));
    out.push_str(&format!(
        "let layer_rlv{id}=select(0.5*(sqrt(max(1.0+{}/max(layer_rco{id}*layer_rco{id},1.0e-12),0.0))-1.0),1.0e6,layer_rco{id}<=1.0e-6);let layer_rll{id}=select(0.5*(sqrt(max(1.0+{}/max(layer_rci{id}*layer_rci{id},1.0e-12),0.0))-1.0),1.0e6,layer_rci{id}<=1.0e-6);",
        slope(&vx, &vy),
        slope(&lx, &ly),
    ));
    let guard = reflection_guard(id, interface, open);
    let reflectance = if film { "vec3<f32>(0.0)" } else { "0.0" };
    out.push_str(&format!(
        "let layer_rr{id}=select({reflectance},layer_rd{id}*(1.0/(1.0+layer_rlv{id}+layer_rll{id}))*layer_rF{id}*layer_rci{id}/max(4.0*max(layer_rci{id},1.0e-6)*max(layer_rco{id},1.0e-6),1.0e-8),{guard});"
    ));
}

/// Two-scale glint reflection lobe: a `density` fraction of the micro-surface
/// reflects with the narrowed alpha `alpha * scale`, the rest with the authored
/// filtered alpha. Both sub-lobes are evaluated at the *same* sampled half
/// vector and their `D * G` products are combined with the compile-time
/// `(1 - density)` / `density` weights, mirroring
/// `layered::InterfaceGlintGgx::lobe_product`. That is a convex combination of
/// two unit-normalised lobes, so the hemisphere integral of the emitted response
/// stays bounded by the Fresnel reflectance of the interface (the bound proven
/// by the white-furnace test in `layered::tests`); summing two independently
/// normalised lobes instead would double the energy, which this body avoids.
///
/// The anisotropic tangent frame and axis split are always emitted. For an
/// isotropic interface both alphas are equal, so the anisotropic NDF and Smith
/// terms degenerate exactly to the isotropic expressions of
/// `emit_reflection_lobe`; a glinted interface is the only one that pays for
/// this body, so the glint-free bytes never change.
///
/// Each sub-lobe keeps the standard Trowbridge-Reitz prefactor
/// (`alpha_t * alpha_b / ...`, the one [`emit_anisotropic_reflection_lobe`]
/// emits), so the `density -> 0` limit of the mixture is the *unchanged* single
/// lobe of the same interface: `(1 - d) * D_base * G_base + d * D_glint *
/// G_glint` starts at the authored `D * G` and only ever mixes toward a
/// narrower lobe of the same normalisation.
fn emit_glint_reflection_lobe(
    out: &mut String,
    id: usize,
    normal: &str,
    view: &str,
    light: &str,
    interface: usize,
    open: &str,
    anisotropy: InterfaceAnisotropy,
    film: bool,
    glint: InterfaceGlint,
    spectrum: crate::spectral::FilmSpectrum,
) {
    out.push_str(&format!(
        "let layer_rn{id}={normal};let layer_rv{id}={view};let layer_rl{id}={light}.direction;let layer_rci{id}=dot(layer_rl{id},layer_rn{id});let layer_rco{id}=dot(layer_rv{id},layer_rn{id});let layer_rsi{id}=layer_rv{id}+layer_rl{id};let layer_rh{id}=select(layer_rn{id},normalize(layer_rsi{id}),dot(layer_rsi{id},layer_rsi{id})>1.0e-12);let layer_rnh{id}=dot(layer_rn{id},layer_rh{id});let layer_rvh{id}=dot(layer_rv{id},layer_rh{id});"
    ));
    // The Fresnel beam is shared: both sub-lobes see the same half vector, so
    // the mixture only rescales the distribution/geometry term.
    if film {
        emit_film_fresnel(out, id, interface, spectrum);
    } else {
        emit_scalar_fresnel(out, id, interface);
    }
    out.push_str(&format!(
        "let layer_rt{id}=normalize(cross(select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(1.0,0.0,0.0),abs(layer_rn{id}.z)>=0.999),layer_rn{id}));let layer_rb{id}=cross(layer_rn{id},layer_rt{id});"
    ));
    out.push_str(&format!(
        "let layer_rhx{id}=dot(layer_rh{id},layer_rt{id});let layer_rhy{id}=dot(layer_rh{id},layer_rb{id});let layer_rvx{id}=dot(layer_rv{id},layer_rt{id});let layer_rvy{id}=dot(layer_rv{id},layer_rb{id});let layer_rlx{id}=dot(layer_rl{id},layer_rt{id});let layer_rly{id}=dot(layer_rl{id},layer_rb{id});"
    ));
    let aspect = crate::rough_transport::anisotropy_aspect(anisotropy.anisotropy);
    let (cos, sin) = (anisotropy.rotation.cos(), anisotropy.rotation.sin());
    let axes = |vector: &str| -> (String, String) {
        if anisotropy.rotation == 0.0 {
            (format!("{vector}x{id}"), format!("{vector}y{id}"))
        } else {
            (
                format!("({vector}x{id}*{cos:?}+{vector}y{id}*{sin:?})"),
                format!("({vector}y{id}*{cos:?}-{vector}x{id}*{sin:?})"),
            )
        }
    };
    let (hx, hy) = axes("layer_rh");
    let (vx, vy) = axes("layer_rv");
    let (lx, ly) = axes("layer_rl");
    // Narrowed perceptual roughness of the glint fraction: `alpha * scale` in
    // alpha space is `r * sqrt(scale)` in perceptual space, the same relation
    // `InterfaceGlintGgx::from_roughness` uses on the CPU.
    out.push_str(&format!(
        "let layer_rgr{id}=layer_fr{interface}*{:?};",
        glint.scale.sqrt()
    ));
    // One sub-lobe per tag: `p` is the authored lobe, `q` the narrowed glint
    // lobe. Each emits only its own alpha split, NDF and Smith lambdas; the
    // half vector, the Fresnel beam and the guards are shared.
    let sub = |tag: &str, roughness: &str| -> String {
        let at = format!("layer_r{tag}at{id}");
        let ab = format!("layer_r{tag}ab{id}");
        let slope = |along: &str, across: &str| {
            format!("(({at}*{along})*({at}*{along})+({ab}*{across})*({ab}*{across}))")
        };
        format!(
            "let layer_r{tag}q{id}=max(({roughness})*({roughness}),1.0e-4);let {at}=max(layer_r{tag}q{id}/{aspect:?},1.0e-3);let {ab}=max(layer_r{tag}q{id}*{aspect:?},1.0e-3);let layer_r{tag}an{id}=clamp(layer_rnh{id},0.0,1.0);let layer_r{tag}ad{id}={at}*{ab}*(({hx}/{at})*({hx}/{at})+({hy}/{ab})*({hy}/{ab})+layer_r{tag}an{id}*layer_r{tag}an{id});let layer_r{tag}nd{id}={at}*{ab}/max(3.14159274*layer_r{tag}ad{id}*layer_r{tag}ad{id},1.0e-8);let layer_r{tag}lv{id}=select(0.5*(sqrt(max(1.0+{}/max(layer_rco{id}*layer_rco{id},1.0e-12),0.0))-1.0),1.0e6,layer_rco{id}<=1.0e-6);let layer_r{tag}ll{id}=select(0.5*(sqrt(max(1.0+{}/max(layer_rci{id}*layer_rci{id},1.0e-12),0.0))-1.0),1.0e6,layer_rci{id}<=1.0e-6);",
            slope(&vx, &vy),
            slope(&lx, &ly),
        )
    };
    out.push_str(&sub("p", &format!("layer_fr{interface}")));
    out.push_str(&sub("q", &format!("layer_rgr{id}")));
    let guard = reflection_guard(id, interface, open);
    let reflectance = if film { "vec3<f32>(0.0)" } else { "0.0" };
    let base_weight = 1.0 - glint.density;
    let glint_weight = glint.density;
    out.push_str(&format!(
        "let layer_rr{id}=select({reflectance},(({base_weight:?})*(layer_rpnd{id}*(1.0/(1.0+layer_rplv{id}+layer_rpll{id})))+({glint_weight:?})*(layer_rqnd{id}*(1.0/(1.0+layer_rqlv{id}+layer_rqll{id}))))*layer_rF{id}*layer_rci{id}/max(4.0*max(layer_rci{id},1.0e-6)*max(layer_rco{id},1.0e-6),1.0e-8),{guard});"
    ));
}

/// Continuous dielectric GGX reflection lobe on the macro normal: two
/// polarization Fresnel at the half vector, GGX NDF, Smith masking/shadowing
/// and the `1 / (4 cos_i cos_o)` geometry factor. Emits `layer_rr{id}` as the
/// response `f * cos(light, n)` including the open/backface/roughness guards. A
/// filmed interface replaces the scalar `s`/`p` average with the per-channel
/// Airy reflectance, so its lobe response is a `vec3` and still energy bounded.
fn emit_reflection_lobe(
    out: &mut String,
    id: usize,
    normal: &str,
    view: &str,
    light: &str,
    interface: usize,
    open: &str,
    film: bool,
    spectrum: crate::spectral::FilmSpectrum,
) {
    out.push_str(&format!(
        "let layer_rn{id}={normal};let layer_rv{id}={view};let layer_rl{id}={light}.direction;let layer_rci{id}=dot(layer_rl{id},layer_rn{id});let layer_rco{id}=dot(layer_rv{id},layer_rn{id});let layer_rsi{id}=layer_rv{id}+layer_rl{id};let layer_rh{id}=select(layer_rn{id},normalize(layer_rsi{id}),dot(layer_rsi{id},layer_rsi{id})>1.0e-12);let layer_rnh{id}=dot(layer_rn{id},layer_rh{id});let layer_rvh{id}=dot(layer_rv{id},layer_rh{id});let layer_rga{id}=max(layer_fr{interface}*layer_fr{interface},1.0e-4);let layer_rg2_{id}=layer_rga{id}*layer_rga{id};let layer_rc{id}=clamp(layer_rnh{id},0.0,1.0);let layer_rden{id}=layer_rc{id}*layer_rc{id}*(layer_rg2_{id}-1.0)+1.0;let layer_rd{id}=layer_rg2_{id}/max(3.14159274*layer_rden{id}*layer_rden{id},1.0e-8);"
    ));
    if film {
        emit_film_fresnel(out, id, interface, spectrum);
    } else {
        emit_scalar_fresnel(out, id, interface);
    }
    let guard = reflection_guard(id, interface, open);
    let reflectance = if film { "vec3<f32>(0.0)" } else { "0.0" };
    out.push_str(&format!(
        "let layer_rr{id}=select({reflectance},layer_rd{id}*(1.0/(1.0+layer_lv{id}+layer_ll{id}))*layer_rF{id}*layer_rci{id}/max(4.0*max(layer_rci{id},1.0e-6)*max(layer_rco{id},1.0e-6),1.0e-8),{guard});"
    ));
}

#[cfg(test)]
#[path = "../../text/unit/directional_codegen_lobes.rs"]
mod lobe_allocation_tests;
