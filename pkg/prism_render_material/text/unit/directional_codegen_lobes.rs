//! GPU codegen must follow the CPU transport plan's per-interface GGX lobe
//! allocation instead of looping a fixed eight times per rough interface.
//!
//! These tests need no GPU: they compare the branch count the emitter resolves
//! for every rough-capable interface against `DirectionalTransportPlan::
//! interface_lobes` (the D1 reference allocation), and they check that the
//! emitted `layer_b*` / `layer_lb*` loop trip counts are exactly those counts.

use super::*;
use crate::{
    ClosureSchemaId, OpticalGraphBuilder, OpticalNodeId, OpticalProgram, SurfaceClosurePort,
};

/// Compiles `program`'s transport plan and returns it together with the branch
/// counts the emitter resolves and the emitted transport text.
fn compile(
    label: &str,
    program: &OpticalProgram,
) -> (
    DirectionalTransportPlan,
    BTreeMap<OpticalNodeId, usize>,
    String,
) {
    let plan = DirectionalTransportPlan::compile(program, 8192)
        .unwrap_or_else(|error| panic!("{label}: transport plan failed: {error:?}"));
    let emitted = emitted_interface_branches(program, &plan);
    let indices = program_indices(program);
    let mut text = String::new();
    emit_transport_with(
        &mut text,
        program,
        &indices,
        &plan,
        DirectionalCodegenOptions::default(),
    )
    .unwrap_or_else(|error| panic!("{label}: transport emission failed: {error:?}"));
    (plan, emitted, text)
}

/// The interface a lobe loop crosses, i.e. the `layer_fr{interface}` roughness
/// input read by the first branch body inside the loop.
fn loop_interface(text: &str, from: usize) -> Option<usize> {
    let window = &text[from..text.len().min(from + 600)];
    let start = window.find("layer_fr")? + "layer_fr".len();
    let digits: String = window[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

/// `(interface program index, trip count)` for every emitted lobe loop whose
/// variable name is `{prefix}{branch child}`.
fn lobe_loops(text: &str, prefix: &str) -> Vec<(usize, usize)> {
    let mut loops = Vec::new();
    let header = format!("for(var {prefix}");
    let mut cursor = 0usize;
    while let Some(offset) = text[cursor..].find(&header) {
        let start = cursor + offset;
        let tail = &text[start + header.len()..];
        let branch: String = tail.chars().take_while(char::is_ascii_digit).collect();
        let trip = format!("{prefix}{branch}<");
        let count_start = tail
            .find(&trip)
            .unwrap_or_else(|| panic!("malformed loop header at {start}: {}", &text[start..start + 120]))
            + trip.len();
        let count: String = tail[count_start..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        let interface = loop_interface(text, start).unwrap_or_else(|| {
            panic!(
                "loop at {start} has no interface crossing: {}",
                &text[start..text.len().min(start + 200)]
            )
        });
        loops.push((interface, count.parse().unwrap()));
        cursor = start + header.len();
    }
    loops
}

/// Asserts, per interface, that codegen emits exactly the plan's lobe count with
/// both numbers in the message, and that the emitted loops match.
fn assert_branches_follow_plan(
    label: &str,
    program: &OpticalProgram,
    plan: &DirectionalTransportPlan,
    emitted: &BTreeMap<OpticalNodeId, usize>,
    text: &str,
) {
    assert_eq!(
        emitted.len(),
        plan.interface_lobes.len(),
        "{label}: codegen resolved {emitted:?} rough interfaces, plan allocated {:?}",
        plan.interface_lobes
    );
    for (interface, planned) in &plan.interface_lobes {
        let branch_count = emitted.get(interface).copied();
        assert_eq!(
            branch_count,
            Some(*planned),
            "{label}: interface {interface:?} emits {branch_count:?} branch(es) but the plan allocates {planned}"
        );
        assert!(
            crate::rough_transport::ROUGH_LOBE_COUNTS.contains(planned),
            "{label}: plan lobe count {planned} is not a quantization step"
        );
    }
    for prefix in ["layer_b", "layer_lb"] {
        for (interface, trip) in lobe_loops(text, prefix) {
            let planned = plan.interface_lobes.get(&program.nodes()[interface].id).copied();
            assert_eq!(
                Some(trip),
                planned,
                "{label}: `{prefix}` loop over interface {interface:?} iterates {trip} times, plan allocates {planned:?}"
            );
            assert!(trip > 1, "{label}: `{prefix}` loop with {trip} iteration");
        }
    }
}

fn surface(b: &mut OpticalGraphBuilder, hash: u64) -> SurfaceClosurePort {
    b.surface_with_content_hash(ClosureSchemaId::new(7), hash)
        .unwrap()
}

/// Every rough-capable interface of `program`.
fn rough_interfaces(program: &OpticalProgram) -> Vec<OpticalNodeId> {
    program
        .nodes()
        .iter()
        .filter_map(|node| match node.op {
            OpticalOp::Layer { interface, .. } if program.is_rough_capable(interface) => {
                Some(interface)
            }
            _ => None,
        })
        .collect()
}

/// A layer stack whose bottom is another rough layer, i.e. two lobe interfaces
/// in one chain.
fn layered_chain(
    b: &mut OpticalGraphBuilder,
    top: SurfaceClosurePort,
    leaf: SurfaceClosurePort,
    roughness: [f32; 2],
) -> SurfaceClosurePort {
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let inner = b.rough_interface(1.0, 1.5, roughness[0]).unwrap();
    let outer = b.rough_interface(1.0, 1.5, roughness[1]).unwrap();
    let inner_layer = b.layer(top, leaf, inner, medium).unwrap();
    b.layer(top, inner_layer, outer, medium).unwrap()
}

#[test]
fn mixed_layers_emits_the_planned_branch_count() {
    let mut b = OpticalGraphBuilder::new();
    let leaf = surface(&mut b, 1);
    let top = surface(&mut b, 2);
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let eta_a = b.rough_interface(1.0, 1.3, 0.2).unwrap();
    let eta_b = b.rough_interface(1.0, 1.7, 0.6).unwrap();
    let a = b.layer(top, leaf, eta_a, medium).unwrap();
    let z = b.layer(top, leaf, eta_b, medium).unwrap();
    let weight = b.scalar(0.3).unwrap();
    let layers = b.mix(a, z, weight).unwrap();
    let root = b.mix(leaf, layers, weight).unwrap();
    let program = b.finish(root, Default::default()).unwrap();

    let (plan, emitted, text) = compile("mixed_layers", &program);
    eprintln!("mixed_layers plan={:?} emitted={emitted:?}", plan.interface_lobes);
    assert_branches_follow_plan("mixed_layers", &program, &plan, &emitted, &text);
}

#[test]
fn deep_mix_of_chains_emits_the_planned_branch_counts() {
    let mut b = OpticalGraphBuilder::new();
    let leaf = surface(&mut b, 1);
    let top = surface(&mut b, 2);
    let left = layered_chain(&mut b, top, leaf, [0.2, 0.45]);
    let right = layered_chain(&mut b, top, leaf, [0.7, 0.9]);
    let weight = b.scalar(0.4).unwrap();
    let root = b.mix(left, right, weight).unwrap();
    let program = b.finish(root, Default::default()).unwrap();

    let (plan, emitted, text) = compile("deep_mix", &program);
    eprintln!("deep_mix plan={:?} emitted={emitted:?}", plan.interface_lobes);
    assert_branches_follow_plan("deep_mix", &program, &plan, &emitted, &text);
}

#[test]
fn coverage_stack_emits_the_planned_branch_count() {
    let mut b = OpticalGraphBuilder::new();
    let leaf = surface(&mut b, 1);
    let top = surface(&mut b, 2);
    let medium = b.medium([0.02, 0.01, 0.005], 0.4).unwrap();
    let interface = b.rough_interface(1.0, 1.45, 0.35).unwrap();
    let layer = b.layer(top, leaf, interface, medium).unwrap();
    let mask = b.coverage_mask(0.8).unwrap();
    let root = b.coverage(layer, mask).unwrap();
    let program = b.finish(root, Default::default()).unwrap();

    let (plan, emitted, text) = compile("coverage_stack", &program);
    eprintln!("coverage_stack plan={:?} emitted={emitted:?}", plan.interface_lobes);
    assert_branches_follow_plan("coverage_stack", &program, &plan, &emitted, &text);
}

#[test]
fn linear_stack_still_emits_the_full_quadrature() {
    let mut b = OpticalGraphBuilder::new();
    let leaf = surface(&mut b, 1);
    let top = surface(&mut b, 2);
    let root = layered_chain(&mut b, top, leaf, [0.15, 0.55]);
    let third = b.rough_interface(1.0, 1.6, 0.85).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let root = b.layer(top, root, third, medium).unwrap();
    let program = b.finish(root, Default::default()).unwrap();

    let (plan, emitted, text) = compile("linear_stack", &program);
    eprintln!("linear_stack plan={:?} emitted={emitted:?}", plan.interface_lobes);
    let interfaces = rough_interfaces(&program);
    assert_eq!(interfaces.len(), 3, "linear_stack: three rough interfaces");
    for interface in interfaces {
        assert_eq!(
            plan.interface_lobes.get(&interface).copied(),
            Some(crate::rough_transport::ROUGH_LOBE_COUNT),
            "linear_stack: interface {interface:?} keeps eight lobes"
        );
    }
    assert_branches_follow_plan("linear_stack", &program, &plan, &emitted, &text);
    // A full-quadrature loop still reads the baked eight-entry sample table, so
    // the linear-stack bytes (and the shipped lobe quadrature) are unchanged.
    assert!(
        text.contains("layer_lobe_u1[layer_b"),
        "linear_stack: full-quadrature lobes must index the baked sample table"
    );
}
