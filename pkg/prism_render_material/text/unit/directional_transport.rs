use super::*;
use crate::{ClosureSchemaId, OpticalGraphBuilder};

#[test]
fn shared_closures_are_interned_per_interface_path() {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(7);
    let leaf = b.surface_with_content_hash(schema, 1).unwrap();
    let top = b.surface_with_content_hash(schema, 2).unwrap();
    let eta_a = b.interface(1.0, 1.3).unwrap();
    let eta_b = b.interface(1.0, 1.7).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let a = b.layer(top, leaf, eta_a, medium).unwrap();
    let z = b.layer(top, leaf, eta_b, medium).unwrap();
    let w = b.scalar(0.3).unwrap();
    let layers = b.mix(a, z, w).unwrap();
    let root = b.mix(leaf, layers, w).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    let plan = DirectionalTransportPlan::compile(&program, 64).unwrap();
    assert_eq!(plan.scopes.len(), 3);
    assert_eq!(plan.nodes.len(), 8);
    let source = |hash| {
        program.nodes().iter().position(|n|matches!(n.op,OpticalOp::SurfaceClosure {content_hash,..} if content_hash==hash)).unwrap()
    };
    let scopes: BTreeSet<_> = plan
        .nodes
        .iter()
        .filter(|n| n.source == source(1))
        .map(|n| n.scope)
        .collect();
    assert_eq!(scopes, BTreeSet::from([0, 1, 2]));
    assert_eq!(
        plan.nodes.iter().filter(|n| n.source == source(2)).count(),
        1
    );
    for (i, node) in plan.nodes.iter().enumerate() {
        match node.op {
            TransportOp::Terminal => {}
            TransportOp::Mix { a, b } => assert!(a < i && b < i),
            TransportOp::Coverage { input } => assert!(input < i),
            TransportOp::Layer {
                top,
                bottom,
                bottom_scope,
                previous,
            } => {
                assert!(top < i && bottom < i);
                if let Some(previous) = previous {
                    assert!(previous < i);
                }
                assert_eq!(plan.nodes[top].scope, node.scope);
                assert_eq!(plan.nodes[bottom].scope, bottom_scope);
                assert_eq!(plan.scopes[bottom_scope].parent, node.scope);
            }
        }
    }
}

#[test]
fn parameter_sources_do_not_become_directional_bsdfs() {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let a = b.surface_with_content_hash(schema, 1).unwrap();
    let z = b.surface_with_content_hash(schema, 2).unwrap();
    let w = b.scalar(0.25).unwrap();
    let root = b.parameter_blend(a, z, w).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    let plan = DirectionalTransportPlan::compile(&program, 1).unwrap();
    assert_eq!(plan.nodes.len(), 1);
    assert_eq!(plan.scopes.len(), 1);
    assert!(matches!(plan.nodes[0].op, TransportOp::Terminal));
}

#[test]
fn shared_dag_expansion_is_checked_before_exponential_work() {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let mut root = b.surface(schema).unwrap();
    let eta = b.interface(1.0, 1.5).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    for _ in 0..20 {
        root = b.layer(root, root, eta, medium).unwrap();
    }
    let program = b.finish(root, Default::default()).unwrap();
    assert!(matches!(
        DirectionalTransportPlan::compile(&program, 128),
        Err(OpticalCodegenError::SourceTooLarge)
    ));
    assert!(matches!(
        DirectionalTransportPlan::compile(&program, 0),
        Err(OpticalCodegenError::SourceTooLarge)
    ));
}

#[test]
fn rough_interface_expands_layer_into_microfacet_lobe_branches() {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let top = b.surface_with_content_hash(schema, 7).unwrap();
    let bottom = b.surface_with_content_hash(schema, 8).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let rough = b.rough_interface(1.0, 1.5, 0.5).unwrap();
    let root = b.layer(top, bottom, rough, medium).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    let plan = DirectionalTransportPlan::compile(&program, 64).unwrap();
    assert_eq!(plan.scopes.len(), 1 + crate::rough_transport::ROUGH_LOBE_COUNT);
    let branch_scopes: Vec<_> = plan.scopes.iter().skip(1).collect();
    assert!(branch_scopes.iter().all(|scope| scope.parent == 0));
    assert!(branch_scopes.iter().all(|scope| scope.branch_count == crate::rough_transport::ROUGH_LOBE_COUNT));
    let weight_sum: f32 = branch_scopes.iter().map(|scope| scope.lobe_weight).sum();
    assert!((weight_sum - 1.0).abs() < 1.0e-5);
    assert!(branch_scopes
        .iter()
        .all(|scope| (scope.lobe_weight - 1.0 / crate::rough_transport::ROUGH_LOBE_COUNT as f32).abs() < 1.0e-6));
    let mut branches: Vec<_> = branch_scopes.iter().map(|scope| scope.branch).collect();
    branches.sort_unstable();
    assert_eq!(
        branches,
        (0..crate::rough_transport::ROUGH_LOBE_COUNT).collect::<Vec<_>>()
    );
    let layer_ops: Vec<_> = plan
        .nodes
        .iter()
        .filter_map(|node| match node.op {
            TransportOp::Layer {
                previous,
                bottom_scope,
                ..
            } => Some((previous, bottom_scope)),
            _ => None,
        })
        .collect();
    assert_eq!(layer_ops.len(), crate::rough_transport::ROUGH_LOBE_COUNT);
    assert!(layer_ops[0].0.is_none());
    for pair in layer_ops.windows(2) {
        assert!(pair[1].0.is_some());
        assert_ne!(pair[0].1, pair[1].1);
    }

    // A smooth interface still produces exactly one branch and the original
    // scope count, preserving existing plans and hashes.
    let mut smooth_builder = OpticalGraphBuilder::new();
    let top = smooth_builder.surface_with_content_hash(schema, 7).unwrap();
    let bottom = smooth_builder.surface_with_content_hash(schema, 8).unwrap();
    let medium = smooth_builder.medium([0.0; 3], 0.0).unwrap();
    let smooth = smooth_builder.interface(1.0, 1.5).unwrap();
    let root = smooth_builder.layer(top, bottom, smooth, medium).unwrap();
    let smooth_program = smooth_builder.finish(root, Default::default()).unwrap();
    let smooth_plan = DirectionalTransportPlan::compile(&smooth_program, 64).unwrap();
    assert_eq!(smooth_plan.scopes.len(), 2);

    // A rough-capable interface with default roughness 0 still owns all eight
    // runtime branches: roughness changes never rebuild transport or WGSL.
    let mut zero_builder = OpticalGraphBuilder::new();
    let top = zero_builder.surface_with_content_hash(schema, 7).unwrap();
    let bottom = zero_builder.surface_with_content_hash(schema, 8).unwrap();
    let medium = zero_builder.medium([0.0; 3], 0.0).unwrap();
    let zero = zero_builder.rough_interface(1.0, 1.5, 0.0).unwrap();
    let root = zero_builder.layer(top, bottom, zero, medium).unwrap();
    let zero_program = zero_builder.finish(root, Default::default()).unwrap();
    let zero_plan = DirectionalTransportPlan::compile(&zero_program, 64).unwrap();
    assert_eq!(zero_plan.scopes.len(), 1 + crate::rough_transport::ROUGH_LOBE_COUNT);
    assert_ne!(zero_program.hash(), smooth_program.hash());
}

fn nested_rough_program(layer_count: usize) -> (OpticalProgram, Vec<OpticalNodeId>) {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let mut root = b.surface_with_content_hash(schema, 1).unwrap();
    let mut interfaces = Vec::new();
    for index in 0..layer_count {
        let top = b
            .surface_with_content_hash(schema, (index + 2) as u64)
            .unwrap();
        // Outer interfaces use (1.0, 1.5); inner ones use (1.5, 1.0).
        let interface = if index == 0 {
            b.rough_interface(1.0, 1.5, 0.0).unwrap()
        } else {
            b.rough_interface(1.5, 1.0, 0.4).unwrap()
        };
        let medium = b.medium([0.0; 3], 0.0).unwrap();
        root = b.layer(top, root, interface, medium).unwrap();
        interfaces.push(interface.node_id());
    }
    let program = b.finish(root, Default::default()).unwrap();
    (program, interfaces)
}

#[test]
fn nested_rough_layers_allocate_full_symmetric_branch_budgets() {
    let (two_layer, two_interfaces) = nested_rough_program(2);
    let plan = DirectionalTransportPlan::compile(&two_layer, 64 * 1024).unwrap();
    assert_eq!(plan.scopes.len(), 73, "2-layer rough plan expands eight lobes per interface");
    // Linear layer stacks are emitted as runtime loops, so every rough-capable
    // interface receives the full eight-lobe quality budget.
    assert_eq!(plan.interface_lobes[&two_interfaces[1]], 8, "outer interface gets eight lobes");
    assert_eq!(plan.interface_lobes[&two_interfaces[0]], 8, "inner interface gets eight lobes");
    for interface in &two_interfaces {
        assert!(matches!(plan.interface_lobes[interface], 1 | 2 | 4 | 8));
    }
    // Every parent scope's branch weights sum to one, so the total energy is
    // preserved across the expanded nested paths.
    for (parent, scope) in plan.scopes.iter().enumerate() {
        let child_sum: f32 = plan
            .scopes
            .iter()
            .enumerate()
            .filter(|(index, child)| *index != parent && child.parent == parent)
            .map(|(_, child)| child.lobe_weight)
            .sum();
        if plan
            .scopes
            .iter()
            .enumerate()
            .any(|(index, child)| index != parent && child.parent == parent)
        {
            assert!(
                (child_sum - 1.0).abs() < 1.0e-5,
                "parent {parent} child weight sum {child_sum} must be 1 (scope {scope:?})"
            );
        }
    }
    for scope in plan.scopes.iter().skip(1) {
        let layer_source = scope.layer.expect("non-root scopes carry a layer");
        let interface = match &two_layer.nodes()[layer_source].op {
            OpticalOp::Layer { interface, .. } => *interface,
            other => panic!("unexpected scope layer op {other:?}"),
        };
        assert_eq!(scope.branch_count, plan.interface_lobes[&interface]);
        assert!((scope.lobe_weight - 1.0 / scope.branch_count as f32).abs() < 1.0e-6);
    }
    // Branch azimuths are symmetric: phi covers the full circle.
    for count in [2usize, 4, 8] {
        let mut phis: Vec<f32> = (0..count)
            .map(|index| {
                let sample = crate::rough_transport::ggx_lobe_sampling(index, count);
                sample.sin_phi.atan2(sample.cos_phi)
            })
            .collect();
        phis.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for pair in phis.windows(2) {
            assert!(
                (pair[1] - pair[0] - core::f32::consts::TAU / count as f32).abs() < 1.0e-5,
                "lobe azimuths for count {count} must be evenly spaced"
            );
        }
    }
    // One lobe uses the macro normal instead of an asymmetric sample.
    assert_eq!(
        crate::rough_transport::ggx_lobe_normal(0.7, 0, 1),
        [0.0, 0.0, 1.0]
    );

    let (three_layer, three_interfaces) = nested_rough_program(3);
    let three_plan = DirectionalTransportPlan::compile(&three_layer, 64 * 1024).unwrap();
    assert_eq!(three_plan.scopes.len(), 585, "3-layer rough plan expands eight lobes per interface");
    assert_eq!(
        three_interfaces
            .iter()
            .map(|interface| three_plan.interface_lobes[interface])
            .collect::<Vec<_>>(),
        vec![8, 8, 8]
    );

    let (four_layer, four_interfaces) = nested_rough_program(4);
    let four_plan = DirectionalTransportPlan::compile(&four_layer, 64 * 1024).unwrap();
    assert_eq!(four_plan.scopes.len(), 4681, "4-layer rough plan expands eight lobes per interface");
    assert!(four_interfaces
        .iter()
        .all(|interface| four_plan.interface_lobes[interface] == 8));
    // The CPU/reference expansion still respects the caller's evaluation
    // budget: a sixth rough layer exceeds the default 64 KiB evaluation budget.
    let (six_layer, _) = nested_rough_program(6);
    assert!(matches!(
        DirectionalTransportPlan::compile(&six_layer, 64 * 1024),
        Err(OpticalCodegenError::SourceTooLarge)
    ));
}
