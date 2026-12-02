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
            } => {
                assert!(top < i && bottom < i);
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
