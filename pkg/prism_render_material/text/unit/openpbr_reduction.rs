use super::*;
use crate::directional_codegen::DirectionalParameterBlendSchema;
use crate::optical::{
    ClosureSchemaId, OpticalBudget, OpticalGraphBuilder, OpticalNodeId, OpticalProgram,
    SurfaceClosurePort,
};
use alloc::boxed::Box;

fn schema() -> ClosureSchemaId {
    ClosureSchemaId::new(7)
}

fn terminal(b: &mut OpticalGraphBuilder, content_hash: u64) -> SurfaceClosurePort {
    b.surface_with_content_hash(schema(), content_hash).unwrap()
}

fn direct_program(content_hash: u64) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let root = terminal(&mut b, content_hash);
    b.finish(root, OpticalBudget::default()).unwrap()
}

fn trusted_policy(frozen: &[OpticalNodeId]) -> ReductionPolicy<'_> {
    ReductionPolicy::new(schema())
        .with_parameter_blend_contract(Some(DirectionalParameterBlendSchema::OpenPbrSurface))
        .with_frozen_inputs(frozen)
}

fn untrusted_policy() -> ReductionPolicy<'static> {
    ReductionPolicy::new(schema())
}

#[test]
fn single_openpbr_terminal_is_existing_fast_path() {
    let program = direct_program(42);
    let policy = untrusted_policy();
    let proof = reduce_to_openpbr(&program, &policy).unwrap();

    assert_eq!(proof.openpbr_schema(), schema());
    assert_eq!(proof.rules(), &[ReductionRule::SingleOpenPbrTerminal]);
    assert_eq!(
        proof.target(),
        &SingleOpenPbrSurface::Terminal { content_hash: 42 }
    );
    assert_eq!(
        proof.legacy_fast_path(),
        LegacyFastPath::ExistingTerminal { content_hash: 42 }
    );

    let again = reduce_to_openpbr(&program, &policy).unwrap();
    assert_eq!(proof, again);
    assert_eq!(proof.hash(), again.hash());
    assert_ne!(proof.hash().get(), 0);
}

#[test]
fn proof_hash_is_independent_of_source_node_ids() {
    let first = direct_program(42);
    let mut b = OpticalGraphBuilder::new();
    let _unused = b.scalar(0.5).unwrap();
    let root = terminal(&mut b, 42);
    let second = b.finish(root, OpticalBudget::default()).unwrap();

    // The source ids differ even though the admitted topology is identical.
    assert_ne!(first.nodes()[0].id, second.nodes()[0].id);

    let policy = untrusted_policy();
    let a = reduce_to_openpbr(&first, &policy).unwrap();
    let c = reduce_to_openpbr(&second, &policy).unwrap();
    assert_eq!(a.hash(), c.hash());
    assert_eq!(a.target(), c.target());
    assert_eq!(a.rules(), c.rules());
}

#[test]
fn parameter_blend_identity_and_frozen_endpoints_need_no_contract() {
    // Identity holds for any weight, including a runtime slot.
    let mut b = OpticalGraphBuilder::new();
    let a = terminal(&mut b, 1);
    let weight = b.scalar(0.4).unwrap();
    let root = b.parameter_blend(a, a, weight).unwrap();
    let program = b.finish(root, OpticalBudget::default()).unwrap();
    let proof = reduce_to_openpbr(&program, &untrusted_policy()).unwrap();
    assert_eq!(
        proof.target(),
        &SingleOpenPbrSurface::Terminal { content_hash: 1 }
    );
    assert_eq!(
        proof.rules(),
        &[
            ReductionRule::SingleOpenPbrTerminal,
            ReductionRule::ParameterBlendIdentity,
        ]
    );
    assert_eq!(
        proof.legacy_fast_path(),
        LegacyFastPath::ExistingTerminal { content_hash: 1 }
    );

    // A frozen zero weight selects the first operand, a frozen one the second.
    for (value, selected, rules) in [
        (
            0.0,
            1,
            [
                ReductionRule::SingleOpenPbrTerminal,
                ReductionRule::ParameterBlendFrozenEndpoint,
            ],
        ),
        (
            1.0,
            2,
            [
                ReductionRule::SingleOpenPbrTerminal,
                ReductionRule::ParameterBlendFrozenEndpoint,
            ],
        ),
    ] {
        let mut b = OpticalGraphBuilder::new();
        let a = terminal(&mut b, 1);
        let c = terminal(&mut b, 2);
        let weight = b.scalar(value).unwrap();
        let frozen = [weight.node_id()];
        let root = b.parameter_blend(a, c, weight).unwrap();
        let program = b.finish(root, OpticalBudget::default()).unwrap();
        let policy = ReductionPolicy::new(schema()).with_frozen_inputs(&frozen);
        let proof = reduce_to_openpbr(&program, &policy).unwrap();
        assert_eq!(
            proof.target(),
            &SingleOpenPbrSurface::Terminal {
                content_hash: selected
            }
        );
        assert_eq!(proof.rules(), &rules);
        assert_eq!(
            proof.legacy_fast_path(),
            LegacyFastPath::ExistingTerminal {
                content_hash: selected
            }
        );
    }
}

#[test]
fn frozen_parameter_blend_of_openpbr_surfaces_reduces_to_single_surface() {
    let mut b = OpticalGraphBuilder::new();
    let a = terminal(&mut b, 1);
    let c = terminal(&mut b, 2);
    let weight = b.scalar(0.25).unwrap();
    let frozen = [weight.node_id()];
    let root = b.parameter_blend(a, c, weight).unwrap();
    let program = b.finish(root, OpticalBudget::default()).unwrap();

    let proof = reduce_to_openpbr(&program, &trusted_policy(&frozen)).unwrap();
    assert_eq!(
        proof.rules(),
        &[
            ReductionRule::SingleOpenPbrTerminal,
            ReductionRule::ParameterBlendParameterDomain,
        ]
    );
    assert_eq!(
        proof.target(),
        &SingleOpenPbrSurface::ParameterBlend {
            a: Box::new(SingleOpenPbrSurface::Terminal { content_hash: 1 }),
            b: Box::new(SingleOpenPbrSurface::Terminal { content_hash: 2 }),
            weight: ParameterBlendWeight::Frozen(0.25),
        }
    );
    assert_eq!(
        proof.legacy_fast_path(),
        LegacyFastPath::FrozenParameterBlend
    );
}

#[test]
fn runtime_parameter_blend_never_bakes_into_constant_topology() {
    // A runtime weight stays a runtime slot even when its authored default is
    // 0.25 or an exact endpoint.
    for default in [0.25_f32, 0.0_f32, 1.0_f32] {
        let mut b = OpticalGraphBuilder::new();
        let a = terminal(&mut b, 1);
        let c = terminal(&mut b, 2);
        let weight = b.scalar(default).unwrap();
        let weight_id = weight.node_id();
        let root = b.parameter_blend(a, c, weight).unwrap();
        let program = b.finish(root, OpticalBudget::default()).unwrap();

        let proof = reduce_to_openpbr(&program, &trusted_policy(&[])).unwrap();
        assert_eq!(
            proof.rules(),
            &[
                ReductionRule::SingleOpenPbrTerminal,
                ReductionRule::ParameterBlendParameterDomain,
            ]
        );
        assert_eq!(
            proof.target(),
            &SingleOpenPbrSurface::ParameterBlend {
                a: Box::new(SingleOpenPbrSurface::Terminal { content_hash: 1 }),
                b: Box::new(SingleOpenPbrSurface::Terminal { content_hash: 2 }),
                weight: ParameterBlendWeight::Runtime {
                    node: weight_id,
                    default,
                },
            }
        );
        assert_eq!(proof.legacy_fast_path(), LegacyFastPath::RuntimeWeight);
    }
}

#[test]
fn parameter_blend_requires_trusted_contract_for_distinct_openpbr() {
    let mut b = OpticalGraphBuilder::new();
    let a = terminal(&mut b, 1);
    let c = terminal(&mut b, 2);
    let weight = b.scalar(0.25).unwrap();
    let frozen = [weight.node_id()];
    let root = b.parameter_blend(a, c, weight).unwrap();
    let root_id = root.node_id();
    let program = b.finish(root, OpticalBudget::default()).unwrap();

    let err = reduce_to_openpbr(
        &program,
        &ReductionPolicy::new(schema()).with_frozen_inputs(&frozen),
    )
    .unwrap_err();
    assert_eq!(err.node(), root_id);
    assert_eq!(
        err.kind(),
        ReductionRejectionKind::ParameterBlendRequiresTrustedOpenPbrContract
    );
    assert_eq!(
        err.code(),
        "openpbr_reduction.parameter_blend_requires_trusted_openpbr_contract"
    );
}

#[test]
fn mix_of_distinct_openpbr_surfaces_stays_layered() {
    // Distinct responses are never converted into one OpenPBR Surface, even
    // with the parameter-domain contract and a frozen weight.
    let mut b = OpticalGraphBuilder::new();
    let a = terminal(&mut b, 1);
    let c = terminal(&mut b, 2);
    let weight = b.scalar(0.5).unwrap();
    let frozen = [weight.node_id()];
    let root = b.mix(a, c, weight).unwrap();
    let root_id = root.node_id();
    let program = b.finish(root, OpticalBudget::default()).unwrap();
    let err = reduce_to_openpbr(&program, &trusted_policy(&frozen)).unwrap_err();
    assert_eq!(err.node(), root_id);
    assert_eq!(
        err.kind(),
        ReductionRejectionKind::ResponseMixIsNotParameterInterpolation
    );
    assert_eq!(
        err.code(),
        "openpbr_reduction.response_mix_is_not_parameter_interpolation"
    );

    // A runtime default of zero is not a frozen endpoint.
    let mut b = OpticalGraphBuilder::new();
    let a = terminal(&mut b, 1);
    let c = terminal(&mut b, 2);
    let weight = b.scalar(0.0).unwrap();
    let root = b.mix(a, c, weight).unwrap();
    let program = b.finish(root, OpticalBudget::default()).unwrap();
    let err = reduce_to_openpbr(&program, &trusted_policy(&[])).unwrap_err();
    assert_eq!(
        err.kind(),
        ReductionRejectionKind::ResponseMixIsNotParameterInterpolation
    );
}

#[test]
fn mix_reduces_via_frozen_endpoints_and_identity() {
    // Frozen endpoints select one exact branch.
    for (value, selected) in [(0.0_f32, 1_u64), (1.0_f32, 2_u64)] {
        let mut b = OpticalGraphBuilder::new();
        let a = terminal(&mut b, 1);
        let c = terminal(&mut b, 2);
        let weight = b.scalar(value).unwrap();
        let frozen = [weight.node_id()];
        let root = b.mix(a, c, weight).unwrap();
        let program = b.finish(root, OpticalBudget::default()).unwrap();
        let proof = reduce_to_openpbr(&program, &trusted_policy(&frozen)).unwrap();
        assert_eq!(
            proof.target(),
            &SingleOpenPbrSurface::Terminal {
                content_hash: selected
            }
        );
        assert_eq!(
            proof.rules(),
            &[
                ReductionRule::SingleOpenPbrTerminal,
                ReductionRule::MixFrozenEndpoint,
            ]
        );
        assert_eq!(
            proof.legacy_fast_path(),
            LegacyFastPath::ExistingTerminal {
                content_hash: selected
            }
        );
    }

    // Mixing a surface with itself is the surface for every weight.
    let mut b = OpticalGraphBuilder::new();
    let a = terminal(&mut b, 1);
    let weight = b.scalar(0.3).unwrap();
    let root = b.mix(a, a, weight).unwrap();
    let program = b.finish(root, OpticalBudget::default()).unwrap();
    let proof = reduce_to_openpbr(&program, &untrusted_policy()).unwrap();
    assert_eq!(
        proof.target(),
        &SingleOpenPbrSurface::Terminal { content_hash: 1 }
    );
    assert_eq!(
        proof.rules(),
        &[
            ReductionRule::SingleOpenPbrTerminal,
            ReductionRule::MixIdentity,
        ]
    );
    assert_eq!(
        proof.legacy_fast_path(),
        LegacyFastPath::ExistingTerminal { content_hash: 1 }
    );

    // Equal reduced targets also match when one side is an identity wrapper.
    let mut b = OpticalGraphBuilder::new();
    let a = terminal(&mut b, 1);
    let mask = b.coverage_mask(1.0).unwrap();
    let frozen = [mask.node_id()];
    let covered = b.coverage(a, mask).unwrap();
    let weight = b.scalar(0.3).unwrap();
    let root = b.mix(a, covered, weight).unwrap();
    let program = b.finish(root, OpticalBudget::default()).unwrap();
    let proof = reduce_to_openpbr(&program, &trusted_policy(&frozen)).unwrap();
    assert_eq!(
        proof.target(),
        &SingleOpenPbrSurface::Terminal { content_hash: 1 }
    );
    assert_eq!(
        proof.rules(),
        &[
            ReductionRule::SingleOpenPbrTerminal,
            ReductionRule::MixIdentity,
            ReductionRule::CoverageUnityMask,
        ]
    );
    assert_eq!(
        proof.legacy_fast_path(),
        LegacyFastPath::ExistingTerminal { content_hash: 1 }
    );
}

#[test]
fn mix_identity_requires_equal_runtime_weight_slots() {
    // Two distinct runtime weight slots with equal defaults are not the same
    // surface, so the mix is not an identity.
    let mut b = OpticalGraphBuilder::new();
    let a = terminal(&mut b, 1);
    let c = terminal(&mut b, 2);
    let w1 = b.scalar(0.5).unwrap();
    let w2 = b.scalar(0.5).unwrap();
    let w3 = b.scalar(0.3).unwrap();
    let left = b.parameter_blend(a, c, w1).unwrap();
    let right = b.parameter_blend(a, c, w2).unwrap();
    let root = b.mix(left, right, w3).unwrap();
    let root_id = root.node_id();
    let program = b.finish(root, OpticalBudget::default()).unwrap();
    let err = reduce_to_openpbr(&program, &trusted_policy(&[])).unwrap_err();
    assert_eq!(err.node(), root_id);
    assert_eq!(
        err.kind(),
        ReductionRejectionKind::ResponseMixIsNotParameterInterpolation
    );

    // Sharing the same runtime weight slot makes the two parameter surfaces
    // runtime-equal, so the mix reduces.
    let mut b = OpticalGraphBuilder::new();
    let a = terminal(&mut b, 1);
    let c = terminal(&mut b, 2);
    let w = b.scalar(0.5).unwrap();
    let w_other = b.scalar(0.3).unwrap();
    let left = b.parameter_blend(a, c, w).unwrap();
    let right = b.parameter_blend(a, c, w).unwrap();
    let root = b.mix(left, right, w_other).unwrap();
    let program = b.finish(root, OpticalBudget::default()).unwrap();
    let proof = reduce_to_openpbr(&program, &trusted_policy(&[])).unwrap();
    assert!(proof.rules().contains(&ReductionRule::MixIdentity));
    assert!(proof
        .rules()
        .contains(&ReductionRule::ParameterBlendParameterDomain));
    assert_eq!(
        proof.target(),
        &SingleOpenPbrSurface::ParameterBlend {
            a: Box::new(SingleOpenPbrSurface::Terminal { content_hash: 1 }),
            b: Box::new(SingleOpenPbrSurface::Terminal { content_hash: 2 }),
            weight: ParameterBlendWeight::Runtime {
                node: w.node_id(),
                default: 0.5,
            },
        }
    );
    assert_eq!(proof.legacy_fast_path(), LegacyFastPath::RuntimeWeight);
}

#[test]
fn coverage_is_reducible_only_with_frozen_unity_mask() {
    let mut b = OpticalGraphBuilder::new();
    let a = terminal(&mut b, 1);
    let mask = b.coverage_mask(1.0).unwrap();
    let frozen = [mask.node_id()];
    let root = b.coverage(a, mask).unwrap();
    let root_id = root.node_id();
    let program = b.finish(root, OpticalBudget::default()).unwrap();

    let proof = reduce_to_openpbr(&program, &trusted_policy(&frozen)).unwrap();
    assert_eq!(
        proof.target(),
        &SingleOpenPbrSurface::Terminal { content_hash: 1 }
    );
    assert_eq!(
        proof.rules(),
        &[
            ReductionRule::SingleOpenPbrTerminal,
            ReductionRule::CoverageUnityMask,
        ]
    );
    assert_eq!(
        proof.legacy_fast_path(),
        LegacyFastPath::ExistingTerminal { content_hash: 1 }
    );

    // The authored default one is not proven unless the mask is frozen.
    let err = reduce_to_openpbr(&program, &trusted_policy(&[])).unwrap_err();
    assert_eq!(err.node(), root_id);
    assert_eq!(
        err.kind(),
        ReductionRejectionKind::CoverageMaskRuntimeMutable
    );
    assert_eq!(
        err.code(),
        "openpbr_reduction.coverage_mask_runtime_mutable"
    );

    // A frozen non-unity mask changes coverage and cannot be dropped.
    let mut b = OpticalGraphBuilder::new();
    let a = terminal(&mut b, 1);
    let mask = b.coverage_mask(0.5).unwrap();
    let frozen = [mask.node_id()];
    let root = b.coverage(a, mask).unwrap();
    let root_id = root.node_id();
    let program = b.finish(root, OpticalBudget::default()).unwrap();
    let err = reduce_to_openpbr(&program, &trusted_policy(&frozen)).unwrap_err();
    assert_eq!(err.node(), root_id);
    assert_eq!(err.kind(), ReductionRejectionKind::CoverageMaskNotUnity);
    assert_eq!(err.code(), "openpbr_reduction.coverage_mask_not_unity");
}

#[test]
fn layer_and_non_openpbr_terminals_stay_layered() {
    let build_layer = |b: &mut OpticalGraphBuilder| {
        let top = terminal(b, 1);
        let bottom = terminal(b, 2);
        let interface = b.interface(1.0, 1.3).unwrap();
        let medium = b.medium([0.0; 3], 0.0).unwrap();
        b.layer(top, bottom, interface, medium).unwrap()
    };

    let mut b = OpticalGraphBuilder::new();
    let layer = build_layer(&mut b);
    let layer_id = layer.node_id();
    let program = b.finish(layer, OpticalBudget::default()).unwrap();
    let err = reduce_to_openpbr(&program, &trusted_policy(&[])).unwrap_err();
    assert_eq!(err.node(), layer_id);
    assert_eq!(
        err.kind(),
        ReductionRejectionKind::LayerRequiresOrderedTransport
    );
    assert_eq!(
        err.code(),
        "openpbr_reduction.layer_requires_ordered_transport"
    );

    // An identity Mix over a Layer cannot hide the Layer's transport.
    let mut b = OpticalGraphBuilder::new();
    let layer = build_layer(&mut b);
    let layer_id = layer.node_id();
    let weight = b.scalar(0.5).unwrap();
    let root = b.mix(layer, layer, weight).unwrap();
    let program = b.finish(root, OpticalBudget::default()).unwrap();
    let err = reduce_to_openpbr(&program, &trusted_policy(&[])).unwrap_err();
    assert_eq!(err.node(), layer_id);
    assert_eq!(
        err.kind(),
        ReductionRejectionKind::LayerRequiresOrderedTransport
    );

    // A terminal of another schema is not the configured OpenPBR Surface.
    let mut b = OpticalGraphBuilder::new();
    let foreign = b
        .surface_with_content_hash(ClosureSchemaId::new(9), 5)
        .unwrap();
    let program = b.finish(foreign, OpticalBudget::default()).unwrap();
    let err = reduce_to_openpbr(&program, &untrusted_policy()).unwrap_err();
    assert_eq!(err.node(), program.root());
    assert_eq!(
        err.kind(),
        ReductionRejectionKind::NonOpenPbrTerminal {
            schema: ClosureSchemaId::new(9)
        }
    );
    assert_eq!(err.code(), "openpbr_reduction.non_openpbr_terminal");
}

#[test]
fn interface_stack_with_distinct_ior_stays_layered() {
    // Two stacked interfaces with different indices of refraction are an
    // ordered transport program even when no medium absorbs.
    let mut b = OpticalGraphBuilder::new();
    let top = terminal(&mut b, 1);
    let bottom = terminal(&mut b, 2);
    let lower_interface = b.interface(1.0, 1.3).unwrap();
    let lower_medium = b.medium([0.0; 3], 0.0).unwrap();
    let lower = b.layer(top, bottom, lower_interface, lower_medium).unwrap();
    let cover = terminal(&mut b, 3);
    let upper_interface = b.interface(1.3, 1.5).unwrap();
    let upper_medium = b.medium([0.0; 3], 0.0).unwrap();
    let root = b
        .layer(cover, lower, upper_interface, upper_medium)
        .unwrap();
    let root_id = root.node_id();
    let program = b.finish(root, OpticalBudget::default()).unwrap();
    let err = reduce_to_openpbr(&program, &trusted_policy(&[])).unwrap_err();
    assert_eq!(err.node(), root_id);
    assert_eq!(
        err.kind(),
        ReductionRejectionKind::LayerRequiresOrderedTransport
    );
    assert_eq!(
        err.code(),
        "openpbr_reduction.layer_requires_ordered_transport"
    );

    // Even a matching index on both sides does not make a Layer one interface:
    // the Layer still combines two independent surface responses.
    let mut b = OpticalGraphBuilder::new();
    let top = terminal(&mut b, 1);
    let bottom = terminal(&mut b, 2);
    let interface = b.interface(1.3, 1.3).unwrap();
    let medium = b.medium([0.0; 3], 0.0).unwrap();
    let root = b.layer(top, bottom, interface, medium).unwrap();
    let root_id = root.node_id();
    let program = b.finish(root, OpticalBudget::default()).unwrap();
    let err = reduce_to_openpbr(&program, &trusted_policy(&[])).unwrap_err();
    assert_eq!(err.node(), root_id);
    assert_eq!(
        err.kind(),
        ReductionRejectionKind::LayerRequiresOrderedTransport
    );
}

#[test]
fn parameter_blend_proof_is_deterministic_across_source_layouts() {
    // Frozen blend: the weight node id differs, yet the proof is identical.
    let mut b1 = OpticalGraphBuilder::new();
    let w1 = b1.scalar(0.25).unwrap();
    let a1 = terminal(&mut b1, 1);
    let c1 = terminal(&mut b1, 2);
    let root1 = b1.parameter_blend(a1, c1, w1).unwrap();
    let p1 = b1.finish(root1, OpticalBudget::default()).unwrap();
    let frozen1 = [w1.node_id()];
    let proof1 = reduce_to_openpbr(&p1, &trusted_policy(&frozen1)).unwrap();

    let mut b2 = OpticalGraphBuilder::new();
    let a2 = terminal(&mut b2, 1);
    let c2 = terminal(&mut b2, 2);
    let w2 = b2.scalar(0.25).unwrap();
    let root2 = b2.parameter_blend(a2, c2, w2).unwrap();
    let p2 = b2.finish(root2, OpticalBudget::default()).unwrap();
    let frozen2 = [w2.node_id()];
    let proof2 = reduce_to_openpbr(&p2, &trusted_policy(&frozen2)).unwrap();
    assert_ne!(w1.node_id(), w2.node_id());
    assert_eq!(proof1.hash(), proof2.hash());
    assert_eq!(proof1.target(), proof2.target());
    assert_eq!(proof1.rules(), proof2.rules());

    // Runtime blend: source slot ids differ, so targets differ for binding, but
    // the semantic proof hash still ignores diagnostic node ids.
    let mut b1 = OpticalGraphBuilder::new();
    let w1 = b1.scalar(0.25).unwrap();
    let a1 = terminal(&mut b1, 1);
    let c1 = terminal(&mut b1, 2);
    let root1 = b1.parameter_blend(a1, c1, w1).unwrap();
    let p1 = b1.finish(root1, OpticalBudget::default()).unwrap();
    let proof1 = reduce_to_openpbr(&p1, &trusted_policy(&[])).unwrap();

    let mut b2 = OpticalGraphBuilder::new();
    let a2 = terminal(&mut b2, 1);
    let c2 = terminal(&mut b2, 2);
    let w2 = b2.scalar(0.25).unwrap();
    let root2 = b2.parameter_blend(a2, c2, w2).unwrap();
    let p2 = b2.finish(root2, OpticalBudget::default()).unwrap();
    let proof2 = reduce_to_openpbr(&p2, &trusted_policy(&[])).unwrap();
    assert_ne!(w1.node_id(), w2.node_id());
    assert_eq!(proof1.hash(), proof2.hash());
    assert_eq!(proof1.rules(), proof2.rules());
    assert_ne!(proof1.target(), proof2.target());
}

#[test]
fn proof_hash_covers_terminal_content_and_rules() {
    let policy = untrusted_policy();
    let first = reduce_to_openpbr(&direct_program(42), &policy).unwrap();
    let second = reduce_to_openpbr(&direct_program(43), &policy).unwrap();
    assert_ne!(first.hash(), second.hash());

    // The same terminal reached through an identity rule has a different proof
    // because the rule set is part of the proof.
    let mut b = OpticalGraphBuilder::new();
    let a = terminal(&mut b, 42);
    let weight = b.scalar(0.3).unwrap();
    let root = b.mix(a, a, weight).unwrap();
    let program = b.finish(root, OpticalBudget::default()).unwrap();
    let identity = reduce_to_openpbr(&program, &policy).unwrap();
    assert_eq!(first.target(), identity.target());
    assert_ne!(first.hash(), identity.hash());

    // The configured OpenPBR schema identity is part of the proof.
    let mut foreign_builder = OpticalGraphBuilder::new();
    let foreign = foreign_builder
        .surface_with_content_hash(ClosureSchemaId::new(8), 42)
        .unwrap();
    let foreign_program = foreign_builder
        .finish(foreign, OpticalBudget::default())
        .unwrap();
    let foreign_proof = reduce_to_openpbr(
        &foreign_program,
        &ReductionPolicy::new(ClosureSchemaId::new(8)),
    )
    .unwrap();
    assert_ne!(first.hash(), foreign_proof.hash());
}
