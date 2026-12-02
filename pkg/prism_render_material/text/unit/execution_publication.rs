use super::*;
use crate::{ClosureSchemaId, OpticalGraphBuilder, OpticalTerminalPayload};

fn program(hash: u64) -> OpticalProgram {
    let mut builder = OpticalGraphBuilder::new();
    let root = builder
        .surface_with_content_hash(ClosureSchemaId::new(7), hash)
        .unwrap();
    builder.finish(root, Default::default()).unwrap()
}

#[test]
fn clones_share_receipts_but_mutations_and_independent_catalogs_do_not() {
    let original = MaterialExecutionTables::builtin();
    assert!(original.same_publication(&original.clone()));
    assert!(!original.same_publication(&MaterialExecutionTables::builtin()));
    let mut edited = original.clone();
    let p = program(1);
    let index = edited.register_optical_program(p.clone()).unwrap();
    assert!(!original.same_publication(&edited));
    let before_source = edited.clone();
    let index2 = edited
        .register_optical_program_with_resolver(p.clone(), &|_, _| {
            OpticalTerminalPayload::new([0.2; 3], [0.5; 3]).ok()
        })
        .unwrap();
    assert_eq!(index, index2);
    assert!(
        !before_source.same_publication(&edited),
        "installing a source changes the publication"
    );
    let compiled = edited.clone();
    assert_eq!(edited.register_optical_program(p.clone()).unwrap(), index);
    assert!(compiled.same_publication(&edited));
    edited
        .register_optical_program_with_sources(
            p.clone(),
            compiled.optical_response_source(index).unwrap().into(),
            compiled.optical_coverage_source(index).map(String::from),
        )
        .unwrap();
    assert!(
        compiled.same_publication(&edited),
        "an exact re-registration is data-quiet"
    );
    assert!(edited
        .register_optical_program_with_sources(p, String::new(), None)
        .is_err());
    assert!(
        compiled.same_publication(&edited),
        "rejection cannot manufacture a new publication"
    );

    let plan = ShadingPlan::single_builtin(BuiltinProgram::Unlit);
    let base = edited.binding_for_plan(&plan).unwrap();
    edited
        .register_plan_with_optical_program(
            plan.clone(),
            base.response_program_index,
            None,
            ExecutionFamily::SplitResponse,
            ChannelMask::default(),
            Some(index),
        )
        .unwrap();
    assert!(!compiled.same_publication(&edited));
    let bound = edited.clone();
    assert!(edited
        .register_plan_with_optical_program(
            plan,
            base.response_program_index,
            None,
            ExecutionFamily::SplitResponse,
            ChannelMask::default(),
            Some(index)
        )
        .is_err());
    assert!(bound.same_publication(&edited));
    assert_eq!(
        original.optical_programs.len(),
        0,
        "editing a clone cannot mutate its owner"
    );
}
