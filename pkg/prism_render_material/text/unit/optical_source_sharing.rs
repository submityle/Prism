//! Exact authored admission remains independent of shared executable identity.

use super::*;
use crate::{
    directional_codegen::compile_bound_directional_response_body,
    directional_parameters::DirectionalParameterLayout, ClosureSchemaId, OpticalGraphBuilder,
};

fn program(value: f32, content: u64) -> OpticalProgram {
    let mut b = OpticalGraphBuilder::new();
    let top = b
        .surface_with_content_hash(ClosureSchemaId::new(7), content)
        .unwrap();
    let bottom = b
        .surface_with_content_hash(ClosureSchemaId::new(7), content + 1)
        .unwrap();
    let interface = b.interface(1.0, 1.0 + value).unwrap();
    let medium = b.medium([value; 3], value).unwrap();
    let root = b.layer(top, bottom, interface, medium).unwrap();
    b.finish(root, Default::default()).unwrap()
}

fn body(p: &OpticalProgram) -> String {
    compile_bound_directional_response_body(p, &DirectionalParameterLayout::compile(p).unwrap())
        .unwrap()
}

#[test]
fn sharing_and_publication_compare_both_response_and_coverage_bytes() {
    let a = program(0.2, 10);
    let b = program(0.8, 20);
    let c = program(0.4, 30);
    let source = body(&a);
    let coverage = crate::directional_codegen::compile_bound_directional_coverage_body(
        &a, &DirectionalParameterLayout::compile(&a).unwrap(),
    ).unwrap();
    let mut tables = MaterialExecutionTables::builtin();
    let ia = tables.register_optical_program_with_sources(a.clone(), source.clone(), Some(coverage.clone())).unwrap();
    let old = tables.clone();
    let before = tables.registered_response_wgsl();
    let ib = tables.register_optical_program_with_sources(b, source.clone(), Some(coverage.clone())).unwrap();
    assert_eq!(tables.optical_source_owner(ib), Some(ia));
    assert_eq!(tables.registered_response_wgsl(), before);
    assert!(Arc::ptr_eq(tables.optical_coverage_sources[ia.get() as usize].as_ref().unwrap(), tables.optical_coverage_sources[ib.get() as usize].as_ref().unwrap()));
    let changed = coverage.clone() + "\n";
    let ic = tables.register_optical_program_with_sources(c, source.clone(), Some(changed.clone())).unwrap();
    assert_eq!(tables.optical_source_owner(ic), Some(ic));
    assert_eq!(tables.optical_executables(), 2, "a response digest cannot merge different coverage code");
    assert_ne!(tables.registered_response_wgsl(), before);
    assert_eq!(old.registered_response_wgsl(), before);
    let stable = tables.clone();
    assert!(tables.register_optical_program_with_sources(a.clone(), source.clone(), Some(changed)).is_err());
    assert!(tables.register_optical_program_with_sources(a, source, None).is_err());
    assert!(tables.same_publication(&stable));
    assert_eq!(tables.optical_coverage_source(ia), Some(coverage.as_str()));
}

#[test]
fn missing_and_rejected_coverage_are_never_replaced_by_a_response_body() {
    let a = program(0.2, 10);
    let b = program(0.8, 20);
    let mut tables = MaterialExecutionTables::builtin();
    let ia = tables.register_optical_program_with_sources(a.clone(), body(&a), None).unwrap();
    let before = tables.clone();
    assert!(tables.optical_coverage_source(ia).is_none());
    let linked = tables.registered_response_wgsl();
    let dispatcher = linked.split("fn prism_native_optical_coverage(").nth(1).unwrap();
    assert!(!dispatcher.contains("case 0u"));
    assert!(!dispatcher.contains("prism_native_optical_p"));
    assert!(tables.register_optical_program_with_sources(b.clone(), body(&b), Some(String::new())).is_err());
    assert!(tables.same_publication(&before));
    assert_eq!(tables.optical_programs.len(), 1);
}

fn plan(tables: &mut MaterialExecutionTables, optical: OpticalProgramIndex) -> PlanIndex {
    let source = ShadingPlan::single_builtin(BuiltinProgram::Lit);
    let left = tables
        .binding_for_plan(&source)
        .unwrap()
        .response_program_index;
    tables
        .register_plan_with_optical_program(
            source,
            left,
            None,
            ExecutionFamily::FusedBuiltin,
            ChannelMask::default(),
            Some(optical),
        )
        .unwrap()
}

/// Appending different authored defaults may grow descriptor data but cannot
/// add source cases, source copies, or change the native/GI pipeline cache key.
#[test]
fn equivalent_runtime_programs_share_code_without_aliasing_authored_identity() {
    let a = program(0.2, 10);
    let b = program(0.8, 20);
    let source = body(&a);
    assert_ne!(a, b);
    assert_eq!(source, body(&b));
    let mut tables = MaterialExecutionTables::builtin();
    let ia = tables
        .register_optical_program_with_sources(a.clone(), source.clone(), None)
        .unwrap();
    let pa = plan(&mut tables, ia);
    let old = tables.clone();
    let before = tables.registered_response_wgsl();
    let ib = tables
        .register_optical_program_with_sources(b.clone(), source, None)
        .unwrap();
    let pb = plan(&mut tables, ib);
    assert_ne!(ia, ib);
    assert_eq!(tables.optical_executables(), 1);
    assert_eq!(tables.optical_source_owner(ib), Some(ia));
    assert_eq!(before, tables.registered_response_wgsl());
    assert_eq!(old.registered_response_wgsl(), before);
    assert!(old.optical_response_source(ib).is_none());
    assert!(Arc::ptr_eq(
        tables.optical_response_sources[ia.get() as usize]
            .as_ref()
            .unwrap(),
        tables.optical_response_sources[ib.get() as usize]
            .as_ref()
            .unwrap()
    ));
    let rows = tables.gpu_plan_rows();
    assert_eq!(rows[pa.get() as usize][7], ia.get());
    assert_eq!(rows[pb.get() as usize][7], ia.get());
    assert_eq!(tables.gpu_optical_program_rows().len(), 2);
    assert_eq!(tables.plan_optical_program(pa).unwrap(), Some(ia));
    assert_eq!(tables.plan_optical_program(pb).unwrap(), Some(ib));
    let source = ShadingPlan::single_builtin(BuiltinProgram::Lit);
    assert_eq!(
        tables
            .binding_for_plan_and_optical_program(&source, Some(&b))
            .unwrap()
            .shading_plan_index,
        pb
    );
    assert!(tables
        .binding_for_plan_and_optical_program(&source, Some(&program(0.4, 30)))
        .is_none());
}

/// Publishing an earlier CPU-only identity must reuse the existing owner,
/// rather than renaming a live function to the smaller descriptor index.
#[test]
fn filling_a_reserved_identity_keeps_the_published_source_owner_stable() {
    let a = program(0.2, 10);
    let b = program(0.8, 20);
    let mut tables = MaterialExecutionTables::builtin();
    let pending = tables.register_optical_program(a.clone()).unwrap();
    assert_eq!(tables.optical_source_owner(pending), None);
    assert_eq!(tables.optical_executables(), 0);
    let owner = tables
        .register_optical_program_with_sources(b.clone(), body(&b), None)
        .unwrap();
    let before = tables.registered_response_wgsl();
    let published = tables
        .register_optical_program_with_sources(a.clone(), body(&a), None)
        .unwrap();
    assert_eq!(published, pending);
    assert_eq!(tables.optical_source_owner(pending), Some(owner));
    assert_eq!(before, tables.registered_response_wgsl());
    let p = plan(&mut tables, pending);
    assert_eq!(tables.gpu_plan_rows()[p.get() as usize][7], owner.get());
}

/// Source conflicts preserve the catalog. Distinct source bytes never merge
/// merely because their graphs or layout hashes happen to match.
#[test]
fn conflicting_and_distinct_sources_cannot_replace_an_existing_executable() {
    let a = program(0.2, 10);
    let b = program(0.8, 20);
    let source = body(&a);
    let mut tables = MaterialExecutionTables::builtin();
    let owner = tables
        .register_optical_program_with_sources(a.clone(), source.clone(), None)
        .unwrap();
    let before = tables.registered_response_wgsl();
    assert!(tables
        .register_optical_program_with_sources(a.clone(), source.clone() + "\n", None)
        .is_err());
    assert_eq!(tables.registered_response_wgsl(), before);
    assert_eq!(tables.optical_executables(), 1);
    assert_eq!(
        tables
            .register_optical_program_with_sources(a, source.clone(), None)
            .unwrap(),
        owner
    );
    let other = tables
        .register_optical_program_with_sources(b, source + "\n", None)
        .unwrap();
    assert_eq!(tables.optical_executables(), 2);
    assert_eq!(tables.optical_source_owner(other), Some(other));
    assert_ne!(tables.registered_response_wgsl(), before);
}

/// A matching digest is only a lookup hint. Inject a collision bucket to
/// prove byte-different code cannot acquire another function's descriptor.
#[test]
fn digest_collision_cannot_merge_distinct_optical_code() {
    let a = program(0.2, 10);
    let b = program(0.8, 20);
    let source_a = body(&a);
    let source_b = source_a.clone() + "\n";
    let mut tables = MaterialExecutionTables::builtin();
    let ia = tables
        .register_optical_program_with_sources(a, source_a, None)
        .unwrap();
    tables
        .optical_source_digest_index
        .entry(ArtifactDigest::from_bytes(source_b.as_bytes()))
        .or_default()
        .push(ia);
    let ib = tables
        .register_optical_program_with_sources(b, source_b.clone(), None)
        .unwrap();
    assert_ne!(ia, ib);
    assert_eq!(tables.optical_source_owner(ib), Some(ib));
    assert_eq!(tables.optical_response_source(ib), Some(source_b.as_str()));
    assert_eq!(tables.optical_executables(), 2);
}
