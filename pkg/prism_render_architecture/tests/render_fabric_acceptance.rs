//! Test-side acceptance ledger for the Render Fabric contract.
//!
//! This target deliberately separates three facts that are easy to conflate:
//! the 32 named contracts exist, their current source/test evidence is
//! discoverable, and the contracts are actually wired through a production
//! scene frame.  A `contract` row is not a claim that the production renderer
//! has consumed the path; `partial` is intentionally used for the water gate.

use prism_render_architecture::backend::capability::CapabilitySet;
use prism_render_architecture::render_fabric::{
    builtin_catalog, builtin_roots, builtin_service_ids, FeatureSelection, RenderQualityTier,
    CUSTOM_FEATURE_ID, DECAL_FEATURE_ID, HAIR_FEATURE_ID, LIT_FEATURE_ID, NPR_FEATURE_ID,
    PARTICLE_FEATURE_ID, SURFACE_FEATURE_ID, VOLUME_FEATURE_ID, VOLUME_SERVICE_IDS,
    WATER_FEATURE_ID,
};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

const GATE_FIXTURE: &str = include_str!("fixtures/render_fabric_gate_matrix.tsv");

#[derive(Debug)]
struct GateRow<'a> {
    id: u32,
    name: &'a str,
    paths: &'a str,
    anchor: &'a str,
    state: &'a str,
    scope: &'a str,
}

fn rows() -> Vec<GateRow<'static>> {
    GATE_FIXTURE
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let fields: Vec<_> = line.split('|').collect();
            assert_eq!(fields.len(), 6, "malformed Render Fabric gate row: {line}");
            GateRow {
                id: fields[0].parse().expect("numeric gate id"),
                name: fields[1],
                paths: fields[2],
                anchor: fields[3],
                state: fields[4],
                scope: fields[5],
            }
        })
        .collect()
}

fn workspace_path(relative_to_package: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative_to_package)
}

#[test]
fn render_fabric_gate_ledger_has_exactly_32_unique_rows_and_live_evidence() {
    let rows = rows();
    assert_eq!(
        rows.len(),
        32,
        "the acceptance ledger must cover all 32 gates"
    );
    let ids: BTreeSet<_> = rows.iter().map(|row| row.id).collect();
    assert_eq!(ids, (1..=32).collect());
    let names: BTreeSet<_> = rows.iter().map(|row| row.name).collect();
    assert_eq!(names.len(), rows.len(), "gate names must be unique");

    let overview = fs::read_to_string(workspace_path(
        "../../docs/refactoring-dev/05-render-fabric_refactor_zh.md",
    ))
    .expect("Render Fabric document is readable");
    for row in rows {
        assert!(
            overview.contains(row.name),
            "gate {} ({}) is missing from the Render Fabric document",
            row.id,
            row.name
        );
        assert!(
            matches!(row.state, "contract" | "partial" | "unverified"),
            "gate {} has an unknown evidence state {:?}",
            row.id,
            row.state
        );
        assert!(
            !row.scope.is_empty(),
            "gate {} must state its evidence scope",
            row.id
        );
        for relative in row.paths.split(';') {
            let path = workspace_path(relative);
            let source = fs::read_to_string(&path).unwrap_or_else(|error| {
                panic!(
                    "gate {} evidence {} is unreadable: {error}",
                    row.id,
                    path.display()
                )
            });
            assert!(
                source.contains(row.anchor),
                "gate {} evidence {} no longer contains anchor {:?}",
                row.id,
                path.display(),
                row.anchor
            );
        }
        eprintln!(
            "PRISM_RENDER_FABRIC_GATE id={} name={} state={} scope={}",
            row.id, row.name, row.state, row.scope
        );
    }
}

#[test]
fn builtin_fanout_resolves_every_domain_response_root_and_package_identity() {
    let catalog = builtin_catalog().expect("built-in catalog must validate");
    let roots = builtin_roots(&catalog).expect("built-in roots must be frozen");
    assert_eq!(
        roots.subsystems(),
        &[
            WATER_FEATURE_ID,
            VOLUME_FEATURE_ID,
            PARTICLE_FEATURE_ID,
            HAIR_FEATURE_ID,
            DECAL_FEATURE_ID,
            SURFACE_FEATURE_ID
        ]
    );
    assert_eq!(
        roots.responses(),
        &[LIT_FEATURE_ID, NPR_FEATURE_ID, CUSTOM_FEATURE_ID]
    );

    let selection = FeatureSelection::resolve(
        &catalog,
        &roots,
        CapabilitySet::WEBGPU_BASELINE,
        RenderQualityTier::Low,
    )
    .expect("the complete built-in fanout must resolve");

    let expected_roots = [
        WATER_FEATURE_ID,
        VOLUME_FEATURE_ID,
        PARTICLE_FEATURE_ID,
        HAIR_FEATURE_ID,
        DECAL_FEATURE_ID,
        SURFACE_FEATURE_ID,
        LIT_FEATURE_ID,
        NPR_FEATURE_ID,
        CUSTOM_FEATURE_ID,
    ];
    for root in expected_roots {
        assert!(
            selection.feature(root).is_some(),
            "root {root:?} was not selected"
        );
    }
    for service in builtin_service_ids()
        .iter()
        .copied()
        .chain(VOLUME_SERVICE_IDS.iter().copied())
    {
        assert!(
            selection.provider(service).is_some(),
            "service {service:?} has no selected provider"
        );
        assert!(
            selection.service_resources(service).is_some(),
            "service {service:?} has no output interface"
        );
    }

    let mut selected = 0;
    for feature in selection.selected() {
        let binding = feature
            .bind_builtin_shader_package()
            .unwrap_or_else(|error| {
                panic!(
                    "selected {:?} has no valid package binding: {error}",
                    feature.feature_id()
                )
            });
        assert_eq!(binding.feature_id(), feature.feature_id());
        assert_eq!(binding.variant_id(), feature.variant_id());
        assert_eq!(binding.pass_descriptors().len(), feature.passes().len());
        selected += 1;
    }
    assert_eq!(
        selected,
        catalog.features().count(),
        "every catalog feature must be selected by the frozen built-in fanout"
    );
    assert!(
        catalog.resources().count() >= 15,
        "all domain resource declarations must remain in the catalog"
    );
}

#[test]
fn gate_ledger_does_not_mislabel_partial_water_evidence_as_complete() {
    let row = rows()
        .into_iter()
        .find(|row| row.id == 23)
        .expect("water gate row");
    assert_eq!(row.state, "partial");
    assert!(row.scope.contains("not deletion-time history"));
    assert!(row.scope.contains("full Scene/Fabric/TAA parity"));
}
