//! Strict audit for the 31-pass SceneFabric full-frame claim.
//!
//! The graph and shading execution ledger are production code, but they are
//! not evidence that one SceneFabric frame imported, recorded, submitted and
//! completed all 31 passes.  This test intentionally audits production source
//! only (never fixtures or contract tables) and exposes an opt-in strict gate
//! for the missing end-to-end proof.

use std::fs;
use std::path::{Path, PathBuf};

const FIXED_PASSES: &[&str] = &[
    "visibility_raster",
    "material_classification_count",
    "material_classification_prefix",
    "material_classification_scatter",
    "texel_space_shade_cache",
    "shading_resolve",
    "water_surface_raster",
    "response_composition",
];

const POST_PASSES: &[&str] = &[
    "post_exposure",
    "post_bloom",
    "post_dof",
    "post_motion_blur",
    "post_ssr",
    "post_spec_denoise",
    "post_ssgi",
    "post_taa",
    "post_posterize",
    "post_outline",
    "post_hatching",
    "post_halftone",
    "post_kuwahara",
    "post_color_grade",
    "post_chromatic_aberration",
    "post_vignette",
    "post_film_grain",
    "post_cas",
    "post_gamut_map",
    "post_ordered_dither",
    "post_lens_flare",
    "post_tonemap",
    "post_upscale",
];

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn read(path: impl AsRef<Path>) -> String {
    let path = path.as_ref();
    fs::read_to_string(path).unwrap_or_else(|error| {
        panic!(
            "SceneFabric full-frame audit cannot read {}: {error}",
            path.display()
        )
    })
}

fn production_sources(root: &Path, output: &mut Vec<(PathBuf, String)>) {
    let entries = fs::read_dir(root).unwrap_or_else(|error| {
        panic!(
            "SceneFabric full-frame audit cannot read {}: {error}",
            root.display()
        )
    });
    for entry in entries {
        let path = entry
            .expect("SceneFabric full-frame audit directory entry")
            .path();
        if path.is_dir() {
            production_sources(&path, output);
        } else if path.extension().and_then(|extension| extension.to_str()) == Some("rs") {
            let file_name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default();
            let is_test_source = path
                .components()
                .any(|component| component.as_os_str() == "tests")
                || file_name.contains("test");
            if !is_test_source {
                // The source root is deliberately passed as `src`; test
                // fixtures and test-only modules are excluded explicitly.
                output.push((path.clone(), read(path)));
            }
        }
    }
}

fn strict_full_frame() -> bool {
    matches!(
        std::env::var("PRISM_REQUIRE_SCENEFABRIC_FULL_FRAME").as_deref(),
        Ok("1")
    )
}

fn has_recording_seam(source: &str) -> bool {
    [
        "SceneFabricPass",
        "RuntimePassBinding",
        "RuntimeFeatureGraph",
        "record_into(",
        "add_command_buffer(",
        "queue().encode(",
    ]
    .iter()
    .any(|marker| source.contains(marker))
}

fn has_import_seam(source: &str) -> bool {
    [
        "RuntimeImport",
        "ImportedBuffer",
        "import_buffer(",
        "import_texture(",
        "prepare_runtime(",
    ]
    .iter()
    .any(|marker| source.contains(marker))
}

fn has_submission_seam(source: &str) -> bool {
    ["add_command_buffer(", "queue().encode(", "submit("]
        .iter()
        .any(|marker| source.contains(marker))
}

fn has_completion_seam(source: &str) -> bool {
    [
        "on_submitted_work_done",
        "track_host(",
        "mark_host_submitted(",
        "wait_for_completion(",
    ]
    .iter()
    .any(|marker| source.contains(marker))
}

#[test]
fn production_graph_inventory_is_exactly_31_passes() {
    let root = workspace_root();
    let graph = read(root.join("pkg/prism_render_scene/src/shading/graph.rs"));
    let composition = read(root.join("pkg/prism_render_scene/src/shading/composition.rs"));
    let post = read(root.join("pkg/prism_render_scene/src/shading/post_graph.rs"));

    for pass in FIXED_PASSES {
        assert!(
            graph.contains(pass) || composition.contains(pass),
            "fixed production graph lost pass {pass}"
        );
    }
    for pass in POST_PASSES {
        assert!(
            post.contains(pass),
            "post production graph lost pass {pass}"
        );
    }
    assert_eq!(FIXED_PASSES.len() + POST_PASSES.len(), 31);
}

#[test]
fn scene_fabric_full_frame_requires_real_production_entrypoint() {
    let root = workspace_root();
    let mut sources = Vec::new();
    production_sources(&root.join("pkg/prism_render_scene/src"), &mut sources);

    let all_passes = FIXED_PASSES
        .iter()
        .chain(POST_PASSES.iter())
        .copied()
        .collect::<Vec<_>>();
    let recorder_sources = sources
        .iter()
        .filter(|(_, source)| has_recording_seam(source))
        .collect::<Vec<_>>();
    let production_entrypoint_sources = recorder_sources
        .iter()
        .filter(|(_, source)| {
            has_import_seam(source) && has_submission_seam(source) && has_completion_seam(source)
        })
        .collect::<Vec<_>>();
    let max_pass_coverage = recorder_sources
        .iter()
        .map(|(_, source)| {
            all_passes
                .iter()
                .filter(|pass| source.contains(**pass))
                .count()
        })
        .max()
        .unwrap_or(0);
    let covered_by_one_source = production_entrypoint_sources
        .iter()
        .any(|(_, source)| all_passes.iter().all(|pass| source.contains(*pass)));

    eprintln!(
        "PRISM_SCENEFABRIC_FULL_FRAME status={} graph_passes=31 max_recorder_source_coverage={} unified_entrypoint={} recorder_sources={} production_entrypoint_sources={}",
        if covered_by_one_source { "CANDIDATE" } else { "UNVERIFIED" },
        max_pass_coverage,
        covered_by_one_source,
        recorder_sources.len(),
        production_entrypoint_sources.len(),
    );

    if strict_full_frame() {
        assert!(
            covered_by_one_source,
            "PRISM_REQUIRE_SCENEFABRIC_FULL_FRAME=1 requires one production SceneFabric entrypoint covering all 31 pass declarations and showing import, record, submit and completion seams; a schedule/contract ledger alone is insufficient"
        );
    } else {
        assert!(
            !covered_by_one_source,
            "full-frame evidence unexpectedly appeared; rerun with PRISM_REQUIRE_SCENEFABRIC_FULL_FRAME=1 to promote it"
        );
    }
}
