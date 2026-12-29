//! Source-level regression gates for the Render Fabric migration.
//!
//! The old water/volume frontend and service-set type names were removed in a
//! prior migration slice. This test keeps them from reappearing as a second
//! authority while the remaining compatibility entry points are retired under
//! their own behavior gates.
//!
//! Boundary definition after the removal of `pkg/prism_render_scene`:
//!
//! - Current owners of the render frontend, which must never grow a second
//!   authority: `prism_render_architecture` (`src/water`, `src/volumetric`,
//!   `src/particle`, `src/render_fabric`), `prism_render_app` (native host
//!   lowering), `prism_render_runtime` (RHI-backed spine) and `prism_scene`
//!   (scene authority).
//! - The frozen `tests/fixtures/legacy_shading_sources/` tree: it is the only
//!   surviving copy of the removed crate's declaration tables and must stay
//!   symbol-clean, otherwise the oracle would silently drift.
//! - This crate's own tests, which are a second authority source.
//!
//! `crates/` is explicitly excluded from the workspace and is never production,
//! so it is not scanned. The legacy crate itself is no longer a workspace
//! member and is not scanned either; only its frozen fixture survives.

use std::fs;
use std::path::{Path, PathBuf};

const FORBIDDEN_SYMBOLS: &[&str] = &[
    "SharedBaseServices",
    "ShadingFrontend",
    "LightingServiceCaps",
    "LightingServices",
    "PARTICLE_LIGHTING_SERVICES",
    "bound_base",
    "shared_base",
];

fn visit_sources(path: &Path, files: &mut Vec<PathBuf>) {
    let metadata = fs::metadata(path).unwrap_or_else(|error| {
        panic!(
            "Render Fabric legacy gate cannot inspect {}: {error}",
            path.display()
        )
    });
    if metadata.is_file() {
        if matches!(
            path.extension().and_then(|extension| extension.to_str()),
            Some("rs" | "wesl")
        ) {
            files.push(path.to_path_buf());
        }
        return;
    }
    for entry in fs::read_dir(path).unwrap_or_else(|error| {
        panic!(
            "Render Fabric legacy gate cannot read {}: {error}",
            path.display()
        )
    }) {
        let entry = entry.expect("Render Fabric legacy gate directory entry");
        visit_sources(&entry.path(), files);
    }
}

fn contains_identifier(source: &str, wanted: &str) -> bool {
    source
        .split(|character: char| !(character.is_ascii_alphanumeric() || character == '_'))
        .any(|identifier| identifier == wanted)
}

#[test]
fn removed_render_fabric_authorities_stay_absent() {
    let architecture = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace = architecture
        .parent()
        .and_then(Path::parent)
        .expect("architecture crate must live under the repository pkg directory")
        .to_path_buf();
    let roots = [
        architecture.join("src/water"),
        architecture.join("src/volumetric"),
        architecture.join("src/particle"),
        architecture.join("src/render_fabric"),
        architecture.join("tests"),
        architecture.join("tests/fixtures/legacy_shading_sources"),
        workspace.join("pkg/prism_render_app/src"),
        workspace.join("pkg/prism_render_runtime/src"),
        workspace.join("pkg/prism_scene/src"),
    ];
    let mut files = Vec::new();
    for root in roots {
        visit_sources(&root, &mut files);
    }
    // `tests/fixtures/legacy_shading_sources` is already reachable from
    // `tests`; keep the explicit root for documentation and deduplicate so a
    // symbol cannot be reported twice for the same file.
    files.sort();
    files.dedup();

    for file in files {
        // The gate necessarily contains the forbidden spellings in its own
        // test data.  Exclude only this file; all production and other test
        // sources remain covered by the repository audit.
        if file.ends_with("render_fabric_legacy_gate.rs") {
            continue;
        }
        let source = fs::read_to_string(&file).unwrap_or_else(|error| {
            panic!(
                "Render Fabric legacy gate cannot read {}: {error}",
                file.display()
            )
        });
        for symbol in FORBIDDEN_SYMBOLS {
            assert!(
                !contains_identifier(&source, symbol),
                "removed Render Fabric symbol {symbol:?} reappeared in {}",
                file.display()
            );
        }
    }
}
