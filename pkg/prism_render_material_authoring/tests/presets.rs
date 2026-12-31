//! Integration tests for the AAA material preset library.
//!
//! The presets are only useful if they provably exercise the layered machinery
//! they were written against, so every test here asserts against the *lowered*
//! optical program or against measured physics, never against the authoring
//! table alone.

use prism_render_material::spectral::FilmSpectrum;
use prism_render_material::{film_reflectance, ClosureSchemaId, ThinFilm};
use prism_render_material_authoring::{
    check_layer_stack, check_preset_manifest, parse_preset_manifest, preset_from_tag,
    preset_manifest, preset_profile, LayerParameter, LayerParameterValue, LayerSpec, LayerStack,
    LayerStackError, LayerStackWorkbench, MaterialPreset, PresetError, PresetInvariant,
    PresetManifestError, PresetOverrides, SurfaceIdentity, PRESET_MANIFEST_MAGIC,
    PRESET_MANIFEST_VERSION,
};

/// Boundary of the fixed bound-response body budget (`MAX_RESPONSE_BODY_BYTES`).
const RESPONSE_BUDGET_BYTES: usize = 64 * 1024;

/// One preset's expected capability profile, counted on the lowered program.
struct Expectation {
    /// Preset under test.
    preset: MaterialPreset,
    /// Authored layers, including the far-interface marker.
    layers: usize,
    /// Interfaces carrying a thin film.
    films: usize,
    /// Interfaces carrying a two-scale glint lobe.
    glints: usize,
    /// Interfaces carrying a non-isotropic GGX frame.
    anisotropies: usize,
    /// Interfaces carrying a non-zero geometric normal variance.
    normal_variances: usize,
    /// Declared film evaluation mode.
    film_spectrum: FilmSpectrum,
    /// Whether a non-vacuum exterior medium is declared.
    exterior: bool,
}

/// The capability table every preset must reproduce after lowering.
///
/// These numbers are the point of the library: `automotive_paint` proves the
/// clearcoat film and the metallic-flake glint both survive lowering,
/// `brushed_metal` proves the anisotropic frame does, and `frosted_glass`
/// proves a non-vacuum exterior plus volumetric absorption does.
fn expectations() -> Vec<Expectation> {
    vec![
        Expectation {
            preset: MaterialPreset::AutomotivePaint,
            layers: 4,
            films: 2,
            glints: 1,
            anisotropies: 0,
            normal_variances: 2,
            film_spectrum: FilmSpectrum::Spectral,
            exterior: false,
        },
        Expectation {
            preset: MaterialPreset::BrushedMetal,
            layers: 4,
            films: 0,
            glints: 0,
            anisotropies: 2,
            normal_variances: 2,
            film_spectrum: FilmSpectrum::ThreeChannel,
            exterior: false,
        },
        Expectation {
            preset: MaterialPreset::FrostedGlass,
            layers: 3,
            films: 0,
            glints: 0,
            anisotropies: 0,
            normal_variances: 2,
            film_spectrum: FilmSpectrum::ThreeChannel,
            exterior: true,
        },
        Expectation {
            preset: MaterialPreset::CarPaintFlakes,
            layers: 4,
            films: 2,
            glints: 1,
            anisotropies: 0,
            normal_variances: 2,
            film_spectrum: FilmSpectrum::Spectral,
            exterior: false,
        },
        Expectation {
            preset: MaterialPreset::SkinLike,
            layers: 5,
            films: 1,
            glints: 0,
            anisotropies: 0,
            normal_variances: 4,
            film_spectrum: FilmSpectrum::ThreeChannel,
            exterior: false,
        },
        Expectation {
            preset: MaterialPreset::Snow,
            layers: 3,
            films: 0,
            glints: 2,
            anisotropies: 0,
            normal_variances: 2,
            film_spectrum: FilmSpectrum::ThreeChannel,
            exterior: false,
        },
    ]
}

/// Counts interfaces of the lowered program that satisfy `predicate`.
fn count_interfaces(
    preview: &prism_render_material_authoring::LayerStackPreview,
    predicate: impl Fn(&prism_render_material::OpticalProgram, prism_render_material::OpticalNodeId) -> bool,
) -> usize {
    let program = preview.program.as_ref().expect("preset must lower a program");
    program
        .nodes()
        .iter()
        .filter(|node| predicate(program, node.id))
        .count()
}

/// `true` when `tag` is a stable lower-snake tag.
fn is_snake_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
}

#[test]
fn every_preset_builds_and_passes_all_invariants() {
    assert_eq!(MaterialPreset::ALL.len(), 6, "the catalogue ships six presets");
    let mut seen = Vec::new();
    for preset in MaterialPreset::ALL {
        let stack = preset.build().expect("preset builds");
        stack.validate().expect("preset stack validates");
        let report = preset.check().expect("preset satisfies its invariants");

        assert_eq!(report.preset, preset);
        assert_eq!(report.tag, preset.name());
        assert_eq!(report.layer_count, stack.layer_count());
        assert!(report.layer_count >= 2, "a preset authors at least two layers");
        assert_eq!(
            report.interface_count, report.layer_count,
            "every layer owns exactly one interface"
        );
        assert_eq!(
            report.invariants,
            PresetInvariant::ALL.to_vec(),
            "{} must run every invariant in catalogue order",
            preset.name()
        );
        assert!(
            report.transport_cost.is_some(),
            "{} must report a layered transport cost",
            preset.name()
        );
        assert_eq!(report.film_spectrum, stack.film_spectrum());

        let tag = preset.name();
        assert!(is_snake_tag(tag), "{tag} must be a stable lower-snake tag");
        assert!(!preset.description().is_empty(), "{tag} needs a description");
        assert_ne!(preset.description(), tag, "{tag} description is not the tag");
        assert!(
            !seen.contains(&tag),
            "{tag} duplicates another preset tag"
        );
        seen.push(tag);
    }
}

#[test]
fn preset_capabilities_are_present_in_the_lowered_program() {
    for expected in expectations() {
        let preset = expected.preset;
        let stack = preset.build().expect("preset builds");
        let report = preset.check().expect("preset satisfies its invariants");
        let preview = stack.preview(&preset_profile());

        assert_eq!(stack.layer_count(), expected.layers, "{} layers", preset.name());
        assert_eq!(report.film_interfaces, expected.films, "{} films", preset.name());
        assert_eq!(report.glint_interfaces, expected.glints, "{} glints", preset.name());
        assert_eq!(
            report.anisotropic_interfaces,
            expected.anisotropies,
            "{} anisotropies",
            preset.name()
        );
        assert_eq!(
            report.normal_variance_interfaces,
            expected.normal_variances,
            "{} normal variances",
            preset.name()
        );
        assert_eq!(report.film_spectrum, expected.film_spectrum);
        assert_eq!(
            report.exterior.is_some(),
            expected.exterior,
            "{} exterior medium",
            preset.name()
        );

        // The report is derived from the program, so re-count it independently
        // here: this is the assertion that the preset really lowered the path
        // instead of merely storing the authored parameter.
        assert_eq!(
            count_interfaces(&preview, |program, id| program.interface_film(id).is_some()),
            expected.films,
            "{} film maps in the program",
            preset.name()
        );
        assert_eq!(
            count_interfaces(&preview, |program, id| program.interface_glint(id).is_some()),
            expected.glints,
            "{} glint maps in the program",
            preset.name()
        );
        assert_eq!(
            count_interfaces(&preview, |program, id| program.interface_anisotropy(id).is_some()),
            expected.anisotropies,
            "{} anisotropy maps in the program",
            preset.name()
        );
        assert_eq!(
            count_interfaces(&preview, |program, id| program
                .interface_normal_variance(id)
                != 0.0),
            expected.normal_variances,
            "{} normal-variance maps in the program",
            preset.name()
        );
    }
}

#[test]
fn automotive_paint_authors_film_and_flake_glint() {
    let stack = MaterialPreset::AutomotivePaint.build().expect("preset builds");
    let clearcoat = stack.layer("clearcoat").expect("clearcoat layer");
    let film = clearcoat
        .film()
        .expect("clearcoat film is valid")
        .expect("clearcoat authors a film");
    assert!((film.ior() - 1.38).abs() < 1e-6);
    assert!((film.thickness_nm() - 180.0).abs() < 1e-6);

    let base_coat = stack.layer("base_coat").expect("base_coat layer");
    assert!(base_coat.glint().is_some(), "base coat authors a glint lobe");
    assert!(base_coat.glint_density() > 0.0);
    assert!(base_coat.glint_scale() < 1.0);

    let flake = stack.layer("flake_layer").expect("flake layer");
    assert!(flake.film().expect("flake film is valid").is_some());
    assert!(flake.interface_roughness() > base_coat.interface_roughness());
}

#[test]
fn brushed_metal_authors_anisotropic_rotation() {
    let stack = MaterialPreset::BrushedMetal.build().expect("preset builds");
    let mut anisotropic = 0;
    for layer in stack.layers() {
        if layer.interface_anisotropy() > 0.0 {
            anisotropic += 1;
            assert!(
                layer.interface_rotation() != 0.0,
                "{} must rotate the anisotropic frame",
                layer.id()
            );
            assert!(layer.interface_roughness() > 0.0);
        }
    }
    assert_eq!(anisotropic, 2, "two brushed interfaces");
}

#[test]
fn frosted_glass_authors_absorbing_body_and_exterior() {
    let stack = MaterialPreset::FrostedGlass.build().expect("preset builds");
    let exterior = stack.exterior_medium().expect("glass declares an exterior");
    assert!(exterior.has_absorption(), "the declared exterior is not vacuum");
    assert!(
        exterior != prism_render_material::ExteriorMedium::VACUUM,
        "the declared exterior differs from the implicit vacuum"
    );
    assert!(exterior.ior() >= 1.0, "the camera sits outside the glass slab");
    let body_ior = stack.layer("glass_body").expect("body layer").interface().0;
    assert!(body_ior > exterior.ior(), "the body is denser than its exterior");

    let (absorption, thickness) = stack.layer("glass_body").expect("body layer").medium();
    assert!(absorption.iter().any(|channel| *channel > 0.0));
    assert!(thickness > 0.0);
    assert!(
        absorption[2] > absorption[0],
        "a soda-lime body absorbs blue more than red"
    );
}

#[test]
fn preset_xml_round_trip_preserves_the_report() {
    for preset in MaterialPreset::ALL {
        let stack = preset.build().expect("preset builds");
        let original = check_layer_stack(preset, &stack).expect("original stack checks");

        let xml = stack.to_xml().expect("preset exports to XML");
        let restored = LayerStack::from_xml(&xml).expect("preset XML round-trips");
        let reloaded = check_layer_stack(preset, &restored).expect("restored stack still checks");

        assert_eq!(restored, stack, "{} round-trips byte-for-byte", preset.name());
        assert_eq!(reloaded.layer_count, original.layer_count);
        assert_eq!(reloaded.interface_count, original.interface_count);
        assert_eq!(reloaded.film_interfaces, original.film_interfaces);
        assert_eq!(reloaded.glint_interfaces, original.glint_interfaces);
        assert_eq!(
            reloaded.anisotropic_interfaces,
            original.anisotropic_interfaces
        );
        assert_eq!(
            reloaded.normal_variance_interfaces,
            original.normal_variance_interfaces
        );
        assert_eq!(reloaded.exterior, original.exterior);
        assert_eq!(reloaded.film_spectrum, original.film_spectrum);
        assert_eq!(
            reloaded.transport_cost.is_some(),
            original.transport_cost.is_some()
        );
        assert_eq!(reloaded.target_admitted, original.target_admitted);
        assert_eq!(reloaded.invariants, original.invariants);
    }
}

#[test]
fn preset_preview_stays_inside_the_bound_source_budget() {
    let mut widest = 0_usize;
    for preset in MaterialPreset::ALL {
        let stack = preset.build().expect("preset builds");
        let preview = stack.preview(&preset_profile());

        assert!(preview.program.is_some(), "{} lowers", preset.name());
        assert!(
            preview.parameter_layout.is_some(),
            "{} compiles a parameter layout",
            preset.name()
        );
        let response = preview
            .response_source
            .as_ref()
            .unwrap_or_else(|| panic!("{} must generate a response body", preset.name()));
        let coverage = preview
            .coverage_source
            .as_ref()
            .unwrap_or_else(|| panic!("{} must generate a coverage body", preset.name()));
        assert!(
            response.len() < RESPONSE_BUDGET_BYTES,
            "{} response body is {} bytes",
            preset.name(),
            response.len()
        );
        assert!(
            coverage.len() < RESPONSE_BUDGET_BYTES,
            "{} coverage body is {} bytes",
            preset.name(),
            coverage.len()
        );
        widest = widest.max(response.len());
    }
    println!("widest preset response body: {widest} bytes");
}

#[test]
fn automotive_paint_film_changes_the_reflection_response() {
    // The clearcoat authors a 1.38 index, 180 nm film over a 1.52 index medium.
    let authored = ThinFilm::new(1.38, 180.0).expect("authored film is valid");
    let response = film_reflectance(1.0, 1.52, authored, 1.0);

    // The degenerate zero-thickness film is the library's own "no film"
    // baseline: it collapses to direct Fresnel transport.
    let bare = ThinFilm::new(1.38, 0.0).expect("degenerate film is valid");
    let direct = film_reflectance(1.0, 1.52, bare, 1.0);

    // Analytic Fresnel for 1.0 -> 1.52 at normal incidence.
    let fresnel = ((1.0_f32 - 1.52) / (1.0 + 1.52)).powi(2);
    for channel in 0..3 {
        assert!(
            (direct[channel] - fresnel).abs() < 1e-5,
            "zero-thickness film must equal Fresnel: {} vs {}",
            direct[channel],
            fresnel
        );
        assert!(
            (0.0..=1.0).contains(&response[channel]),
            "film reflectance stays in [0, 1]"
        );
    }

    let delta: Vec<f32> = (0..3).map(|channel| response[channel] - direct[channel]).collect();
    let largest = delta.iter().fold(0.0_f32, |acc, value| acc.max(value.abs()));
    println!(
        "fresnel {fresnel:.5} direct {direct:?} filmed {response:?} delta {delta:?} max {largest:.5}"
    );
    assert!(
        largest > 0.01,
        "a 180 nm film must move reflectance measurably, largest delta {largest}"
    );
}

#[test]
fn removing_the_film_changes_the_interface_topology_hash() {
    let filmed = MaterialPreset::AutomotivePaint.build().expect("preset builds");
    let filmed_hash = filmed
        .preview(&preset_profile())
        .report
        .topology_hash
        .expect("filmed program hashes");

    let mut unfilmed = filmed.clone();
    unfilmed
        .set_parameter(
            "clearcoat",
            LayerParameter::FilmThickness,
            LayerParameterValue::Scalar(0.0),
        )
        .expect("clearing the film thickness is a valid edit");
    assert_eq!(
        unfilmed
            .layer("clearcoat")
            .expect("clearcoat layer")
            .film()
            .expect("valid")
            .is_none(),
        true,
        "a zero thickness authors no film"
    );
    let unfilmed_preview = unfilmed.preview(&preset_profile());
    let unfilmed_hash = unfilmed_preview
        .report
        .topology_hash
        .expect("unfilmed program hashes");

    assert_ne!(
        filmed_hash, unfilmed_hash,
        "the film must change the interface topology hash"
    );
    assert_eq!(
        count_interfaces(&unfilmed_preview, |program, id| program
            .interface_film(id)
            .is_some()),
        1,
        "clearing one film leaves the flake film in place"
    );
}

#[test]
fn invalid_preset_parameters_are_rejected() {
    // A non-finite incident index cannot describe an interface.
    let nan_index = MaterialPreset::AutomotivePaint
        .build_with(&PresetOverrides {
            top_eta_a: Some(f32::NAN),
            ..PresetOverrides::default()
        })
        .expect_err("a NaN index must be rejected");
    assert!(
        matches!(
            nan_index,
            LayerStackError::InvalidValue {
                parameter: LayerParameter::InterfaceEtaA,
                ..
            }
        ),
        "unexpected error: {nan_index}"
    );

    // A negative thickness is not a medium.
    let negative_thickness = MaterialPreset::FrostedGlass
        .build_with(&PresetOverrides {
            top_thickness: Some(-1.0),
            ..PresetOverrides::default()
        })
        .expect_err("a negative thickness must be rejected");
    assert!(
        matches!(
            negative_thickness,
            LayerStackError::InvalidValue {
                parameter: LayerParameter::MediumThickness,
                ..
            }
        ),
        "unexpected error: {negative_thickness}"
    );

    // Roughness is a unit-interval lobe width.
    let rough = MaterialPreset::Snow
        .build_with(&PresetOverrides {
            top_roughness: Some(1.5),
            ..PresetOverrides::default()
        })
        .expect_err("roughness above one must be rejected");
    assert!(
        matches!(
            rough,
            LayerStackError::InvalidValue {
                parameter: LayerParameter::InterfaceRoughness,
                ..
            }
        ),
        "unexpected error: {rough}"
    );

    // A negative absorption channel is not physical.
    let negative_absorption = MaterialPreset::SkinLike
        .build_with(&PresetOverrides {
            top_absorption: Some([-0.1, 0.0, 0.0]),
            ..PresetOverrides::default()
        })
        .expect_err("a negative absorption must be rejected");
    assert!(
        matches!(
            negative_absorption,
            LayerStackError::InvalidValue {
                parameter: LayerParameter::MediumAbsorption,
                ..
            }
        ),
        "unexpected error: {negative_absorption}"
    );
}

#[test]
fn from_preset_matches_build() {
    for preset in MaterialPreset::ALL {
        let built = preset.build().expect("preset builds");
        let converted = LayerStack::from_preset(preset).expect("preset converts");
        assert_eq!(converted, built, "{} conversion path", preset.name());
    }
}

#[test]
fn loading_a_preset_is_one_undoable_edit() {
    let surface = SurfaceIdentity::new(ClosureSchemaId::new(4), 0x1234).expect("surface identity");
    let placeholder =
        LayerSpec::new("placeholder", surface, 1.0, 1.5, [0.0; 3], 1.0e-6).expect("layer");
    let mut bare = LayerStack::new("hand", "material", surface).expect("stack");
    bare.add_bottom_layer(placeholder).expect("layer inserted");

    let mut workbench = LayerStackWorkbench::from_layer_stack(bare).expect("workbench opens");
    workbench.mark_clean();
    assert!(!workbench.is_dirty());
    let revision = workbench.revision();

    let after = workbench
        .load_preset(MaterialPreset::FrostedGlass)
        .expect("preset loads");
    assert_eq!(after, revision + 1, "a preset load advances one revision");
    assert!(workbench.is_dirty(), "a preset load marks the workbench dirty");
    let loaded = workbench.layer_stack().expect("stack reads back");
    assert_eq!(loaded.layer_count(), 3);
    assert_eq!(loaded.name(), "frosted_glass", "the stack carries the preset tag");
    assert!(loaded.exterior_medium().is_some());

    assert!(workbench.undo().expect("undo works"), "the load is undoable");
    let restored = workbench.layer_stack().expect("stack reads back");
    assert_eq!(restored.layer_count(), 1, "undo restores the single layer");
    assert_eq!(restored.layer("placeholder").expect("layer").id(), "placeholder");
    // The revision is a monotonic edit counter, not a history index: undo is an
    // edit of its own, so it advances the revision instead of rewinding it.
    assert_eq!(workbench.revision(), after + 1, "undo advances one revision");
    assert!(workbench.is_dirty(), "an undone edit still differs from the save");
}

#[test]
fn preset_errors_are_readable() {
    let error = PresetError::Invariant {
        invariant: PresetInvariant::LayerCount,
        detail: "found 1".to_owned(),
    };
    let rendered = error.to_string();
    assert!(rendered.contains("layer_count"));
    assert!(rendered.contains("found 1"));
}

#[test]
fn manifest_matches_the_catalogue_and_round_trips() {
    let text = preset_manifest().expect("catalogue builds");
    let header = text.lines().next().expect("header");
    assert_eq!(
        header,
        format!(
            "{PRESET_MANIFEST_MAGIC} version={PRESET_MANIFEST_VERSION} count={}",
            MaterialPreset::ALL.len()
        )
    );
    let entries = check_preset_manifest(&text).expect("manifest describes this build");
    assert_eq!(entries.len(), MaterialPreset::ALL.len());
    for (entry, preset) in entries.iter().zip(MaterialPreset::ALL) {
        assert_eq!(entry.tag, preset.name());
        assert_eq!(
            Some(preset),
            preset_from_tag(&entry.tag),
            "tag '{}' must resolve back to its preset",
            entry.tag
        );
        let built = preset.build().expect("preset builds").layer_count();
        assert_eq!(entry.layers, built, "declared layers for {}", preset.name());
    }
    // Rebuilding the manifest from a parsed copy must be byte-stable: the format
    // has no unordered fields, so a diff means a formatter regression.
    let entry_lines: Vec<&str> = text.lines().skip(1).collect();
    assert_eq!(entry_lines.len(), entries.len());
    for (line, entry) in entry_lines.iter().zip(&entries) {
        assert_eq!(*line, format!("preset {} layers={}", entry.tag, entry.layers));
    }
    // The syntax step alone must accept the same text.
    let parsed = parse_preset_manifest(&text).expect("manifest syntax");
    assert_eq!(parsed, entries);
    for tag in ["automotive_paint", "brushed_metal", "frosted_glass", "car_paint_flakes", "skin_like", "snow"] {
        assert!(preset_from_tag(tag).is_some(), "missing catalogue tag {tag}");
    }
    assert!(preset_from_tag("automotive-paint").is_none(), "tags are exact");
    assert!(preset_from_tag("").is_none());
    assert!(preset_from_tag(" Snow ").is_none());
}

#[test]
fn manifest_rejects_divergence_from_the_catalogue() {
    let text = preset_manifest().expect("catalogue builds");
    let lines: Vec<&str> = text.lines().collect();

    // A version bump must be refused rather than migrated on the fly.
    let bumped = format!(
        "{PRESET_MANIFEST_MAGIC} version={} count={}",
        PRESET_MANIFEST_VERSION + 1,
        MaterialPreset::ALL.len() - 1
    );
    let mut lines_bumped: Vec<String> = lines.iter().map(|line| (*line).to_owned()).collect();
    lines_bumped[0] = bumped.clone();
    match parse_preset_manifest(&lines_bumped.join("\n")) {
        Err(PresetManifestError::UnsupportedVersion { found, supported }) => {
            assert_eq!(found, PRESET_MANIFEST_VERSION + 1);
            assert_eq!(supported, PRESET_MANIFEST_VERSION);
        }
        other => panic!("expected UnsupportedVersion, got {other:?}"),
    }

    // A declared count that disagrees with the body is a syntax error.
    let mut lines_count: Vec<String> = lines.iter().map(|line| (*line).to_owned()).collect();
    lines_count[0] =
        format!("{PRESET_MANIFEST_MAGIC} version={PRESET_MANIFEST_VERSION} count=99");
    assert!(matches!(
        parse_preset_manifest(&lines_count.join("\n")),
        Err(PresetManifestError::CountMismatch { declared: 99, .. })
    ));

    // Unknown tag: syntactically fine, but the catalogue gate must reject it.
    let unknown = text.replace("preset snow layers=", "preset teflon layers=");
    assert!(parse_preset_manifest(&unknown).is_ok());
    assert!(matches!(
        check_preset_manifest(&unknown),
        Err(PresetManifestError::UnknownPreset { .. }) | Err(PresetManifestError::OrderMismatch { .. })
    ));

    // A layer count that no longer matches the built stack.
    let drifted = text.replacen(
        "preset automotive_paint layers=4",
        "preset automotive_paint layers=3",
        1,
    );
    assert!(matches!(
        check_preset_manifest(&drifted),
        Err(PresetManifestError::LayerCountMismatch {
            declared: 3,
            ..
        })
    ));

    // Duplicated entry, malformed entry and malformed header.
    let mut duplicated: Vec<String> = lines.iter().map(|line| (*line).to_owned()).collect();
    duplicated.push("preset snow layers=3".to_owned());
    assert!(matches!(
        parse_preset_manifest(&duplicated.join("\n")),
        Err(PresetManifestError::DuplicatePreset { .. }) | Err(PresetManifestError::CountMismatch { .. })
    ));
    let mut malformed_entry: Vec<String> = lines.iter().map(|line| (*line).to_owned()).collect();
    malformed_entry[1] = "preset automotive_paint layers=-1".to_owned();
    assert!(matches!(
        parse_preset_manifest(&malformed_entry.join("\n")),
        Err(PresetManifestError::MalformedLine { line: 2 })
    ));
    assert!(matches!(
        parse_preset_manifest("not_prism_presets version=1 count=0"),
        Err(PresetManifestError::MalformedHeader)
    ));
    assert!(matches!(
        parse_preset_manifest(""),
        Err(PresetManifestError::MalformedHeader)
    ));
    assert!(matches!(
        parse_preset_manifest(&format!(
            "{PRESET_MANIFEST_MAGIC} version={PRESET_MANIFEST_VERSION} count=0 extra=1"
        )),
        Err(PresetManifestError::MalformedHeader)
    ));

    // Dropping a preset from the list must fail the count gate, not silently
    // shrink the catalogue.
    let mut shortened: Vec<String> = lines.iter().map(|line| (*line).to_owned()).collect();
    shortened.pop();
    shortened[0] = format!("{PRESET_MANIFEST_MAGIC} version={PRESET_MANIFEST_VERSION} count=5");
    assert!(matches!(
        check_preset_manifest(&shortened.join("\n")),
        Err(PresetManifestError::CountMismatch { .. })
    ));

    // Swapping two entries is an ordering failure, not an unknown preset.
    let mut swapped: Vec<String> = lines.iter().map(|line| (*line).to_owned()).collect();
    swapped.swap(1, 2);
    assert!(matches!(
        check_preset_manifest(&swapped.join("\n")),
        Err(PresetManifestError::OrderMismatch { position: 1, .. })
    ));
}
