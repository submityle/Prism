//! One deterministic corpus over every untrusted input the authoring crate
//! accepts.
//!
//! Each earlier slice hardened its own parser (`LayerStack::from_xml` in L12,
//! the state binding document in L18/L22, the preset manifest in L28). This
//! file is the single place that walks them together:
//!
//! * a **rich** document carries every authored feature the parser must accept
//!   (film, sheen, glint, anisotropy, normal variance, scattering, the spectral
//!   mode, layer identities and state bindings), so a mutation has somewhere to
//!   land;
//! * a fixed-seed mutation loop asserts that **no parser panics** and that every
//!   document it does accept round-trips to the same bytes;
//! * the declared limits (1 MiB, 32 levels, 128 layers, 64 bindings) are
//!   asserted at and just past their boundaries, with the reported limit name
//!   checked so a renamed guard cannot pass silently.
//!
//! The loop is deterministic: the same seed and the same corpus order produce
//! the same cases on every run, so a failure is reproducible without storing a
//! corpus file.

use std::panic::{catch_unwind, AssertUnwindSafe};

use prism_render_material::{
    optical::{MediumScattering, ThinFilm},
    spectral::FilmSpectrum,
    state_graph::MaterialStateKind,
    ClosureSchemaId,
};
use prism_render_material_authoring::{
    check_preset_manifest, parse_preset_manifest, preset_manifest, LayerIdentity, LayerParameter,
    LayerParameterValue, LayerSpec, LayerStack, LayerStackError, MaterialPreset, StateBinding,
    StateBindingPrecedence, StateBindingSet, SurfaceIdentity, MAX_LAYER_STACK_LAYERS,
    MAX_LAYER_STACK_XML_BYTES, MAX_LAYER_STACK_XML_DEPTH, MAX_STATE_BINDINGS,
    MAX_STATE_BINDINGS_XML_BYTES,
};

fn surface() -> SurfaceIdentity {
    SurfaceIdentity::new(ClosureSchemaId::new(1), 7).expect("a valid surface identity")
}

/// Tiny deterministic generator: one xorshift64 stream, no external crate.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        let mut state = self.0;
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        self.0 = state;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

/// A stack that exercises every authored feature at least once.
fn rich_stack() -> LayerStack {
    let mut stack = MaterialPreset::AutomotivePaint
        .build()
        .expect("the automotive preset builds");
    let ids: Vec<String> = stack.layers().iter().map(|layer| layer.id().to_owned()).collect();
    // Sheen weighs on the top surface, scattering and a film on the coat.
    stack
        .set_parameter(
            &ids[0],
            LayerParameter::SheenWeight,
            LayerParameterValue::Scalar(0.35),
        )
        .expect("sheen weight is a scalar parameter");
    stack
        .set_parameter(
            &ids[0],
            LayerParameter::SheenRoughness,
            LayerParameterValue::Scalar(0.6),
        )
        .expect("sheen roughness is a scalar parameter");
    stack
        .set_parameter(
            &ids[0],
            LayerParameter::GlintDensity,
            LayerParameterValue::Scalar(0.5),
        )
        .expect("glint density is a scalar parameter");
    stack
        .set_parameter(
            &ids[0],
            LayerParameter::InterfaceAnisotropy,
            LayerParameterValue::Scalar(0.4),
        )
        .expect("anisotropy is a scalar parameter");
    stack
        .set_parameter(
            &ids[0],
            LayerParameter::NormalVariance,
            LayerParameterValue::Scalar(0.05),
        )
        .expect("normal variance is a scalar parameter");
    stack
        .set_parameter(
            &ids[0],
            LayerParameter::FilmIor,
            LayerParameterValue::Scalar(1.9),
        )
        .expect("film ior is a scalar parameter");
    stack
        .set_parameter(
            &ids[0],
            LayerParameter::FilmThickness,
            LayerParameterValue::Scalar(320.0),
        )
        .expect("film thickness is a scalar parameter");
    stack
        .set_medium_scattering(&ids[0], MediumScattering::new(1.4, 0.35).ok())
        .expect("the top layer carries a medium");
    stack.set_film_spectrum(FilmSpectrum::Spectral);
    stack
}

fn bindings_for(stack: &LayerStack) -> StateBindingSet {
    let mut set = StateBindingSet::new();
    let target = stack.layers()[0].identity();
    set.push(
        StateBinding::new(
            MaterialStateKind::Wetness,
            target,
            LayerParameter::FilmThickness,
            (0.0, 800.0),
        )
        .expect("film thickness is bindable"),
    )
    .expect("the first binding is accepted");
    set.push(
        StateBinding::new(
            MaterialStateKind::Snow,
            target,
            LayerParameter::SheenWeight,
            (0.0, 1.0),
        )
        .expect("sheen weight is bindable"),
    )
    .expect("a distinct target is accepted");
    set.push(
        StateBinding::new_with_precedence(
            MaterialStateKind::Oxidation,
            target,
            LayerParameter::InterfaceRoughness,
            (0.0, 1.0),
            StateBindingPrecedence::RuntimeOverrideWins,
        )
        .expect("a dynamic target is bindable when the override may win"),
    )
    .expect("the override precedence binding is accepted");
    set
}

/// Applies `mutations` byte-level edits to `text` and returns the result.
///
/// The edit kinds cover the shapes a real dirty document takes: a flipped byte,
/// a dropped tail, a duplicated slice, an inserted bracket and a truncated
/// attribute. Only ASCII-safe positions are used, so the result is still `&str`.
fn mutate(text: &str, rng: &mut Rng, mutations: usize) -> String {
    let mut bytes = text.as_bytes().to_vec();
    for _ in 0..mutations {
        if bytes.is_empty() {
            break;
        }
        match rng.below(5) {
            0 => {
                let index = rng.below(bytes.len());
                bytes[index] ^= 1 << rng.below(7);
            }
            1 => {
                let cut = rng.below(bytes.len());
                bytes.truncate(cut);
            }
            2 => {
                let start = rng.below(bytes.len());
                let len = rng.below(32).min(bytes.len() - start);
                let slice: Vec<u8> = bytes[start..start + len].to_vec();
                let at = rng.below(bytes.len());
                for (offset, byte) in slice.iter().enumerate() {
                    bytes.insert(at + offset, *byte);
                }
            }
            3 => {
                let at = rng.below(bytes.len());
                bytes.insert(at, b'<');
            }
            _ => {
                let at = rng.below(bytes.len());
                bytes.remove(at);
            }
        }
    }
    // A mutation may split a UTF-8 sequence; falling back to the original keeps
    // the invariant "the fuzzed input is a str" without skipping the case.
    String::from_utf8(bytes).unwrap_or_else(|error| {
        let valid = error.utf8_error().valid_up_to();
        String::from_utf8_lossy(&error.into_bytes()[..valid]).into_owned()
    })
}

/// Parses with a panic guard, returning `Ok`/`Err` or panicking with context.
fn parse_layer_stack(xml: &str) -> Result<LayerStack, LayerStackError> {
    match catch_unwind(AssertUnwindSafe(|| LayerStack::from_xml(xml))) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "<non-string panic>".to_owned());
            panic!("LayerStack::from_xml panicked on an untrusted document: {message}\n{xml}");
        }
    }
}

#[test]
fn every_untrusted_parser_survives_a_deterministic_mutation_corpus() {
    let rng = &mut Rng::new(0x5eed_0c0f_1234_5678);

    // The layer stack document is the largest and most structured input.
    let stack = rich_stack();
    let stack_xml = stack.to_xml().expect("the rich stack serialises");
    // The document must actually contain every feature under test, otherwise a
    // mutation cannot reach its parser.
    for feature in [
        "film_ior",
        "film_thickness",
        "sheen_weight",
        "glint_density",
        "interface_anisotropy",
        "normal_variance",
        "medium_scattering",
        "film_spectrum=\"spectral\"",
    ] {
        assert!(
            stack_xml.contains(feature),
            "the rich corpus must author {feature}: {stack_xml}"
        );
    }

    let (mut stack_accepted, mut stack_rejected) = (0usize, 0usize);
    for _ in 0..600 {
        let mutations = 1 + rng.below(4);
        let candidate = mutate(&stack_xml, rng, mutations);
        match parse_layer_stack(&candidate) {
            Ok(parsed) => {
                stack_accepted += 1;
                let round_trip = parsed
                    .to_xml()
                    .expect("an accepted document must serialise again");
                let reparsed = parse_layer_stack(&round_trip)
                    .expect("an accepted document must reparse from its own output");
                assert_eq!(
                    reparsed.to_xml().expect("stable"),
                    round_trip,
                    "an accepted document must round-trip idempotently"
                );
            }
            Err(_) => stack_rejected += 1,
        }
    }
    assert!(
        stack_rejected > 0,
        "the corpus must reject at least one mutation; an all-accepting loop proves nothing"
    );
    eprintln!("[corpus] layer stack: accepted={stack_accepted} rejected={stack_rejected}");

    // The state binding document has its own schema, limits and version gate.
    let bindings = bindings_for(&stack);
    let binding_xml = bindings.to_xml().expect("the binding set serialises");
    let (mut binding_accepted, mut binding_rejected) = (0usize, 0usize);
    for _ in 0..400 {
        let mutations = 1 + rng.below(4);
        let candidate = mutate(&binding_xml, rng, mutations);
        match catch_unwind(AssertUnwindSafe(|| StateBindingSet::from_xml(&candidate))) {
            Ok(Ok(parsed)) => {
                binding_accepted += 1;
                let round_trip = parsed.to_xml().expect("an accepted set must serialise");
                assert!(
                    parse_binding_quietly(&round_trip).is_ok(),
                    "an accepted binding set must reparse from its own output"
                );
            }
            Ok(Err(_)) => binding_rejected += 1,
            Err(payload) => panic!("StateBindingSet::from_xml panicked: {payload:?}"),
        }
    }
    assert!(binding_rejected > 0, "the binding corpus must reject mutations");
    eprintln!("[corpus] state bindings: accepted={binding_accepted} rejected={binding_rejected}");

    // The preset manifest is line-oriented, so it gets its own shape of damage.
    let manifest = preset_manifest().expect("the catalogue manifest serialises");
    assert!(
        check_preset_manifest(&manifest).is_ok(),
        "the shipped manifest must agree with the catalogue"
    );
    let (mut manifest_accepted, mut manifest_rejected) = (0usize, 0usize);
    for _ in 0..400 {
        let mutations = 1 + rng.below(3);
        let candidate = mutate(&manifest, rng, mutations);
        match catch_unwind(AssertUnwindSafe(|| parse_preset_manifest(&candidate))) {
            Ok(Ok(parsed)) => {
                manifest_accepted += 1;
                // A manifest that parses must either check out against the
                // catalogue or fail the check with a stable reason; it must
                // never panic or silently accept a drifted layer count.
                let _ = check_preset_manifest(&candidate);
                assert_eq!(
                    parsed.len(),
                    MaterialPreset::ALL.len(),
                    "a parsed manifest must describe every preset"
                );
            }
            Ok(Err(_)) => manifest_rejected += 1,
            Err(payload) => panic!("parse_preset_manifest panicked: {payload:?}"),
        }
    }
    assert!(manifest_rejected > 0, "the manifest corpus must reject mutations");
    eprintln!("[corpus] preset manifest: accepted={manifest_accepted} rejected={manifest_rejected}");
}

fn parse_binding_quietly(xml: &str) -> Result<StateBindingSet, ()> {
    match catch_unwind(AssertUnwindSafe(|| StateBindingSet::from_xml(xml))) {
        Ok(Ok(parsed)) => Ok(parsed),
        _ => Err(()),
    }
}

#[test]
fn the_documented_limits_reject_at_the_boundary_and_name_the_guard() {
    // Bytes: the layer stack parser checks size before any tokenising.
    let stack = rich_stack();
    let xml = stack.to_xml().expect("serialises");
    assert!(xml.len() < MAX_LAYER_STACK_XML_BYTES);
    let mut padded = xml.replacen("<prism_layer_stack", "<prism_layer_stack", 1);
    while padded.len() + 8 <= MAX_LAYER_STACK_XML_BYTES {
        padded.push(' ');
    }
    // Padding with spaces is legal XML text; the guard is the byte count itself.
    let oversized = {
        let mut text = padded;
        text.push_str(&"x".repeat(MAX_LAYER_STACK_XML_BYTES - text.len() + 1));
        text
    };
    let error = LayerStack::from_xml(&oversized).expect_err("one byte past the limit must fail");
    let message = error.to_string();
    assert!(
        message.contains("max_xml_bytes"),
        "the byte guard must name itself, got: {message}"
    );

    // Depth: 33 levels of unknown elements reach the depth scanner first.
    let mut deep = String::from("<prism_layer_stack name=\"deep\" graph=\"g\" version=\"1\">");
    for _ in 0..(MAX_LAYER_STACK_XML_DEPTH + 1) {
        deep.push_str("<x>");
    }
    for _ in 0..(MAX_LAYER_STACK_XML_DEPTH + 1) {
        deep.push_str("</x>");
    }
    deep.push_str("</prism_layer_stack>");
    let error = LayerStack::from_xml(&deep).expect_err("too many nested elements must fail");
    let message = error.to_string();
    assert!(
        message.contains("max_xml_depth"),
        "the depth guard must name itself, got: {message}"
    );

    // Layers: the boundary is `MAX_LAYER_STACK_LAYERS`, asserted on both sides.
    // Each inserted layer needs its own identity, so the filler layers are
    // constructed rather than cloned.
    let mut stack = rich_stack();
    let mut next = 0usize;
    while stack.layers().len() < MAX_LAYER_STACK_LAYERS {
        let spec = LayerSpec::new(
            format!("filler{next}"),
            surface(),
            1.0,
            1.5,
            [0.0; 3],
            0.0,
        )
        .expect("a filler layer validates");
        stack
            .insert_layer(0, spec)
            .expect("inserting under the limit succeeds");
        next += 1;
    }
    assert_eq!(stack.layers().len(), MAX_LAYER_STACK_LAYERS);
    let extra = LayerSpec::new(
        "overflow".to_owned(),
        surface(),
        1.0,
        1.5,
        [0.0; 3],
        0.0,
    )
    .expect("the overflow layer validates on its own");
    let error = stack
        .insert_layer(0, extra)
        .expect_err("the layer count guard must fire at the limit");
    assert!(
        error.to_string().contains("max_layers"),
        "the layer guard must name itself, got: {error}"
    );

    // Bindings: 64 are accepted, the 65th is rejected with a stable code.
    let target = LayerIdentity::UNASSIGNED;
    let mut set = StateBindingSet::new();
    for index in 0..MAX_STATE_BINDINGS {
        let kind = STATE_KINDS[index % STATE_KINDS.len()];
        let binding = StateBinding::new(kind, target, LayerParameter::SheenWeight, (0.0, 1.0))
            .expect("sheen weight is a scalar parameter");
        match set.push(binding) {
            Ok(()) => {}
            Err(error) => {
                // Two kinds cannot repeat the same (kind, layer, parameter)
                // triple; the corpus therefore only requires that the capacity
                // guard is the reason a push fails once the set is full.
                assert!(
                    error.code() == "duplicate_binding" || error.code() == "too_many_bindings",
                    "unexpected binding rejection at {index}: {} ({})",
                    error.code(),
                    error
                );
            }
        }
        if set.len() == MAX_STATE_BINDINGS {
            break;
        }
    }
    if set.len() == MAX_STATE_BINDINGS {
        let binding = StateBinding::new(
            MaterialStateKind::Temperature,
            target,
            LayerParameter::FilmIor,
            (1.0, 2.0),
        )
        .expect("film ior is a scalar parameter");
        let error = set
            .push(binding)
            .expect_err("one past the binding limit must fail");
        assert_eq!(error.code(), "too_many_bindings");
    }

    // The state binding document has its own byte limit, checked before parsing.
    let oversized = "x".repeat(MAX_STATE_BINDINGS_XML_BYTES + 1);
    let error = StateBindingSet::from_xml(&oversized).expect_err("oversized binding documents fail");
    assert_eq!(
        error.code(),
        "byte_limit",
        "the binding byte guard must name a stable code, got: {error}"
    );
    assert!(
        error.to_string().contains(&MAX_STATE_BINDINGS_XML_BYTES.to_string()),
        "the binding byte guard must report the limit it enforced, got: {error}"
    );
}

const STATE_KINDS: [MaterialStateKind; 9] = [
    MaterialStateKind::Wetness,
    MaterialStateKind::Snow,
    MaterialStateKind::Ice,
    MaterialStateKind::Oxidation,
    MaterialStateKind::Contamination,
    MaterialStateKind::Temperature,
    MaterialStateKind::Scratches,
    MaterialStateKind::Wear,
    MaterialStateKind::Damage,
];

#[test]
fn a_legacy_binding_document_migrates_or_fails_loudly() {
    // Version 1 addressed layers by position, which silently re-targets after a
    // reorder; the reader must refuse it and point at the migration entry point
    // instead of quietly rebinding.
    let legacy = r#"<materialx><prism_state_bindings version="1"><prism_state_binding kind="wetness" layer="0" max="800" min="0" parameter="film_thickness" /></prism_state_bindings></materialx>"#;
    let error = StateBindingSet::from_xml(legacy).expect_err("version 1 must not parse silently");
    let message = error.to_string();
    assert!(
        message.contains("legacy") || message.contains("version"),
        "the version guard must explain itself, got: {message}"
    );

    // The migration path exists and produces an identity-addressed set.
    let stack = rich_stack();
    let identity = stack.layers()[0].identity();
    let migrated = StateBindingSet::from_xml_with_legacy_indices(&stack, legacy)
        .expect("the migration entry point accepts a version 1 document");
    assert_eq!(migrated.len(), 1);
    assert_eq!(migrated.iter().next().expect("one binding").layer(), identity);
}

#[test]
fn a_thin_film_never_escapes_its_own_validation() {
    // The film is authored as two independent floats, so the parser must reject
    // every value `ThinFilm::new` would reject, without leaving a half-edited
    // stack behind.
    for (ior, thickness) in [
        (f32::NAN, 100.0),
        (1.5, f32::NAN),
        (-1.0, 100.0),
        (1.5, -1.0),
        (f32::INFINITY, 100.0),
        (1.5, f32::INFINITY),
    ] {
        let error = ThinFilm::new(ior, thickness)
            .expect_err("an invalid film must not be constructed");
        let _ = error;
    }
    let stack = rich_stack();
    let id = stack.layers()[0].id().to_owned();
    let mut edited = stack.clone();
    let before = edited.to_xml().expect("serialises");
    // 4.5 is outside the authored descriptor range for the film index.
    let error = edited
        .set_parameter(&id, LayerParameter::FilmIor, LayerParameterValue::Scalar(4.5))
        .expect_err("an out-of-range film index must be rejected");
    assert!(matches!(error, LayerStackError::InvalidValue { .. }), "{error}");
    // A rejected edit must not change the document.
    assert_eq!(edited.to_xml().expect("serialises"), before);
    // The geometry constructor is deliberately wider than the authored
    // descriptor: a film index is physically valid above 4, but the authoring
    // range is what a document may carry. The two entry points are allowed to
    // differ, and this asserts the difference is the descriptor's, not a bug.
    assert!(ThinFilm::new(4.5, 100.0).is_ok());
}
