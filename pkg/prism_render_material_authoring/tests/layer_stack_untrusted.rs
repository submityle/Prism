#![allow(missing_docs, reason = "integration tests are self-describing")]

//! Untrusted-input boundaries for [`LayerStack::from_xml`] and the authoring
//! parameter API: the byte, layer and nesting limits are exercised at their
//! exact boundary, and a seeded structural mutator asserts that parsing never
//! panics and that every accepted document round-trips.

use std::panic::{catch_unwind, AssertUnwindSafe};

use prism_render_material::ClosureSchemaId;
use prism_render_material_authoring::*;

const MAX_BYTES: usize = MAX_LAYER_STACK_XML_BYTES;
const MAX_LAYERS: usize = MAX_LAYER_STACK_LAYERS;
const MAX_DEPTH: usize = MAX_LAYER_STACK_XML_DEPTH;

/// Document head for a stack whose substrate matches [`coat_stack`]'s.
const XML_STACK_HEAD: &str = "\
<materialx version=\"1.39\">\
<prism_layer_stack name=\"stack\" graph=\"material\" version=\"1\">\
<input name=\"substrate_schema\" type=\"string\" value=\"4\" />\
<input name=\"substrate_content_hash\" type=\"string\" value=\"10\" />";
const XML_STACK_TAIL: &str = "</prism_layer_stack></materialx>";

fn surface(schema: u64, hash: u64) -> SurfaceIdentity {
    SurfaceIdentity::new(ClosureSchemaId::new(schema), hash).expect("valid surface identity")
}

/// A layer whose values are exactly representable, so XML round-trips are
/// bit-identical.
fn layer(id: &str) -> LayerSpec {
    LayerSpec::new(id, surface(4, 11), 1.0, 1.5, [0.1, 0.2, 0.3], 0.25).expect("valid layer spec")
}

/// The stack [`layer_element`] encodes, decoded through the typed API.
fn coat_stack() -> LayerStack {
    let mut stack = LayerStack::new("stack", "material", surface(4, 10)).expect("valid stack");
    stack.add_top_layer(layer("coat")).expect("add coat");
    stack
}

fn layer_element(id: &str) -> String {
    format!(
        "<prism_layer name=\"{id}\">\
         <input name=\"surface_schema\" type=\"string\" value=\"4\" />\
         <input name=\"surface_content_hash\" type=\"string\" value=\"11\" />\
         <input name=\"interface_eta_a\" type=\"float\" value=\"1\" />\
         <input name=\"interface_eta_b\" type=\"float\" value=\"1.5\" />\
         <input name=\"interface_roughness\" type=\"float\" value=\"0\" />\
         <input name=\"medium_absorption\" type=\"color3\" value=\"0.1, 0.2, 0.3\" />\
         <input name=\"medium_thickness\" type=\"float\" value=\"0.25\" />\
         </prism_layer>"
    )
}

fn stack_xml(body: &str) -> String {
    format!("{XML_STACK_HEAD}{body}{XML_STACK_TAIL}")
}

fn coat_document() -> String {
    stack_xml(&layer_element("coat"))
}

/// A comment of `padding` bytes, which an XML parser drops as opaque markup.
fn comment_document(padding: usize) -> String {
    format!(
        "{XML_STACK_HEAD}{}<!--{}-->{XML_STACK_TAIL}",
        layer_element("coat"),
        "x".repeat(padding)
    )
}

fn newline_document(newlines: usize) -> String {
    format!(
        "{XML_STACK_HEAD}{}{}{XML_STACK_TAIL}",
        layer_element("coat"),
        "\n".repeat(newlines)
    )
}

/// Pads `builder`'s output with `filler` bytes so the document is exactly
/// `total` bytes long.
fn pad_to(builder: fn(usize) -> String, total: usize) -> String {
    let skeleton = builder(0).len();
    let padding = total
        .checked_sub(skeleton)
        .expect("target length exceeds the document skeleton");
    let document = builder(padding);
    assert_eq!(document.len(), total, "padding is exact");
    document
}

fn layers_document(count: usize) -> String {
    let mut body = String::new();
    for index in 0..count {
        body.push_str(&layer_element(&format!("l{index}")));
    }
    stack_xml(&body)
}

/// `levels` unknown elements nested inside the stack element.
fn nested_document(levels: usize) -> String {
    let mut body = layer_element("coat");
    for _ in 0..levels {
        body.push_str("<x>");
    }
    body.push_str(&"</x>".repeat(levels));
    stack_xml(&body)
}

fn limit_fields(error: &LayerStackError) -> (&'static str, u64, u64) {
    match error {
        LayerStackError::LimitExceeded {
            limit,
            observed,
            maximum,
        } => (limit, *observed, *maximum),
        other => panic!("expected LimitExceeded, got {other:?}"),
    }
}

fn assert_limit(error: &LayerStackError, limit: &str, observed: u64, maximum: u64) {
    let (name, got_observed, got_maximum) = limit_fields(error);
    assert_eq!(name, limit, "unstable limit name for {error}");
    assert_eq!(got_observed, observed, "observed value for {error}");
    assert_eq!(got_maximum, maximum, "maximum value for {error}");
}

#[test]
fn xml_byte_limit_passes_exactly_and_rejects_one_byte_more() {
    let expected = coat_stack();
    for builder in [comment_document, newline_document] {
        let at_limit = pad_to(builder, MAX_BYTES);
        let parsed = LayerStack::from_xml(&at_limit).expect("a document at the byte limit parses");
        assert_eq!(
            parsed, expected,
            "padding must not change the decoded stack"
        );

        let over_limit = pad_to(builder, MAX_BYTES + 1);
        let error = LayerStack::from_xml(&over_limit).expect_err("one byte over is rejected");
        assert_limit(
            &error,
            "max_xml_bytes",
            (MAX_BYTES + 1) as u64,
            MAX_BYTES as u64,
        );
    }
}

#[test]
fn xml_bytes_are_checked_before_nesting_is_measured() {
    // 1.8 MiB of nested open tags: the byte limit must answer before the depth
    // scan walks 600 000 levels.
    let huge = "<x>".repeat(600_000);
    assert!(huge.len() > MAX_BYTES);
    let error = LayerStack::from_xml(&huge).expect_err("oversized payload is rejected");
    assert_limit(&error, "max_xml_bytes", huge.len() as u64, MAX_BYTES as u64);
    assert!(
        !error.to_string().contains("max_xml_depth"),
        "byte limit must take precedence: {error}"
    );
}

#[test]
fn layer_count_limit_passes_exactly_and_rejects_one_more() {
    let at_limit = LayerStack::from_xml(&layers_document(MAX_LAYERS))
        .expect("a stack at the layer limit parses");
    assert_eq!(at_limit.layer_count(), MAX_LAYERS);
    assert_eq!(
        at_limit.layers().first().map(LayerSpec::id),
        Some("l0"),
        "layers keep document order"
    );
    let expected_last = format!("l{}", MAX_LAYERS - 1);
    assert_eq!(
        at_limit.layers().last().map(LayerSpec::id),
        Some(expected_last.as_str())
    );

    let error = LayerStack::from_xml(&layers_document(MAX_LAYERS + 1))
        .expect_err("one layer over the limit is rejected");
    assert_limit(
        &error,
        "max_layers",
        (MAX_LAYERS + 1) as u64,
        MAX_LAYERS as u64,
    );
}

#[test]
fn authoring_api_refuses_to_grow_a_stack_past_the_layer_limit() {
    let mut stack = LayerStack::new("stack", "material", surface(4, 10)).expect("valid stack");
    for index in 0..MAX_LAYERS {
        stack
            .add_top_layer(layer(&format!("l{index}")))
            .expect("layers below the limit are accepted");
    }
    assert_eq!(stack.layer_count(), MAX_LAYERS);
    let before = stack.clone();

    let error = stack
        .add_top_layer(layer("overflow"))
        .expect_err("appending past the limit is rejected");
    assert_limit(
        &error,
        "max_layers",
        (MAX_LAYERS + 1) as u64,
        MAX_LAYERS as u64,
    );
    assert_eq!(stack, before, "a rejected append must not mutate the stack");

    let error = stack
        .insert_layer(0, layer("front"))
        .expect_err("inserting into a full stack is rejected");
    assert_limit(
        &error,
        "max_layers",
        (MAX_LAYERS + 1) as u64,
        MAX_LAYERS as u64,
    );
    assert_eq!(stack, before, "a rejected insert must not mutate the stack");

    // The exported document is re-readable, so the limit is not a dead end.
    let xml = stack.to_xml().expect("a full stack still exports");
    let reparsed = LayerStack::from_xml(&xml).expect("a full stack round-trips");
    assert_eq!(reparsed.layer_count(), MAX_LAYERS);
}

#[test]
fn nesting_limit_passes_exactly_and_rejects_one_level_more() {
    // The stack element is two levels deep, so `MAX_DEPTH - 2` nested children
    // sit exactly at the limit.
    let at_limit = nested_document(MAX_DEPTH - 2);
    let error = LayerStack::from_xml(&at_limit).expect_err("nested unknown children are rejected");
    assert!(
        matches!(error, LayerStackError::MalformedDocument { .. }),
        "a document at the depth limit reaches the tree validator, got {error:?}"
    );
    assert!(
        error.to_string().contains("unexpected child element"),
        "unexpected rejection reason: {error}"
    );

    let over_limit = nested_document(MAX_DEPTH - 1);
    let error = LayerStack::from_xml(&over_limit).expect_err("one level over is rejected");
    assert_limit(
        &error,
        "max_xml_depth",
        (MAX_DEPTH + 1) as u64,
        MAX_DEPTH as u64,
    );

    // An authored stack only needs four levels, so real documents are far from
    // the limit.
    let authored = coat_document();
    assert!(LayerStack::from_xml(&authored).is_ok());
}

#[test]
fn deeply_nested_payloads_are_rejected_without_recursion() {
    let deep = nested_document(5_000);
    assert!(
        deep.len() < MAX_BYTES,
        "the depth check must not rely on size"
    );
    let error = LayerStack::from_xml(&deep).expect_err("5000 levels are rejected");
    assert_limit(
        &error,
        "max_xml_depth",
        (MAX_DEPTH + 1) as u64,
        MAX_DEPTH as u64,
    );
}

#[test]
fn nesting_scan_ignores_comments_cdata_instructions_and_quoted_tags() {
    // Markup that looks deeply nested but lives inside opaque spans (comments,
    // CDATA, processing instructions) or inside a quoted attribute value.
    let nested = "<x>".repeat(200);
    let quotes = ">".repeat(200);
    let document = format!(
        "{XML_STACK_HEAD}\
         <!--{nested}-->\
         <?pi data=\"{nested}\"?>\
         <remarks><![CDATA[{nested}]]></remarks>\
         <other name=\"a{quotes}b\"/>\
         <!--{nested}-->\
         {XML_STACK_TAIL}"
    );
    // The document carries no stack element, so a depth rejection here would
    // mean the scan counted markup text as nesting.
    let error = LayerStack::from_xml(&document).expect_err("no stack element");
    assert!(
        !matches!(error, LayerStackError::LimitExceeded { .. }),
        "markup text must not count as nesting: {error}"
    );
    assert!(
        matches!(error, LayerStackError::MalformedDocument { .. })
            && error.to_string().contains("unexpected child element"),
        "the tree validator, not the depth scan, must reject the payload: {error:?}"
    );
}

#[test]
fn self_closing_siblings_do_not_count_as_nesting() {
    let document = format!(
        "<materialx version=\"1.39\">{}</materialx>",
        "<a/>".repeat(1_000)
    );
    let error = LayerStack::from_xml(&document).expect_err("no stack element");
    assert_eq!(error, LayerStackError::MissingStack, "depth stayed at one");
}

#[test]
fn limit_error_names_and_display_are_stable() {
    let cases: [(&str, String, u64, u64); 3] = [
        (
            "max_xml_bytes",
            pad_to(comment_document, MAX_BYTES + 1),
            (MAX_BYTES + 1) as u64,
            MAX_BYTES as u64,
        ),
        (
            "max_layers",
            layers_document(MAX_LAYERS + 1),
            (MAX_LAYERS + 1) as u64,
            MAX_LAYERS as u64,
        ),
        (
            "max_xml_depth",
            nested_document(MAX_DEPTH),
            (MAX_DEPTH + 1) as u64,
            MAX_DEPTH as u64,
        ),
    ];
    for (limit, document, observed, maximum) in cases {
        let error = LayerStack::from_xml(&document).expect_err("document exceeds a limit");
        assert_limit(&error, limit, observed, maximum);
        let text = error.to_string();
        assert!(text.contains(limit), "display names the limit: {text}");
        assert!(
            text.contains(&observed.to_string()),
            "display has observed: {text}"
        );
        assert!(
            text.contains(&maximum.to_string()),
            "display has maximum: {text}"
        );
        let dynamic: &dyn std::error::Error = &error;
        assert!(!dynamic.to_string().is_empty());
    }
}

#[test]
fn content_hash_overflow_in_xml_is_malformed_not_a_panic() {
    let overflow = layer_element("coat").replace("value=\"11\"", "value=\"18446744073709551616\"");
    let error = LayerStack::from_xml(&stack_xml(&overflow)).expect_err("u64 overflow is rejected");
    assert!(
        matches!(error, LayerStackError::MalformedDocument { .. }),
        "unexpected error for an out-of-range content hash: {error:?}"
    );
}

#[test]
fn non_finite_xml_literals_are_rejected_before_a_layer_is_built() {
    for parameter in [
        "interface_eta_a",
        "interface_eta_b",
        "interface_roughness",
        "medium_thickness",
    ] {
        for literal in ["NaN", "inf", "-inf", "1e400", "-1e400"] {
            let current = match parameter {
                "interface_eta_a" => "1",
                "interface_eta_b" => "1.5",
                "medium_thickness" => "0.25",
                _ => "0",
            };
            let original =
                format!("<input name=\"{parameter}\" type=\"float\" value=\"{current}\" />");
            let document = layer_element("coat").replace(
                &original,
                &format!("<input name=\"{parameter}\" type=\"float\" value=\"{literal}\" />"),
            );
            assert_ne!(
                document,
                layer_element("coat"),
                "the literal was substituted"
            );
            let error = LayerStack::from_xml(&stack_xml(&document))
                .expect_err("a non-finite literal is rejected");
            // The XML parser rejects some non-finite literals before the layer
            // is decoded and the decoder rejects the rest; either way the value
            // never reaches a layer.
            assert!(
                matches!(
                    error,
                    LayerStackError::InvalidValue { .. }
                        | LayerStackError::MalformedDocument { .. }
                        | LayerStackError::InvalidXml(_)
                ),
                "unexpected error for {parameter}={literal}: {error:?}"
            );
        }
    }
}

#[test]
fn every_layer_parameter_rejects_hostile_values_without_mutation() {
    // Both non-finite and extreme finite magnitudes, per numeric parameter.
    let mut stack = editable_stack();
    let before = stack.clone();
    for parameter in [
        LayerParameter::InterfaceEtaA,
        LayerParameter::InterfaceEtaB,
        LayerParameter::InterfaceRoughness,
        LayerParameter::MediumThickness,
    ] {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_invalid_value(
                &mut stack,
                &before,
                parameter,
                LayerParameterValue::Scalar(value),
            );
        }
    }
    // Index of refraction and thickness require strictly positive magnitudes.
    for parameter in [LayerParameter::InterfaceEtaA, LayerParameter::InterfaceEtaB] {
        for value in [0.0, -1.0, -f32::MAX] {
            assert_invalid_value(
                &mut stack,
                &before,
                parameter,
                LayerParameterValue::Scalar(value),
            );
        }
    }
    // Roughness is a fraction in `0..=1`.
    for value in [-0.1, 1.1, 2.0, f32::MAX] {
        assert_invalid_value(
            &mut stack,
            &before,
            LayerParameter::InterfaceRoughness,
            LayerParameterValue::Scalar(value),
        );
    }
    assert_invalid_value(
        &mut stack,
        &before,
        LayerParameter::MediumThickness,
        LayerParameterValue::Scalar(-1.0),
    );
    // Absorption is a non-negative color; every component is checked.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5] {
        for slot in 0..3 {
            let mut components = [0.1f32, 0.2, 0.3];
            components[slot] = bad;
            assert_invalid_value(
                &mut stack,
                &before,
                LayerParameter::MediumAbsorption,
                LayerParameterValue::Color(components),
            );
        }
    }
    assert_invalid_value(
        &mut stack,
        &before,
        LayerParameter::SurfaceSchema,
        LayerParameterValue::Schema(ClosureSchemaId::new(0)),
    );
    assert_eq!(stack, before, "no rejected value may alter the stack");

    // Finite, in-range magnitudes stay accepted.
    let mut stack = editable_stack();
    stack
        .set_parameter(
            LAYER_ID,
            LayerParameter::InterfaceEtaA,
            LayerParameterValue::Scalar(f32::MAX),
        )
        .expect("finite positive eta is accepted");
    stack
        .set_parameter(
            LAYER_ID,
            LayerParameter::MediumAbsorption,
            LayerParameterValue::Color([0.0, f32::MAX, 0.0]),
        )
        .expect("finite non-negative absorption is accepted");
    // Content hashes are opaque 64-bit identities with no invalid value.
    for hash in [0u64, u64::MAX] {
        stack
            .set_parameter(
                LAYER_ID,
                LayerParameter::SurfaceContentHash,
                LayerParameterValue::ContentHash(hash),
            )
            .expect("any content hash is accepted");
    }

    // Every parameter rejects a value of the wrong kind, mutating nothing.
    for parameter in LayerParameter::ALL {
        let wrong = match parameter {
            LayerParameter::SurfaceSchema | LayerParameter::SurfaceContentHash => {
                LayerParameterValue::Scalar(1.0)
            }
            _ => LayerParameterValue::ContentHash(1),
        };
        let mut stack = editable_stack();
        let before = stack.clone();
        let error = stack
            .set_parameter(LAYER_ID, parameter, wrong)
            .expect_err("a mismatched value kind is rejected");
        assert!(
            matches!(
                error,
                LayerStackError::MismatchedValue { parameter: rejected, .. } if rejected == parameter
            ),
            "unexpected error for {parameter:?}: {error:?}"
        );
        assert_eq!(stack, before, "a rejected kind must not alter the stack");
    }
}

const LAYER_ID: &str = "coat";

fn editable_stack() -> LayerStack {
    coat_stack()
}

fn assert_invalid_value(
    stack: &mut LayerStack,
    before: &LayerStack,
    parameter: LayerParameter,
    value: LayerParameterValue,
) {
    let error = stack
        .set_parameter(LAYER_ID, parameter, value)
        .expect_err("hostile value must be rejected");
    match error {
        LayerStackError::InvalidValue {
            parameter: rejected,
            ref reason,
        } => {
            assert_eq!(rejected, parameter);
            assert!(!reason.is_empty(), "the rejection explains itself");
        }
        other => panic!("expected InvalidValue for {parameter:?} = {value:?}, got {other:?}"),
    }
    assert_eq!(
        stack, before,
        "a rejected {parameter:?} must leave the stack unchanged"
    );
}

/// Deterministic xorshift64 generator; no external dependency.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        assert!(seed != 0, "xorshift requires a non-zero seed");
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        let mut state = self.0;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        self.0 = state;
        state
    }

    fn below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next() % bound as u64) as usize
    }

    fn pick<'a>(&mut self, items: &'a [&'a str]) -> &'a str {
        items[self.below(items.len())]
    }
}

/// Rounds `index` down to a UTF-8 boundary so slicing never panics.
fn boundary(text: &str, index: usize) -> usize {
    let mut index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn truncate_at(text: &str, rng: &mut Rng) -> String {
    let point = boundary(text, rng.below(text.len() + 1));
    text[..point].to_owned()
}

const HOSTILE_TOKENS: [&str; 20] = [
    "<",
    ">",
    "/>",
    "</x>",
    "<x>",
    "]]>",
    "<!--",
    "-->",
    "&amp;",
    "&",
    "\"",
    "'",
    "é",
    "中",
    "𝄞",
    "\u{0}",
    "18446744073709551616",
    "NaN",
    "inf",
    "name=\"interface_eta_a\" type=\"float\" value=\"-0.5\"",
];

fn insert_token(text: &str, rng: &mut Rng) -> String {
    let point = boundary(text, rng.below(text.len() + 1));
    let token = rng.pick(&HOSTILE_TOKENS);
    let mut result = String::with_capacity(text.len() + token.len());
    result.push_str(&text[..point]);
    result.push_str(token);
    result.push_str(&text[point..]);
    result
}

fn duplicate_span(text: &str, rng: &mut Rng) -> String {
    if text.is_empty() {
        return String::new();
    }
    let start = boundary(text, rng.below(text.len()));
    let end = boundary(text, start + rng.below(text.len() - start + 1));
    let mut result = String::with_capacity(text.len() + (end - start));
    result.push_str(&text[..end]);
    result.push_str(&text[start..end]);
    result.push_str(&text[end..]);
    result
}

fn delete_span(text: &str, rng: &mut Rng) -> String {
    if text.is_empty() {
        return String::new();
    }
    let start = boundary(text, rng.below(text.len()));
    let end = boundary(text, start + rng.below(text.len() - start + 1));
    let mut result = String::with_capacity(text.len() - (end - start));
    result.push_str(&text[..start]);
    result.push_str(&text[end..]);
    result
}

fn long_text(text: &str, rng: &mut Rng) -> String {
    let point = boundary(text, rng.below(text.len() + 1));
    let run = "x".repeat(1 + rng.below(512));
    let mut result = String::with_capacity(text.len() + run.len());
    result.push_str(&text[..point]);
    result.push_str(&run);
    result.push_str(&text[point..]);
    result
}

fn deepen(text: &str, rng: &mut Rng) -> String {
    let levels = 1 + rng.below(40);
    let point = boundary(text, rng.below(text.len() + 1));
    let mut result = String::with_capacity(text.len() + levels * 8);
    result.push_str(&text[..point]);
    result.push_str(&"<x>".repeat(levels));
    result.push_str(&text[point..]);
    result.push_str(&"</x>".repeat(levels));
    result
}

fn duplicate_tags(text: &str, rng: &mut Rng) -> String {
    let token = rng.pick(&[
        "<prism_layer name=\"dup\">",
        "</prism_layer>",
        "<input name=\"interface_eta_a\" type=\"float\" value=\"1\" />",
        "<prism_layer_stack name=\"dup\" graph=\"g\" version=\"1\">",
        "<materialx version=\"1.39\">",
    ]);
    let count = 1 + rng.below(4);
    let point = boundary(text, rng.below(text.len() + 1));
    let mut result = String::with_capacity(text.len() + count * token.len());
    result.push_str(&text[..point]);
    for _ in 0..count {
        result.push_str(token);
    }
    result.push_str(&text[point..]);
    result
}

/// Inserts markup that leaves a well-formed document well-formed, so the
/// accept-and-round-trip path is exercised as often as the reject path.
fn benign_padding(text: &str, rng: &mut Rng) -> String {
    let token = rng.pick(&[
        "\n",
        " ",
        "\t",
        "\r\n",
        "<!-- pad -->",
        "<?pi data?>",
        "&#65;",
    ]);
    let point = boundary(text, rng.below(text.len() + 1));
    let mut result = String::with_capacity(text.len() + token.len());
    result.push_str(&text[..point]);
    result.push_str(token);
    result.push_str(&text[point..]);
    result
}

/// Grows a document to just at or just past the byte limit.
fn pad_past_limit(text: &str, rng: &mut Rng) -> String {
    let target = MAX_BYTES + rng.below(8);
    let mut result = text.to_owned();
    if result.len() < target {
        result.push_str(&"x".repeat(target - result.len()));
    }
    result
}

fn mutate(text: &str, rng: &mut Rng) -> String {
    match rng.below(9) {
        0 => truncate_at(text, rng),
        1 => insert_token(text, rng),
        2 => duplicate_span(text, rng),
        3 => delete_span(text, rng),
        4 => long_text(text, rng),
        5 => deepen(text, rng),
        6 => duplicate_tags(text, rng),
        7 => benign_padding(text, rng),
        _ => pad_past_limit(text, rng),
    }
}

fn commented_document() -> String {
    format!(
        "{XML_STACK_HEAD}<!-- layer stack -->{}{}<!-- trailer -->{XML_STACK_TAIL}",
        layer_element("l0"),
        layer_element("l1")
    )
}

#[test]
fn structured_mutations_never_panic_and_accepted_documents_round_trip() {
    let mut rng = Rng::new(0x5eed_c0de_1234_5678);
    let corpus = [
        coat_document(),
        commented_document(),
        coat_stack().to_xml().expect("export the reference stack"),
    ];
    assert_eq!(
        LayerStack::from_xml(&corpus[0]).expect("corpus documents parse"),
        coat_stack(),
        "the reference document decodes to the reference stack"
    );
    assert_eq!(
        LayerStack::from_xml(&corpus[1])
            .expect("commented document parses")
            .layer_count(),
        2,
        "comments and padding do not disturb decoding"
    );
    assert_eq!(
        LayerStack::from_xml(&corpus[2]).expect("exported document parses"),
        coat_stack(),
        "an exported stack re-reads to itself"
    );

    const CASES: usize = 2_500;
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    let mut limited = 0usize;
    for case in 0..CASES {
        if case % 10 == 0 {
            // Every tenth case is an unmutated document: the accept path is
            // covered deterministically, not only by lucky mutations.
            let parsed = LayerStack::from_xml(&corpus[case / 10 % corpus.len()])
                .expect("unmutated corpus parses");
            let exported = parsed.to_xml().expect("unmutated corpus exports");
            assert_eq!(
                LayerStack::from_xml(&exported).expect("re-parse"),
                parsed,
                "unmutated round-trip is idempotent"
            );
            accepted += 1;
            continue;
        }
        let mut text = corpus[case % corpus.len()].clone();
        for _ in 0..=rng.below(4) {
            text = mutate(&text, &mut rng);
        }
        if text.len() > MAX_BYTES + 4_096 {
            // Keep memory bounded; the trimmed payload still exceeds the byte
            // limit, so the limit rejection stays covered.
            let mut rng = Rng(0x1234_5678_9abc_def1);
            text = truncate_at(&text, &mut rng);
        }

        let outcome = catch_unwind(AssertUnwindSafe(|| LayerStack::from_xml(&text)));
        let parsed = match outcome {
            Ok(result) => result,
            Err(_) => panic!("from_xml panicked for case {case} on input {text:?}"),
        };
        match parsed {
            Err(error) => {
                rejected += 1;
                if matches!(error, LayerStackError::LimitExceeded { .. }) {
                    limited += 1;
                    // Limit errors always carry a stable name and ordered values.
                    let (name, observed, maximum) = limit_fields(&error);
                    assert!(
                        matches!(name, "max_xml_bytes" | "max_layers" | "max_xml_depth"),
                        "unexpected limit name {name} for case {case}"
                    );
                    assert!(observed > maximum, "observed must exceed maximum: {error}");
                }
                assert!(
                    !error.to_string().is_empty(),
                    "errors render a message for case {case}"
                );
            }
            Ok(parsed) => {
                accepted += 1;
                let exported = catch_unwind(AssertUnwindSafe(|| parsed.to_xml()))
                    .unwrap_or_else(|_| panic!("to_xml panicked for case {case}"));
                let exported = exported
                    .unwrap_or_else(|error| panic!("to_xml failed for case {case}: {error}"));
                let reparsed = catch_unwind(AssertUnwindSafe(|| LayerStack::from_xml(&exported)))
                    .unwrap_or_else(|_| panic!("re-parse panicked for case {case}"));
                let reparsed = reparsed
                    .unwrap_or_else(|error| panic!("round-trip failed for case {case}: {error}"));
                assert_eq!(reparsed, parsed, "round-trip is idempotent for case {case}");
                assert_eq!(
                    reparsed.to_xml().expect("re-export"),
                    exported,
                    "serialisation is stable for case {case}"
                );
            }
        }
    }

    assert_eq!(accepted + rejected, CASES);
    assert!(
        accepted >= 250,
        "the accept path must be exercised, saw {accepted}"
    );
    assert!(
        rejected >= 250,
        "the reject path must be exercised, saw {rejected}"
    );
    assert!(
        limited >= 1,
        "at least one payload must hit a hard limit, saw {limited}"
    );
    println!(
        "fuzz: {CASES} cases, {accepted} accepted, {rejected} rejected, {limited} limit rejections"
    );
}
