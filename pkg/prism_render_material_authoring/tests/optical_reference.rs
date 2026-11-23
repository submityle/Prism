use prism_render_architecture::reference_pt::layered::{
    InterfaceSpec, LayerNode, MediumSpec, TerminalResponse,
};
use prism_render_architecture::reference_pt::Vec3;
use prism_render_material::{ClosureSchemaId, OpticalBudget, OpticalGraphBuilder};
use prism_render_material_authoring::{
    resolve_optical_program, OpticalParameterPayload, OpticalParameterSchema,
    OpticalParameterValue, OpticalReferenceError, OpticalSchemaError, SchemaAwareTerminalResolver,
    TerminalResponseResolver,
};

fn resolver() -> TerminalResponseResolver {
    resolver_for(ClosureSchemaId::new(7))
}

fn resolver_for(schema: ClosureSchemaId) -> TerminalResponseResolver {
    let mut resolver = TerminalResponseResolver::new();
    resolver.insert_for_schema(
        schema,
        11,
        TerminalResponse::new(Vec3::splat(0.08), Vec3::splat(0.78)),
    );
    resolver.insert_for_schema(
        schema,
        22,
        TerminalResponse::new(Vec3::splat(0.16), Vec3::splat(0.64)),
    );
    resolver
}

fn layered_program(absorption: [f32; 3], thickness: f32) -> prism_render_material::OpticalProgram {
    let mut builder = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(7);
    let top = builder
        .surface_with_content_hash(schema, 11)
        .expect("top terminal");
    let bottom = builder
        .surface_with_content_hash(schema, 22)
        .expect("bottom terminal");
    let interface = builder.interface(1.0, 1.5).expect("interface");
    let medium = builder.medium(absorption, thickness).expect("medium");
    let root = builder
        .layer(top, bottom, interface, medium)
        .expect("layer");
    builder
        .finish(root, OpticalBudget::default())
        .expect("admitted layer program")
}

#[test]
fn layer_consumption_retains_all_four_optical_inputs() {
    let program = layered_program([2.0, 3.0, 4.0], 0.25);
    let reference = resolve_optical_program(&program, &resolver()).expect("reference graph");

    match reference.root() {
        LayerNode::ComposedLayer {
            top,
            bottom,
            interface,
            medium,
        } => {
            assert!(matches!(top.as_ref(), LayerNode::Terminal(_)));
            assert!(matches!(bottom.as_ref(), LayerNode::Terminal(_)));
            assert_eq!(*interface, InterfaceSpec::new(1.0, 1.5));
            assert_eq!(*medium, MediumSpec::new(Vec3::new(2.0, 3.0, 4.0), 0.25));
        }
        other => panic!("expected explicit composed layer, got {other:?}"),
    }

    let response = reference.evaluate(0.8).expect("evaluate composed layer");
    assert!(response.reflectance.is_finite());
    assert!(response.transmittance.is_finite());
    assert!(response.absorbed.is_finite());
}

#[test]
fn medium_is_consumed_and_changes_transport() {
    let clear = resolve_optical_program(&layered_program([0.0; 3], 0.25), &resolver())
        .expect("clear reference")
        .evaluate(0.8)
        .expect("clear response");
    let absorbing = resolve_optical_program(&layered_program([8.0, 8.0, 8.0], 0.25), &resolver())
        .expect("absorbing reference")
        .evaluate(0.8)
        .expect("absorbing response");
    assert!(absorbing.transmittance.x < clear.transmittance.x);
    assert!(absorbing.transmittance.y < clear.transmittance.y);
    assert!(absorbing.transmittance.z < clear.transmittance.z);
}

#[test]
fn mix_is_consumed_as_response_composition() {
    let mut builder = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(11);
    let left = builder
        .surface_with_content_hash(schema, 11)
        .expect("left terminal");
    let right = builder
        .surface_with_content_hash(schema, 22)
        .expect("right terminal");
    let weight = builder.scalar(0.25).expect("mix weight");
    let root = builder.mix(left, right, weight).expect("mix root");
    let program = builder
        .finish(root, OpticalBudget::default())
        .expect("admitted mix program");
    let response = resolve_optical_program(&program, &resolver_for(schema))
        .expect("mix reference")
        .evaluate(1.0)
        .expect("mix response");
    assert!((response.reflectance.x - 0.1).abs() < 1.0e-6);
    assert!((response.transmittance.x - 0.745).abs() < 1.0e-6);
}

#[test]
fn coverage_is_deterministic_and_does_not_scale_transport() {
    let mut builder = OpticalGraphBuilder::new();
    let terminal = builder
        .surface_with_content_hash(ClosureSchemaId::new(8), 11)
        .expect("terminal");
    let mask = builder.coverage_mask(0.25).expect("coverage");
    let root = builder.coverage(terminal, mask).expect("coverage root");
    let program = builder
        .finish(root, OpticalBudget::default())
        .expect("admitted coverage program");
    let first = resolve_optical_program(&program, &resolver_for(ClosureSchemaId::new(8)))
        .expect("first reference");
    let second = resolve_optical_program(&program, &resolver_for(ClosureSchemaId::new(8)))
        .expect("second reference");
    assert_eq!(first, second);
    assert_eq!(first.coverage(), 0.25);

    let response = first.evaluate(1.0).expect("coverage response");
    assert_eq!(response.coverage, 0.25);
    assert_eq!(response.reflectance, Vec3::splat(0.08));
    assert_eq!(response.transmittance, Vec3::splat(0.78));
}

#[test]
fn missing_terminal_fails_closed() {
    let mut builder = OpticalGraphBuilder::new();
    let root = builder
        .surface_with_content_hash(ClosureSchemaId::new(9), 999)
        .expect("terminal");
    let program = builder
        .finish(root, OpticalBudget::default())
        .expect("admitted terminal program");
    let error = resolve_optical_program(&program, &TerminalResponseResolver::new())
        .expect_err("unresolved terminal must fail closed");
    assert_eq!(
        error,
        OpticalReferenceError::MissingTerminal {
            node: root.node_id(),
            content_hash: 999,
            schema: ClosureSchemaId::new(9),
        }
    );
}

#[test]
fn parameter_blend_fails_closed_instead_of_becoming_response_mix() {
    let mut builder = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(10);
    let a = builder
        .surface_with_content_hash(schema, 11)
        .expect("first terminal");
    let b = builder
        .surface_with_content_hash(schema, 22)
        .expect("second terminal");
    let weight = builder.scalar(0.5).expect("blend weight");
    let root = builder
        .parameter_blend(a, b, weight)
        .expect("parameter blend admission");
    let program = builder
        .finish(root, OpticalBudget::default())
        .expect("admitted parameter blend");
    let error = resolve_optical_program(&program, &resolver_for(schema))
        .expect_err("parameter blend must not be approximated");
    assert_eq!(
        error,
        OpticalReferenceError::ParameterBlendUnavailable {
            node: root.node_id(),
        }
    );
}

struct QuadraticRoughnessSchema;

impl OpticalParameterSchema for QuadraticRoughnessSchema {
    fn evaluate(
        &self,
        payload: &OpticalParameterPayload,
    ) -> Result<TerminalResponse, OpticalSchemaError> {
        let roughness =
            payload
                .scalar("roughness")
                .ok_or_else(|| OpticalSchemaError::TypeMismatch {
                    field: "roughness".to_owned(),
                })?;
        let reflectance = roughness * roughness;
        Ok(TerminalResponse::new(
            Vec3::splat(reflectance),
            Vec3::splat(1.0 - reflectance),
        ))
    }
}

fn roughness_payload(value: f32) -> OpticalParameterPayload {
    OpticalParameterPayload::new()
        .with_field("roughness", OpticalParameterValue::Scalar(value))
        .expect("valid roughness payload")
}

struct InvalidBlendResponseSchema;

impl OpticalParameterSchema for InvalidBlendResponseSchema {
    fn evaluate(
        &self,
        _payload: &OpticalParameterPayload,
    ) -> Result<TerminalResponse, OpticalSchemaError> {
        Ok(TerminalResponse::new(Vec3::splat(0.2), Vec3::splat(0.7)))
    }

    fn resolve_parameter_blend(
        &self,
        _a: &OpticalParameterPayload,
        _b: &OpticalParameterPayload,
        _weight: f32,
    ) -> Result<TerminalResponse, OpticalSchemaError> {
        Ok(TerminalResponse::new(Vec3::splat(0.8), Vec3::splat(0.8)))
    }
}

#[test]
fn schema_aware_parameter_blend_revalidates_custom_response_before_reference_admission() {
    let mut builder = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(15);
    let a = builder
        .surface_with_content_hash(schema, 501)
        .expect("first terminal");
    let b = builder
        .surface_with_content_hash(schema, 502)
        .expect("second terminal");
    let weight = builder.scalar(0.5).expect("blend weight");
    let root = builder
        .parameter_blend(a, b, weight)
        .expect("parameter blend admission");
    let program = builder
        .finish(root, OpticalBudget::default())
        .expect("admitted parameter blend");

    let mut resolver = SchemaAwareTerminalResolver::new();
    resolver
        .register_schema(schema, InvalidBlendResponseSchema)
        .expect("schema registration");
    resolver
        .register_terminal(schema, 501, roughness_payload(0.0))
        .expect("first payload registration");
    resolver
        .register_terminal(schema, 502, roughness_payload(1.0))
        .expect("second payload registration");

    let error = resolve_optical_program(&program, &resolver)
        .expect_err("invalid custom response must fail closed");
    assert!(matches!(
        error,
        OpticalReferenceError::ParameterBlendRejected { node, source }
            if node == root.node_id()
                && source == OpticalSchemaError::InvalidResponse
    ));
}

#[test]
fn schema_aware_parameter_blend_evaluates_authored_fields_before_transport() {
    let mut builder = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(12);
    let a = builder
        .surface_with_content_hash(schema, 101)
        .expect("first terminal");
    let b = builder
        .surface_with_content_hash(schema, 202)
        .expect("second terminal");
    let weight = builder.scalar(0.5).expect("blend weight");
    let root = builder
        .parameter_blend(a, b, weight)
        .expect("parameter blend admission");
    let program = builder
        .finish(root, OpticalBudget::default())
        .expect("admitted parameter blend");

    let mut resolver = SchemaAwareTerminalResolver::new();
    resolver
        .register_schema(schema, QuadraticRoughnessSchema)
        .expect("schema registration");
    resolver
        .register_terminal(schema, 101, roughness_payload(0.0))
        .expect("first payload registration");
    resolver
        .register_terminal(schema, 202, roughness_payload(1.0))
        .expect("second payload registration");

    let response = resolve_optical_program(&program, &resolver)
        .expect("schema-aware reference graph")
        .evaluate(1.0)
        .expect("schema-aware response");

    // Field blending gives (0.5)^2 = 0.25. Response-space Mix would give
    // 0.5, so this assertion guards the semantic distinction.
    assert!((response.reflectance.x - 0.25).abs() < 1.0e-6);
    assert!((response.transmittance.x - 0.75).abs() < 1.0e-6);
}

#[test]
fn schema_aware_parameter_blend_resolves_nested_parameter_payloads() {
    let mut builder = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(14);
    let a = builder
        .surface_with_content_hash(schema, 401)
        .expect("first terminal");
    let b = builder
        .surface_with_content_hash(schema, 402)
        .expect("second terminal");
    let inner_weight = builder.scalar(0.5).expect("inner weight");
    let inner = builder
        .parameter_blend(a, b, inner_weight)
        .expect("inner parameter blend");
    let c = builder
        .surface_with_content_hash(schema, 403)
        .expect("third terminal");
    let outer_weight = builder.scalar(0.5).expect("outer weight");
    let root = builder
        .parameter_blend(inner, c, outer_weight)
        .expect("outer parameter blend");
    let program = builder
        .finish(root, OpticalBudget::default())
        .expect("admitted nested parameter blend");

    let mut resolver = SchemaAwareTerminalResolver::new();
    resolver
        .register_schema(schema, QuadraticRoughnessSchema)
        .expect("schema registration");
    resolver
        .register_terminal(schema, 401, roughness_payload(0.0))
        .expect("first payload registration");
    resolver
        .register_terminal(schema, 402, roughness_payload(1.0))
        .expect("second payload registration");
    resolver
        .register_terminal(schema, 403, roughness_payload(1.0))
        .expect("third payload registration");

    let response = resolve_optical_program(&program, &resolver)
        .expect("nested schema-aware reference graph")
        .evaluate(1.0)
        .expect("nested schema-aware response");
    // The inner payload is 0.5 and the outer payload is 0.75; the schema
    // evaluator therefore returns 0.75^2 rather than mixing endpoint output.
    assert!((response.reflectance.x - 0.5625).abs() < 1.0e-6);
    assert!((response.transmittance.x - 0.4375).abs() < 1.0e-6);
}

#[test]
fn schema_aware_parameter_blend_rejects_response_only_endpoints() {
    let mut builder = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(13);
    let a = builder
        .surface_with_content_hash(schema, 301)
        .expect("first terminal");
    let b = builder
        .surface_with_content_hash(schema, 302)
        .expect("second terminal");
    let weight = builder.scalar(0.5).expect("blend weight");
    let root = builder
        .parameter_blend(a, b, weight)
        .expect("parameter blend admission");
    let program = builder
        .finish(root, OpticalBudget::default())
        .expect("admitted parameter blend");

    let mut resolver = SchemaAwareTerminalResolver::new();
    resolver
        .register_schema(schema, QuadraticRoughnessSchema)
        .expect("schema registration");
    resolver
        .register_terminal_response(
            schema,
            301,
            TerminalResponse::new(Vec3::ZERO, Vec3::splat(1.0)),
        )
        .expect("first response registration");
    resolver
        .register_terminal_response(
            schema,
            302,
            TerminalResponse::new(Vec3::splat(1.0), Vec3::ZERO),
        )
        .expect("second response registration");

    let error = resolve_optical_program(&program, &resolver)
        .expect_err("response-only endpoints must not become a mix");
    assert_eq!(
        error,
        OpticalReferenceError::ParameterBlendUnavailable {
            node: root.node_id(),
        }
    );
}

#[test]
fn schema_registration_uses_exact_schema_for_same_content_hash() {
    let schema_a = ClosureSchemaId::new(21);
    let schema_b = ClosureSchemaId::new(22);
    let mut resolver = TerminalResponseResolver::new();
    resolver.insert_for_schema(
        schema_a,
        777,
        TerminalResponse::new(Vec3::splat(0.1), Vec3::splat(0.9)),
    );
    resolver.insert_for_schema(
        schema_b,
        777,
        TerminalResponse::new(Vec3::splat(0.2), Vec3::splat(0.8)),
    );

    let mut builder = OpticalGraphBuilder::new();
    let root = builder
        .surface_with_content_hash(schema_b, 777)
        .expect("terminal");
    let program = builder
        .finish(root, OpticalBudget::default())
        .expect("admitted terminal");
    let response = resolve_optical_program(&program, &resolver)
        .expect("schema-specific terminal")
        .evaluate(1.0)
        .expect("terminal response");
    assert_eq!(response.reflectance, Vec3::splat(0.2));
}
