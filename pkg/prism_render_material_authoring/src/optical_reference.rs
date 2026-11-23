//! Authoring-side consumer for the admitted optical program.
//!
//! This is the only boundary that resolves runtime terminal content into the
//! independent path-traced layered oracle. Every admitted node is either
//! represented explicitly or rejected; in particular, parameter-shaped
//! blending is never approximated as response mixing.

use std::collections::BTreeMap;

use prism_render_architecture::reference_pt::layered::{
    InterfaceSpec, LayerError, LayerNode, LayeredReference, MediumSpec, TerminalResponse,
};
use prism_render_architecture::reference_pt::Vec3;
use prism_render_material::{
    ClosureSchemaId, OpticalNode, OpticalNodeId, OpticalOp, OpticalProgram, OpticalTerminalPayload,
    OpticalTerminalResolver,
};

/// A typed value in the minimal parameter payload carried by the reference
/// resolver.
///
/// The optical IR deliberately stores a stable terminal content key rather
/// than copying a material's full authored fields into every graph node. The
/// resolver therefore supplies the typed payload at publication time. Scalar
/// and RGB/vector fields cover the numeric fields needed by the reference
/// schemas; a schema can reject or extend interpolation semantics through
/// [`OpticalParameterSchema::blend_payload`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OpticalParameterValue {
    /// A finite scalar field.
    Scalar(f32),
    /// Three finite numeric components, normally an RGB or vector field.
    Vec3([f32; 3]),
}

impl OpticalParameterValue {
    fn validate(self, field: &str) -> Result<(), OpticalSchemaError> {
        let finite = match self {
            Self::Scalar(value) => value.is_finite(),
            Self::Vec3(values) => values.into_iter().all(f32::is_finite),
        };
        finite
            .then_some(())
            .ok_or_else(|| OpticalSchemaError::NonFiniteField {
                field: field.to_owned(),
            })
    }
}

/// The typed authored fields for one terminal closure.
///
/// This payload is intentionally separate from [`TerminalResponse`]. A
/// response is the result of evaluating a schema; it is not valid input to a
/// `ParameterBlend`, because blending responses would change the meaning to
/// the distinct [`OpticalOp::Mix`] operation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OpticalParameterPayload {
    fields: BTreeMap<String, OpticalParameterValue>,
}

impl OpticalParameterPayload {
    /// Creates an empty typed payload.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds or replaces one typed field after validating its numeric value.
    pub fn insert(
        &mut self,
        field: impl Into<String>,
        value: OpticalParameterValue,
    ) -> Result<(), OpticalSchemaError> {
        let field = field.into();
        if field.is_empty() {
            return Err(OpticalSchemaError::EmptyFieldName);
        }
        value.validate(&field)?;
        self.fields.insert(field, value);
        Ok(())
    }

    /// Returns a payload with one field added.
    pub fn with_field(
        mut self,
        field: impl Into<String>,
        value: OpticalParameterValue,
    ) -> Result<Self, OpticalSchemaError> {
        self.insert(field, value)?;
        Ok(self)
    }

    /// Returns the value of a named field.
    #[must_use]
    pub fn get(&self, field: &str) -> Option<OpticalParameterValue> {
        self.fields.get(field).copied()
    }

    /// Returns a scalar field, if it exists with the requested type.
    #[must_use]
    pub fn scalar(&self, field: &str) -> Option<f32> {
        match self.get(field) {
            Some(OpticalParameterValue::Scalar(value)) => Some(value),
            _ => None,
        }
    }

    /// Returns a three-component field, if it exists with the requested type.
    #[must_use]
    pub fn vec3(&self, field: &str) -> Option<[f32; 3]> {
        match self.get(field) {
            Some(OpticalParameterValue::Vec3(value)) => Some(value),
            _ => None,
        }
    }

    /// Linearly blends matching numeric fields without evaluating transport.
    ///
    /// Schema implementations can override this when a field has a
    /// schema-specific interpolation rule. The default is deliberately strict:
    /// both payloads must have the same field set and field types, and the
    /// weight must be the admitted unit-interval value.
    pub fn linear_blend(&self, other: &Self, weight: f32) -> Result<Self, OpticalSchemaError> {
        if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
            return Err(OpticalSchemaError::InvalidWeight);
        }
        if self.fields.len() != other.fields.len() {
            return Err(OpticalSchemaError::FieldSetMismatch {
                field: first_field_difference(self, other),
            });
        }

        let mut blended = Self::new();
        for (field, left) in &self.fields {
            let Some(right) = other.fields.get(field) else {
                return Err(OpticalSchemaError::FieldSetMismatch {
                    field: field.clone(),
                });
            };
            let value = match (left, right) {
                (OpticalParameterValue::Scalar(left), OpticalParameterValue::Scalar(right)) => {
                    OpticalParameterValue::Scalar(left.mul_add(1.0 - weight, right * weight))
                }
                (OpticalParameterValue::Vec3(left), OpticalParameterValue::Vec3(right)) => {
                    OpticalParameterValue::Vec3([
                        left[0].mul_add(1.0 - weight, right[0] * weight),
                        left[1].mul_add(1.0 - weight, right[1] * weight),
                        left[2].mul_add(1.0 - weight, right[2] * weight),
                    ])
                }
                _ => {
                    return Err(OpticalSchemaError::TypeMismatch {
                        field: field.clone(),
                    });
                }
            };
            blended.insert(field.clone(), value)?;
        }
        Ok(blended)
    }
}

fn first_field_difference(
    left: &OpticalParameterPayload,
    right: &OpticalParameterPayload,
) -> String {
    left.fields
        .keys()
        .chain(right.fields.keys())
        .find(|field| left.fields.contains_key(*field) != right.fields.contains_key(*field))
        .cloned()
        .unwrap_or_default()
}

/// Errors raised while constructing or evaluating a typed optical payload.
#[derive(Clone, Debug, PartialEq)]
pub enum OpticalSchemaError {
    /// A field name was empty.
    EmptyFieldName,
    /// A blend weight was not finite or was outside `[0, 1]`.
    InvalidWeight,
    /// The two payloads did not contain the same field set.
    FieldSetMismatch {
        /// First field whose presence differed.
        field: String,
    },
    /// The two payloads used different value types for one field.
    TypeMismatch {
        /// Field with the incompatible types.
        field: String,
    },
    /// A numeric field contained a non-finite value.
    NonFiniteField {
        /// Invalid field name.
        field: String,
    },
    /// A schema evaluator returned a response outside the passive contract.
    InvalidResponse,
}

impl core::fmt::Display for OpticalSchemaError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyFieldName => formatter.write_str("optical parameter field name is empty"),
            Self::InvalidWeight => formatter.write_str("optical parameter blend weight is invalid"),
            Self::FieldSetMismatch { field } => {
                write!(
                    formatter,
                    "optical parameter field set differs at '{field}'"
                )
            }
            Self::TypeMismatch { field } => {
                write!(
                    formatter,
                    "optical parameter field '{field}' has incompatible types"
                )
            }
            Self::NonFiniteField { field } => {
                write!(formatter, "optical parameter field '{field}' is not finite")
            }
            Self::InvalidResponse => {
                formatter.write_str("schema evaluator returned an invalid response")
            }
        }
    }
}

impl std::error::Error for OpticalSchemaError {}

/// Evaluates one closure schema for the independent reference.
pub trait OpticalParameterSchema: Send + Sync {
    /// Evaluates authored fields into a transport response.
    fn evaluate(
        &self,
        payload: &OpticalParameterPayload,
    ) -> Result<TerminalResponse, OpticalSchemaError>;

    /// Blends authored fields before evaluation.
    ///
    /// The default is field-wise numeric interpolation. Implementations may
    /// override this for schema-defined rules such as remapped roughness, but
    /// must return a payload rather than a pre-blended [`TerminalResponse`].
    fn blend_payload(
        &self,
        a: &OpticalParameterPayload,
        b: &OpticalParameterPayload,
        weight: f32,
    ) -> Result<OpticalParameterPayload, OpticalSchemaError> {
        a.linear_blend(b, weight)
    }

    /// Performs authored-field blending and then evaluates the resulting
    /// schema payload. This is the only path used for `ParameterBlend`.
    fn resolve_parameter_blend(
        &self,
        a: &OpticalParameterPayload,
        b: &OpticalParameterPayload,
        weight: f32,
    ) -> Result<TerminalResponse, OpticalSchemaError> {
        let payload = self.blend_payload(a, b, weight)?;
        validate_payload(&payload)?;
        let response = self.evaluate(&payload)?;
        validate_terminal_response(response)?;
        Ok(response)
    }
}

/// Registration failure for [`SchemaAwareTerminalResolver`].
#[derive(Clone, Debug, PartialEq)]
pub enum OpticalSchemaRegistrationError {
    /// Schema id zero is reserved by the optical IR.
    ReservedSchema,
    /// A schema evaluator was already registered for this id.
    DuplicateSchema(ClosureSchemaId),
    /// A terminal payload/response was already registered for this identity.
    DuplicateTerminal {
        /// Schema identity.
        schema: ClosureSchemaId,
        /// Terminal content identity.
        content_hash: u64,
    },
    /// A typed payload was invalid.
    InvalidPayload(OpticalSchemaError),
    /// A direct terminal response was outside the passive contract.
    InvalidResponse,
}

impl core::fmt::Display for OpticalSchemaRegistrationError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ReservedSchema => formatter.write_str("schema id zero is reserved"),
            Self::DuplicateSchema(schema) => {
                write!(formatter, "schema {} is already registered", schema.get())
            }
            Self::DuplicateTerminal {
                schema,
                content_hash,
            } => write!(
                formatter,
                "terminal schema {} content {} is already registered",
                schema.get(),
                content_hash
            ),
            Self::InvalidPayload(source) => {
                write!(formatter, "invalid optical parameter payload: {source}")
            }
            Self::InvalidResponse => formatter.write_str("invalid optical terminal response"),
        }
    }
}

impl std::error::Error for OpticalSchemaRegistrationError {}

/// A deterministic schema-aware terminal registry for the path-traced
/// reference.
///
/// Each `(schema, content_hash)` entry is either an authored parameter payload
/// or an already-resolved response. `ParameterBlend` accepts only the former,
/// invokes the registered schema evaluator, and therefore cannot accidentally
/// turn into response-space `Mix`.
pub struct SchemaAwareTerminalResolver {
    schemas: BTreeMap<ClosureSchemaId, Box<dyn OpticalParameterSchema>>,
    terminals: BTreeMap<(ClosureSchemaId, u64), RegisteredTerminal>,
}

#[derive(Clone, Debug, PartialEq)]
enum RegisteredTerminal {
    Payload(OpticalParameterPayload),
    Response(TerminalResponse),
}

impl Default for SchemaAwareTerminalResolver {
    fn default() -> Self {
        Self {
            schemas: BTreeMap::new(),
            terminals: BTreeMap::new(),
        }
    }
}

impl SchemaAwareTerminalResolver {
    /// Creates an empty schema-aware registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers the evaluator for one closure schema.
    pub fn register_schema<S: OpticalParameterSchema + 'static>(
        &mut self,
        schema: ClosureSchemaId,
        evaluator: S,
    ) -> Result<(), OpticalSchemaRegistrationError> {
        if schema.get() == 0 {
            return Err(OpticalSchemaRegistrationError::ReservedSchema);
        }
        if self.schemas.contains_key(&schema) {
            return Err(OpticalSchemaRegistrationError::DuplicateSchema(schema));
        }
        self.schemas.insert(schema, Box::new(evaluator));
        Ok(())
    }

    /// Registers authored fields for an exact schema/content identity.
    pub fn register_terminal(
        &mut self,
        schema: ClosureSchemaId,
        content_hash: u64,
        payload: OpticalParameterPayload,
    ) -> Result<(), OpticalSchemaRegistrationError> {
        validate_schema_id(schema)?;
        validate_payload(&payload).map_err(OpticalSchemaRegistrationError::InvalidPayload)?;
        self.insert_terminal(schema, content_hash, RegisteredTerminal::Payload(payload))
    }

    /// Registers an already-resolved response for an exact identity.
    ///
    /// Such an entry can be used by direct terminals, but it is intentionally
    /// not eligible as an endpoint of `ParameterBlend`.
    pub fn register_terminal_response(
        &mut self,
        schema: ClosureSchemaId,
        content_hash: u64,
        response: TerminalResponse,
    ) -> Result<(), OpticalSchemaRegistrationError> {
        validate_schema_id(schema)?;
        validate_terminal_response(response)
            .map_err(|_| OpticalSchemaRegistrationError::InvalidResponse)?;
        self.insert_terminal(schema, content_hash, RegisteredTerminal::Response(response))
    }

    fn insert_terminal(
        &mut self,
        schema: ClosureSchemaId,
        content_hash: u64,
        terminal: RegisteredTerminal,
    ) -> Result<(), OpticalSchemaRegistrationError> {
        if self.terminals.contains_key(&(schema, content_hash)) {
            return Err(OpticalSchemaRegistrationError::DuplicateTerminal {
                schema,
                content_hash,
            });
        }
        self.terminals.insert((schema, content_hash), terminal);
        Ok(())
    }

    fn resolve_schema_terminal(
        &self,
        schema: ClosureSchemaId,
        content_hash: u64,
    ) -> Option<TerminalResponse> {
        match self.terminals.get(&(schema, content_hash))? {
            RegisteredTerminal::Response(response) => Some(*response),
            RegisteredTerminal::Payload(payload) => self
                .schemas
                .get(&schema)?
                .evaluate(payload)
                .ok()
                .filter(|response| validate_terminal_response(*response).is_ok()),
        }
    }

    fn resolve_parameter_payload(
        &self,
        program: &OpticalProgram,
        node_id: OpticalNodeId,
    ) -> Result<Option<(ClosureSchemaId, OpticalParameterPayload)>, OpticalSchemaError> {
        let Some(node) = program.nodes().iter().find(|node| node.id == node_id) else {
            return Ok(None);
        };
        match &node.op {
            OpticalOp::SurfaceClosure {
                schema,
                content_hash,
            } => match self.terminals.get(&(*schema, *content_hash)) {
                Some(RegisteredTerminal::Payload(payload)) => Ok(Some((*schema, payload.clone()))),
                Some(RegisteredTerminal::Response(_)) | None => Ok(None),
            },
            OpticalOp::ParameterBlend { a, b, weight } => {
                let Some((a_schema, a_payload)) = self.resolve_parameter_payload(program, *a)?
                else {
                    return Ok(None);
                };
                let Some((b_schema, b_payload)) = self.resolve_parameter_payload(program, *b)?
                else {
                    return Ok(None);
                };
                if a_schema != b_schema {
                    return Ok(None);
                }
                let Some(weight) = program
                    .nodes()
                    .iter()
                    .find(|candidate| candidate.id == *weight)
                    .and_then(|candidate| match candidate.op {
                        OpticalOp::ScalarConstant { value } => Some(value),
                        _ => None,
                    })
                else {
                    return Ok(None);
                };
                let Some(evaluator) = self.schemas.get(&a_schema) else {
                    return Ok(None);
                };
                let payload = evaluator.blend_payload(&a_payload, &b_payload, weight)?;
                validate_payload(&payload)?;
                Ok(Some((a_schema, payload)))
            }
            _ => Ok(None),
        }
    }
}

fn validate_schema_id(schema: ClosureSchemaId) -> Result<(), OpticalSchemaRegistrationError> {
    if schema.get() == 0 {
        Err(OpticalSchemaRegistrationError::ReservedSchema)
    } else {
        Ok(())
    }
}

fn validate_payload(payload: &OpticalParameterPayload) -> Result<(), OpticalSchemaError> {
    for (field, value) in &payload.fields {
        value.validate(field)?;
    }
    Ok(())
}

fn validate_terminal_response(response: TerminalResponse) -> Result<(), OpticalSchemaError> {
    for channel in [
        response.reflectance.x,
        response.reflectance.y,
        response.reflectance.z,
        response.transmittance.x,
        response.transmittance.y,
        response.transmittance.z,
    ] {
        if !channel.is_finite() || channel < 0.0 {
            return Err(OpticalSchemaError::InvalidResponse);
        }
    }
    if response.reflectance.x + response.transmittance.x > 1.00001
        || response.reflectance.y + response.transmittance.y > 1.00001
        || response.reflectance.z + response.transmittance.z > 1.00001
    {
        return Err(OpticalSchemaError::InvalidResponse);
    }
    Ok(())
}

/// Resolves a terminal optical content key into its independent reference
/// transport response.
pub trait TerminalResolver {
    /// Returns the response for `content_hash`, or `None` when it is not
    /// available in the reference fixture/resource set.
    fn resolve_terminal(&self, content_hash: u64) -> Option<TerminalResponse>;

    /// Resolves a terminal with its exact schema/content identity.
    ///
    /// The legacy hash-only method remains the fallback for existing fixture
    /// resolvers. Production registries should override this method so that
    /// equal content hashes in different schemas cannot alias each other.
    fn resolve_terminal_for_schema(
        &self,
        _schema: ClosureSchemaId,
        content_hash: u64,
    ) -> Option<TerminalResponse> {
        self.resolve_terminal(content_hash)
    }

    /// Resolves a schema-aware parameter interpolation.
    ///
    /// Implementations must interpolate the authored fields for `schema` and
    /// evaluate the resulting closure. Returning `None` keeps the reference
    /// consumer fail-closed; it must never silently become `LayerNode::Mix`.
    fn resolve_parameter_blend(
        &self,
        _schema: ClosureSchemaId,
        _a_content_hash: u64,
        _b_content_hash: u64,
        _weight: f32,
    ) -> Option<TerminalResponse> {
        None
    }

    /// Resolves a parameter blend in full program context.
    ///
    /// Override this for nested authored parameter values. The default handles
    /// two direct terminals through [`Self::resolve_parameter_blend`].
    fn resolve_parameter_blend_program(
        &self,
        program: &OpticalProgram,
        node: &OpticalNode,
    ) -> Option<TerminalResponse> {
        let OpticalOp::ParameterBlend { a, b, weight } = node.op else {
            return None;
        };
        let (schema, a_content_hash) = terminal_identity(program, a)?;
        let (b_schema, b_content_hash) = terminal_identity(program, b)?;
        if schema != b_schema {
            return None;
        }
        let weight = program
            .nodes()
            .iter()
            .find(|candidate| candidate.id == weight)
            .and_then(|candidate| match candidate.op {
                OpticalOp::ScalarConstant { value } => Some(value),
                _ => None,
            })?;
        self.resolve_parameter_blend(schema, a_content_hash, b_content_hash, weight)
    }

    /// Resolves a parameter blend while retaining schema evaluation errors.
    ///
    /// The compatibility method above is intentionally option-shaped. New
    /// schema-aware registries override this checked entry point so malformed
    /// payloads are reported instead of being mistaken for a missing terminal.
    fn resolve_parameter_blend_program_checked(
        &self,
        program: &OpticalProgram,
        node: &OpticalNode,
    ) -> Result<Option<TerminalResponse>, OpticalSchemaError> {
        Ok(self.resolve_parameter_blend_program(program, node))
    }
}

impl<F> TerminalResolver for F
where
    F: Fn(u64) -> Option<TerminalResponse>,
{
    fn resolve_terminal(&self, content_hash: u64) -> Option<TerminalResponse> {
        self(content_hash)
    }
}

/// Deterministic content-key resolver backed by an ordered map.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TerminalResponseResolver {
    responses: BTreeMap<u64, TerminalResponse>,
    schema_responses: BTreeMap<(ClosureSchemaId, u64), TerminalResponse>,
}

impl TerminalResponseResolver {
    /// Creates an empty resolver.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces the response for a terminal content key.
    pub fn insert(&mut self, content_hash: u64, response: TerminalResponse) {
        self.responses.insert(content_hash, response);
    }

    /// Inserts or replaces a response for an exact schema/content identity.
    ///
    /// This is the schema-aware companion to [`Self::insert`]. It prevents a
    /// content hash reused by two closure schemas from resolving through the
    /// wrong schema.
    pub fn insert_for_schema(
        &mut self,
        schema: ClosureSchemaId,
        content_hash: u64,
        response: TerminalResponse,
    ) {
        self.schema_responses
            .insert((schema, content_hash), response);
    }

    /// Returns the response currently registered for a content key.
    #[must_use]
    pub fn get(&self, content_hash: u64) -> Option<TerminalResponse> {
        self.responses.get(&content_hash).copied()
    }
}

impl TerminalResolver for TerminalResponseResolver {
    fn resolve_terminal(&self, content_hash: u64) -> Option<TerminalResponse> {
        self.get(content_hash)
    }

    fn resolve_terminal_for_schema(
        &self,
        schema: ClosureSchemaId,
        content_hash: u64,
    ) -> Option<TerminalResponse> {
        self.schema_responses
            .get(&(schema, content_hash))
            .copied()
            .or_else(|| self.get(content_hash))
    }
}

impl TerminalResolver for SchemaAwareTerminalResolver {
    fn resolve_terminal(&self, content_hash: u64) -> Option<TerminalResponse> {
        let mut matches = self
            .terminals
            .iter()
            .filter(|((_, registered_hash), _)| *registered_hash == content_hash)
            .filter_map(|((schema, _), _)| self.resolve_schema_terminal(*schema, content_hash));
        let first = matches.next()?;
        matches.next().is_none().then_some(first)
    }

    fn resolve_terminal_for_schema(
        &self,
        schema: ClosureSchemaId,
        content_hash: u64,
    ) -> Option<TerminalResponse> {
        self.resolve_schema_terminal(schema, content_hash)
    }

    fn resolve_parameter_blend_program_checked(
        &self,
        program: &OpticalProgram,
        node: &OpticalNode,
    ) -> Result<Option<TerminalResponse>, OpticalSchemaError> {
        let OpticalOp::ParameterBlend { a, b, weight } = node.op else {
            return Ok(None);
        };
        let Some((schema, a_payload)) = self.resolve_parameter_payload(program, a)? else {
            return Ok(None);
        };
        let Some((b_schema, b_payload)) = self.resolve_parameter_payload(program, b)? else {
            return Ok(None);
        };
        if schema != b_schema {
            return Ok(None);
        }
        let Some(weight) = program
            .nodes()
            .iter()
            .find(|candidate| candidate.id == weight)
            .and_then(|candidate| match candidate.op {
                OpticalOp::ScalarConstant { value } => Some(value),
                _ => None,
            })
        else {
            return Ok(None);
        };
        let Some(evaluator) = self.schemas.get(&schema) else {
            return Ok(None);
        };
        let response = evaluator.resolve_parameter_blend(&a_payload, &b_payload, weight)?;
        validate_terminal_response(response)?;
        Ok(Some(response))
    }
}

impl OpticalTerminalResolver for SchemaAwareTerminalResolver {
    fn resolve_terminal(
        &self,
        schema: ClosureSchemaId,
        content_hash: u64,
    ) -> Option<OpticalTerminalPayload> {
        self.resolve_schema_terminal(schema, content_hash)
            .and_then(optical_terminal_payload)
    }

    fn resolve_parameter_blend_program(
        &self,
        program: &OpticalProgram,
        node: &OpticalNode,
    ) -> Option<OpticalTerminalPayload> {
        let OpticalOp::ParameterBlend { a, b, weight } = node.op else {
            return None;
        };
        let (schema, a_payload) = self.resolve_parameter_payload(program, a).ok()??;
        let (b_schema, b_payload) = self.resolve_parameter_payload(program, b).ok()??;
        if schema != b_schema {
            return None;
        }
        let weight = program
            .nodes()
            .iter()
            .find(|candidate| candidate.id == weight)
            .and_then(|candidate| match candidate.op {
                OpticalOp::ScalarConstant { value } => Some(value),
                _ => None,
            })?;
        let response = self
            .schemas
            .get(&schema)?
            .resolve_parameter_blend(&a_payload, &b_payload, weight)
            .ok()?;
        optical_terminal_payload(response)
    }
}

fn optical_terminal_payload(response: TerminalResponse) -> Option<OpticalTerminalPayload> {
    OpticalTerminalPayload::new(
        response.reflectance.to_array(),
        response.transmittance.to_array(),
    )
    .ok()
}

/// Failure while consuming an admitted optical program as a reference graph.
#[derive(Clone, Debug, PartialEq)]
pub enum OpticalReferenceError {
    /// The admitted program has no nodes.
    EmptyProgram,
    /// A dependency required by a node is absent from the program.
    MissingDependency {
        /// Node requesting the dependency.
        node: OpticalNodeId,
        /// Named input port.
        input: &'static str,
        /// Missing dependency identity.
        target: OpticalNodeId,
    },
    /// A terminal content key was not present in the resolver.
    MissingTerminal {
        /// Node containing the unresolved terminal.
        node: OpticalNodeId,
        /// Content key requested from the resolver.
        content_hash: u64,
        /// Schema carried by the terminal for diagnostics.
        schema: ClosureSchemaId,
    },
    /// Parameter interpolation has no reference-time field schema evaluator.
    ParameterBlendUnavailable {
        /// Node containing the unsupported operation.
        node: OpticalNodeId,
    },
    /// A schema-aware evaluator rejected the authored parameter payload.
    ParameterBlendRejected {
        /// Node containing the invalid operation.
        node: OpticalNodeId,
        /// Schema evaluator diagnostic.
        source: OpticalSchemaError,
    },
    /// A valid IR operation produced a shape this consumer does not support.
    UnsupportedShape {
        /// Node producing the unsupported value.
        node: OpticalNodeId,
        /// Required value shape.
        expected: &'static str,
        /// Actual value shape.
        actual: &'static str,
    },
    /// A LayeredReference rejected the explicit composed graph.
    Layer {
        /// Node whose composed graph was rejected.
        node: OpticalNodeId,
        /// Validation failure from the reference oracle.
        source: LayerError,
    },
}

impl core::fmt::Display for OpticalReferenceError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyProgram => formatter.write_str("optical program is empty"),
            Self::MissingDependency {
                node,
                input,
                target,
            } => write!(
                formatter,
                "optical node {} is missing {} dependency {}",
                node.get(),
                input,
                target.get()
            ),
            Self::MissingTerminal {
                node,
                content_hash,
                schema,
            } => write!(
                formatter,
                "optical node {} terminal content hash {} (schema {}) is unresolved",
                node.get(),
                content_hash,
                schema.get()
            ),
            Self::ParameterBlendUnavailable { node } => write!(
                formatter,
                "optical node {} has no schema-aware ParameterBlend evaluator",
                node.get(),
            ),
            Self::ParameterBlendRejected { node, source } => write!(
                formatter,
                "optical node {} schema-aware ParameterBlend rejected: {source}",
                node.get(),
            ),
            Self::UnsupportedShape {
                node,
                expected,
                actual,
            } => write!(
                formatter,
                "optical node {} needs {}, but resolved {}",
                node.get(),
                expected,
                actual
            ),
            Self::Layer { node, source } => write!(
                formatter,
                "optical node {} composed layer rejected: {source}",
                node.get()
            ),
        }
    }
}

impl std::error::Error for OpticalReferenceError {}

/// Resolves one admitted [`OpticalProgram`] into the path-traced layered
/// reference. Terminal content is supplied by `resolver`; no terminal is
/// replaced with a default response when the resolver misses it.
pub fn resolve_optical_program<R: TerminalResolver>(
    program: &OpticalProgram,
    resolver: &R,
) -> Result<LayeredReference, OpticalReferenceError> {
    if program.nodes().is_empty() {
        return Err(OpticalReferenceError::EmptyProgram);
    }

    let mut values = BTreeMap::<OpticalNodeId, ResolvedValue>::new();
    for node in program.nodes() {
        let value = match &node.op {
            OpticalOp::ScalarConstant { value } => ResolvedValue::Scalar(*value),
            OpticalOp::ColorConstant { .. } => ResolvedValue::Color,
            OpticalOp::NormalConstant { .. } => ResolvedValue::Normal,
            OpticalOp::CoverageConstant { value } => ResolvedValue::Coverage(*value),
            OpticalOp::SurfaceClosure {
                schema,
                content_hash,
            } => {
                let Some(response) = resolver.resolve_terminal_for_schema(*schema, *content_hash)
                else {
                    return Err(OpticalReferenceError::MissingTerminal {
                        node: node.id,
                        content_hash: *content_hash,
                        schema: *schema,
                    });
                };
                ResolvedValue::Surface(LayerNode::terminal(response))
            }
            OpticalOp::Interface { eta_a, eta_b } => {
                ResolvedValue::Interface(InterfaceSpec::new(*eta_a, *eta_b))
            }
            OpticalOp::Medium {
                absorption,
                thickness,
            } => ResolvedValue::Medium(MediumSpec::new(Vec3::from_array(*absorption), *thickness)),
            OpticalOp::ParameterBlend { .. } => {
                let response = resolver
                    .resolve_parameter_blend_program_checked(program, node)
                    .map_err(|source| OpticalReferenceError::ParameterBlendRejected {
                        node: node.id,
                        source,
                    })?
                    .ok_or(OpticalReferenceError::ParameterBlendUnavailable { node: node.id })?;
                ResolvedValue::Surface(LayerNode::terminal(response))
            }
            OpticalOp::Mix { a, b, weight } => {
                let left = require_surface(&values, node.id, "a", *a)?;
                let right = require_surface(&values, node.id, "b", *b)?;
                let weight = require_scalar(&values, node.id, "weight", *weight)?;
                ResolvedValue::Surface(LayerNode::mix(left, right, weight))
            }
            OpticalOp::Layer {
                top,
                bottom,
                interface,
                medium,
            } => {
                let top = require_surface(&values, node.id, "top", *top)?;
                let bottom = require_surface(&values, node.id, "bottom", *bottom)?;
                let interface = require_interface(&values, node.id, "interface", *interface)?;
                let medium = require_medium(&values, node.id, "medium", *medium)?;
                ResolvedValue::Surface(LayerNode::composed_layer(top, bottom, interface, medium))
            }
            OpticalOp::Coverage { surface, mask } => {
                let surface = require_surface(&values, node.id, "surface", *surface)?;
                let mask = require_coverage(&values, node.id, "mask", *mask)?;
                ResolvedValue::Surface(LayerNode::coverage(surface, mask))
            }
        };
        values.insert(node.id, value);
    }

    let root = values
        .get(&program.root())
        .ok_or(OpticalReferenceError::MissingDependency {
            node: program.root(),
            input: "root",
            target: program.root(),
        })?;
    let ResolvedValue::Surface(root) = root else {
        return Err(OpticalReferenceError::UnsupportedShape {
            node: program.root(),
            expected: "surface closure",
            actual: root.shape(),
        });
    };
    let (root, coverage) = match root {
        LayerNode::Coverage { surface, coverage } => (surface.as_ref().clone(), *coverage),
        _ => (root.clone(), 1.0),
    };
    LayeredReference::new(root, coverage).map_err(|source| OpticalReferenceError::Layer {
        node: program.root(),
        source,
    })
}

#[derive(Clone, Debug)]
enum ResolvedValue {
    Surface(LayerNode),
    Scalar(f32),
    Coverage(f32),
    Color,
    Normal,
    Interface(InterfaceSpec),
    Medium(MediumSpec),
}

impl ResolvedValue {
    fn shape(&self) -> &'static str {
        match self {
            Self::Surface(_) => "surface closure",
            Self::Scalar(_) => "scalar",
            Self::Coverage(_) => "coverage",
            Self::Color => "color",
            Self::Normal => "normal",
            Self::Interface(_) => "interface",
            Self::Medium(_) => "medium",
        }
    }
}

fn terminal_identity(
    program: &OpticalProgram,
    id: OpticalNodeId,
) -> Option<(ClosureSchemaId, u64)> {
    match program.nodes().iter().find(|node| node.id == id)?.op {
        OpticalOp::SurfaceClosure {
            schema,
            content_hash,
        } => Some((schema, content_hash)),
        _ => None,
    }
}

fn dependency<'a>(
    values: &'a BTreeMap<OpticalNodeId, ResolvedValue>,
    node: OpticalNodeId,
    input: &'static str,
    target: OpticalNodeId,
) -> Result<&'a ResolvedValue, OpticalReferenceError> {
    values
        .get(&target)
        .ok_or(OpticalReferenceError::MissingDependency {
            node,
            input,
            target,
        })
}

fn require_surface(
    values: &BTreeMap<OpticalNodeId, ResolvedValue>,
    node: OpticalNodeId,
    input: &'static str,
    target: OpticalNodeId,
) -> Result<LayerNode, OpticalReferenceError> {
    match dependency(values, node, input, target)? {
        ResolvedValue::Surface(value) => Ok(value.clone()),
        value => Err(OpticalReferenceError::UnsupportedShape {
            node,
            expected: "surface closure",
            actual: value.shape(),
        }),
    }
}

fn require_scalar(
    values: &BTreeMap<OpticalNodeId, ResolvedValue>,
    node: OpticalNodeId,
    input: &'static str,
    target: OpticalNodeId,
) -> Result<f32, OpticalReferenceError> {
    match dependency(values, node, input, target)? {
        ResolvedValue::Scalar(value) => Ok(*value),
        value => Err(OpticalReferenceError::UnsupportedShape {
            node,
            expected: "scalar",
            actual: value.shape(),
        }),
    }
}

fn require_coverage(
    values: &BTreeMap<OpticalNodeId, ResolvedValue>,
    node: OpticalNodeId,
    input: &'static str,
    target: OpticalNodeId,
) -> Result<f32, OpticalReferenceError> {
    match dependency(values, node, input, target)? {
        ResolvedValue::Coverage(value) => Ok(*value),
        value => Err(OpticalReferenceError::UnsupportedShape {
            node,
            expected: "coverage",
            actual: value.shape(),
        }),
    }
}

fn require_interface(
    values: &BTreeMap<OpticalNodeId, ResolvedValue>,
    node: OpticalNodeId,
    input: &'static str,
    target: OpticalNodeId,
) -> Result<InterfaceSpec, OpticalReferenceError> {
    match dependency(values, node, input, target)? {
        ResolvedValue::Interface(value) => Ok(*value),
        value => Err(OpticalReferenceError::UnsupportedShape {
            node,
            expected: "interface",
            actual: value.shape(),
        }),
    }
}

fn require_medium(
    values: &BTreeMap<OpticalNodeId, ResolvedValue>,
    node: OpticalNodeId,
    input: &'static str,
    target: OpticalNodeId,
) -> Result<MediumSpec, OpticalReferenceError> {
    match dependency(values, node, input, target)? {
        ResolvedValue::Medium(value) => Ok(*value),
        value => Err(OpticalReferenceError::UnsupportedShape {
            node,
            expected: "medium",
            actual: value.shape(),
        }),
    }
}
