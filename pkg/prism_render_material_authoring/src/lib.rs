//! MaterialX authoring frontend for Prism.
//!
//! This crate parses a documented MaterialX subset into a loss-aware authoring
//! IR and depends on Prism's runtime material crate only at the explicit
//! OpenPBR/Standard Surface adapter boundary. That adapter evaluates literals,
//! graph interfaces, graph outputs, and a bounded pure numeric expression
//! subset. The bounded procedural subset can also be lowered into the runtime
//! material IR and baked into the production material-VT source contract;
//! unsupported nodes remain explicit errors instead of being treated as
//! defaults.

#![allow(
    clippy::doc_markdown,
    clippy::std_instead_of_alloc,
    reason = "MaterialX/OpenPBR are domain names; the crate intentionally uses std collections"
)]

mod archetype;
mod artifact;
mod author_node;
pub mod compile_report;
mod diagnostic;
mod evaluator;
mod export;
mod import;
mod ir;
mod layer_stack;
mod layer_stack_validation;
pub mod layer_stack_workbench;
pub mod medium_stack;
mod optical_reference;
mod parse;
mod presets;
mod procedural;
mod reduction;
mod reference;
mod session;
mod shade_time;
pub mod state_binding;

pub use archetype::MaterialArchetype;
pub use artifact::{
    MaterialArtifact, MaterialArtifactError, MaterialArtifactRequest, MaterialOpticalSourceStatus,
    MaterialRuntimeResponse, MaterialVtAuthoringBinding, MaterialVtPublication,
};
pub use author_node::{author_node_identity, author_node_manifest, AuthorNodeIdentity};
pub use compile_report::{compile_report, CompileReport, CompileReportInput, CompileReportRequest};
pub use diagnostic::{AuthoringError, Diagnostic, DiagnosticCode, Severity, SourceLocation};
pub use evaluator::{evaluate_connection, evaluate_connection_at_shade_time};
pub use export::export_materialx;
pub use import::{adapt_openpbr_surface, AdapterReport, RuntimeSurface, RuntimeTextureInput};
pub use ir::{
    value_type_kind, Connection, Document, DocumentElement, Input, Node, NodeDef, NodeGraph,
    Output, TypedValue, ValueTypeKind,
};
pub use prism_render_material::ExteriorMedium;
pub use layer_stack::{
    LAYER_CATEGORY, LAYER_STACK_CATEGORY, LAYER_STACK_SOURCE_DIAGNOSTIC_VERSION,
    LAYER_STACK_VERSION, LayerIdentity, LayerNodeMap, LayerOverrideNames, LayerParameter,
    LayerParameterDescriptor, LayerParameterValue, LayerSpec, LayerStack, LayerStackError,
    LayerStackPreview, LayerStackSourceDiagnostic,
    LayerStackSourceDiagnosticCode, LayerStackSourceStage, LayerStackStrategy,
    MAX_IDENTITY_BYTES, MAX_LAYER_STACK_LAYERS, MAX_LAYER_STACK_XML_BYTES,
    MAX_LAYER_STACK_XML_DEPTH, SUBSTRATE_SOURCE_NODE, SurfaceIdentity,
};
pub use layer_stack_validation::{
    validate_layer_stack, LayerStackCheckStatus, LayerStackDirectionalMeasurement,
    LayerStackValidationCheck, LayerStackValidationError, LayerStackValidationIssue,
    LayerStackValidationMeasurement, LayerStackValidationMeasurements,
    LayerStackValidationOptions, LayerStackValidationReport, LayerStackValidationSourceBytes,
    LayerStackValidationStatus, LayerStackValidationThresholds, LayerStackViewEnergy,
    TirValidationConfig, ValidationDirection, ValidationDirectionGrid,
    LAYER_STACK_VALIDATION_REPORT_VERSION,
};
pub use layer_stack_workbench::{
    LAYER_STACK_WORKBENCH_VIEW_VERSION, LayerStackPublishError, LayerStackPublishRefusal,
    LayerStackPublishRejection, LayerStackWorkbench, LayerStackWorkbenchLayer,
    LayerStackWorkbenchParameter, LayerStackWorkbenchPreview, LayerStackWorkbenchValidation,
    LayerStackWorkbenchValidationError, LayerStackWorkbenchView,
};
pub use medium_stack::{
    lower_medium_stack, to_layer_stack, LayerStackMediumError, LoweredInterface,
    LoweredMediumStack, MediumStackLoweringError, MEDIUM_LAYER_ID_PREFIX, MEDIUM_STACK_GRAPH,
    SUBSTRATE_INTERFACE_ID,
};
pub use optical_reference::{
    resolve_optical_program, OpticalParameterPayload, OpticalParameterSchema,
    OpticalParameterValue, OpticalReferenceError, OpticalSchemaError,
    OpticalSchemaRegistrationError, SchemaAwareTerminalResolver, TerminalResolver,
    TerminalResponseResolver,
};
pub use parse::parse_materialx;
pub use presets::{
    check_layer_stack, check_preset_manifest, parse_preset_manifest, preset_from_tag,
    preset_manifest, preset_profile, MaterialPreset, PresetError, PresetInvariant,
    PresetManifestEntry, PresetManifestError, PresetOverrides, PresetReport,
    PRESET_MANIFEST_MAGIC, PRESET_MANIFEST_VERSION,
};
pub use procedural::{bake_procedural_graph, lower_procedural_graph, ProceduralGraphError};
pub use reduction::MaterialOpenPbrReduction;
pub use reference::{
    reference_material, reference_material_from_parameters,
    reference_material_from_parameters_with_context, reference_material_with_context,
    ReferenceMaterial, ReferenceMaterialError, ReferenceShadeContext,
};
pub use session::{AuthoringEdit, AuthoringEditError, AuthoringSession, LayerStackEdit};
pub use shade_time::{ShadeTimeProvider, StaticShadeTimeContext};
pub use state_binding::{
    sample_and_apply, StateBinding, StateBindingError, StateBindingPrecedence, StateBindingSet,
    MAX_STATE_BINDINGS, MAX_STATE_BINDINGS_XML_BYTES, STATE_BINDING_CATEGORY,
    STATE_BINDINGS_CATEGORY, STATE_BINDINGS_LEGACY_INDEX_VERSION, STATE_BINDINGS_VERSION,
};
/// Validate a parsed document before publishing or editing it.
pub fn validate_document(document: &Document) -> Result<(), AuthoringError> {
    author_node::validate_document(document)?;
    parse::validate_references(document)
}
