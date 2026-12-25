//! Authoring binding of the runtime OpenPBR equivalence reduction proof.
//!
//! `prism_render_material::reduction` proves whether an admitted L0 optical
//! program is equivalent to one OpenPBR Surface.  This module owns the
//! authoring-side trust configuration and maps the proof onto the published
//! artifact/response contract:
//!
//! * an `ExistingTerminal` proof drops the optical program so the existing
//!   OpenPBR fast path is used;
//! * a `FrozenParameterBlend` proof is materialized as the single block only
//!   when the artifact adds no texture/procedural resource rows, otherwise the
//!   directional program remains authoritative;
//! * a `RuntimeWeight` proof, a rejection, or the absence of a configured
//!   policy keeps the layered/directional program unchanged.
//!
//! The trust configuration is explicit because `ClosureSchemaId` is opaque in
//! the optical IR: authoring never guesses which numeric id the caller's
//! resolver defines as canonical OpenPBR Surface, and never guesses which
//! constant inputs are frozen for the lifetime of the compiled program.

use prism_render_material::directional_codegen::DirectionalParameterBlendSchema;
use prism_render_material::reduction::{
    reduce_to_openpbr, LegacyFastPath, ReductionPolicy,
};
use prism_render_material::{ClosureSchemaId, OpticalNodeId, OpticalProgram};

use crate::artifact::MaterialArtifact;

/// Stable authoring diagnostic codes emitted for reduction decisions.
pub(crate) const REDUCTION_APPLIED: &str = "openpbr_reduction.applied";
pub(crate) const REDUCTION_RUNTIME_WEIGHT: &str = "openpbr_reduction.runtime_weight";
pub(crate) const REDUCTION_FROZEN_BLEND_RESOURCES: &str =
    "openpbr_reduction.frozen_blend_requires_resources";

/// Caller-supplied trust facts for OpenPBR equivalence reduction.
///
/// The policy is stored on [`MaterialArtifact`] and applied deterministically
/// by every `compile_runtime_response*` entry and by `compile_report`, so the
/// compiled response and its report cannot disagree about whether the program
/// was reduced.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MaterialOpenPbrReduction {
    /// Closure schema identity the caller's resolver defines as canonical
    /// OpenPBR Surface.
    pub openpbr_schema: ClosureSchemaId,
    /// Resolver-declared parameter-domain blend contract for that schema.
    /// Distinct OpenPBR terminals are only combined when this is
    /// [`DirectionalParameterBlendSchema::OpenPbrSurface`].
    pub parameter_blend_contract: Option<DirectionalParameterBlendSchema>,
    /// Constant source nodes proven immutable for the lifetime of the
    /// compiled program.  Membership only; order and duplicates are ignored.
    pub frozen_inputs: Vec<OpticalNodeId>,
}

impl MaterialOpenPbrReduction {
    /// Creates a policy with no trusted parameter blend contract and no frozen
    /// inputs.  Only direct OpenPBR terminals and pure structural identities
    /// can reduce under this policy.
    #[must_use]
    pub fn new(openpbr_schema: ClosureSchemaId) -> Self {
        Self {
            openpbr_schema,
            parameter_blend_contract: None,
            frozen_inputs: Vec::new(),
        }
    }

    /// Sets the resolver-declared parameter blend contract for OpenPBR.
    #[must_use]
    pub fn with_parameter_blend_contract(
        mut self,
        contract: Option<DirectionalParameterBlendSchema>,
    ) -> Self {
        self.parameter_blend_contract = contract;
        self
    }

    /// Replaces the frozen-input set.
    #[must_use]
    pub fn with_frozen_inputs(
        mut self,
        frozen_inputs: impl Into<Vec<OpticalNodeId>>,
    ) -> Self {
        self.frozen_inputs = frozen_inputs.into();
        self
    }

    fn reduction_policy(&self) -> ReductionPolicy<'_> {
        ReductionPolicy::new(self.openpbr_schema)
            .with_parameter_blend_contract(self.parameter_blend_contract)
            .with_frozen_inputs(&self.frozen_inputs)
    }
}

/// Stable diagnostic describing one reduction decision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct MaterialReductionDiagnostic {
    /// Stable `openpbr_reduction.*` code.
    pub code: &'static str,
    /// Deterministic explanation; includes proof hash and rules on success.
    pub reason: String,
    /// Blocking source node for a rejection.
    pub node: Option<OpticalNodeId>,
}

/// Deterministic outcome of evaluating the reduction policy on a program.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct MaterialReductionEvaluation {
    /// `true` means `response.optical_program` keeps the admitted program.
    pub retained: bool,
    /// `None` when no reduction policy is configured on the artifact.
    pub diagnostic: Option<MaterialReductionDiagnostic>,
}

/// True when the artifact publishes resource rows that a frozen parameter bake
/// could add reads or bindings to.  L0 terminal content keys and constants do
/// not expose texture slots, so visible artifact resources are treated as a
/// dependency and the directional program is kept.
fn has_extra_resource_reads(artifact: &MaterialArtifact) -> bool {
    !artifact.textures.is_empty() || artifact.procedural_source.is_some()
}

/// Evaluates the artifact's configured reduction policy against `program`.
///
/// This function is pure and deterministic: compile and report call it on the
/// same normalized program and artifact, so they always reach the same
/// retained/reduced decision.
pub(crate) fn evaluate_material_reduction(
    artifact: &MaterialArtifact,
    program: &OpticalProgram,
) -> MaterialReductionEvaluation {
    let Some(configuration) = artifact.openpbr_reduction.as_ref() else {
        return MaterialReductionEvaluation {
            retained: true,
            diagnostic: None,
        };
    };
    let policy = configuration.reduction_policy();
    match reduce_to_openpbr(program, &policy) {
        Ok(proof) => {
            let rules = proof
                .rules()
                .iter()
                .map(|rule| rule.code())
                .collect::<Vec<_>>()
                .join(",");
            let proof_prefix = format!(
                "proof_hash={} rules=[{}]",
                proof.hash().get(),
                rules
            );
            match proof.legacy_fast_path() {
                LegacyFastPath::ExistingTerminal { content_hash } => {
                    MaterialReductionEvaluation {
                        retained: false,
                        diagnostic: Some(MaterialReductionDiagnostic {
                            code: REDUCTION_APPLIED,
                            reason: format!(
                                "{proof_prefix} fast_path=existing_terminal content_hash={content_hash}"
                            ),
                            node: None,
                        }),
                    }
                }
                LegacyFastPath::FrozenParameterBlend => {
                    if has_extra_resource_reads(artifact) {
                        MaterialReductionEvaluation {
                            retained: true,
                            diagnostic: Some(MaterialReductionDiagnostic {
                                code: REDUCTION_FROZEN_BLEND_RESOURCES,
                                reason: format!(
                                    "{proof_prefix} fast_path=frozen_parameter_blend; artifact carries texture or procedural resource rows, so the directional program remains authoritative"
                                ),
                                node: None,
                            }),
                        }
                    } else {
                        MaterialReductionEvaluation {
                            retained: false,
                            diagnostic: Some(MaterialReductionDiagnostic {
                                code: REDUCTION_APPLIED,
                                reason: format!(
                                    "{proof_prefix} fast_path=frozen_parameter_blend"
                                ),
                                node: None,
                            }),
                        }
                    }
                }
                LegacyFastPath::RuntimeWeight => MaterialReductionEvaluation {
                    retained: true,
                    diagnostic: Some(MaterialReductionDiagnostic {
                        code: REDUCTION_RUNTIME_WEIGHT,
                        reason: format!(
                            "{proof_prefix} fast_path=runtime_weight; runtime weights stay in the directional parameter-blend program"
                        ),
                        node: None,
                    }),
                },
            }
        }
        Err(rejection) => MaterialReductionEvaluation {
            retained: true,
            diagnostic: Some(MaterialReductionDiagnostic {
                code: rejection.code(),
                reason: rejection.to_string(),
                node: Some(rejection.node()),
            }),
        },
    }
}
