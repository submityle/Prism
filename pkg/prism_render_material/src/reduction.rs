//! Sound structural reduction of admitted L0 optical programs to a single
//! OpenPBR Surface.
//!
//! The rules here are proof rules, not approximation thresholds.  A program is
//! reported as reducible only when the structure of the admitted graph proves
//! it equivalent to one OpenPBR Surface; every other graph keeps its layered
//! program.  This module never rewrites a program, never assigns a schema
//! identity by itself, and never changes the existing OpenPBR fast path.
//!
//! Two caller-provided facts are mandatory parts of the proof:
//!
//! * The closure schema identity that the caller's resolver defines as the
//!   canonical OpenPBR Surface.  `ClosureSchemaId` is opaque in the IR, so no
//!   built-in numeric identity is assumed here.
//! * Which constant source nodes are immutable for the lifetime of the
//!   compiled program.  Every admitted `ScalarConstant`, `CoverageConstant`,
//!   `Interface` and `Medium` node is exposed as a runtime input slot, so its
//!   authored value is only a default unless the caller proves it frozen.
//!   Behavior that depends on a constant value (a `Mix`/`ParameterBlend`
//!   endpoint, a coverage mask of one) is therefore only folded for frozen
//!   inputs.
//!
//! # Reduction rules
//!
//! 1. A single `SurfaceClosure` with the configured OpenPBR schema reduces to
//!    that existing terminal ([`ReductionRule::SingleOpenPbrTerminal`]).
//! 2. `Coverage(surface, mask)` with a frozen `mask == 1` is the coverage
//!    identity and reduces to `surface` ([`ReductionRule::CoverageUnityMask`]).
//!    A frozen mask other than one changes coverage and a mutable mask is not
//!    proven, so both are rejected.
//! 3. `Mix(a, b, weight)` reduces only when:
//!    * the weight is frozen at exactly `0` or `1` (the endpoints of the
//!      response mix are exact), selecting `a` or `b`, or
//!    * `a` and `b` reduce to the same single OpenPBR Surface for every
//!      weight.
//!    Mixing distinct responses is response composition, not parameter
//!    interpolation, and is rejected even when both operands are OpenPBR.
//! 4. `ParameterBlend(a, b, weight)` reduces when:
//!    * the weight is frozen at exactly `0` or `1`, selecting an endpoint, or
//!    * `a` and `b` reduce to the same single OpenPBR Surface, or
//!    * both operands reduce to single OpenPBR Surfaces and the caller's
//!      resolver declares the trusted OpenPBR parameter-domain blend contract
//!      ([`crate::directional_codegen::DirectionalParameterBlendSchema::OpenPbrSurface`]).
//!      Linear parameter-space interpolation of OpenPBR parameters introduces
//!      no optical interface and is itself a single OpenPBR Surface.  Runtime
//!      weights stay runtime inputs in the proof target.
//! 5. `Layer` is always rejected.  Ordered interface/medium transport can only
//!    become a single OpenPBR Surface through a parameter-level match (for
//!    example OpenPBR's built-in transmission or coat semantics), and the L0
//!    IR stores opaque content keys, not those parameters.  Layer adjacency
//!    is also not a proof of equivalence: swapping layers is not equivalent.
//!    `Interface`/`Medium` nodes are not surface roots.  Non-OpenPBR terminals
//!    are rejected.
//!
//! # Legacy fast path
//!
//! [`ReductionProof::legacy_fast_path`] distinguishes three cases:
//!
//! * [`LegacyFastPath::ExistingTerminal`] — the proof target is one existing
//!   OpenPBR parameter block (direct terminal, identity, or frozen endpoint).
//!   The existing single-block program can be used directly; its ABI and
//!   coverage are preserved because no parameter slot or binding is rewritten.
//! * [`LegacyFastPath::FrozenParameterBlend`] — a parameter-domain blend with
//!   only frozen weights.  A single block may be materialized with the existing
//!   parameter-bake path only if that adds no resource reads or new bindings;
//!   the L0 IR cannot see texture/dynamic slots inside terminal content keys,
//!   so that check belongs to the caller.  Otherwise the directional program
//!   remains authoritative.
//! * [`LegacyFastPath::RuntimeWeight`] — a parameter-domain blend with a
//!   runtime-mutable weight.  The result is still one OpenPBR Surface in
//!   parameter space, but it must not be baked into constant topology; keep
//!   the directional parameter-blend program.
//!
//! # Limits
//!
//! * No OpenPBR built-in coat matching: it needs parameter values that L0
//!   content keys do not expose.
//! * No `Layer` equivalence and no conversion of a response `Mix` into
//!   parameter interpolation.
//! * No coverage-class change: only a frozen unity mask is eliminated.
//! * The proof hash excludes source node ids, including runtime weight slot
//!   ids, because stable node ids are diagnostic only.  Use
//!   [`ReductionProof::target`] for binding and diagnostics.
//! * Callers own lowering: in particular, dropping an unselected branch is
//!   allowed only with the frozen-input proof above and requires regenerating
//!   the runtime artifacts; this module performs no mutation and no I/O.

use alloc::{
    boxed::Box,
    collections::{BTreeMap, BTreeSet},
    vec::Vec,
};
use core::fmt;

use crate::directional_codegen::DirectionalParameterBlendSchema;
use crate::optical::{ClosureSchemaId, OpticalNodeId, OpticalOp, OpticalProgram};

/// Version of the reduction proof encoding and rule set.
pub const OPENPBR_REDUCTION_VERSION: u16 = 1;

/// Caller-supplied trust facts and schema identity for a reduction proof.
#[derive(Clone, Debug)]
pub struct ReductionPolicy<'a> {
    /// Closure schema identity the caller's resolver defines as canonical
    /// OpenPBR Surface.
    pub openpbr_schema: ClosureSchemaId,
    /// Parameter-domain blend contract declared by the caller's resolver for
    /// [`Self::openpbr_schema`], for example
    /// `resolver.parameter_blend_schema(schema)`.  Only
    /// [`DirectionalParameterBlendSchema::OpenPbrSurface`] authorizes combining
    /// distinct OpenPBR terminals; the default is no trusted contract.
    pub parameter_blend_contract: Option<DirectionalParameterBlendSchema>,
    /// Source nodes whose authored constants are proven immutable for the
    /// lifetime of the compiled program.  Every other constant may be updated
    /// through its runtime parameter slot.  Membership only; order and
    /// duplicates are ignored.
    pub frozen_inputs: &'a [OpticalNodeId],
}

impl<'a> ReductionPolicy<'a> {
    /// Creates a policy with no trusted parameter blend contract and no frozen
    /// inputs.  Only pure structural identities and the direct OpenPBR
    /// terminal can reduce under this policy.
    pub const fn new(openpbr_schema: ClosureSchemaId) -> Self {
        Self {
            openpbr_schema,
            parameter_blend_contract: None,
            frozen_inputs: &[],
        }
    }

    /// Sets the resolver-declared parameter blend contract for OpenPBR.
    pub const fn with_parameter_blend_contract(
        mut self,
        contract: Option<DirectionalParameterBlendSchema>,
    ) -> Self {
        self.parameter_blend_contract = contract;
        self
    }

    /// Sets the source nodes whose constant values are proven immutable.
    pub const fn with_frozen_inputs(mut self, frozen_inputs: &'a [OpticalNodeId]) -> Self {
        self.frozen_inputs = frozen_inputs;
        self
    }

    fn is_frozen(&self, node: OpticalNodeId) -> bool {
        self.frozen_inputs.contains(&node)
    }

    fn trusts_openpbr_parameter_blend(&self) -> bool {
        matches!(
            self.parameter_blend_contract,
            Some(DirectionalParameterBlendSchema::OpenPbrSurface)
        )
    }
}

/// One stable, deterministic reduction rule that participated in a proof.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum ReductionRule {
    /// A terminal whose schema is the configured OpenPBR Surface schema.
    SingleOpenPbrTerminal,
    /// `ParameterBlend(a, a, w)` with both operands reducing to the same
    /// single OpenPBR Surface.
    ParameterBlendIdentity,
    /// A `ParameterBlend` whose weight is proven frozen at exactly 0 or 1.
    ParameterBlendFrozenEndpoint,
    /// Distinct OpenPBR operands combined under the trusted OpenPBR
    /// parameter-domain blend contract.
    ParameterBlendParameterDomain,
    /// `Mix(a, b, w)` with both operands reducing to the same single OpenPBR
    /// Surface, independent of the weight.
    MixIdentity,
    /// A `Mix` whose weight is proven frozen at exactly 0 or 1.
    MixFrozenEndpoint,
    /// A `Coverage` whose mask is proven frozen at exactly one.
    CoverageUnityMask,
}

impl ReductionRule {
    /// Stable diagnostic/report code.
    pub const fn code(self) -> &'static str {
        match self {
            Self::SingleOpenPbrTerminal => "single_openpbr_terminal",
            Self::ParameterBlendIdentity => "parameter_blend_identity",
            Self::ParameterBlendFrozenEndpoint => "parameter_blend_frozen_endpoint",
            Self::ParameterBlendParameterDomain => "parameter_blend_parameter_domain",
            Self::MixIdentity => "mix_identity",
            Self::MixFrozenEndpoint => "mix_frozen_endpoint",
            Self::CoverageUnityMask => "coverage_unity_mask",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::SingleOpenPbrTerminal => 1,
            Self::ParameterBlendIdentity => 2,
            Self::ParameterBlendFrozenEndpoint => 3,
            Self::ParameterBlendParameterDomain => 4,
            Self::MixIdentity => 5,
            Self::MixFrozenEndpoint => 6,
            Self::CoverageUnityMask => 7,
        }
    }
}

/// A scalar weight of a parameter-domain blend in the proof target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParameterBlendWeight {
    /// The weight is proven immutable; the value is the exact authored value.
    Frozen(f32),
    /// The weight is a runtime scalar slot; `node` is its source identity for
    /// binding and `default` is the authored default.
    Runtime {
        /// Source scalar node that addresses the runtime slot.
        node: OpticalNodeId,
        /// Authored default value of that slot.
        default: f32,
    },
}

/// The single OpenPBR Surface expression proven equivalent to the root.
#[derive(Clone, Debug, PartialEq)]
pub enum SingleOpenPbrSurface {
    /// One existing OpenPBR parameter block identified by its terminal content
    /// key.
    Terminal {
        /// Terminal content key from the admitted optical graph.
        content_hash: u64,
    },
    /// Parameter-domain interpolation of two single OpenPBR Surfaces.
    ParameterBlend {
        /// First parameter surface.
        a: Box<SingleOpenPbrSurface>,
        /// Second parameter surface.
        b: Box<SingleOpenPbrSurface>,
        /// Interpolation weight.
        weight: ParameterBlendWeight,
    },
}

/// Whether and how the legacy single-block OpenPBR program may be used.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LegacyFastPath {
    /// One existing OpenPBR parameter block already equals the result; the old
    /// single-block program can be used directly without rewriting slots or
    /// bindings.
    ExistingTerminal {
        /// Terminal content key of the existing block.
        content_hash: u64,
    },
    /// A fully frozen parameter-domain blend.  A single block may be built
    /// with the existing parameter-bake path only if that adds no resource
    /// reads or bindings; otherwise the directional program remains.
    FrozenParameterBlend,
    /// At least one blend weight is a runtime scalar slot.  Keep the
    /// directional parameter-blend program; never bake a dynamic weight into
    /// constant topology.
    RuntimeWeight,
}

/// Stable rejection code for a non-reducible program.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReductionRejectionKind {
    /// The blocking terminal uses a schema other than the configured OpenPBR
    /// schema.
    NonOpenPbrTerminal {
        /// Schema identity of the blocking terminal.
        schema: ClosureSchemaId,
    },
    /// Distinct OpenPBR operands need the trusted OpenPBR parameter-domain
    /// blend contract, which the caller did not declare.
    ParameterBlendRequiresTrustedOpenPbrContract,
    /// A response `Mix` of distinct surfaces is not parameter interpolation
    /// and cannot be represented by one OpenPBR Surface.
    ResponseMixIsNotParameterInterpolation,
    /// A frozen coverage mask other than one changes coverage and cannot be
    /// dropped.
    CoverageMaskNotUnity,
    /// A coverage mask is not proven frozen at one, so coverage could change
    /// at runtime.
    CoverageMaskRuntimeMutable,
    /// Ordered `Layer` interface/medium transport cannot be proven equivalent
    /// to one OpenPBR Surface from L0 content keys.
    LayerRequiresOrderedTransport,
    /// The admitted program unexpectedly referenced a missing or mistyped
    /// dependency.
    MalformedProgram,
}

impl ReductionRejectionKind {
    /// Stable diagnostic code.
    pub const fn code(self) -> &'static str {
        match self {
            Self::NonOpenPbrTerminal { .. } => "openpbr_reduction.non_openpbr_terminal",
            Self::ParameterBlendRequiresTrustedOpenPbrContract => {
                "openpbr_reduction.parameter_blend_requires_trusted_openpbr_contract"
            }
            Self::ResponseMixIsNotParameterInterpolation => {
                "openpbr_reduction.response_mix_is_not_parameter_interpolation"
            }
            Self::CoverageMaskNotUnity => "openpbr_reduction.coverage_mask_not_unity",
            Self::CoverageMaskRuntimeMutable => "openpbr_reduction.coverage_mask_runtime_mutable",
            Self::LayerRequiresOrderedTransport => {
                "openpbr_reduction.layer_requires_ordered_transport"
            }
            Self::MalformedProgram => "openpbr_reduction.malformed_program",
        }
    }

    const fn message(self) -> &'static str {
        match self {
            Self::NonOpenPbrTerminal { .. } => {
                "terminal schema is not the configured OpenPBR Surface schema"
            }
            Self::ParameterBlendRequiresTrustedOpenPbrContract => {
                "distinct OpenPBR operands have no trusted parameter-domain blend contract"
            }
            Self::ResponseMixIsNotParameterInterpolation => {
                "response Mix of distinct surfaces is not parameter interpolation"
            }
            Self::CoverageMaskNotUnity => "coverage mask is frozen at a value other than one",
            Self::CoverageMaskRuntimeMutable => "coverage mask is not proven frozen at one",
            Self::LayerRequiresOrderedTransport => {
                "ordered Layer interface/medium transport is not provably one OpenPBR Surface"
            }
            Self::MalformedProgram => "reduction encountered a missing or mistyped dependency",
        }
    }
}

/// Stable diagnostic explaining why a program was kept layered.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReductionRejection {
    node: OpticalNodeId,
    kind: ReductionRejectionKind,
}

impl ReductionRejection {
    /// Source node at which reduction was blocked.
    pub const fn node(self) -> OpticalNodeId {
        self.node
    }

    /// Blocking rule kind.
    pub const fn kind(self) -> ReductionRejectionKind {
        self.kind
    }

    /// Stable diagnostic code.
    pub const fn code(self) -> &'static str {
        self.kind.code()
    }
}

impl fmt::Display for ReductionRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            ReductionRejectionKind::NonOpenPbrTerminal { schema } => write!(
                f,
                "{} (node {}): terminal schema {} is not the configured OpenPBR Surface schema",
                self.code(),
                self.node.get(),
                schema.get()
            ),
            _ => write!(
                f,
                "{} (node {}): {}",
                self.code(),
                self.node.get(),
                self.kind.message()
            ),
        }
    }
}

/// Stable hash of a reduction proof.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct ReductionProofHash(u64);

impl ReductionProofHash {
    /// Returns the encoded proof hash.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Proof that an admitted optical program is equivalent to one OpenPBR
/// Surface.
#[derive(Clone, Debug, PartialEq)]
pub struct ReductionProof {
    openpbr_schema: ClosureSchemaId,
    rules: Vec<ReductionRule>,
    target: SingleOpenPbrSurface,
    hash: ReductionProofHash,
}

impl ReductionProof {
    /// The OpenPBR Surface schema identity the proof is stated against.
    pub const fn openpbr_schema(&self) -> ClosureSchemaId {
        self.openpbr_schema
    }

    /// All rules that participated in the proof, sorted and deduplicated.
    pub fn rules(&self) -> &[ReductionRule] {
        &self.rules
    }

    /// The single OpenPBR Surface expression proven equivalent to the root.
    pub fn target(&self) -> &SingleOpenPbrSurface {
        &self.target
    }

    /// Deterministic proof hash.  Independent of diagnostic source node ids.
    pub const fn hash(&self) -> ReductionProofHash {
        self.hash
    }

    /// Whether and how the legacy single-block program may be used.
    pub fn legacy_fast_path(&self) -> LegacyFastPath {
        match &self.target {
            SingleOpenPbrSurface::Terminal { content_hash } => LegacyFastPath::ExistingTerminal {
                content_hash: *content_hash,
            },
            SingleOpenPbrSurface::ParameterBlend { .. } => {
                if target_has_runtime_weight(&self.target) {
                    LegacyFastPath::RuntimeWeight
                } else {
                    LegacyFastPath::FrozenParameterBlend
                }
            }
        }
    }
}

/// Attempts to prove that an admitted optical program is equivalent to a
/// single OpenPBR Surface.
///
/// On success the proof states exactly which rules were used, the single
/// OpenPBR Surface expression, and whether the legacy single-block program may
/// be used.  On failure the stable rejection identifies the blocking node and
/// rule; the caller keeps the layered program.
pub fn reduce_to_openpbr(
    program: &OpticalProgram,
    policy: &ReductionPolicy<'_>,
) -> Result<ReductionProof, ReductionRejection> {
    let by_id: BTreeMap<OpticalNodeId, &OpticalOp> = program
        .nodes()
        .iter()
        .map(|node| (node.id, &node.op))
        .collect();
    let mut results = BTreeMap::<OpticalNodeId, NodeResult>::new();
    for node in program.nodes() {
        let result = reduce_node(node.id, &node.op, &by_id, &results, policy);
        results.insert(node.id, result);
    }
    match results.remove(&program.root()) {
        Some(NodeResult::Reduced { target, rules }) => {
            let rules: Vec<ReductionRule> = rules.into_iter().collect();
            let hash = proof_hash(policy.openpbr_schema, &rules, &target);
            Ok(ReductionProof {
                openpbr_schema: policy.openpbr_schema,
                rules,
                target,
                hash,
            })
        }
        Some(NodeResult::Rejected(rejection)) => Err(rejection),
        Some(NodeResult::NotSurface) | None => Err(ReductionRejection {
            node: program.root(),
            kind: ReductionRejectionKind::MalformedProgram,
        }),
    }
}

#[derive(Clone, Debug)]
enum NodeResult {
    Reduced {
        target: SingleOpenPbrSurface,
        rules: BTreeSet<ReductionRule>,
    },
    Rejected(ReductionRejection),
    NotSurface,
}

enum ChildOutcome<'a> {
    Reduced {
        target: &'a SingleOpenPbrSurface,
        rules: &'a BTreeSet<ReductionRule>,
    },
    Rejected(&'a ReductionRejection),
    Malformed,
}

fn reduce_node(
    node: OpticalNodeId,
    op: &OpticalOp,
    by_id: &BTreeMap<OpticalNodeId, &OpticalOp>,
    results: &BTreeMap<OpticalNodeId, NodeResult>,
    policy: &ReductionPolicy<'_>,
) -> NodeResult {
    match op {
        OpticalOp::SurfaceClosure {
            schema,
            content_hash,
        } => {
            if *schema == policy.openpbr_schema {
                NodeResult::Reduced {
                    target: SingleOpenPbrSurface::Terminal {
                        content_hash: *content_hash,
                    },
                    rules: BTreeSet::from([ReductionRule::SingleOpenPbrTerminal]),
                }
            } else {
                NodeResult::Rejected(ReductionRejection {
                    node,
                    kind: ReductionRejectionKind::NonOpenPbrTerminal { schema: *schema },
                })
            }
        }
        OpticalOp::Coverage { surface, mask } => match frozen_coverage(by_id, policy, *mask) {
            Some(value) if value == 1.0 => {
                propagate_with_rule(node, results, *surface, ReductionRule::CoverageUnityMask)
            }
            Some(_) => NodeResult::Rejected(ReductionRejection {
                node,
                kind: ReductionRejectionKind::CoverageMaskNotUnity,
            }),
            None => NodeResult::Rejected(ReductionRejection {
                node,
                kind: ReductionRejectionKind::CoverageMaskRuntimeMutable,
            }),
        },
        OpticalOp::Mix { a, b, weight } => {
            reduce_mix(node, *a, *b, *weight, by_id, results, policy)
        }
        OpticalOp::ParameterBlend { a, b, weight } => {
            reduce_parameter_blend(node, *a, *b, *weight, by_id, results, policy)
        }
        OpticalOp::Layer { .. } => NodeResult::Rejected(ReductionRejection {
            node,
            kind: ReductionRejectionKind::LayerRequiresOrderedTransport,
        }),
        OpticalOp::ScalarConstant { .. }
        | OpticalOp::ColorConstant { .. }
        | OpticalOp::NormalConstant { .. }
        | OpticalOp::CoverageConstant { .. }
        | OpticalOp::Interface { .. }
        | OpticalOp::Medium { .. } => NodeResult::NotSurface,
    }
}

fn reduce_mix(
    node: OpticalNodeId,
    a: OpticalNodeId,
    b: OpticalNodeId,
    weight: OpticalNodeId,
    by_id: &BTreeMap<OpticalNodeId, &OpticalOp>,
    results: &BTreeMap<OpticalNodeId, NodeResult>,
    policy: &ReductionPolicy<'_>,
) -> NodeResult {
    match frozen_scalar(by_id, policy, weight) {
        Some(value) if value == 0.0 => {
            return propagate_with_rule(node, results, a, ReductionRule::MixFrozenEndpoint);
        }
        Some(value) if value == 1.0 => {
            return propagate_with_rule(node, results, b, ReductionRule::MixFrozenEndpoint);
        }
        _ => {}
    }
    let a_child = surface_child(results, a);
    let b_child = surface_child(results, b);
    if matches!(a_child, ChildOutcome::Malformed) || matches!(b_child, ChildOutcome::Malformed) {
        return malformed(node);
    }
    if let (
        ChildOutcome::Reduced {
            target: a_target,
            rules: a_rules,
        },
        ChildOutcome::Reduced {
            target: b_target,
            rules: b_rules,
        },
    ) = (&a_child, &b_child)
    {
        if target_equal(a_target, b_target) {
            let mut rules: BTreeSet<ReductionRule> = a_rules.iter().copied().collect();
            rules.extend(b_rules.iter().copied());
            rules.insert(ReductionRule::MixIdentity);
            return NodeResult::Reduced {
                target: (*a_target).clone(),
                rules,
            };
        }
    }
    // Mix(x, x, w) is x for every weight, so an irreducible operand's own
    // rejection is the precise blocker when both inputs are the same node.
    if a == b {
        if let ChildOutcome::Rejected(rejection) = a_child {
            return NodeResult::Rejected(*rejection);
        }
    }
    NodeResult::Rejected(ReductionRejection {
        node,
        kind: ReductionRejectionKind::ResponseMixIsNotParameterInterpolation,
    })
}

fn reduce_parameter_blend(
    node: OpticalNodeId,
    a: OpticalNodeId,
    b: OpticalNodeId,
    weight: OpticalNodeId,
    by_id: &BTreeMap<OpticalNodeId, &OpticalOp>,
    results: &BTreeMap<OpticalNodeId, NodeResult>,
    policy: &ReductionPolicy<'_>,
) -> NodeResult {
    let frozen_weight = frozen_scalar(by_id, policy, weight);
    match frozen_weight {
        Some(value) if value == 0.0 => {
            return propagate_with_rule(
                node,
                results,
                a,
                ReductionRule::ParameterBlendFrozenEndpoint,
            );
        }
        Some(value) if value == 1.0 => {
            return propagate_with_rule(
                node,
                results,
                b,
                ReductionRule::ParameterBlendFrozenEndpoint,
            );
        }
        _ => {}
    }
    let a_child = surface_child(results, a);
    let b_child = surface_child(results, b);
    if matches!(a_child, ChildOutcome::Malformed) || matches!(b_child, ChildOutcome::Malformed) {
        return malformed(node);
    }
    let (a_target, a_rules) = match &a_child {
        ChildOutcome::Reduced { target, rules } => (*target, rules),
        ChildOutcome::Rejected(rejection) => return NodeResult::Rejected(**rejection),
        ChildOutcome::Malformed => return malformed(node),
    };
    let (b_target, b_rules) = match &b_child {
        ChildOutcome::Reduced { target, rules } => (*target, rules),
        ChildOutcome::Rejected(rejection) => return NodeResult::Rejected(**rejection),
        ChildOutcome::Malformed => return malformed(node),
    };
    let mut rules: BTreeSet<ReductionRule> = a_rules.iter().copied().collect();
    rules.extend(b_rules.iter().copied());
    if target_equal(a_target, b_target) {
        rules.insert(ReductionRule::ParameterBlendIdentity);
        return NodeResult::Reduced {
            target: a_target.clone(),
            rules,
        };
    }
    if !policy.trusts_openpbr_parameter_blend() {
        return NodeResult::Rejected(ReductionRejection {
            node,
            kind: ReductionRejectionKind::ParameterBlendRequiresTrustedOpenPbrContract,
        });
    }
    let weight = match frozen_weight {
        Some(value) => ParameterBlendWeight::Frozen(value),
        None => match scalar_default(by_id, weight) {
            Some(default) => ParameterBlendWeight::Runtime {
                node: weight,
                default,
            },
            None => return malformed(node),
        },
    };
    rules.insert(ReductionRule::ParameterBlendParameterDomain);
    NodeResult::Reduced {
        target: SingleOpenPbrSurface::ParameterBlend {
            a: Box::new(a_target.clone()),
            b: Box::new(b_target.clone()),
            weight,
        },
        rules,
    }
}

fn propagate_with_rule(
    node: OpticalNodeId,
    results: &BTreeMap<OpticalNodeId, NodeResult>,
    child: OpticalNodeId,
    rule: ReductionRule,
) -> NodeResult {
    match surface_child(results, child) {
        ChildOutcome::Reduced { target, rules } => {
            let mut rules: BTreeSet<ReductionRule> = rules.iter().copied().collect();
            rules.insert(rule);
            NodeResult::Reduced {
                target: target.clone(),
                rules,
            }
        }
        ChildOutcome::Rejected(rejection) => NodeResult::Rejected(*rejection),
        ChildOutcome::Malformed => malformed(node),
    }
}

fn surface_child<'a>(
    results: &'a BTreeMap<OpticalNodeId, NodeResult>,
    child: OpticalNodeId,
) -> ChildOutcome<'a> {
    match results.get(&child) {
        Some(NodeResult::Reduced { target, rules }) => ChildOutcome::Reduced { target, rules },
        Some(NodeResult::Rejected(rejection)) => ChildOutcome::Rejected(rejection),
        Some(NodeResult::NotSurface) | None => ChildOutcome::Malformed,
    }
}

fn frozen_scalar(
    by_id: &BTreeMap<OpticalNodeId, &OpticalOp>,
    policy: &ReductionPolicy<'_>,
    id: OpticalNodeId,
) -> Option<f32> {
    if !policy.is_frozen(id) {
        return None;
    }
    match by_id.get(&id) {
        Some(OpticalOp::ScalarConstant { value }) if value.is_finite() => Some(*value),
        _ => None,
    }
}

fn frozen_coverage(
    by_id: &BTreeMap<OpticalNodeId, &OpticalOp>,
    policy: &ReductionPolicy<'_>,
    id: OpticalNodeId,
) -> Option<f32> {
    if !policy.is_frozen(id) {
        return None;
    }
    match by_id.get(&id) {
        Some(OpticalOp::CoverageConstant { value }) if value.is_finite() => Some(*value),
        _ => None,
    }
}

fn scalar_default(by_id: &BTreeMap<OpticalNodeId, &OpticalOp>, id: OpticalNodeId) -> Option<f32> {
    match by_id.get(&id) {
        Some(OpticalOp::ScalarConstant { value }) if value.is_finite() => Some(*value),
        _ => None,
    }
}

fn malformed(node: OpticalNodeId) -> NodeResult {
    NodeResult::Rejected(ReductionRejection {
        node,
        kind: ReductionRejectionKind::MalformedProgram,
    })
}

/// Runtime equality of proof targets.  Runtime scalar weights compare by slot
/// identity, because two distinct slots can diverge even with equal defaults.
fn target_equal(a: &SingleOpenPbrSurface, b: &SingleOpenPbrSurface) -> bool {
    match (a, b) {
        (
            SingleOpenPbrSurface::Terminal { content_hash: a },
            SingleOpenPbrSurface::Terminal { content_hash: b },
        ) => a == b,
        (
            SingleOpenPbrSurface::ParameterBlend {
                a: a_a,
                b: a_b,
                weight: a_w,
            },
            SingleOpenPbrSurface::ParameterBlend {
                a: b_a,
                b: b_b,
                weight: b_w,
            },
        ) => target_equal(a_a, b_a) && target_equal(a_b, b_b) && weight_equal(a_w, b_w),
        _ => false,
    }
}

fn weight_equal(a: &ParameterBlendWeight, b: &ParameterBlendWeight) -> bool {
    match (a, b) {
        (ParameterBlendWeight::Frozen(a), ParameterBlendWeight::Frozen(b)) => {
            canonical_bits(*a) == canonical_bits(*b)
        }
        (
            ParameterBlendWeight::Runtime {
                node: a_node,
                default: a_default,
            },
            ParameterBlendWeight::Runtime {
                node: b_node,
                default: b_default,
            },
        ) => a_node == b_node && canonical_bits(*a_default) == canonical_bits(*b_default),
        _ => false,
    }
}

fn canonical_bits(value: f32) -> u32 {
    // Authored zero is one value even if a source encodes negative zero.
    if value == 0.0 {
        0.0_f32.to_bits()
    } else {
        value.to_bits()
    }
}

fn target_has_runtime_weight(target: &SingleOpenPbrSurface) -> bool {
    match target {
        SingleOpenPbrSurface::Terminal { .. } => false,
        SingleOpenPbrSurface::ParameterBlend { a, b, weight } => {
            matches!(weight, ParameterBlendWeight::Runtime { .. })
                || target_has_runtime_weight(a)
                || target_has_runtime_weight(b)
        }
    }
}

fn proof_hash(
    schema: ClosureSchemaId,
    rules: &[ReductionRule],
    target: &SingleOpenPbrSurface,
) -> ReductionProofHash {
    let mut hasher = Fnv64::new();
    hasher.write_bytes(b"prism.openpbr-reduction");
    hasher.write_u16(OPENPBR_REDUCTION_VERSION);
    hasher.write_u64(schema.get());
    hasher.write_u8(rules.len() as u8);
    for rule in rules {
        hasher.write_u8(rule.tag());
    }
    hash_target(target, &mut hasher);
    ReductionProofHash(hasher.finish())
}

fn hash_target(target: &SingleOpenPbrSurface, hasher: &mut Fnv64) {
    match target {
        SingleOpenPbrSurface::Terminal { content_hash } => {
            hasher.write_u8(1);
            hasher.write_u64(*content_hash);
        }
        SingleOpenPbrSurface::ParameterBlend { a, b, weight } => {
            hasher.write_u8(2);
            hash_target(a, hasher);
            hash_target(b, hasher);
            match weight {
                ParameterBlendWeight::Frozen(value) => {
                    hasher.write_u8(0);
                    hasher.write_scalar(*value);
                }
                ParameterBlendWeight::Runtime {
                    node: _,
                    default: value,
                } => {
                    // Source node ids are diagnostic and excluded from the
                    // proof hash; the authored default is part of the proof.
                    hasher.write_u8(1);
                    hasher.write_scalar(*value);
                }
            }
        }
    }
}

struct Fnv64(u64);

impl Fnv64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.write_u8(*byte);
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.0 ^= u64::from(value);
        self.0 = self.0.wrapping_mul(Self::PRIME);
    }

    fn write_u16(&mut self, value: u16) {
        for byte in value.to_le_bytes() {
            self.write_u8(byte);
        }
    }

    fn write_u32(&mut self, value: u32) {
        for byte in value.to_le_bytes() {
            self.write_u8(byte);
        }
    }

    fn write_u64(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.write_u8(byte);
        }
    }

    fn write_scalar(&mut self, value: f32) {
        self.write_u32(canonical_bits(value));
    }

    const fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
#[path = "../text/unit/openpbr_reduction.rs"]
mod reduction_tests;
