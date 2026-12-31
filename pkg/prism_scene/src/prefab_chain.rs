//! Prefab inheritance chains: `base → … → leaf` resolved to final field bytes.
//!
//! [`prefab_override`](crate::prefab_override) owns *one* override stack: a set
//! of rank-ordered layers merged into disjoint per-byte winners. It has no
//! notion of a prefab **deriving from** another prefab, so a derived prefab
//! that only declares `transform.scale` cannot answer "what is this instance's
//! `transform.translation`?" — nobody recorded where the other values came
//! from.
//!
//! This module adds exactly that, without touching the existing stack:
//!
//! - [`PrefabNode`] — one prefab definition: an id, an optional parent id, a
//!   generation, and the sparse declared field set (byte spans) it owns.
//! - [`PrefabChain`] — the parsed, validated `base → … → leaf` order of those
//!   nodes. Construction is where a cycle, a broken parent link, a branching
//!   `A → B, C` shape and every budget are refused; nothing is deferred to
//!   resolve time.
//! - [`PrefabChain::resolve`] — merges the chain (plus the instance's own
//!   delta) into [`ResolvedFields`]: the final payload bytes per field, **and**
//!   the node each value came from, so an editor can render
//!   "this value is inherited from `weapon_rifle_base`".
//!
//! # Why rank is the chain depth
//!
//! A node's rank is its **depth in the chain** (base = 0, leaf = `n - 1`), and
//! that rank is not authorable. The alternative — an explicit
//! [`LayerRank`] per node — was rejected because it lets a chain declare an
//! order that contradicts its own shape, and every such contradiction then has
//! to be caught by a second validator. Depth-as-rank makes the two facts the
//! same fact:
//!
//! - *nearest wins* (leaf overrides base) **is** *highest rank wins*, the rule
//!   [`merge_override_layers`] already implements, so resolution reuses that
//!   merge instead of re-deriving the winner per field;
//! - ranks are unique by construction, so the existing
//!   `DuplicateLayerRank` check can never fire from a valid chain;
//! - the degenerate one-node chain is byte-identical to the existing
//!   single-layer path (`rank 0`, source [`OverrideSource::Prefab`]), which is
//!   what keeps [`retain_override_set`](crate::prefab_override::retain_override_set)
//!   behaviour unchanged: that function never reads a rank at all, so the only
//!   way a chain could disturb it is by *not* reproducing the single-layer
//!   merge bit for bit.
//!
//! The single cost is that an instance layer folded in through
//! [`ChainInstance::with_layer`] must out-rank the leaf; that is checked
//! (`InstanceRankBelowChain`) rather than silently repaired.
//!
//! # Determinism
//!
//! Resolution is a pure function of the chain and the instance layer. Nodes may
//! be supplied in any order (parents are resolved through the id map, never
//! through the slice index), fields are re-ordered canonically before the
//! merge, and every internal map is a `BTreeMap`, so two parses of the same
//! definitions produce identical [`ResolvedFields`] — payload bytes included.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::identity::LocalEntityId;
use crate::overrides::{fnv1a_64, ComponentTypeId, OverrideSet};
use crate::prefab_override::{
    merge_override_layers, FieldMetadata, LayerEntry, LayerRank, MergedFieldOverride,
    MergedOverrides, OverrideBudgets, OverrideLayer, OverridePayloadError, OverridePlan,
    OverrideReport, OverrideSource, PrefabOverrideError,
};

/// Fingerprint domain separator for a parsed chain.
const CHAIN_FINGERPRINT_SEED: &[u8] = b"prism_scene.prefab_chain";

/// Framing bytes one entry costs in the canonical layer encoding.
///
/// Mirrors the private `prefab_override::ENTRY_HEADER_BYTES`; repeated here
/// because the chain's byte accounting has to run *before* the first
/// allocation, i.e. before any [`OverrideLayer`] exists to ask.
const ENTRY_FRAMING_BYTES: u64 = 20;

/// Framing bytes one layer costs in the canonical stack encoding.
///
/// Mirrors the private `prefab_override::LAYER_HEADER_BYTES` for the same
/// reason as [`ENTRY_FRAMING_BYTES`].
const LAYER_FRAMING_BYTES: u64 = 16;

/// Work charged per chain node (parse, cycle walk, layer build).
const WORK_PER_NODE: u64 = 2;

/// Work charged per declared field (canonical-order check, copy, merge).
const WORK_PER_FIELD: u64 = 4;

/// Work charged per declared field for the merge's boundary/winner scans.
const WORK_PER_SCAN: u64 = 2;

/// Work charged per field in the resolved output.
const WORK_PER_RESOLVED_FIELD: u64 = 1;

/// Depth reported by [`FieldOrigin::depth`] for an instance-authored value.
///
/// An instance delta sits one step above the leaf, so it is *not* a chain
/// depth; the sentinel keeps the accessor total while [`FieldOrigin::prefab`]
/// still answers "none" for it.
pub const INSTANCE_DEPTH: u32 = u32::MAX;

/// Stable identifier of one prefab definition inside a chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrefabId(u64);

impl PrefabId {
    /// Wraps an explicit raw id (a disk id, a bake-manifest id, a GUID hash).
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// The raw id.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// One prefab definition: its declared field set and its place in the chain.
///
/// A node is *sparse* on purpose. It declares only the fields this prefab
/// overrides relative to its parent, exactly like one layer of
/// [`OverrideLayer`]; every other field stays whatever the chain below (or the
/// template default) says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefabNode {
    id: PrefabId,
    parent: Option<PrefabId>,
    generation: u32,
    entries: Vec<LayerEntry>,
}

impl PrefabNode {
    /// Builds a node from already-encoded field writes.
    ///
    /// The entries must be in canonical order — strictly ascending by
    /// `(target, component, start)` and non-overlapping inside one
    /// `(target, component)` — because that is the contract
    /// [`merge_override_layers`] enforces on a layer; checking it here means a
    /// malformed node is refused at definition time rather than at every
    /// resolve.
    ///
    /// # Errors
    ///
    /// [`PrefabChainError::UnorderedField`], [`PrefabChainError::DuplicateField`]
    /// or [`PrefabChainError::OverlappingField`] when the order contract is
    /// broken.
    pub fn new(
        id: PrefabId,
        parent: Option<PrefabId>,
        generation: u32,
        entries: Vec<LayerEntry>,
    ) -> Result<Self, PrefabChainError> {
        validate_canonical_entries(&entries)?;
        Ok(Self {
            id,
            parent,
            generation,
            entries,
        })
    }

    /// Builds a node that declares nothing (a pass-through prefab).
    #[must_use]
    pub const fn empty(id: PrefabId, parent: Option<PrefabId>, generation: u32) -> Self {
        Self {
            id,
            parent,
            generation,
            entries: Vec::new(),
        }
    }

    /// Builds a node from an authored typed [`OverrideSet`].
    ///
    /// This is the editor-facing direction: a prefab's authored delta is a set
    /// of `(target, component, path, value)` properties, and `metadata` maps
    /// each path onto the byte span the runtime stores. The conversion is
    /// [`FieldMetadata::from_override_set`], so the value bytes are the same
    /// bytes the existing instance layer path would produce.
    ///
    /// # Errors
    ///
    /// [`PrefabChainError::Payload`] when a property has no declared span or
    /// its value kind disagrees with the declared width.
    pub fn from_override_set(
        id: PrefabId,
        parent: Option<PrefabId>,
        generation: u32,
        set: &OverrideSet,
        metadata: &FieldMetadata,
    ) -> Result<Self, PrefabChainError> {
        let mut entries = Vec::with_capacity(set.property_count());
        for field in metadata
            .from_override_set(set)
            .map_err(PrefabChainError::Payload)?
        {
            entries.push(
                LayerEntry::new(
                    field.target(),
                    field.component(),
                    field.start(),
                    field.payload().to_vec(),
                )
                .map_err(PrefabChainError::Override)?,
            );
        }
        Self::new(id, parent, generation, entries)
    }

    /// The prefab id.
    #[must_use]
    pub const fn id(&self) -> PrefabId {
        self.id
    }

    /// The inherited parent, or `None` for the chain's base.
    #[must_use]
    pub const fn parent(&self) -> Option<PrefabId> {
        self.parent
    }

    /// The definition generation (bumped whenever the authored set changes).
    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// The declared field writes, in canonical order.
    #[must_use]
    pub fn entries(&self) -> &[LayerEntry] {
        &self.entries
    }

    /// Number of declared fields.
    #[must_use]
    pub fn field_count(&self) -> usize {
        self.entries.len()
    }

    /// Payload bytes this node declares.
    #[must_use]
    pub fn payload_bytes(&self) -> u64 {
        let mut total = 0u64;
        for entry in &self.entries {
            total = total.saturating_add(u64::from(entry.len()));
        }
        total
    }

    /// Canonical layer-encoding size of this node, framing included.
    #[must_use]
    pub fn encoded_size(&self) -> u64 {
        let mut size = LAYER_FRAMING_BYTES;
        for entry in &self.entries {
            size = size.saturating_add(ENTRY_FRAMING_BYTES + u64::from(entry.len()));
        }
        size
    }
}

/// Checked budgets for one chain parse and its resolves (fail-closed, design §7.4).
///
/// Every dimension is checked before the allocation it bounds, so a refused
/// call leaves no half-built chain or result behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefabChainBudgets {
    /// Maximum chain length in nodes (the deepest base → leaf path).
    pub max_depth: usize,
    /// Maximum node definitions handed to one parse.
    pub max_nodes: usize,
    /// Maximum declared fields across the whole chain.
    pub max_fields: u64,
    /// Maximum canonical layer-encoding bytes across the whole chain.
    pub max_bytes: u64,
    /// Maximum parse + resolve work.
    pub max_work: u64,
    /// Maximum resolved output bytes.
    pub max_output_bytes: u64,
}

impl Default for PrefabChainBudgets {
    fn default() -> Self {
        Self {
            max_depth: 64,
            max_nodes: 256,
            max_fields: 1 << 18,
            max_bytes: 32 * 1024 * 1024,
            max_work: 1 << 20,
            max_output_bytes: 64 * 1024 * 1024,
        }
    }
}

impl PrefabChainBudgets {
    /// Builds an explicit budget set.
    #[must_use]
    pub const fn new(
        max_depth: usize,
        max_nodes: usize,
        max_fields: u64,
        max_bytes: u64,
        max_work: u64,
        max_output_bytes: u64,
    ) -> Self {
        Self {
            max_depth,
            max_nodes,
            max_fields,
            max_bytes,
            max_work,
            max_output_bytes,
        }
    }
}

/// Which header field of a `PCHN` container disagreed with its records.
///
/// The label is stable and machine-readable for the same reason
/// [`PrefabChainError::code`] is: a diagnostic written today must stay
/// comparable after a release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainHeaderField {
    /// Number of node records.
    NodeCount,
    /// Highest node generation.
    Generation,
    /// Declared fields across all nodes.
    FieldCount,
    /// Canonical layer-encoding bytes across all nodes.
    EncodedBytes,
    /// Payload bytes across all nodes.
    PayloadBytes,
    /// The chain fingerprint.
    Fingerprint,
}

impl ChainHeaderField {
    /// Stable machine-readable label (`"node_count"`, …).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::NodeCount => "node_count",
            Self::Generation => "generation",
            Self::FieldCount => "field_count",
            Self::EncodedBytes => "encoded_bytes",
            Self::PayloadBytes => "payload_bytes",
            Self::Fingerprint => "fingerprint",
        }
    }
}

/// Prefab inheritance failures.
///
/// Every variant is a refusal, never a partial result: a chain that fails to
/// parse cannot be resolved, and a refused resolve leaves the chain usable.
///
/// The variants below [`Self::UnorderedNode`] also cover the `PCHN` container
/// ([`encode_prefab_chain`](crate::prefab_chain_codec::encode_prefab_chain)):
/// one error type keeps "this chain is unusable" a single answer, so a caller
/// cannot accidentally handle a disk fault differently from a parse fault.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrefabChainError {
    /// No node was supplied.
    EmptyChain,
    /// Two definitions reused one prefab id.
    DuplicatePrefabId {
        /// The reused id.
        id: PrefabId,
    },
    /// A node named a parent that is not in the chain.
    UnknownParent {
        /// The child.
        id: PrefabId,
        /// The missing parent.
        parent: PrefabId,
    },
    /// The parent links form a cycle (`A → B → A`, `A → A`, …).
    ///
    /// This is reported by walking the links themselves, never by hitting the
    /// depth limit, so a cycle and an over-deep chain stay distinguishable.
    Cycle {
        /// One node on the cycle.
        at: PrefabId,
    },
    /// More than one node claims to be the base.
    MultipleRoots {
        /// How many parentless nodes were found.
        roots: usize,
    },
    /// A node is the parent of more than one node (`A → B, C`).
    BranchingChain {
        /// The branching parent.
        id: PrefabId,
        /// How many children it has.
        children: usize,
    },
    /// The nodes do not form one connected `base → … → leaf` path.
    Disconnected {
        /// A node outside the reached chain.
        at: PrefabId,
    },
    /// The chain is not a cycle but is deeper than the depth budget.
    DepthExceeded {
        /// Chain length in nodes.
        depth: usize,
        /// Configured limit.
        limit: usize,
    },
    /// The node budget rejected the parse.
    NodeBudgetExceeded {
        /// Nodes supplied.
        nodes: u64,
        /// Configured limit.
        limit: u64,
    },
    /// The field budget rejected the parse.
    FieldBudgetExceeded {
        /// Fields declared.
        fields: u64,
        /// Configured limit.
        limit: u64,
    },
    /// The byte budget rejected the parse.
    ByteBudgetExceeded {
        /// Canonical bytes declared.
        bytes: u64,
        /// Configured limit.
        limit: u64,
    },
    /// The work budget rejected the parse or the resolve.
    WorkBudgetExceeded {
        /// Work accounted.
        work: u64,
        /// Configured limit.
        limit: u64,
    },
    /// The output budget rejected the resolve.
    OutputBudgetExceeded {
        /// Upper bound on resolved bytes.
        bytes: u64,
        /// Configured limit.
        limit: u64,
    },
    /// The instance layer does not out-rank the chain's leaf.
    InstanceRankBelowChain {
        /// The instance layer's rank.
        rank: LayerRank,
        /// The leaf's rank (the chain's highest).
        leaf: LayerRank,
    },
    /// A node's entries are not in canonical order.
    UnorderedField {
        /// Index of the first offending entry.
        index: usize,
    },
    /// A node declared the same field twice.
    DuplicateField {
        /// Index of the repeated entry.
        index: usize,
    },
    /// A node declared two overlapping spans of one component.
    OverlappingField {
        /// Index of the overlapping entry.
        index: usize,
    },
    /// A component has no declared row layout in the plan.
    UnknownComponent {
        /// The component.
        component: ComponentTypeId,
    },
    /// A template-default row length disagrees with the declared row width.
    RowWidthMismatch {
        /// Declared row width.
        declared: u32,
        /// Provided row length.
        provided: usize,
    },
    /// A resolved field does not fit the row it was assembled into.
    FieldOutOfRow {
        /// The component.
        component: ComponentTypeId,
        /// Span start.
        start: u32,
        /// Span end (exclusive).
        end: u32,
        /// Declared row width.
        row_width: u32,
    },
    /// A `PCHN` container did not start with its magic.
    BadMagic {
        /// The four bytes that were found instead.
        found: [u8; 4],
    },
    /// A `PCHN` container declares a container version this build cannot read.
    UnsupportedVersion {
        /// The version the container declared.
        found: u16,
        /// The only version this build writes and reads.
        supported: u16,
    },
    /// A `PCHN` container ends before a declared field completed.
    Truncated {
        /// Byte offset where more input was required.
        offset: usize,
    },
    /// Bytes follow a `PCHN` container's checksum trailer.
    TrailingBytes {
        /// How many bytes follow the container.
        extra: usize,
    },
    /// A `PCHN` container's CRC-32 trailer disagrees with its bytes.
    ChecksumMismatch {
        /// The trailer's value.
        expected: u32,
        /// The recomputed value.
        actual: u32,
    },
    /// A `PCHN` header field disagrees with the records it describes.
    HeaderMismatch {
        /// Which field.
        field: ChainHeaderField,
        /// The value the header declared.
        declared: u64,
        /// The value the records produce.
        computed: u64,
    },
    /// A size does not fit the platform's address space.
    TooLarge {
        /// The declared size in bytes or records.
        bytes: u64,
    },
    /// Node records are not in canonical `base → … → leaf` order.
    ///
    /// Re-ordering is deliberately *not* performed: the record order is part of
    /// the format, so a container whose bytes do not already state the chain
    /// order is refused instead of being repaired on the way in.
    UnorderedNode {
        /// Index of the first record out of place.
        index: usize,
    },
    /// The bytes are not the canonical encoding of the chain they decode to.
    NonCanonical {
        /// Byte offset of the first difference after re-encoding.
        offset: usize,
    },
    /// The underlying layer merge refused the chain.
    Override(PrefabOverrideError),
    /// The typed bridge refused an authored value.
    Payload(OverridePayloadError),
}

impl PrefabChainError {
    /// Stable machine-readable code (`"prefab_chain/cycle"`, …).
    ///
    /// The string is part of the on-disk diagnostic contract: it is stable
    /// across releases, payload-independent, and never built by formatting.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::EmptyChain => "prefab_chain/empty",
            Self::DuplicatePrefabId { .. } => "prefab_chain/duplicate_node",
            Self::UnknownParent { .. } => "prefab_chain/unknown_parent",
            Self::Cycle { .. } => "prefab_chain/cycle",
            Self::MultipleRoots { .. } => "prefab_chain/multiple_roots",
            Self::BranchingChain { .. } => "prefab_chain/branching",
            Self::Disconnected { .. } => "prefab_chain/disconnected",
            Self::DepthExceeded { .. } => "prefab_chain/depth",
            Self::NodeBudgetExceeded { .. } => "prefab_chain/budget_nodes",
            Self::FieldBudgetExceeded { .. } => "prefab_chain/budget_fields",
            Self::ByteBudgetExceeded { .. } => "prefab_chain/budget_bytes",
            Self::WorkBudgetExceeded { .. } => "prefab_chain/budget_work",
            Self::OutputBudgetExceeded { .. } => "prefab_chain/budget_output",
            Self::InstanceRankBelowChain { .. } => "prefab_chain/instance_rank",
            Self::UnorderedField { .. } => "prefab_chain/unordered_field",
            Self::DuplicateField { .. } => "prefab_chain/duplicate_field",
            Self::OverlappingField { .. } => "prefab_chain/overlapping_field",
            Self::UnknownComponent { .. } => "prefab_chain/unknown_component",
            Self::RowWidthMismatch { .. } => "prefab_chain/row_width",
            Self::FieldOutOfRow { .. } => "prefab_chain/field_out_of_row",
            Self::BadMagic { .. } => "prefab_chain/bad_magic",
            Self::UnsupportedVersion { .. } => "prefab_chain/unsupported_version",
            Self::Truncated { .. } => "prefab_chain/truncated",
            Self::TrailingBytes { .. } => "prefab_chain/trailing_bytes",
            Self::ChecksumMismatch { .. } => "prefab_chain/checksum",
            Self::HeaderMismatch { .. } => "prefab_chain/header_mismatch",
            Self::TooLarge { .. } => "prefab_chain/too_large",
            Self::UnorderedNode { .. } => "prefab_chain/unordered_node",
            Self::NonCanonical { .. } => "prefab_chain/non_canonical",
            Self::Override(inner) => inner.code(),
            Self::Payload(inner) => inner.code(),
        }
    }
}

/// Where one resolved value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldOrigin {
    /// A prefab node of this chain inherited the value.
    Prefab {
        /// Depth of the node (base = 0, leaf = `n - 1`).
        depth: u32,
        /// The node's id, for the editor's "inherited from X" label.
        id: PrefabId,
    },
    /// The instance's own delta set the value.
    Instance,
}

impl FieldOrigin {
    /// Depth of the origin node, or [`INSTANCE_DEPTH`] for an instance value.
    #[must_use]
    pub const fn depth(self) -> u32 {
        match self {
            Self::Prefab { depth, .. } => depth,
            Self::Instance => INSTANCE_DEPTH,
        }
    }

    /// The origin prefab, or `None` for an instance value.
    #[must_use]
    pub const fn prefab(self) -> Option<PrefabId> {
        match self {
            Self::Prefab { id, .. } => Some(id),
            Self::Instance => None,
        }
    }

    /// Whether the value came from a prefab node.
    #[must_use]
    pub const fn is_prefab(self) -> bool {
        matches!(self, Self::Prefab { .. })
    }

    /// Whether the value came from the instance's own delta.
    #[must_use]
    pub const fn is_instance(self) -> bool {
        matches!(self, Self::Instance)
    }
}

/// What one instance contributes on top of its prefab chain.
///
/// The instance delta is optional: an instance that overrode nothing resolves
/// to exactly the chain's inherited values.
pub struct ChainInstance<'a> {
    plan: &'a OverridePlan,
    layer: Option<&'a OverrideLayer>,
}

impl<'a> ChainInstance<'a> {
    /// An instance that overrode nothing.
    #[must_use]
    pub const fn new(plan: &'a OverridePlan) -> Self {
        Self { plan, layer: None }
    }

    /// An instance with its own authored delta layered above the chain.
    ///
    /// The layer must out-rank the chain's leaf; resolution refuses a layer
    /// that would tie with, or sit below, an inherited value.
    #[must_use]
    pub const fn with_layer(plan: &'a OverridePlan, layer: &'a OverrideLayer) -> Self {
        Self {
            plan,
            layer: Some(layer),
        }
    }

    /// The layout the spans are checked against.
    #[must_use]
    pub const fn plan(&self) -> &'a OverridePlan {
        self.plan
    }

    /// The instance delta, when there is one.
    #[must_use]
    pub const fn layer(&self) -> Option<&'a OverrideLayer> {
        self.layer
    }
}

/// A parsed `base → … → leaf` prefab chain.
///
/// Parsing validates the whole shape once (ids, parent links, acyclicity,
/// root/leaf uniqueness, depth) and accounts every budget up front, so
/// [`resolve`](Self::resolve) is allocation-bounded and cannot fail for
/// structural reasons.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefabChain {
    nodes: Vec<PrefabNode>,
    budgets: PrefabChainBudgets,
    fingerprint: u64,
}

impl PrefabChain {
    /// Parses an unordered set of prefab definitions into a chain.
    ///
    /// `nodes` may arrive in any order; the shape is recovered from the parent
    /// links, never from slice positions, so shuffling the input cannot change
    /// the result. Refusals happen in this order, all before the first
    /// allocation the budget bounds: node count, field count, byte count, work,
    /// duplicate ids, unknown parents, cycles, root/leaf shape, depth.
    ///
    /// # Errors
    ///
    /// A [`PrefabChainError`] naming the first violated rule. The cycle walk is
    /// independent of the depth limit, so [`PrefabChainError::Cycle`] and
    /// [`PrefabChainError::DepthExceeded`] never mask each other.
    pub fn new(
        nodes: Vec<PrefabNode>,
        budgets: PrefabChainBudgets,
    ) -> Result<Self, PrefabChainError> {
        if nodes.is_empty() {
            return Err(PrefabChainError::EmptyChain);
        }
        if nodes.len() > budgets.max_nodes {
            return Err(PrefabChainError::NodeBudgetExceeded {
                nodes: nodes.len() as u64,
                limit: budgets.max_nodes as u64,
            });
        }
        let mut fields = 0u64;
        let mut bytes = 0u64;
        for node in &nodes {
            fields = fields.saturating_add(node.field_count() as u64);
            bytes = bytes.saturating_add(node.encoded_size());
        }
        if fields > budgets.max_fields {
            return Err(PrefabChainError::FieldBudgetExceeded {
                fields,
                limit: budgets.max_fields,
            });
        }
        if bytes > budgets.max_bytes {
            return Err(PrefabChainError::ByteBudgetExceeded {
                bytes,
                limit: budgets.max_bytes,
            });
        }
        let work = parse_work(nodes.len(), fields);
        if work > budgets.max_work {
            return Err(PrefabChainError::WorkBudgetExceeded {
                work,
                limit: budgets.max_work,
            });
        }

        let mut index: BTreeMap<u64, usize> = BTreeMap::new();
        for (position, node) in nodes.iter().enumerate() {
            if index.insert(node.id.raw(), position).is_some() {
                return Err(PrefabChainError::DuplicatePrefabId { id: node.id });
            }
        }
        let mut parents: Vec<Option<usize>> = Vec::with_capacity(nodes.len());
        for node in &nodes {
            match node.parent {
                None => parents.push(None),
                Some(parent) => match index.get(&parent.raw()) {
                    Some(&position) => parents.push(Some(position)),
                    None => {
                        return Err(PrefabChainError::UnknownParent {
                            id: node.id,
                            parent,
                        });
                    }
                },
            }
        }

        check_acyclic(&nodes, &parents)?;

        let mut roots = 0usize;
        let mut children = vec![0usize; nodes.len()];
        for parent in &parents {
            match *parent {
                Some(position) => {
                    children[position] += 1;
                    if children[position] > 1 {
                        return Err(PrefabChainError::BranchingChain {
                            id: nodes[position].id,
                            children: children[position],
                        });
                    }
                }
                None => roots += 1,
            }
        }
        if roots > 1 {
            return Err(PrefabChainError::MultipleRoots { roots });
        }

        let depths = resolve_depths(&parents);
        let mut depth_of = 0usize;
        for depth in &depths {
            match *depth {
                Some(value) => depth_of = depth_of.max(value as usize + 1),
                None => {
                    return Err(PrefabChainError::Disconnected { at: nodes[0].id });
                }
            }
        }
        if depth_of > budgets.max_depth {
            return Err(PrefabChainError::DepthExceeded {
                depth: depth_of,
                limit: budgets.max_depth,
            });
        }

        let mut slots: Vec<Option<usize>> = vec![None; depth_of];
        let mut pending: Vec<Option<PrefabNode>> = nodes.into_iter().map(Some).collect();
        for (position, entry) in depths.iter().enumerate() {
            let depth = match *entry {
                Some(value) => value as usize,
                None => {
                    return Err(PrefabChainError::Disconnected {
                        at: PrefabId::new(position as u64),
                    });
                }
            };
            if slots[depth].is_some() {
                return Err(PrefabChainError::BranchingChain {
                    id: PrefabId::new(position as u64),
                    children: 2,
                });
            }
            slots[depth] = Some(position);
        }
        let mut ordered: Vec<PrefabNode> = Vec::with_capacity(depth_of);
        for slot in &slots {
            match slot {
                Some(position) => match pending.get_mut(*position).and_then(Option::take) {
                    Some(node) => ordered.push(node),
                    None => {
                        return Err(PrefabChainError::Disconnected {
                            at: PrefabId::new(*position as u64),
                        });
                    }
                },
                None => {
                    return Err(PrefabChainError::Disconnected {
                        at: PrefabId::new(0),
                    });
                }
            }
        }

        let fingerprint = chain_fingerprint(&ordered);
        Ok(Self {
            nodes: ordered,
            budgets,
            fingerprint,
        })
    }

    /// The nodes in chain order (`base`, …, `leaf`).
    #[must_use]
    pub fn nodes(&self) -> &[PrefabNode] {
        &self.nodes
    }

    /// Chain length in nodes.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.nodes.len()
    }

    /// The base prefab (depth 0).
    #[must_use]
    pub fn root(&self) -> Option<&PrefabNode> {
        self.nodes.first()
    }

    /// The leaf prefab (the one an instance instantiates).
    #[must_use]
    pub fn leaf(&self) -> Option<&PrefabNode> {
        self.nodes.last()
    }

    /// The node at `depth`.
    #[must_use]
    pub fn node(&self, depth: usize) -> Option<&PrefabNode> {
        self.nodes.get(depth)
    }

    /// The depth of `id` inside this chain.
    #[must_use]
    pub fn depth_of(&self, id: PrefabId) -> Option<u32> {
        self.nodes
            .iter()
            .position(|node| node.id == id)
            .and_then(|position| u32::try_from(position).ok())
    }

    /// The rank the node at `depth` participates with (depth itself).
    #[must_use]
    pub fn rank_of(depth: usize) -> LayerRank {
        LayerRank::new(depth as u32)
    }

    /// The budgets the chain was parsed with.
    #[must_use]
    pub const fn budgets(&self) -> PrefabChainBudgets {
        self.budgets
    }

    /// Content fingerprint of the parsed chain.
    ///
    /// Independent of the order the definitions were supplied in, and of any
    /// map iteration order: it folds the canonical `base → leaf` sequence of
    /// `(id, parent, generation, span, payload)`.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// Highest generation across the chain's nodes.
    #[must_use]
    pub fn generation(&self) -> u32 {
        let mut generation = 0u32;
        for node in &self.nodes {
            generation = generation.max(node.generation());
        }
        generation
    }

    /// Total declared fields across the chain.
    #[must_use]
    pub fn field_count(&self) -> u64 {
        let mut total = 0u64;
        for node in &self.nodes {
            total = total.saturating_add(node.field_count() as u64);
        }
        total
    }

    /// Canonical layer-encoding bytes of the whole chain, framing included.
    #[must_use]
    pub fn encoded_bytes(&self) -> u64 {
        let mut total = 0u64;
        for node in &self.nodes {
            total = total.saturating_add(node.encoded_size());
        }
        total
    }

    /// Declared payload bytes across the chain (no framing).
    #[must_use]
    pub fn payload_bytes(&self) -> u64 {
        let mut total = 0u64;
        for node in &self.nodes {
            total = total.saturating_add(node.payload_bytes());
        }
        total
    }

    /// Work one resolve of this chain charges.
    #[must_use]
    pub fn work(&self) -> u64 {
        chain_work(self.nodes.len(), self.field_count())
    }

    /// The smallest budgets this chain parses and resolves under.
    ///
    /// `max_output_bytes` is the no-instance upper bound; passing an instance
    /// delta raises it by that layer's payload bytes, which
    /// [`output_upper_bound`](Self::output_upper_bound) returns.
    #[must_use]
    pub fn required_budgets(&self) -> PrefabChainBudgets {
        PrefabChainBudgets {
            max_depth: self.nodes.len(),
            max_nodes: self.nodes.len(),
            max_fields: self.field_count(),
            max_bytes: self.encoded_bytes(),
            max_work: self.work(),
            max_output_bytes: self.payload_bytes(),
        }
    }

    /// Upper bound on the bytes one resolve can emit.
    ///
    /// Merged output can never exceed the declared payload bytes: the merge
    /// assigns every `(target, component)` byte at most one winner, so the
    /// bound holds before the merge runs — which is what lets the output budget
    /// refuse a resolve without allocating its result first.
    #[must_use]
    pub fn output_upper_bound(&self, instance: Option<&OverrideLayer>) -> u64 {
        let mut bound = self.payload_bytes();
        if let Some(layer) = instance {
            for entry in layer.entries() {
                bound = bound.saturating_add(u64::from(entry.len()));
            }
        }
        bound
    }

    /// Resolves the chain (and the instance's own delta) to final field bytes.
    ///
    /// Each returned field carries the bytes that win (`payload`) and the node
    /// they came from (`origin`), so "this value is inherited from X" is a
    /// lookup, not a re-derivation. Fields no node declares are absent: the
    /// caller's template default still supplies them, and
    /// [`ResolvedFields::row_bytes`] performs that overlay.
    ///
    /// # Errors
    ///
    /// [`PrefabChainError::OutputBudgetExceeded`] before anything is allocated
    /// when the output bound exceeds `max_output_bytes`,
    /// [`PrefabChainError::InstanceRankBelowChain`] when the instance delta does
    /// not out-rank the leaf, and the wrapped layer-merge errors for a plan that
    /// contradicts the chain (`Override`).
    pub fn resolve(&self, instance: ChainInstance<'_>) -> Result<ResolvedFields, PrefabChainError> {
        let leaf_rank = Self::rank_of(self.nodes.len() - 1);
        if let Some(layer) = instance.layer()
            && layer.rank().raw() <= leaf_rank.raw()
        {
            return Err(PrefabChainError::InstanceRankBelowChain {
                rank: layer.rank(),
                leaf: leaf_rank,
            });
        }
        let bound = self.output_upper_bound(instance.layer());
        if bound > self.budgets.max_output_bytes {
            return Err(PrefabChainError::OutputBudgetExceeded {
                bytes: bound,
                limit: self.budgets.max_output_bytes,
            });
        }
        let work = self.work().saturating_add(match instance.layer() {
            Some(layer) => (layer.entry_count() as u64).saturating_mul(WORK_PER_FIELD),
            None => 0,
        });
        if work > self.budgets.max_work {
            return Err(PrefabChainError::WorkBudgetExceeded {
                work,
                limit: self.budgets.max_work,
            });
        }

        let instance_present = instance.layer().is_some();
        let mut layers: Vec<OverrideLayer> = Vec::with_capacity(self.nodes.len() + 1);
        for (depth, node) in self.nodes.iter().enumerate() {
            layers.push(OverrideLayer::new(
                OverrideSource::Prefab,
                Self::rank_of(depth),
                node.entries().to_vec(),
            ));
        }
        if let Some(layer) = instance.layer() {
            layers.push(layer.clone());
        }
        let merge_budgets = OverrideBudgets::new(
            self.budgets.max_nodes.max(1),
            self.budgets.max_fields.max(1),
            self.budgets.max_bytes.max(self.encoded_bytes()),
            self.budgets.max_work.max(1),
        );
        let merged = merge_override_layers(instance.plan(), &layers, merge_budgets)
            .map_err(PrefabChainError::Override)?;

        let mut origins: Vec<FieldOrigin> = Vec::with_capacity(merged.entry_count());
        for entry in merged.entries() {
            let depth = entry.layer().raw();
            let origin = match usize::try_from(depth)
                .ok()
                .filter(|index| *index < self.nodes.len())
            {
                Some(index) => FieldOrigin::Prefab {
                    depth,
                    id: self.nodes[index].id(),
                },
                None if instance_present => FieldOrigin::Instance,
                None => FieldOrigin::Prefab {
                    depth,
                    id: self.nodes[self.nodes.len() - 1].id(),
                },
            };
            origins.push(origin);
        }
        let mut generation = self.generation();
        if let Some(layer) = instance.layer() {
            generation = generation.max(layer.generation());
        }
        let resolved_fingerprint = resolved_fingerprint(instance.layer(), &merged, &origins);
        let report = merged.report().clone();
        Ok(ResolvedFields {
            merged,
            origins,
            generation,
            chain_fingerprint: self.fingerprint,
            resolved_fingerprint,
            report,
        })
    }
}

/// The outcome of one [`PrefabChain::resolve`].
///
/// Holds the merged writes (disjoint, canonically ordered, byte-exact) next to
/// one [`FieldOrigin`] per write. Nothing is recomputed on access, so a caller
/// can walk large field sets without re-merging.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedFields {
    merged: MergedOverrides,
    origins: Vec<FieldOrigin>,
    generation: u32,
    chain_fingerprint: u64,
    resolved_fingerprint: u64,
    report: OverrideReport,
}

impl ResolvedFields {
    /// The resolved fields, each with its origin, in canonical order.
    pub fn fields(&self) -> impl Iterator<Item = ResolvedField<'_>> + '_ {
        self.merged
            .entries()
            .iter()
            .zip(self.origins.iter().copied())
            .map(|(entry, origin)| ResolvedField { entry, origin })
    }

    /// The underlying merged writes (for `retain` / typed bridging).
    #[must_use]
    pub const fn merged(&self) -> &MergedOverrides {
        &self.merged
    }

    /// Number of resolved fields.
    #[must_use]
    pub fn len(&self) -> usize {
        self.merged.entry_count()
    }

    /// Whether nothing at all was resolved.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.merged.is_empty()
    }

    /// Total resolved payload bytes.
    #[must_use]
    pub fn output_bytes(&self) -> u64 {
        let mut total = 0u64;
        for entry in self.merged.entries() {
            total = total.saturating_add(u64::from(entry.len()));
        }
        total
    }

    /// The resolved fields of one entity, in canonical order.
    pub fn fields_for(
        &self,
        target: LocalEntityId,
    ) -> impl Iterator<Item = ResolvedField<'_>> + '_ {
        self.fields().filter(move |field| field.target() == target)
    }

    /// The resolved field at one exact span, if any.
    #[must_use]
    pub fn field(
        &self,
        target: LocalEntityId,
        component: ComponentTypeId,
        start: u32,
    ) -> Option<ResolvedField<'_>> {
        self.fields().find(|field| {
            field.target() == target && field.component() == component && field.start() == start
        })
    }

    /// Where the value of one exact span came from.
    #[must_use]
    pub fn origin_of(
        &self,
        target: LocalEntityId,
        component: ComponentTypeId,
        start: u32,
    ) -> Option<FieldOrigin> {
        self.field(target, component, start)
            .map(|field| field.origin())
    }

    /// Number of resolved fields inherited from prefab nodes.
    #[must_use]
    pub fn inherited_count(&self) -> usize {
        self.origins
            .iter()
            .filter(|origin| origin.is_prefab())
            .count()
    }

    /// Number of resolved fields set by the instance's own delta.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.origins
            .iter()
            .filter(|origin| origin.is_instance())
            .count()
    }

    /// What the merge did (dropped fields, per-layer hits, …).
    #[must_use]
    pub const fn report(&self) -> &OverrideReport {
        &self.report
    }

    /// Fields dropped by the merge (unknown target/component, bad span, …).
    #[must_use]
    pub fn dropped(&self) -> &[crate::prefab_override::DroppedField] {
        self.report.dropped()
    }

    /// Highest generation of everything that contributed.
    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// Fingerprint of the parsed chain this came from.
    #[must_use]
    pub const fn chain_fingerprint(&self) -> u64 {
        self.chain_fingerprint
    }

    /// Fingerprint of the resolved values (chain + instance + winners).
    ///
    /// Equal fingerprints mean byte-identical resolution, which is what the
    /// determinism tests assert instead of comparing whole field vectors.
    #[must_use]
    pub const fn resolved_fingerprint(&self) -> u64 {
        self.resolved_fingerprint
    }

    /// Overlays the resolved fields onto one component's template-default row.
    ///
    /// This is the "final value of this field for this instance" view: the
    /// template default supplies every byte no prefab declared, and the chain
    /// writes the rest. The row width comes from the plan's declared layout, so
    /// a field that does not fit is refused rather than truncated.
    ///
    /// # Errors
    ///
    /// [`PrefabChainError::UnknownComponent`] when the plan declares no layout,
    /// [`PrefabChainError::RowWidthMismatch`] when `template_default` disagrees
    /// with it, and [`PrefabChainError::FieldOutOfRow`] for an impossible span.
    pub fn row_bytes(
        &self,
        plan: &OverridePlan,
        target: LocalEntityId,
        component: ComponentTypeId,
        template_default: &[u8],
    ) -> Result<Vec<u8>, PrefabChainError> {
        let row_width = match plan.layout(component) {
            Some(layout) => layout.row_width(),
            None => return Err(PrefabChainError::UnknownComponent { component }),
        };
        if row_width as usize != template_default.len() {
            return Err(PrefabChainError::RowWidthMismatch {
                declared: row_width,
                provided: template_default.len(),
            });
        }
        let mut row = template_default.to_vec();
        for field in self.fields() {
            if field.target() != target || field.component() != component {
                continue;
            }
            let start = field.start() as usize;
            let end = start.saturating_add(field.payload().len());
            if end > row.len() {
                return Err(PrefabChainError::FieldOutOfRow {
                    component,
                    start: field.start(),
                    end: u32::try_from(end).unwrap_or(u32::MAX),
                    row_width,
                });
            }
            row[start..end].copy_from_slice(field.payload());
        }
        Ok(row)
    }

    /// Rebuilds the typed authored set from the resolved writes.
    ///
    /// # Errors
    ///
    /// [`PrefabChainError::Payload`] when a span has no declared field or its
    /// bytes do not decode as the declared kind.
    pub fn to_override_set(
        &self,
        metadata: &FieldMetadata,
    ) -> Result<OverrideSet, PrefabChainError> {
        self.merged
            .to_override_set(metadata)
            .map_err(PrefabChainError::Payload)
    }
}

/// One resolved value: its bytes, its address, and where it came from.
#[derive(Clone, Copy, Debug)]
pub struct ResolvedField<'a> {
    entry: &'a MergedFieldOverride,
    origin: FieldOrigin,
}

impl<'a> ResolvedField<'a> {
    /// The entity the field belongs to.
    #[must_use]
    pub const fn target(&self) -> LocalEntityId {
        self.entry.target()
    }

    /// The component the field belongs to.
    #[must_use]
    pub const fn component(&self) -> ComponentTypeId {
        self.entry.component()
    }

    /// Byte offset of the field inside the component row.
    #[must_use]
    pub const fn start(&self) -> u32 {
        self.entry.start()
    }

    /// Byte length of the field.
    #[must_use]
    pub fn len(&self) -> u32 {
        self.entry.len()
    }

    /// Whether the field has no bytes (never true for a resolved field).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entry.len() == 0
    }

    /// The winning bytes.
    #[must_use]
    pub fn payload(&self) -> &'a [u8] {
        self.entry.payload()
    }

    /// Where the winning value came from.
    #[must_use]
    pub const fn origin(&self) -> FieldOrigin {
        self.origin
    }

    /// The rank of the winning layer.
    #[must_use]
    pub const fn rank(&self) -> LayerRank {
        self.entry.layer()
    }
}

/// Rejects entries that violate the canonical layer order contract.
fn validate_canonical_entries(entries: &[LayerEntry]) -> Result<(), PrefabChainError> {
    let mut previous: Option<(u32, u64, u32, u32)> = None;
    for (index, entry) in entries.iter().enumerate() {
        let key = (entry.target().0, entry.component().raw(), entry.start());
        if let Some((target, component, start, end)) = previous {
            let previous_key = (target, component, start);
            if key == previous_key {
                return Err(PrefabChainError::DuplicateField { index });
            }
            if key < previous_key {
                return Err(PrefabChainError::UnorderedField { index });
            }
            if target == key.0 && component == key.1 && key.2 < end {
                return Err(PrefabChainError::OverlappingField { index });
            }
        }
        previous = Some((
            key.0,
            key.1,
            key.2,
            entry.start().saturating_add(entry.len()),
        ));
    }
    Ok(())
}

/// Work one parse of `nodes` definitions declaring `fields` fields charges.
fn parse_work(nodes: usize, fields: u64) -> u64 {
    (nodes as u64)
        .saturating_mul(WORK_PER_NODE)
        .saturating_add(fields.saturating_mul(WORK_PER_FIELD))
}

/// Work one chain of `nodes` definitions declaring `fields` fields charges for
/// a parse plus one resolve.
///
/// The container decoder charges exactly this from its header, *before* it
/// reads a record, which is what makes `required_budgets().max_work` a limit a
/// decoder can honour without allocating the chain first.
pub(crate) fn chain_work(nodes: usize, fields: u64) -> u64 {
    parse_work(nodes, fields)
        .saturating_add(fields.saturating_mul(WORK_PER_SCAN))
        .saturating_add(fields.saturating_mul(WORK_PER_RESOLVED_FIELD))
}

/// Refuses a cycle in the parent links, without recursion and without leaning
/// on the depth limit.
fn check_acyclic(nodes: &[PrefabNode], parents: &[Option<usize>]) -> Result<(), PrefabChainError> {
    // 0 = unvisited, 1 = on the current walk, 2 = proven acyclic.
    let mut state = vec![0u8; nodes.len()];
    for start in 0..nodes.len() {
        if state[start] == 2 {
            continue;
        }
        let mut current = start;
        loop {
            match state[current] {
                1 => {
                    return Err(PrefabChainError::Cycle {
                        at: nodes[current].id,
                    })
                }
                2 => break,
                _ => state[current] = 1,
            }
            match parents[current] {
                Some(parent) => current = parent,
                None => break,
            }
        }
        // Clear this walk's markers; a `2` above ends it early.
        let mut current = start;
        while state[current] == 1 {
            state[current] = 2;
            match parents[current] {
                Some(parent) => current = parent,
                None => break,
            }
        }
    }
    Ok(())
}

/// Parent-link depths, memoized per node (acyclicity proven beforehand).
fn resolve_depths(parents: &[Option<usize>]) -> Vec<Option<u32>> {
    let mut depths: Vec<Option<u32>> = vec![None; parents.len()];
    for start in 0..parents.len() {
        if depths[start].is_some() {
            continue;
        }
        let mut path: Vec<usize> = Vec::new();
        let mut current = start;
        while depths[current].is_none() {
            path.push(current);
            match parents[current] {
                Some(parent) => current = parent,
                None => {
                    depths[current] = Some(0);
                    break;
                }
            }
        }
        for &node in path.iter().rev() {
            if depths[node].is_none() {
                let depth = match parents[node] {
                    Some(parent) => depths[parent].unwrap_or(0).saturating_add(1),
                    None => 0,
                };
                depths[node] = Some(depth);
            }
        }
    }
    depths
}

/// FNV-1a fingerprint of a chain in `base → leaf` order.
fn chain_fingerprint(nodes: &[PrefabNode]) -> u64 {
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(CHAIN_FINGERPRINT_SEED);
    bytes.extend_from_slice(&(nodes.len() as u32).to_le_bytes());
    for node in nodes {
        bytes.extend_from_slice(&node.id().raw().to_le_bytes());
        match node.parent() {
            Some(parent) => {
                bytes.push(1);
                bytes.extend_from_slice(&parent.raw().to_le_bytes());
            }
            None => bytes.push(0),
        }
        bytes.extend_from_slice(&node.generation().to_le_bytes());
        bytes.extend_from_slice(&(node.field_count() as u32).to_le_bytes());
        for entry in node.entries() {
            bytes.extend_from_slice(&entry.target().0.to_le_bytes());
            bytes.extend_from_slice(&entry.component().raw().to_le_bytes());
            bytes.extend_from_slice(&entry.start().to_le_bytes());
            bytes.extend_from_slice(&entry.len().to_le_bytes());
            bytes.extend_from_slice(entry.payload());
        }
    }
    fnv1a_64(&bytes)
}

/// FNV-1a fingerprint of one resolution (values, addresses and origins).
fn resolved_fingerprint(
    instance: Option<&OverrideLayer>,
    merged: &MergedOverrides,
    origins: &[FieldOrigin],
) -> u64 {
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(CHAIN_FINGERPRINT_SEED);
    bytes.extend_from_slice(b".resolved");
    match instance {
        Some(layer) => {
            bytes.push(1);
            bytes.extend_from_slice(&layer.rank().raw().to_le_bytes());
            bytes.extend_from_slice(&layer.generation().to_le_bytes());
        }
        None => bytes.push(0),
    }
    bytes.extend_from_slice(&(merged.entry_count() as u32).to_le_bytes());
    for (entry, origin) in merged.entries().iter().zip(origins.iter()) {
        bytes.extend_from_slice(&entry.target().0.to_le_bytes());
        bytes.extend_from_slice(&entry.component().raw().to_le_bytes());
        bytes.extend_from_slice(&entry.start().to_le_bytes());
        bytes.extend_from_slice(&entry.len().to_le_bytes());
        match origin.prefab() {
            Some(id) => {
                bytes.push(1);
                bytes.extend_from_slice(&id.raw().to_le_bytes());
            }
            None => bytes.push(0),
        }
        bytes.extend_from_slice(&origin.depth().to_le_bytes());
        bytes.extend_from_slice(entry.payload());
    }
    fnv1a_64(&bytes)
}
