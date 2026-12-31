//! Canonical, idempotent replication of the scene tree set over the world seam.
//!
//! Where [`crate::residency_delta`] replicates *which* trees a client keeps
//! resident, this module replicates *what is inside* them: the instance set of
//! every scene tree, the component values of each instance, and the instance
//! variant (persistent identity plus residency tier) it renders. The two
//! protocols are siblings — same frame namespace discipline, same chunk
//! assembler, same generation gate, both extracted into
//! [`crate::delta_common`] — but they carry disjoint kinds on the wire and
//! never accept each other's frames.
//!
//! Three properties drive the design:
//!
//! * **Only changes travel.** [`SceneTreeDelta::between`] emits an op only for a
//!   tree or an instance that was added, removed, or actually changed, and each
//!   op carries an explicit [`SceneTreeOpTag`]. A delta that touches one
//!   component of one instance in a tree of thousands therefore puts exactly one
//!   instance on the wire, and the section counts say so.
//! * **Explicit tags, not inference.** Instance addition, instance removal,
//!   component change, and variant switch are four different records with four
//!   different tags and four different counters. A receiver never has to guess
//!   which change produced a record, and the four cases stay distinguishable in
//!   diagnostics and budgets.
//! * **Absolute and atomic.** Every op assigns an absolute value rather than a
//!   relative adjustment, so replaying a delta is a no-op
//!   ([`SceneTreeApplyOutcome::AlreadyCurrent`]) and re-applying a full snapshot
//!   is idempotent. [`SceneTreeState::apply`] mutates a clone and swaps it in
//!   only after every op succeeded, so a rejected delta leaves no half tree.
//!
//! Body layout (little-endian, `u8`/`u16`/`u32` as noted):
//!
//! ```text
//! 6 × u16 section counts:
//!   tree_additions, tree_removals, instance_additions, instance_removals,
//!   component_updates, variant_updates
//! then every record of each section in that order, each starting with its tag:
//!   tag(1) tree(24)                                     TreeAdd | TreeRemove
//!   tag(1) tree(24) local(8) variant(2|18) components(4+n)   InstanceAdd
//!   tag(1) tree(24) local(8)                            InstanceRemove
//!   tag(1) tree(24) local(8) components(4+n)            ComponentUpdate
//!   tag(1) tree(24) local(8) variant(2|18)              VariantUpdate
//! variant: present(1) [persistent u128] tier(1)
//! components: length(4) followed by the persistence override-delta bytes
//! ```
//!
//! That flat layout is the *canonical* form of the body: it is what
//! [`SceneTreeDelta::encode_body_v1`] produces and what
//! [`SceneTreeDelta::decode_body_v1`] parses. On the wire the body travels in
//! the compacted form defined by [`crate::delta_codec`], which reproduces this
//! layout byte for byte on decode and is what [`SceneTreeDelta::encode_body`]
//! and [`SceneTreeDelta::decode_body`] use. The frame's protocol version byte
//! selects the form: `2` is compacted, `1` is the legacy flat body, which stays
//! readable so an old sender's frames still decode.
//!
//! Every length, count, tag, and index is validated before the corresponding
//! bytes are read, budgets fail closed without publishing a partial message, and
//! no path panics on malformed input.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use prism_world_persist::{
    decode_delta, encode_delta, CodecError, InstanceVariant, LocalInstanceId, OverrideDelta,
    OverrideValue, PersistentId, SceneSegmentError, SceneTreeKey, MAX_INSTANCE_TIER,
};

use crate::delta_codec::{
    compact_decode, compact_encode, BodyFormat, BodySchema, CodecBudget, DeltaCodecError,
};
use crate::delta_common::{
    self, put_tree_key, put_u128, put_u16, put_u32, put_u64, read_tree_key, ByteReader,
    ChunkAccept, ChunkBuffer, ChunkFrameHeader, ChunkHeaderKey, DeltaFrameError, Envelope,
    GateDecision, ResyncReason, SharedFrame, CHUNK_FRAME_OVERHEAD, TREE_KEY_BYTES,
};

/// Version of the scene tree wire protocol implemented by this module.
///
/// Version two carries the compact delta body of [`crate::delta_codec`]. Version
/// one carried the flat fixed-width body and is still accepted on decode, so a
/// version-one peer keeps working against a version-two sender; see
/// [`SceneTreeDelta::encode_body_v1`] and [`SceneTreeDelta::decode_body_v1`].
pub const SCENE_TREE_PROTOCOL_VERSION: u8 = 2;

/// Older scene tree protocol versions this module still decodes.
pub const SCENE_TREE_LEGACY_PROTOCOL_VERSIONS: &[u8] = &[1];

/// Maximum number of chunks one scene tree delta message may be split into.
pub const MAX_SCENE_TREE_CHUNKS: u16 = 64;

/// Four-byte marker of a standalone scene tree frame.
const MAGIC: [u8; 4] = *b"PWT1";
/// Frame kind: one chunk of a scene tree delta.
const KIND_DELTA_CHUNK: u8 = 1;
/// Frame kind: a client request for a full scene tree snapshot.
const KIND_RESYNC_REQUEST: u8 = 2;
/// The scene tree namespace of the shared chunk framing.
const ENVELOPE: Envelope = Envelope {
    magic: MAGIC,
    version: SCENE_TREE_PROTOCOL_VERSION,
    legacy_versions: SCENE_TREE_LEGACY_PROTOCOL_VERSIONS,
    chunk_kind: KIND_DELTA_CHUNK,
    resync_kind: KIND_RESYNC_REQUEST,
};
/// Encoded bytes of one instance local id.
const LOCAL_BYTES: usize = 8;
/// Encoded bytes of one op tag.
const TAG_BYTES: usize = 1;
/// Fixed bytes of one variant state other than the optional persistent id.
const VARIANT_FIXED_BYTES: usize = 2;
/// Encoded bytes of the component-delta length prefix.
const COMPONENT_LEN_BYTES: usize = 4;
/// Number of `u16` counts at the front of a delta body.
const BODY_SECTION_COUNT: usize = 6;

/// A replication generation of the server's scene tree set.
///
/// Versions start at one. [`Self::EMPTY`] is reserved for "no scene state yet"
/// and doubles as the `base_version` of a full snapshot, so a snapshot and an
/// incremental delta share one copy path.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SceneTreeVersion(pub u64);

impl SceneTreeVersion {
    /// The empty generation, used as the base of a full snapshot.
    pub const EMPTY: Self = Self(0);

    /// Returns the raw generation number.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns whether this is the empty generation.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// One budget dimension of the scene tree protocol.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SceneTreeBudgetKind {
    /// Bytes of the encoded delta body.
    MessageBytes,
    /// Tree records (additions plus removals).
    Trees,
    /// Instance records (additions, removals, component and variant updates).
    Instances,
    /// Chunks one message may be split into.
    Chunks,
}

impl SceneTreeBudgetKind {
    /// Returns the stable lower-case name of this dimension.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MessageBytes => "message_bytes",
            Self::Trees => "trees",
            Self::Instances => "instances",
            Self::Chunks => "chunks",
        }
    }
}

/// Hard limits a scene tree delta must stay inside.
///
/// All four dimensions are fail closed: a delta is rejected, never truncated, as
/// soon as one of them is exceeded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SceneTreeBudget {
    max_message_bytes: usize,
    max_trees: usize,
    max_instances: usize,
    max_chunks: usize,
}

impl SceneTreeBudget {
    /// Creates a budget from its four independent limits.
    pub const fn new(
        max_message_bytes: usize,
        max_trees: usize,
        max_instances: usize,
        max_chunks: usize,
    ) -> Self {
        Self {
            max_message_bytes,
            max_trees,
            max_instances,
            max_chunks,
        }
    }

    /// The default budget for one delta message.
    pub const DEFAULT: Self = Self::new(64 * 1024, 512, 8_192, 64);

    /// The widest budget a single transport packet can carry.
    pub const TRANSPORT_CEILING: Self = Self::new(
        crate::wire::MAX_TRANSPORT_PAYLOAD,
        u16::MAX as usize,
        u16::MAX as usize,
        MAX_SCENE_TREE_CHUNKS as usize,
    );

    /// Returns the byte limit of one encoded frame.
    pub const fn max_message_bytes(&self) -> usize {
        self.max_message_bytes
    }

    /// Returns the tree-record limit of one delta.
    pub const fn max_trees(&self) -> usize {
        self.max_trees
    }

    /// Returns the instance-record limit of one delta.
    pub const fn max_instances(&self) -> usize {
        self.max_instances
    }

    /// Returns the chunk limit of one delta message.
    pub const fn max_chunks(&self) -> usize {
        self.max_chunks
    }

    /// Derives the compaction decode budget this budget implies.
    ///
    /// The three dimensions follow the tree and instance record limits and the
    /// message byte limit one for one, so a body that fits this budget can never
    /// exceed the compaction budget, and a body that exceeds it is rejected
    /// before any allocation.
    pub fn codec_budget(&self) -> CodecBudget {
        let entries = self
            .max_trees
            .saturating_mul(2)
            .saturating_add(self.max_instances);
        let bytes = self.max_message_bytes;
        let work = bytes
            .saturating_mul(2)
            .saturating_add(entries.saturating_mul(2));
        CodecBudget::new(work, bytes, entries)
    }

    /// Rejects an unusable budget.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::EmptyBudget`] when a limit is zero and
    /// [`SceneTreeError::MessageTooSmall`] when the byte limit cannot hold a
    /// single chunk frame carrying one payload byte.
    pub fn validate(&self) -> Result<(), SceneTreeError> {
        let limits = [
            (SceneTreeBudgetKind::MessageBytes, self.max_message_bytes),
            (SceneTreeBudgetKind::Trees, self.max_trees),
            (SceneTreeBudgetKind::Instances, self.max_instances),
            (SceneTreeBudgetKind::Chunks, self.max_chunks),
        ];
        for (kind, limit) in limits {
            if limit == 0 {
                return Err(SceneTreeError::EmptyBudget(kind));
            }
        }
        if self.max_message_bytes <= CHUNK_FRAME_OVERHEAD {
            return Err(SceneTreeError::MessageTooSmall {
                limit: self.max_message_bytes,
                minimum: CHUNK_FRAME_OVERHEAD + 1,
            });
        }
        Ok(())
    }

    /// Returns the largest chunk payload that still fits one frame.
    fn chunk_payload_capacity(&self) -> Result<usize, SceneTreeError> {
        self.validate()?;
        Ok(self.max_message_bytes - CHUNK_FRAME_OVERHEAD)
    }

    /// Returns the protocol chunk ceiling under this budget.
    fn chunk_ceiling(&self) -> u16 {
        self.max_chunks.min(usize::from(MAX_SCENE_TREE_CHUNKS)) as u16
    }

    fn check_counts(&self, delta: &SceneTreeDelta) -> Result<(), SceneTreeError> {
        let checks = [
            (
                SceneTreeBudgetKind::Trees,
                self.max_trees,
                delta.tree_count(),
            ),
            (
                SceneTreeBudgetKind::Instances,
                self.max_instances,
                delta.instance_count(),
            ),
        ];
        for (kind, limit, requested) in checks {
            if requested > limit {
                return Err(SceneTreeError::BudgetExceeded {
                    kind,
                    limit,
                    requested,
                });
            }
        }
        Ok(())
    }
}

impl Default for SceneTreeBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A key that appears in a canonical scene tree delta list.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SceneTreeListKey {
    /// A scene tree record.
    Tree(SceneTreeKey),
    /// An instance record inside one scene tree.
    Instance {
        /// Tree the instance belongs to.
        tree: SceneTreeKey,
        /// Local instance identity inside that tree.
        local: LocalInstanceId,
    },
}

/// Failures raised by the scene tree codec, budgets, and application.
///
/// Every variant is explicit: malformed input is never reported as an empty
/// delta, and a rejected delta never leaves a partially applied state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SceneTreeError {
    /// The input ended before the requested field.
    UnexpectedEof,
    /// The four-byte scene tree marker is wrong.
    InvalidMagic([u8; 4]),
    /// The scene tree protocol version is not supported.
    UnsupportedVersion(u8),
    /// The frame kind is not supported.
    UnsupportedKind(u8),
    /// A declared length does not match the available bytes.
    InvalidLength,
    /// A length cannot be represented on this platform.
    LengthOverflow,
    /// An op record carries a tag that does not belong to its section.
    InvalidOpTag {
        /// Section the record was read from.
        section: &'static str,
        /// Tag byte the record carried.
        tag: u8,
    },
    /// The encoded message exceeds the byte budget.
    MessageTooLarge {
        /// Encoded size offered to the codec.
        bytes: usize,
        /// Configured byte limit.
        limit: usize,
    },
    /// The byte budget cannot hold even one minimal chunk frame.
    MessageTooSmall {
        /// Configured byte limit.
        limit: usize,
        /// Smallest byte limit that can carry a frame.
        minimum: usize,
    },
    /// A budget dimension was configured as zero.
    EmptyBudget(SceneTreeBudgetKind),
    /// The delta exceeds one budget dimension.
    BudgetExceeded {
        /// Dimension that was exceeded.
        kind: SceneTreeBudgetKind,
        /// Configured limit.
        limit: usize,
        /// Size the delta requested.
        requested: usize,
    },
    /// The declared target does not follow the declared base.
    InvalidVersionSpan {
        /// Base generation of the delta.
        base: SceneTreeVersion,
        /// Target generation of the delta.
        target: SceneTreeVersion,
    },
    /// A chunk count outside the protocol ceiling.
    InvalidChunkCount(u16),
    /// A chunk index outside `1..=total`.
    InvalidChunkIndex {
        /// Index declared by the chunk.
        index: u16,
        /// Total chunks the message needs.
        total: u16,
    },
    /// The frame trailer checksum does not match the frame bytes.
    ChunkChecksumMismatch {
        /// Checksum stored in the frame.
        expected: u32,
        /// Checksum computed over the received bytes.
        actual: u32,
    },
    /// Two chunks of one message disagree about the message header.
    ChunkHeaderMismatch {
        /// Header field that disagreed.
        field: &'static str,
    },
    /// A chunk index was received twice with different bytes.
    ConflictingChunk(u16),
    /// The reassembled body length differs from the declared length.
    BodyLengthMismatch {
        /// Declared length.
        expected: usize,
        /// Reassembled length.
        actual: usize,
    },
    /// The reassembled body checksum differs from the declared checksum.
    BodyChecksumMismatch {
        /// Checksum declared by the chunk header.
        expected: u32,
        /// Checksum computed over the reassembled body.
        actual: u32,
    },
    /// A key appears twice in one canonical list.
    DuplicateKey(SceneTreeListKey),
    /// A canonical list is not strictly ascending.
    NotCanonical(SceneTreeListKey),
    /// One key appears in two sections that cannot share it.
    ConflictingKey(SceneTreeListKey),
    /// A tree removal names a tree the receiver does not hold.
    RemoveUnknownTree(SceneTreeKey),
    /// A tree addition names a tree the receiver already holds.
    AddExistingTree(SceneTreeKey),
    /// An instance op names a tree the receiver does not hold.
    UnknownTree(SceneTreeKey),
    /// An instance addition names an instance the receiver already holds.
    AddExistingInstance {
        /// Tree the instance belongs to.
        tree: SceneTreeKey,
        /// Local instance identity inside that tree.
        local: LocalInstanceId,
    },
    /// An instance op names an instance the receiver does not hold.
    UnknownInstance {
        /// Tree the instance belongs to.
        tree: SceneTreeKey,
        /// Local instance identity inside that tree.
        local: LocalInstanceId,
    },
    /// A variant or component value was rejected by the persistence contracts.
    Scene(SceneSegmentError),
    /// The persistence override-delta codec rejected a component payload.
    Codec(CodecError),
    /// The compaction layer rejected a delta body.
    Compression(DeltaCodecError),
    /// An allocation failed before any state was published.
    AllocationFailed,
}

impl From<DeltaFrameError> for SceneTreeError {
    fn from(error: DeltaFrameError) -> Self {
        match error {
            DeltaFrameError::UnexpectedEof => Self::UnexpectedEof,
            DeltaFrameError::InvalidMagic(magic) => Self::InvalidMagic(magic),
            DeltaFrameError::UnsupportedVersion(version) => Self::UnsupportedVersion(version),
            DeltaFrameError::UnsupportedKind(kind) => Self::UnsupportedKind(kind),
            DeltaFrameError::InvalidLength => Self::InvalidLength,
            DeltaFrameError::LengthOverflow => Self::LengthOverflow,
            DeltaFrameError::MessageTooLarge { bytes, limit } => {
                Self::MessageTooLarge { bytes, limit }
            }
            DeltaFrameError::InvalidVersionSpan { base, target } => Self::InvalidVersionSpan {
                base: SceneTreeVersion(base),
                target: SceneTreeVersion(target),
            },
            DeltaFrameError::InvalidChunkCount(total) => Self::InvalidChunkCount(total),
            DeltaFrameError::InvalidChunkIndex { index, total } => {
                Self::InvalidChunkIndex { index, total }
            }
            DeltaFrameError::ChunkChecksumMismatch { expected, actual } => {
                Self::ChunkChecksumMismatch { expected, actual }
            }
            DeltaFrameError::ChunkHeaderMismatch { field } => Self::ChunkHeaderMismatch { field },
            DeltaFrameError::ConflictingChunk(index) => Self::ConflictingChunk(index),
            DeltaFrameError::BodyLengthMismatch { expected, actual } => {
                Self::BodyLengthMismatch { expected, actual }
            }
            DeltaFrameError::BodyChecksumMismatch { expected, actual } => {
                Self::BodyChecksumMismatch { expected, actual }
            }
            DeltaFrameError::AllocationFailed => Self::AllocationFailed,
        }
    }
}

fn scene(error: SceneSegmentError) -> SceneTreeError {
    SceneTreeError::Scene(error)
}

/// The variant identity of one instance: its persistent identity and tier.
///
/// This is the value half of [`InstanceVariant`]; the component values live
/// beside it in [`InstanceState`] so that a component change and a variant
/// switch stay distinguishable on the wire.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InstanceVariantState {
    persistent: Option<PersistentId>,
    tier: u8,
}

impl InstanceVariantState {
    /// Creates a variant identity, validating the residency tier.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::Scene`] with
    /// [`SceneSegmentError::InvalidTier`] when `tier` exceeds
    /// [`MAX_INSTANCE_TIER`].
    pub fn new(persistent: Option<PersistentId>, tier: u8) -> Result<Self, SceneTreeError> {
        if tier > MAX_INSTANCE_TIER {
            return Err(scene(SceneSegmentError::InvalidTier(tier)));
        }
        Ok(Self { persistent, tier })
    }

    /// Creates the variant identity of a non-persistent tier-zero instance.
    pub const fn none() -> Self {
        Self {
            persistent: None,
            tier: 0,
        }
    }

    /// Returns the persistent identity, when the instance has one.
    pub const fn persistent(&self) -> Option<PersistentId> {
        self.persistent
    }

    /// Returns the residency tier.
    pub const fn tier(&self) -> u8 {
        self.tier
    }
}

/// The absolute state of one instance: component values plus variant identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstanceState {
    local: LocalInstanceId,
    components: OverrideDelta,
    variant: InstanceVariantState,
}

impl InstanceState {
    /// Creates one instance state.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::Scene`] with
    /// [`SceneSegmentError::DeleteOverride`] when a component carries a deletion
    /// tombstone, and with [`SceneSegmentError::InvalidTier`] when the variant
    /// tier is out of range.
    pub fn new(
        local: LocalInstanceId,
        components: OverrideDelta,
        variant: InstanceVariantState,
    ) -> Result<Self, SceneTreeError> {
        validate_components(&components)?;
        InstanceVariantState::new(variant.persistent(), variant.tier())?;
        Ok(Self {
            local,
            components,
            variant,
        })
    }

    /// Returns the local instance identity.
    pub const fn local(&self) -> LocalInstanceId {
        self.local
    }

    /// Returns the component values of this instance.
    pub fn components(&self) -> &OverrideDelta {
        &self.components
    }

    /// Returns the variant identity of this instance.
    pub const fn variant(&self) -> InstanceVariantState {
        self.variant
    }

    /// Maps this state onto the persistence [`InstanceVariant`] contract.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::Scene`] when the persistence variant validates
    /// the tier or a component value differently.
    pub fn to_variant(&self) -> Result<InstanceVariant, SceneTreeError> {
        InstanceVariant::new(
            self.variant.persistent,
            self.variant.tier,
            self.components.clone(),
        )
        .map_err(SceneTreeError::Scene)
    }
}

fn validate_components(components: &OverrideDelta) -> Result<(), SceneTreeError> {
    if components
        .iter()
        .any(|change| matches!(change.value, OverrideValue::Delete))
    {
        return Err(scene(SceneSegmentError::DeleteOverride));
    }
    Ok(())
}

/// One scene tree and its absolute instance set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneTreeEntry {
    key: SceneTreeKey,
    instances: BTreeMap<LocalInstanceId, InstanceState>,
}

impl SceneTreeEntry {
    /// Creates a tree entry from its instances.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::DuplicateKey`] when two instances share one
    /// local identity.
    pub fn new(
        key: SceneTreeKey,
        mut instances: Vec<InstanceState>,
    ) -> Result<Self, SceneTreeError> {
        instances.sort_unstable_by_key(|instance| instance.local);
        check_local_order(key, &instances)?;
        let mut map = BTreeMap::new();
        for instance in instances {
            map.insert(instance.local, instance);
        }
        Ok(Self {
            key,
            instances: map,
        })
    }

    /// Returns the tree identity.
    pub const fn key(&self) -> SceneTreeKey {
        self.key
    }

    /// Returns one instance of this tree.
    pub fn instance(&self, local: LocalInstanceId) -> Option<&InstanceState> {
        self.instances.get(&local)
    }

    /// Iterates the instances of this tree in ascending local order.
    pub fn instances(&self) -> impl Iterator<Item = &InstanceState> + '_ {
        self.instances.values()
    }

    /// Returns how many instances this tree holds.
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    /// Returns how many component values this tree holds in total.
    pub fn component_count(&self) -> usize {
        self.instances
            .values()
            .map(|instance| instance.components.len())
            .sum()
    }
}

/// The absolute scene tree set of one generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneTreeState {
    version: SceneTreeVersion,
    trees: BTreeMap<SceneTreeKey, SceneTreeEntry>,
}

impl SceneTreeState {
    /// Creates an empty state at `version`.
    pub const fn empty(version: SceneTreeVersion) -> Self {
        Self {
            version,
            trees: BTreeMap::new(),
        }
    }

    /// Creates a state from its trees.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::DuplicateKey`] when two trees share one key.
    pub fn new(
        version: SceneTreeVersion,
        mut trees: Vec<SceneTreeEntry>,
    ) -> Result<Self, SceneTreeError> {
        trees.sort_unstable_by_key(|tree| tree.key);
        let keys: Vec<SceneTreeKey> = trees.iter().map(|tree| tree.key).collect();
        check_tree_strict_order(&keys)?;
        let mut map = BTreeMap::new();
        for tree in trees {
            map.insert(tree.key, tree);
        }
        Ok(Self {
            version,
            trees: map,
        })
    }

    /// Returns the generation this state belongs to.
    pub const fn version(&self) -> SceneTreeVersion {
        self.version
    }

    /// Returns one tree of this state.
    pub fn tree(&self, key: SceneTreeKey) -> Option<&SceneTreeEntry> {
        self.trees.get(&key)
    }

    /// Iterates the trees of this state in ascending key order.
    pub fn trees(&self) -> impl Iterator<Item = &SceneTreeEntry> + '_ {
        self.trees.values()
    }

    /// Returns how many trees this state holds.
    pub fn tree_count(&self) -> usize {
        self.trees.len()
    }

    /// Returns how many instances this state holds across every tree.
    pub fn instance_count(&self) -> usize {
        self.trees
            .values()
            .map(SceneTreeEntry::instance_count)
            .sum()
    }

    /// Returns how many component values this state holds across every tree.
    pub fn component_count(&self) -> usize {
        self.trees
            .values()
            .map(SceneTreeEntry::component_count)
            .sum()
    }

    /// Decides whether a delta can be applied to this state.
    ///
    /// The gate distinguishes every outcome the caller must act on: apply,
    /// replay, stale, and "obtain a full snapshot".
    pub fn gate(&self, delta: &SceneTreeDelta) -> SceneTreeGate {
        match delta_common::gate_decision(self.version.0, delta.base().0, delta.target().0) {
            GateDecision::Apply => SceneTreeGate::Apply,
            GateDecision::AlreadyCurrent => SceneTreeGate::AlreadyCurrent,
            GateDecision::Stale => SceneTreeGate::Stale,
            GateDecision::RequiresFullResync(ResyncReason::BehindBase) => {
                SceneTreeGate::RequiresFullResync(SceneTreeResyncCause::BehindBase)
            }
            GateDecision::RequiresFullResync(ResyncReason::CrossGeneration) => {
                SceneTreeGate::RequiresFullResync(SceneTreeResyncCause::CrossGeneration)
            }
        }
    }

    /// Applies one delta atomically.
    ///
    /// Every op is an absolute assignment, so applying the same delta twice
    /// leaves the state unchanged; and because the ops run on a clone that is
    /// swapped in only after the last op succeeded, a rejected delta leaves this
    /// state byte-identical, with no half tree.
    ///
    /// # Errors
    ///
    /// Returns a structural error when the delta contradicts this state: an
    /// unknown tree or instance, or a repeated addition.
    pub fn apply(
        &mut self,
        delta: &SceneTreeDelta,
    ) -> Result<SceneTreeApplyOutcome, SceneTreeError> {
        match self.gate(delta) {
            SceneTreeGate::Apply => {}
            SceneTreeGate::AlreadyCurrent => {
                return Ok(SceneTreeApplyOutcome::AlreadyCurrent {
                    version: self.version,
                });
            }
            SceneTreeGate::Stale => {
                return Ok(SceneTreeApplyOutcome::Stale {
                    current: self.version,
                    target: delta.target(),
                });
            }
            SceneTreeGate::RequiresFullResync(cause) => {
                return Ok(SceneTreeApplyOutcome::ResyncRequired {
                    current: self.version,
                    base: delta.base(),
                    target: delta.target(),
                    cause,
                });
            }
        }

        let from = self.version;
        let mut next = self.clone();
        if delta.is_full_snapshot() {
            next.trees.clear();
        }
        for key in delta.tree_removals() {
            if next.trees.remove(key).is_none() {
                return Err(SceneTreeError::RemoveUnknownTree(*key));
            }
        }
        for key in delta.tree_additions() {
            let entry = SceneTreeEntry::new(*key, Vec::new())?;
            if next.trees.insert(*key, entry).is_some() {
                return Err(SceneTreeError::AddExistingTree(*key));
            }
        }
        for addition in delta.instance_additions() {
            let tree = next
                .trees
                .get_mut(&addition.tree)
                .ok_or(SceneTreeError::UnknownTree(addition.tree))?;
            let state = InstanceState::new(
                addition.local,
                addition.components.clone(),
                addition.variant,
            )?;
            if tree.instances.insert(addition.local, state).is_some() {
                return Err(SceneTreeError::AddExistingInstance {
                    tree: addition.tree,
                    local: addition.local,
                });
            }
        }
        for removal in delta.instance_removals() {
            let tree = next
                .trees
                .get_mut(&removal.tree)
                .ok_or(SceneTreeError::UnknownTree(removal.tree))?;
            if tree.instances.remove(&removal.local).is_none() {
                return Err(SceneTreeError::UnknownInstance {
                    tree: removal.tree,
                    local: removal.local,
                });
            }
        }
        for update in delta.component_updates() {
            let tree = next
                .trees
                .get_mut(&update.tree)
                .ok_or(SceneTreeError::UnknownTree(update.tree))?;
            let instance =
                tree.instances
                    .get_mut(&update.local)
                    .ok_or(SceneTreeError::UnknownInstance {
                        tree: update.tree,
                        local: update.local,
                    })?;
            instance.components = update.components.clone();
        }
        for update in delta.variant_updates() {
            let tree = next
                .trees
                .get_mut(&update.tree)
                .ok_or(SceneTreeError::UnknownTree(update.tree))?;
            let instance =
                tree.instances
                    .get_mut(&update.local)
                    .ok_or(SceneTreeError::UnknownInstance {
                        tree: update.tree,
                        local: update.local,
                    })?;
            instance.variant = update.variant;
        }
        next.version = delta.target();
        let changed = delta.op_count();
        *self = next;
        Ok(SceneTreeApplyOutcome::Applied {
            from,
            to: delta.target(),
            changed,
        })
    }
}

/// Result of gating one delta against a receiver's current generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SceneTreeGate {
    /// The receiver sits exactly on the delta's base; apply it.
    Apply,
    /// The receiver already sits on the delta's target; the delta is a replay.
    AlreadyCurrent,
    /// The receiver is ahead of the delta; the delta must be dropped.
    Stale,
    /// The receiver cannot use this delta and must request a full snapshot.
    RequiresFullResync(SceneTreeResyncCause),
}

/// Why an incremental scene tree delta cannot be applied.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SceneTreeResyncCause {
    /// The receiver's generation predates the delta's base.
    BehindBase,
    /// The receiver's generation falls strictly inside `(base, target)`.
    CrossGeneration,
}

/// Outcome of applying one delta to a [`SceneTreeState`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SceneTreeApplyOutcome {
    /// The state advanced from `from` to `to` after applying `changed` ops.
    Applied {
        /// Generation the receiver held before the delta.
        from: SceneTreeVersion,
        /// Generation the receiver holds after the delta.
        to: SceneTreeVersion,
        /// Number of delta ops applied.
        changed: usize,
    },
    /// The delta was already applied; the state was not touched.
    AlreadyCurrent {
        /// Generation the receiver holds.
        version: SceneTreeVersion,
    },
    /// The receiver is ahead of the delta; the delta was dropped.
    Stale {
        /// Generation the receiver holds.
        current: SceneTreeVersion,
        /// Generation the delta would have produced.
        target: SceneTreeVersion,
    },
    /// The receiver must request a full snapshot instead.
    ResyncRequired {
        /// Generation the receiver holds.
        current: SceneTreeVersion,
        /// Base generation of the rejected delta.
        base: SceneTreeVersion,
        /// Target generation of the rejected delta.
        target: SceneTreeVersion,
        /// Why the delta was rejected.
        cause: SceneTreeResyncCause,
    },
}

/// The identity of one instance inside one tree.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct InstanceRef {
    tree: SceneTreeKey,
    local: LocalInstanceId,
}

impl InstanceRef {
    /// Creates an instance reference.
    pub const fn new(tree: SceneTreeKey, local: LocalInstanceId) -> Self {
        Self { tree, local }
    }

    /// Returns the tree the instance belongs to.
    pub const fn tree(&self) -> SceneTreeKey {
        self.tree
    }

    /// Returns the local instance identity.
    pub const fn local(&self) -> LocalInstanceId {
        self.local
    }

    fn list_key(&self) -> SceneTreeListKey {
        SceneTreeListKey::Instance {
            tree: self.tree,
            local: self.local,
        }
    }
}

/// One instance added by a delta, with its complete absolute state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstanceAddition {
    tree: SceneTreeKey,
    local: LocalInstanceId,
    components: OverrideDelta,
    variant: InstanceVariantState,
}

impl InstanceAddition {
    /// Creates an instance addition.
    ///
    /// # Errors
    ///
    /// Returns the same variant and component validation errors as
    /// [`InstanceState::new`].
    pub fn new(
        tree: SceneTreeKey,
        local: LocalInstanceId,
        components: OverrideDelta,
        variant: InstanceVariantState,
    ) -> Result<Self, SceneTreeError> {
        InstanceState::new(local, components.clone(), variant)?;
        Ok(Self {
            tree,
            local,
            components,
            variant,
        })
    }

    /// Returns the tree the instance is added to.
    pub const fn tree(&self) -> SceneTreeKey {
        self.tree
    }

    /// Returns the local instance identity.
    pub const fn local(&self) -> LocalInstanceId {
        self.local
    }

    /// Returns the component values of the added instance.
    pub fn components(&self) -> &OverrideDelta {
        &self.components
    }

    /// Returns the variant identity of the added instance.
    pub const fn variant(&self) -> InstanceVariantState {
        self.variant
    }

    fn instance_ref(&self) -> InstanceRef {
        InstanceRef::new(self.tree, self.local)
    }
}

/// One absolute component replacement for an existing instance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComponentUpdate {
    tree: SceneTreeKey,
    local: LocalInstanceId,
    components: OverrideDelta,
}

impl ComponentUpdate {
    /// Creates a component update.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::Scene`] with
    /// [`SceneSegmentError::DeleteOverride`] when a component carries a deletion
    /// tombstone.
    pub fn new(
        tree: SceneTreeKey,
        local: LocalInstanceId,
        components: OverrideDelta,
    ) -> Result<Self, SceneTreeError> {
        validate_components(&components)?;
        Ok(Self {
            tree,
            local,
            components,
        })
    }

    /// Returns the tree the instance belongs to.
    pub const fn tree(&self) -> SceneTreeKey {
        self.tree
    }

    /// Returns the local instance identity.
    pub const fn local(&self) -> LocalInstanceId {
        self.local
    }

    /// Returns the replacement component values.
    pub fn components(&self) -> &OverrideDelta {
        &self.components
    }

    fn instance_ref(&self) -> InstanceRef {
        InstanceRef::new(self.tree, self.local)
    }
}

/// One absolute variant replacement for an existing instance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VariantUpdate {
    tree: SceneTreeKey,
    local: LocalInstanceId,
    variant: InstanceVariantState,
}

impl VariantUpdate {
    /// Creates a variant update.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::Scene`] with
    /// [`SceneSegmentError::InvalidTier`] when the tier is out of range.
    pub fn new(
        tree: SceneTreeKey,
        local: LocalInstanceId,
        variant: InstanceVariantState,
    ) -> Result<Self, SceneTreeError> {
        InstanceVariantState::new(variant.persistent(), variant.tier())?;
        Ok(Self {
            tree,
            local,
            variant,
        })
    }

    /// Returns the tree the instance belongs to.
    pub const fn tree(&self) -> SceneTreeKey {
        self.tree
    }

    /// Returns the local instance identity.
    pub const fn local(&self) -> LocalInstanceId {
        self.local
    }

    /// Returns the replacement variant identity.
    pub const fn variant(&self) -> InstanceVariantState {
        self.variant
    }

    fn instance_ref(&self) -> InstanceRef {
        InstanceRef::new(self.tree, self.local)
    }
}

/// The wire tag of one scene tree delta op.
///
/// The four instance-level tags are what makes "added", "removed", "components
/// changed", and "variant switched" distinguishable on the wire instead of
/// inferable only by replaying the delta.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SceneTreeOpTag {
    /// A tree was added; the record carries its key.
    TreeAdd = 1,
    /// A tree was removed; the record carries its key.
    TreeRemove = 2,
    /// An instance was added; the record carries its complete state.
    InstanceAdd = 3,
    /// An instance was removed; the record carries its identity.
    InstanceRemove = 4,
    /// An instance's component values were replaced.
    ComponentUpdate = 5,
    /// An instance's variant identity was replaced.
    VariantUpdate = 6,
}

impl SceneTreeOpTag {
    /// Returns the wire tag byte.
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Parses a wire tag byte.
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::TreeAdd),
            2 => Some(Self::TreeRemove),
            3 => Some(Self::InstanceAdd),
            4 => Some(Self::InstanceRemove),
            5 => Some(Self::ComponentUpdate),
            6 => Some(Self::VariantUpdate),
            _ => None,
        }
    }
}

/// The canonical op sections of one scene tree delta.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SceneTreeDeltaSections {
    /// Trees added by this delta.
    pub tree_additions: Vec<SceneTreeKey>,
    /// Trees removed by this delta.
    pub tree_removals: Vec<SceneTreeKey>,
    /// Instances added by this delta.
    pub instance_additions: Vec<InstanceAddition>,
    /// Instances removed by this delta.
    pub instance_removals: Vec<InstanceRef>,
    /// Instances whose component values were replaced.
    pub component_updates: Vec<ComponentUpdate>,
    /// Instances whose variant identity was replaced.
    pub variant_updates: Vec<VariantUpdate>,
}

/// One canonical, versioned scene tree delta.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneTreeDelta {
    base: SceneTreeVersion,
    target: SceneTreeVersion,
    sections: SceneTreeDeltaSections,
}

impl SceneTreeDelta {
    /// Creates a delta from its sections and validates canonical form.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::InvalidVersionSpan`] when `target` does not
    /// follow `base`, [`SceneTreeError::DuplicateKey`] or
    /// [`SceneTreeError::NotCanonical`] for an unordered list, and
    /// [`SceneTreeError::ConflictingKey`] when one key appears in two sections
    /// that cannot share it.
    pub fn new(
        base: SceneTreeVersion,
        target: SceneTreeVersion,
        mut sections: SceneTreeDeltaSections,
    ) -> Result<Self, SceneTreeError> {
        sections.tree_additions.sort_unstable();
        sections.tree_removals.sort_unstable();
        sections
            .instance_additions
            .sort_unstable_by_key(InstanceAddition::instance_ref);
        sections
            .instance_removals
            .sort_unstable_by_key(|instance| *instance);
        sections
            .component_updates
            .sort_unstable_by_key(ComponentUpdate::instance_ref);
        sections
            .variant_updates
            .sort_unstable_by_key(VariantUpdate::instance_ref);
        Self::assemble(base, target, sections)
    }

    /// Validates sections that are already in canonical order.
    ///
    /// Encoding canonicalises through [`Self::new`]; decoding goes through here
    /// so that a non-canonical body is rejected instead of silently repaired.
    fn assemble(
        base: SceneTreeVersion,
        target: SceneTreeVersion,
        sections: SceneTreeDeltaSections,
    ) -> Result<Self, SceneTreeError> {
        if target <= base {
            return Err(SceneTreeError::InvalidVersionSpan { base, target });
        }
        check_tree_strict_order(&sections.tree_additions)?;
        check_tree_strict_order(&sections.tree_removals)?;
        check_instance_strict_order(&sections.instance_additions, InstanceAddition::instance_ref)?;
        check_instance_strict_order(&sections.instance_removals, |instance| *instance)?;
        check_instance_strict_order(&sections.component_updates, ComponentUpdate::instance_ref)?;
        check_instance_strict_order(&sections.variant_updates, VariantUpdate::instance_ref)?;

        let tree_added: BTreeSet<SceneTreeKey> = sections.tree_additions.iter().copied().collect();
        let tree_removed: BTreeSet<SceneTreeKey> = sections.tree_removals.iter().copied().collect();
        if let Some(key) = tree_added.intersection(&tree_removed).next() {
            return Err(SceneTreeError::ConflictingKey(SceneTreeListKey::Tree(*key)));
        }
        let added: BTreeSet<InstanceRef> = sections
            .instance_additions
            .iter()
            .map(InstanceAddition::instance_ref)
            .collect();
        let removed: BTreeSet<InstanceRef> = sections.instance_removals.iter().copied().collect();
        if let Some(key) = added.intersection(&removed).next() {
            return Err(SceneTreeError::ConflictingKey(key.list_key()));
        }
        let updated: BTreeSet<InstanceRef> = sections
            .component_updates
            .iter()
            .map(ComponentUpdate::instance_ref)
            .chain(
                sections
                    .variant_updates
                    .iter()
                    .map(VariantUpdate::instance_ref),
            )
            .collect();
        if let Some(key) = added.intersection(&updated).next() {
            return Err(SceneTreeError::ConflictingKey(key.list_key()));
        }
        if let Some(key) = removed.intersection(&updated).next() {
            return Err(SceneTreeError::ConflictingKey(key.list_key()));
        }
        Ok(Self {
            base,
            target,
            sections,
        })
    }

    /// Computes the minimal delta that turns `from` into `to`.
    ///
    /// Unchanged trees and unchanged instances produce no record at all, so the
    /// resulting delta puts exactly the changed instances on the wire.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::InvalidVersionSpan`] when `to` does not follow
    /// `from`.
    pub fn between(from: &SceneTreeState, to: &SceneTreeState) -> Result<Self, SceneTreeError> {
        if to.version <= from.version {
            return Err(SceneTreeError::InvalidVersionSpan {
                base: from.version,
                target: to.version,
            });
        }
        let mut sections = SceneTreeDeltaSections::default();
        for (key, entry) in &to.trees {
            match from.trees.get(key) {
                None => {
                    sections.tree_additions.push(*key);
                    for instance in entry.instances() {
                        sections.instance_additions.push(InstanceAddition {
                            tree: *key,
                            local: instance.local,
                            components: instance.components.clone(),
                            variant: instance.variant,
                        });
                    }
                }
                Some(previous) => {
                    for instance in entry.instances() {
                        match previous.instances.get(&instance.local) {
                            None => sections.instance_additions.push(InstanceAddition {
                                tree: *key,
                                local: instance.local,
                                components: instance.components.clone(),
                                variant: instance.variant,
                            }),
                            Some(old) => {
                                if old.components != instance.components {
                                    sections.component_updates.push(ComponentUpdate {
                                        tree: *key,
                                        local: instance.local,
                                        components: instance.components.clone(),
                                    });
                                }
                                if old.variant != instance.variant {
                                    sections.variant_updates.push(VariantUpdate {
                                        tree: *key,
                                        local: instance.local,
                                        variant: instance.variant,
                                    });
                                }
                            }
                        }
                    }
                    for local in previous.instances.keys() {
                        if !entry.instances.contains_key(local) {
                            sections
                                .instance_removals
                                .push(InstanceRef::new(*key, *local));
                        }
                    }
                }
            }
        }
        for key in from.trees.keys() {
            if !to.trees.contains_key(key) {
                sections.tree_removals.push(*key);
            }
        }
        Self::new(from.version, to.version, sections)
    }

    /// Returns the generation this delta applies to.
    pub const fn base(&self) -> SceneTreeVersion {
        self.base
    }

    /// Returns the generation this delta produces.
    pub const fn target(&self) -> SceneTreeVersion {
        self.target
    }

    /// Returns whether this delta is a full snapshot.
    pub const fn is_full_snapshot(&self) -> bool {
        self.base.is_empty()
    }

    /// Returns the canonical sections of this delta.
    pub fn sections(&self) -> &SceneTreeDeltaSections {
        &self.sections
    }

    /// Returns the trees added by this delta.
    pub fn tree_additions(&self) -> &[SceneTreeKey] {
        &self.sections.tree_additions
    }

    /// Returns the trees removed by this delta.
    pub fn tree_removals(&self) -> &[SceneTreeKey] {
        &self.sections.tree_removals
    }

    /// Returns the instances added by this delta.
    pub fn instance_additions(&self) -> &[InstanceAddition] {
        &self.sections.instance_additions
    }

    /// Returns the instances removed by this delta.
    pub fn instance_removals(&self) -> &[InstanceRef] {
        &self.sections.instance_removals
    }

    /// Returns the component updates of this delta.
    pub fn component_updates(&self) -> &[ComponentUpdate] {
        &self.sections.component_updates
    }

    /// Returns the variant updates of this delta.
    pub fn variant_updates(&self) -> &[VariantUpdate] {
        &self.sections.variant_updates
    }

    /// Returns how many tree records this delta carries.
    pub fn tree_count(&self) -> usize {
        self.sections.tree_additions.len() + self.sections.tree_removals.len()
    }

    /// Returns how many instance records this delta carries.
    pub fn instance_count(&self) -> usize {
        self.sections.instance_additions.len()
            + self.sections.instance_removals.len()
            + self.sections.component_updates.len()
            + self.sections.variant_updates.len()
    }

    /// Returns how many instances carry component values in this delta.
    pub fn component_count(&self) -> usize {
        self.sections.instance_additions.len() + self.sections.component_updates.len()
    }

    /// Returns how many instances carry a variant identity in this delta.
    pub fn variant_count(&self) -> usize {
        self.sections.instance_additions.len() + self.sections.variant_updates.len()
    }

    /// Returns how many ops this delta carries in total.
    pub fn op_count(&self) -> usize {
        self.tree_count() + self.instance_count()
    }

    /// Returns every instance this delta puts on the wire.
    pub fn touched_instances(&self) -> BTreeSet<InstanceRef> {
        self.sections
            .instance_additions
            .iter()
            .map(InstanceAddition::instance_ref)
            .chain(self.sections.instance_removals.iter().copied())
            .chain(
                self.sections
                    .component_updates
                    .iter()
                    .map(ComponentUpdate::instance_ref),
            )
            .chain(
                self.sections
                    .variant_updates
                    .iter()
                    .map(VariantUpdate::instance_ref),
            )
            .collect()
    }

    /// Returns whether this delta carries no op at all.
    pub fn is_empty(&self) -> bool {
        self.op_count() == 0
    }

    /// Validates this delta against a budget.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::EmptyBudget`] or
    /// [`SceneTreeError::MessageTooSmall`] for an unusable budget, and
    /// [`SceneTreeError::BudgetExceeded`] when a count or the encoded body
    /// exceeds its limit.
    pub fn validate(&self, budget: &SceneTreeBudget) -> Result<(), SceneTreeError> {
        budget.validate()?;
        budget.check_counts(self)?;
        let body_bytes = self.encode_body()?.len();
        if body_bytes > budget.max_message_bytes() {
            return Err(SceneTreeError::BudgetExceeded {
                kind: SceneTreeBudgetKind::MessageBytes,
                limit: budget.max_message_bytes(),
                requested: body_bytes,
            });
        }
        Ok(())
    }

    /// Encodes this delta as one or more chunk frames.
    ///
    /// # Errors
    ///
    /// Returns a budget error when the delta does not fit, and never returns a
    /// partial message.
    pub fn encode_frames(
        &self,
        budget: &SceneTreeBudget,
        max_chunk_body: usize,
    ) -> Result<Vec<Vec<u8>>, SceneTreeError> {
        self.validate(budget)?;
        let body = self.encode_body()?;
        let capacity = budget.chunk_payload_capacity()?.min(max_chunk_body.max(1));
        let chunk_total = u16::try_from(body.len().div_ceil(capacity).max(1)).map_err(|_| {
            SceneTreeError::BudgetExceeded {
                kind: SceneTreeBudgetKind::Chunks,
                limit: budget.max_chunks,
                requested: body.len(),
            }
        })?;
        if usize::from(chunk_total) > budget.max_chunks || chunk_total > MAX_SCENE_TREE_CHUNKS {
            return Err(SceneTreeError::BudgetExceeded {
                kind: SceneTreeBudgetKind::Chunks,
                limit: budget.max_chunks.min(usize::from(MAX_SCENE_TREE_CHUNKS)),
                requested: usize::from(chunk_total),
            });
        }
        let body_checksum = prism_world_persist::checksum32(&body);
        let mut frames = Vec::new();
        frames
            .try_reserve_exact(usize::from(chunk_total))
            .map_err(|_| SceneTreeError::AllocationFailed)?;
        for chunk_index in 1..=chunk_total {
            let start = usize::from(chunk_index - 1) * capacity;
            let end = body.len().min(start + capacity);
            let payload = body.get(start..end).ok_or(SceneTreeError::InvalidLength)?;
            let frame = delta_common::encode_chunk(
                &ENVELOPE,
                ChunkFrameHeader {
                    version: SCENE_TREE_PROTOCOL_VERSION,
                    base: self.base.0,
                    target: self.target.0,
                    total: chunk_total,
                    index: chunk_index,
                    body_bytes: body.len(),
                    body_checksum,
                    payload,
                },
                MAX_SCENE_TREE_CHUNKS,
            )?;
            if frame.len() > budget.max_message_bytes {
                return Err(SceneTreeError::MessageTooLarge {
                    bytes: frame.len(),
                    limit: budget.max_message_bytes,
                });
            }
            frames.push(frame);
        }
        Ok(frames)
    }

    /// Encodes the compact delta body without chunk framing.
    ///
    /// The compact body is the protocol version two body: it is what
    /// [`Self::encode_frames`] frames, what [`Self::validate`] measures, and what
    /// the bandwidth ledger prices. The compaction is record-local and
    /// deterministic, so one operation always contributes the same byte count
    /// wherever it sits in the body.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::Compression`] when the compaction layer rejects
    /// the raw body, plus every error [`Self::encode_body_v1`] can raise.
    pub fn encode_body(&self) -> Result<Vec<u8>, SceneTreeError> {
        let raw = self.encode_body_v1()?;
        compact_encode(BodySchema::SceneTree, &raw).map_err(SceneTreeError::Compression)
    }

    /// Encodes the version one flat delta body without chunk framing.
    ///
    /// This is the layout a version one peer expects. It is kept because the
    /// protocol still accepts version one frames on decode, and because the
    /// compaction layer is defined as a transformation of exactly this body.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::LengthOverflow`] when a count or payload length
    /// cannot be represented, [`SceneTreeError::Codec`] when the persistence
    /// override codec rejects a component payload, and
    /// [`SceneTreeError::AllocationFailed`] when the body cannot be allocated.
    pub fn encode_body_v1(&self) -> Result<Vec<u8>, SceneTreeError> {
        let mut body = Vec::new();
        body.try_reserve_exact(self.raw_body_capacity_hint())
            .map_err(|_| SceneTreeError::AllocationFailed)?;
        for count in [
            self.sections.tree_additions.len(),
            self.sections.tree_removals.len(),
            self.sections.instance_additions.len(),
            self.sections.instance_removals.len(),
            self.sections.component_updates.len(),
            self.sections.variant_updates.len(),
        ] {
            put_u16(
                &mut body,
                u16::try_from(count).map_err(|_| SceneTreeError::LengthOverflow)?,
            );
        }
        for key in &self.sections.tree_additions {
            body.push(SceneTreeOpTag::TreeAdd.as_u8());
            put_tree_key(&mut body, *key);
        }
        for key in &self.sections.tree_removals {
            body.push(SceneTreeOpTag::TreeRemove.as_u8());
            put_tree_key(&mut body, *key);
        }
        for addition in &self.sections.instance_additions {
            body.push(SceneTreeOpTag::InstanceAdd.as_u8());
            put_tree_key(&mut body, addition.tree);
            put_u64(&mut body, addition.local.0);
            put_variant(&mut body, addition.variant);
            put_components(&mut body, &addition.components)?;
        }
        for removal in &self.sections.instance_removals {
            body.push(SceneTreeOpTag::InstanceRemove.as_u8());
            put_tree_key(&mut body, removal.tree);
            put_u64(&mut body, removal.local.0);
        }
        for update in &self.sections.component_updates {
            body.push(SceneTreeOpTag::ComponentUpdate.as_u8());
            put_tree_key(&mut body, update.tree);
            put_u64(&mut body, update.local.0);
            put_components(&mut body, &update.components)?;
        }
        for update in &self.sections.variant_updates {
            body.push(SceneTreeOpTag::VariantUpdate.as_u8());
            put_tree_key(&mut body, update.tree);
            put_u64(&mut body, update.local.0);
            put_variant(&mut body, update.variant);
        }
        Ok(body)
    }

    /// Returns the exact byte length of the fixed-width portion of the body.
    fn raw_body_capacity_hint(&self) -> usize {
        BODY_SECTION_COUNT * 2
            + self.tree_count() * (TAG_BYTES + TREE_KEY_BYTES)
            + self.component_count() * COMPONENT_LEN_BYTES
            + self.variant_count() * VARIANT_FIXED_BYTES
            + self.instance_count() * (TAG_BYTES + TREE_KEY_BYTES + LOCAL_BYTES)
    }

    /// Decodes a compact delta body under the given header and budget.
    ///
    /// The compact body is expanded first and then validated by exactly the
    /// version one parser, so compaction cannot admit anything the flat body
    /// would reject.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::Compression`] when the compact body is damaged,
    /// not canonical, or over the decode budget, plus every error
    /// [`Self::decode_body_v1`] can raise.
    pub fn decode_body(
        body: &[u8],
        base: SceneTreeVersion,
        target: SceneTreeVersion,
        budget: &SceneTreeBudget,
    ) -> Result<Self, SceneTreeError> {
        let codec_budget = budget.codec_budget();
        let raw = compact_decode(BodySchema::SceneTree, body, &codec_budget)
            .map_err(SceneTreeError::Compression)?;
        Self::decode_body_v1(&raw, base, target, budget)
    }

    /// Decodes a version one flat delta body under the given header and budget.
    ///
    /// Every declared count and every op tag is checked before the corresponding
    /// bytes are read, and the decoded delta must satisfy the same budget the
    /// encoder enforces.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::UnexpectedEof`] for a truncated body, a budget
    /// error for an over-budget count or message, a canonicalisation error for a
    /// repeated or conflicting key, [`SceneTreeError::InvalidOpTag`] for a tag
    /// that does not belong to its section, and
    /// [`SceneTreeError::Codec`]/[`SceneTreeError::Scene`] when a component or
    /// variant value is rejected by the persistence contracts.
    pub fn decode_body_v1(
        body: &[u8],
        base: SceneTreeVersion,
        target: SceneTreeVersion,
        budget: &SceneTreeBudget,
    ) -> Result<Self, SceneTreeError> {
        let mut reader = ByteReader::new(body);
        let mut counts = [0_u16; BODY_SECTION_COUNT];
        for (index, count) in counts.iter_mut().enumerate() {
            *count = reader.u16()?;
            let (kind, limit) = if index < 2 {
                (SceneTreeBudgetKind::Trees, budget.max_trees)
            } else {
                (SceneTreeBudgetKind::Instances, budget.max_instances)
            };
            if usize::from(*count) > limit {
                return Err(SceneTreeError::BudgetExceeded {
                    kind,
                    limit,
                    requested: usize::from(*count),
                });
            }
        }
        let mut tree_additions = Vec::new();
        tree_additions
            .try_reserve_exact(usize::from(counts[0]))
            .map_err(|_| SceneTreeError::AllocationFailed)?;
        for _ in 0..counts[0] {
            read_tag(&mut reader, "tree_additions", SceneTreeOpTag::TreeAdd)?;
            tree_additions.push(read_tree_key(&mut reader)?);
        }
        let mut tree_removals = Vec::new();
        tree_removals
            .try_reserve_exact(usize::from(counts[1]))
            .map_err(|_| SceneTreeError::AllocationFailed)?;
        for _ in 0..counts[1] {
            read_tag(&mut reader, "tree_removals", SceneTreeOpTag::TreeRemove)?;
            tree_removals.push(read_tree_key(&mut reader)?);
        }
        let mut instance_additions = Vec::new();
        instance_additions
            .try_reserve_exact(usize::from(counts[2]))
            .map_err(|_| SceneTreeError::AllocationFailed)?;
        for _ in 0..counts[2] {
            read_tag(
                &mut reader,
                "instance_additions",
                SceneTreeOpTag::InstanceAdd,
            )?;
            let tree = read_tree_key(&mut reader)?;
            let local = LocalInstanceId(reader.u64()?);
            let variant = read_variant(&mut reader)?;
            let components = read_components(&mut reader)?;
            instance_additions.push(InstanceAddition {
                tree,
                local,
                components,
                variant,
            });
        }
        let mut instance_removals = Vec::new();
        instance_removals
            .try_reserve_exact(usize::from(counts[3]))
            .map_err(|_| SceneTreeError::AllocationFailed)?;
        for _ in 0..counts[3] {
            read_tag(
                &mut reader,
                "instance_removals",
                SceneTreeOpTag::InstanceRemove,
            )?;
            let tree = read_tree_key(&mut reader)?;
            let local = LocalInstanceId(reader.u64()?);
            instance_removals.push(InstanceRef::new(tree, local));
        }
        let mut component_updates = Vec::new();
        component_updates
            .try_reserve_exact(usize::from(counts[4]))
            .map_err(|_| SceneTreeError::AllocationFailed)?;
        for _ in 0..counts[4] {
            read_tag(
                &mut reader,
                "component_updates",
                SceneTreeOpTag::ComponentUpdate,
            )?;
            let tree = read_tree_key(&mut reader)?;
            let local = LocalInstanceId(reader.u64()?);
            let components = read_components(&mut reader)?;
            component_updates.push(ComponentUpdate {
                tree,
                local,
                components,
            });
        }
        let mut variant_updates = Vec::new();
        variant_updates
            .try_reserve_exact(usize::from(counts[5]))
            .map_err(|_| SceneTreeError::AllocationFailed)?;
        for _ in 0..counts[5] {
            read_tag(
                &mut reader,
                "variant_updates",
                SceneTreeOpTag::VariantUpdate,
            )?;
            let tree = read_tree_key(&mut reader)?;
            let local = LocalInstanceId(reader.u64()?);
            let variant = read_variant(&mut reader)?;
            variant_updates.push(VariantUpdate {
                tree,
                local,
                variant,
            });
        }
        reader.finish()?;
        let delta = Self::assemble(
            base,
            target,
            SceneTreeDeltaSections {
                tree_additions,
                tree_removals,
                instance_additions,
                instance_removals,
                component_updates,
                variant_updates,
            },
        )?;
        budget.check_counts(&delta)?;
        Ok(delta)
    }
}

/// One chunk of a canonical scene tree delta.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneTreeDeltaChunk {
    format: BodyFormat,
    base: SceneTreeVersion,
    target: SceneTreeVersion,
    index: u16,
    total: u16,
    body_bytes: usize,
    body_checksum: u32,
    payload: Vec<u8>,
}

impl SceneTreeDeltaChunk {
    /// Creates one chunk of a scene tree delta message.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::InvalidChunkCount`] or
    /// [`SceneTreeError::InvalidChunkIndex`] when the index/total pair is outside
    /// one message, and [`SceneTreeError::InvalidVersionSpan`] when the target
    /// does not follow the base.
    pub fn new(
        base: SceneTreeVersion,
        target: SceneTreeVersion,
        index: u16,
        total: u16,
        body_bytes: usize,
        body_checksum: u32,
        payload: Vec<u8>,
    ) -> Result<Self, SceneTreeError> {
        if total == 0 || total > MAX_SCENE_TREE_CHUNKS {
            return Err(SceneTreeError::InvalidChunkCount(total));
        }
        if index == 0 || index > total {
            return Err(SceneTreeError::InvalidChunkIndex { index, total });
        }
        if target <= base {
            return Err(SceneTreeError::InvalidVersionSpan { base, target });
        }
        Ok(Self {
            format: BodyFormat::Compact,
            base,
            target,
            index,
            total,
            body_bytes,
            body_checksum,
            payload,
        })
    }

    /// Returns this chunk relabelled with `format`.
    ///
    /// The format decides how a receiver reads the reassembled body. It
    /// travels in the frame's protocol version byte, so a chunk relabelled
    /// here must agree with the version its frame declares.
    #[must_use]
    pub fn with_format(mut self, format: BodyFormat) -> Self {
        self.format = format;
        self
    }

    /// Returns the body format this chunk carries.
    pub const fn format(&self) -> BodyFormat {
        self.format
    }

    /// Returns the generation this delta applies to.
    pub const fn base(&self) -> SceneTreeVersion {
        self.base
    }

    /// Returns the generation this delta produces.
    pub const fn target(&self) -> SceneTreeVersion {
        self.target
    }

    /// Returns the one-based chunk index.
    pub const fn index(&self) -> u16 {
        self.index
    }

    /// Returns how many chunks the whole message needs.
    pub const fn total(&self) -> u16 {
        self.total
    }

    /// Returns the declared length of the reassembled body.
    pub const fn body_bytes(&self) -> usize {
        self.body_bytes
    }

    /// Returns the checksum the reassembled body must match.
    pub const fn body_checksum(&self) -> u32 {
        self.body_checksum
    }

    /// Returns this chunk's payload bytes.
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }
}

/// A client request for a full scene tree snapshot.
///
/// The server answers with a snapshot delta whose base is
/// [`SceneTreeVersion::EMPTY`], which any client generation can apply.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SceneTreeResyncRequest {
    have: SceneTreeVersion,
}

impl SceneTreeResyncRequest {
    /// Creates a request stating the generation the client holds.
    pub const fn new(have: SceneTreeVersion) -> Self {
        Self { have }
    }

    /// Returns the generation the client holds.
    pub const fn have(&self) -> SceneTreeVersion {
        self.have
    }
}

/// One standalone scene tree frame.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SceneTreeFrame {
    /// One chunk of a scene tree delta.
    DeltaChunk(SceneTreeDeltaChunk),
    /// A request for a full scene tree snapshot.
    ResyncRequest(SceneTreeResyncRequest),
}

/// Encodes one scene tree frame.
///
/// The frame is self-describing: marker, protocol version, frame kind, delta
/// versions, chunk position, body length and checksum, and a trailer checksum
/// over the whole frame. A single flipped bit anywhere in the frame is detected.
///
/// # Errors
///
/// Returns a budget, span, or chunk-index error, and never returns a partial
/// frame.
pub fn encode_frame(
    frame: &SceneTreeFrame,
    budget: &SceneTreeBudget,
) -> Result<Vec<u8>, SceneTreeError> {
    let bytes = match frame {
        SceneTreeFrame::DeltaChunk(chunk) => delta_common::encode_chunk(
            &ENVELOPE,
            ChunkFrameHeader {
                version: chunk.format.version(),
                base: chunk.base.0,
                target: chunk.target.0,
                total: chunk.total,
                index: chunk.index,
                body_bytes: chunk.body_bytes,
                body_checksum: chunk.body_checksum,
                payload: &chunk.payload,
            },
            MAX_SCENE_TREE_CHUNKS,
        )?,
        SceneTreeFrame::ResyncRequest(request) => {
            delta_common::encode_resync(&ENVELOPE, request.have.0)?
        }
    };
    if bytes.len() > budget.max_message_bytes() {
        return Err(SceneTreeError::MessageTooLarge {
            bytes: bytes.len(),
            limit: budget.max_message_bytes(),
        });
    }
    Ok(bytes)
}

/// Decodes one scene tree frame under the given budget.
///
/// The byte budget, marker, version, kind, chunk position, and trailer checksum
/// are all validated before the payload is copied. A residency frame is rejected
/// here as [`SceneTreeError::InvalidMagic`], and vice versa.
///
/// # Errors
///
/// Returns an explicit error for every malformed input; a damaged frame is never
/// interpreted as an empty delta.
pub fn decode_frame(
    bytes: &[u8],
    budget: &SceneTreeBudget,
) -> Result<SceneTreeFrame, SceneTreeError> {
    match delta_common::decode_frame(
        &ENVELOPE,
        bytes,
        budget.max_message_bytes(),
        budget.chunk_ceiling(),
    )? {
        SharedFrame::Chunk(chunk) => {
            let format = BodyFormat::from_protocol_version(chunk.version)
                .ok_or(SceneTreeError::UnsupportedVersion(chunk.version))?;
            Ok(SceneTreeFrame::DeltaChunk(
                SceneTreeDeltaChunk::new(
                    SceneTreeVersion(chunk.base),
                    SceneTreeVersion(chunk.target),
                    chunk.index,
                    chunk.total,
                    chunk.body_bytes,
                    chunk.body_checksum,
                    chunk.payload,
                )
                .map(|chunk| chunk.with_format(format))?,
            ))
        }
        SharedFrame::Resync { have } => Ok(SceneTreeFrame::ResyncRequest(
            SceneTreeResyncRequest::new(SceneTreeVersion(have)),
        )),
    }
}

/// Result of feeding one chunk into a [`SceneTreeChunkAssembler`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SceneTreeAssembly {
    /// More chunks are required; `missing` lists the indexes still absent.
    NeedMore {
        /// Chunks held so far.
        received: usize,
        /// Chunks the message needs.
        total: u16,
        /// One-based indexes still missing, in ascending order.
        missing: Vec<u16>,
    },
    /// The chunk was already held byte-for-byte and was absorbed.
    Duplicate {
        /// Index of the duplicate chunk.
        index: u16,
    },
    /// Every chunk arrived and the delta decoded.
    Complete(SceneTreeDelta),
}

/// Reassembles a chunked scene tree delta.
///
/// The assembler accepts out-of-order chunks, absorbs byte-identical
/// duplicates, rejects a conflicting duplicate, and never yields a partial
/// delta: [`SceneTreeAssembly::Complete`] is returned only for a body whose
/// length and checksum match the chunk header. A gap keeps returning
/// [`SceneTreeAssembly::NeedMore`] with the missing indexes so the caller can
/// request retransmission.
#[derive(Clone, Debug)]
pub struct SceneTreeChunkAssembler {
    budget: SceneTreeBudget,
    buffer: ChunkBuffer,
}

impl SceneTreeChunkAssembler {
    /// Creates an assembler that enforces `budget` on the reassembled message.
    pub const fn new(budget: SceneTreeBudget) -> Self {
        Self {
            budget,
            buffer: ChunkBuffer::new(),
        }
    }

    /// Returns how many chunks are currently held.
    pub fn received(&self) -> usize {
        self.buffer.received()
    }

    /// Returns the one-based indexes still missing, in ascending order.
    pub fn missing(&self) -> Vec<u16> {
        self.buffer.missing()
    }

    /// Feeds one chunk.
    ///
    /// # Errors
    ///
    /// Returns [`SceneTreeError::ChunkHeaderMismatch`] when a chunk disagrees
    /// with the message header, [`SceneTreeError::ConflictingChunk`] when an
    /// index is repeated with different bytes, and
    /// [`SceneTreeError::BodyLengthMismatch`],
    /// [`SceneTreeError::BodyChecksumMismatch`], or a decode error when the
    /// reassembled body does not match what the header declared.
    pub fn push(
        &mut self,
        chunk: SceneTreeDeltaChunk,
    ) -> Result<SceneTreeAssembly, SceneTreeError> {
        let key = ChunkHeaderKey {
            version: chunk.format().version(),
            base: chunk.base.0,
            target: chunk.target.0,
            total: chunk.total,
            body_bytes: chunk.body_bytes,
            body_checksum: chunk.body_checksum,
        };
        let accepted = self.buffer.accept(
            key,
            chunk.index,
            chunk.payload(),
            self.budget.max_message_bytes(),
        )?;
        match accepted {
            ChunkAccept::NeedMore => Ok(SceneTreeAssembly::NeedMore {
                received: self.buffer.received(),
                total: key.total,
                missing: self.buffer.missing(),
            }),
            ChunkAccept::Duplicate { index } => Ok(SceneTreeAssembly::Duplicate { index }),
            ChunkAccept::Complete => {
                let body = self.buffer.assemble()?;
                let format = chunk.format();
                let delta = match format {
                    BodyFormat::Raw => SceneTreeDelta::decode_body_v1(
                        &body,
                        SceneTreeVersion(key.base),
                        SceneTreeVersion(key.target),
                        &self.budget,
                    ),
                    BodyFormat::Compact => SceneTreeDelta::decode_body(
                        &body,
                        SceneTreeVersion(key.base),
                        SceneTreeVersion(key.target),
                        &self.budget,
                    ),
                }?;
                self.buffer.reset();
                Ok(SceneTreeAssembly::Complete(delta))
            }
        }
    }
}

fn read_tag(
    reader: &mut ByteReader<'_>,
    section: &'static str,
    expected: SceneTreeOpTag,
) -> Result<(), SceneTreeError> {
    let tag = reader.u8()?;
    if tag != expected.as_u8() {
        return Err(SceneTreeError::InvalidOpTag { section, tag });
    }
    Ok(())
}

fn put_variant(bytes: &mut Vec<u8>, variant: InstanceVariantState) {
    match variant.persistent() {
        None => bytes.push(0),
        Some(persistent) => {
            bytes.push(1);
            put_u128(bytes, persistent.0);
        }
    }
    bytes.push(variant.tier());
}

fn read_variant(reader: &mut ByteReader<'_>) -> Result<InstanceVariantState, SceneTreeError> {
    let persistent = match reader.u8()? {
        0 => None,
        1 => Some(PersistentId(reader.u128()?)),
        other => return Err(SceneTreeError::UnsupportedKind(other)),
    };
    let tier = reader.u8()?;
    InstanceVariantState::new(persistent, tier)
}

fn put_components(bytes: &mut Vec<u8>, components: &OverrideDelta) -> Result<(), SceneTreeError> {
    let encoded = encode_delta(components).map_err(SceneTreeError::Codec)?;
    put_u32(
        bytes,
        u32::try_from(encoded.len()).map_err(|_| SceneTreeError::LengthOverflow)?,
    );
    bytes.extend_from_slice(&encoded);
    Ok(())
}

fn read_components(reader: &mut ByteReader<'_>) -> Result<OverrideDelta, SceneTreeError> {
    let len = usize::try_from(reader.u32()?).map_err(|_| SceneTreeError::LengthOverflow)?;
    let bytes = reader.take(len)?;
    let components = decode_delta(bytes).map_err(SceneTreeError::Codec)?;
    validate_components(&components)?;
    Ok(components)
}

fn check_tree_strict_order(trees: &[SceneTreeKey]) -> Result<(), SceneTreeError> {
    for pair in trees.windows(2) {
        match pair[0].cmp(&pair[1]) {
            core::cmp::Ordering::Less => {}
            core::cmp::Ordering::Equal => {
                return Err(SceneTreeError::DuplicateKey(SceneTreeListKey::Tree(
                    pair[0],
                )));
            }
            core::cmp::Ordering::Greater => {
                return Err(SceneTreeError::NotCanonical(SceneTreeListKey::Tree(
                    pair[1],
                )));
            }
        }
    }
    Ok(())
}

fn check_instance_strict_order<T>(
    items: &[T],
    key: impl Fn(&T) -> InstanceRef,
) -> Result<(), SceneTreeError> {
    for pair in items.windows(2) {
        let left = key(&pair[0]);
        let right = key(&pair[1]);
        match left.cmp(&right) {
            core::cmp::Ordering::Less => {}
            core::cmp::Ordering::Equal => {
                return Err(SceneTreeError::DuplicateKey(left.list_key()));
            }
            core::cmp::Ordering::Greater => {
                return Err(SceneTreeError::NotCanonical(right.list_key()));
            }
        }
    }
    Ok(())
}

fn check_local_order(
    tree: SceneTreeKey,
    instances: &[InstanceState],
) -> Result<(), SceneTreeError> {
    for pair in instances.windows(2) {
        match pair[0].local.cmp(&pair[1].local) {
            core::cmp::Ordering::Less => {}
            core::cmp::Ordering::Equal => {
                return Err(SceneTreeError::DuplicateKey(SceneTreeListKey::Instance {
                    tree,
                    local: pair[0].local,
                }));
            }
            core::cmp::Ordering::Greater => {
                return Err(SceneTreeError::NotCanonical(SceneTreeListKey::Instance {
                    tree,
                    local: pair[1].local,
                }));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../text/unit/scene_tree_delta_tests.rs"]
mod scene_tree_delta_tests;
