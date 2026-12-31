//! Canonical, idempotent residency-delta replication for the world network seam.
//!
//! The server owns a *resident set*: the sectors it keeps streamed, the scene
//! trees registered in those sectors, the entity-to-instance bindings of every
//! tree, and the instance variant each tree currently renders. This module
//! replicates that set as an incremental, canonically ordered delta that a
//! client applies to its own copy.
//!
//! Three properties drive the design:
//!
//! * **Canonical order.** Every list is strictly ascending by key — sectors by
//!   `(level, x, y, z)`, trees by `(template, id)` — and a repeated key is
//!   rejected. Two equal resident sets therefore always encode to identical
//!   bytes, and a non-canonical delta is a decode error rather than a
//!   different-but-equal message.
//! * **Explicit versions.** The delta header carries `base_version` and
//!   `target_version`. [`ResidencyState::apply`] never guesses: a client that
//!   is behind, ahead, or straddling the delta's span gets an explicit
//!   [`ResidencyApplyOutcome`] instead of a silent mis-application, and the
//!   "behind" and "cross generation" cases ask for a full snapshot.
//! * **Idempotence.** Replaying the exact delta is a no-op
//!   ([`ResidencyApplyOutcome::AlreadyCurrent`]), every delta op is an absolute
//!   assignment rather than a relative increment, and duplicate chunks are
//!   absorbed. A full snapshot is a delta from [`ResidencyVersion::EMPTY`], so
//!   there is exactly one copy path.
//!
//! The delta body is a canonical flat layout: six `u16` section counts followed
//! by the records of each section. [`ResidencyDelta::encode_body_v1`] produces
//! that layout and [`ResidencyDelta::decode_body_v1`] parses it. On the wire the
//! body travels in the compacted form defined by [`crate::delta_codec`] (a
//! one-byte-prefix integer code plus per-record control bytes), which reproduces
//! the flat layout byte for byte on decode and is what
//! [`ResidencyDelta::encode_body`] and [`ResidencyDelta::decode_body`] use. The
//! frame's protocol version byte selects the form: `2` is compacted, `1` is the
//! legacy flat body, which stays readable so an old sender's frames still
//! decode.
//!
//! Every length, count, and index is validated before the corresponding bytes
//! are read, budgets fail closed without publishing a partial message, and no
//! path panics on malformed input.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use prism_world_persist::{
    checksum32, decode_delta, encode_delta, CodecError, EntityBinding, InstanceVariant,
    LocalInstanceId, OverrideDelta, PersistentId, SceneSegmentError, SceneTreeKey,
};

use crate::delta_codec::{
    compact_decode, compact_encode, BodyFormat, BodySchema, CodecBudget, DeltaCodecError,
};
use crate::delta_common::{
    self, put_tree_key, put_u128, put_u16, put_u32, put_u64, read_tree_key, ByteReader,
    ChunkAccept, ChunkBuffer, ChunkFrameHeader, ChunkHeaderKey, DeltaFrameError, Envelope,
    GateDecision, ResyncReason, SharedFrame,
};
use crate::SectorId;

/// Version of the residency wire protocol implemented by this module.
///
/// Version two carries the compact delta body of [`crate::delta_codec`]. Version
/// one carried the flat fixed-width body and is still accepted on decode, so a
/// version-one peer keeps working against a version-two sender; see
/// [`ResidencyDelta::encode_body_v1`] and [`ResidencyDelta::decode_body_v1`].
pub const RESIDENCY_PROTOCOL_VERSION: u8 = 2;

/// Older residency protocol versions this module still decodes.
pub const RESIDENCY_LEGACY_PROTOCOL_VERSIONS: &[u8] = &[1];

/// Maximum number of chunks one delta message may be split into.
pub const MAX_RESIDENCY_CHUNKS: u16 = 64;

/// Four-byte marker of a standalone residency frame.
const MAGIC: [u8; 4] = *b"PWR1";
/// Frame kind: one chunk of a residency delta.
const KIND_DELTA_CHUNK: u8 = 1;
/// Frame kind: a client request for a full residency snapshot.
const KIND_RESYNC_REQUEST: u8 = 2;
/// Fixed overhead of one delta chunk frame.
const DELTA_FRAME_OVERHEAD: usize = delta_common::CHUNK_FRAME_OVERHEAD;
/// The residency namespace of the shared chunk framing.
const ENVELOPE: Envelope = Envelope {
    magic: MAGIC,
    version: RESIDENCY_PROTOCOL_VERSION,
    legacy_versions: RESIDENCY_LEGACY_PROTOCOL_VERSIONS,
    chunk_kind: KIND_DELTA_CHUNK,
    resync_kind: KIND_RESYNC_REQUEST,
};
/// Encoded bytes of one sector key.
const SECTOR_BYTES: usize = 25;
/// Encoded bytes of one tree key.
const TREE_BYTES: usize = delta_common::TREE_KEY_BYTES;
/// Encoded bytes of one entity binding.
const BINDING_BYTES: usize = 16;
/// Number of `u16` counts at the front of a delta body.
const BODY_SECTION_COUNT: usize = 6;

/// A replication generation of the server's resident set.
///
/// Versions start at one. [`Self::EMPTY`] is reserved for "no residency yet" and
/// doubles as the `base_version` of a full snapshot, so a snapshot and an
/// incremental delta share one code path.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ResidencyVersion(pub u64);

impl ResidencyVersion {
    /// The version of an empty resident set and of a full snapshot's base.
    pub const EMPTY: Self = Self(0);

    /// Returns the raw generation counter.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns whether this is the empty version.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// One of the five fail-closed residency budgets.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidencyBudgetKind {
    /// Bytes of one reassembled delta message.
    MessageBytes,
    /// Sector additions plus sector removals.
    Sectors,
    /// Tree registrations plus tree removals.
    Trees,
    /// Entity bindings carried by rebinding entries.
    Bindings,
    /// Tree variant updates, including variant clears.
    Variants,
}

impl ResidencyBudgetKind {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MessageBytes => "message_bytes",
            Self::Sectors => "sectors",
            Self::Trees => "trees",
            Self::Bindings => "bindings",
            Self::Variants => "variants",
        }
    }
}

/// Fail-closed limits applied while encoding, decoding, and reassembling deltas.
///
/// Limits are checked against declared counts *before* any payload byte is
/// read, and an over-budget delta produces an error instead of a truncated or
/// partially applied message.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResidencyBudget {
    max_message_bytes: usize,
    max_sectors: usize,
    max_trees: usize,
    max_bindings: usize,
    max_variants: usize,
}

impl ResidencyBudget {
    /// Creates a budget. Callers must keep every limit non-zero; [`Self::validate`]
    /// rejects a zero limit rather than treating it as "unlimited".
    pub const fn new(
        max_message_bytes: usize,
        max_sectors: usize,
        max_trees: usize,
        max_bindings: usize,
        max_variants: usize,
    ) -> Self {
        Self {
            max_message_bytes,
            max_sectors,
            max_trees,
            max_bindings,
            max_variants,
        }
    }

    /// The default replication budget: 64 KiB, 512 sectors, 1024 trees,
    /// 8192 bindings, and 1024 variants per message.
    pub const DEFAULT: Self = Self::new(64 * 1024, 512, 1024, 8192, 1024);

    /// The structural ceiling used by the transport carrier.
    ///
    /// The wire codec keeps a residency frame structurally valid without
    /// imposing a replication policy; policy limits are enforced by
    /// [`ResidencyChunkAssembler`] and [`ResidencyDelta::validate`].
    pub const TRANSPORT_CEILING: Self = Self::new(
        crate::wire::MAX_TRANSPORT_PAYLOAD,
        u16::MAX as usize,
        u16::MAX as usize,
        u16::MAX as usize,
        u16::MAX as usize,
    );

    /// Returns the maximum reassembled message size in bytes.
    pub const fn max_message_bytes(&self) -> usize {
        self.max_message_bytes
    }

    /// Returns the sector budget.
    pub const fn max_sectors(&self) -> usize {
        self.max_sectors
    }

    /// Returns the tree budget.
    pub const fn max_trees(&self) -> usize {
        self.max_trees
    }

    /// Returns the binding budget.
    pub const fn max_bindings(&self) -> usize {
        self.max_bindings
    }

    /// Returns the variant budget.
    pub const fn max_variants(&self) -> usize {
        self.max_variants
    }

    /// Rejects an unusable budget.
    ///
    /// # Errors
    ///
    /// Returns [`ResidencyError::EmptyBudget`] when a limit is zero and
    /// [`ResidencyError::MessageTooSmall`] when the byte limit cannot hold a
    /// single chunk frame carrying one payload byte.
    pub fn validate(&self) -> Result<(), ResidencyError> {
        let limits = [
            (ResidencyBudgetKind::MessageBytes, self.max_message_bytes),
            (ResidencyBudgetKind::Sectors, self.max_sectors),
            (ResidencyBudgetKind::Trees, self.max_trees),
            (ResidencyBudgetKind::Bindings, self.max_bindings),
            (ResidencyBudgetKind::Variants, self.max_variants),
        ];
        for (kind, limit) in limits {
            if limit == 0 {
                return Err(ResidencyError::EmptyBudget(kind));
            }
        }
        if self.max_message_bytes <= DELTA_FRAME_OVERHEAD {
            return Err(ResidencyError::MessageTooSmall {
                limit: self.max_message_bytes,
                minimum: DELTA_FRAME_OVERHEAD + 1,
            });
        }
        Ok(())
    }

    /// Derives the compaction decode budget this budget implies.
    ///
    /// The three dimensions follow the four count limits and the message byte
    /// limit one for one, so a body that fits this budget can never exceed the
    /// compaction budget, and a body that exceeds it is rejected before any
    /// allocation.
    pub fn codec_budget(&self) -> CodecBudget {
        let entries = self
            .max_sectors
            .saturating_mul(2)
            .saturating_add(self.max_trees.saturating_mul(2))
            .saturating_add(self.max_bindings)
            .saturating_add(self.max_variants);
        let bytes = self.max_message_bytes;
        let work = bytes
            .saturating_mul(2)
            .saturating_add(entries.saturating_mul(2));
        CodecBudget::new(work, bytes, entries)
    }

    /// Returns the largest chunk payload that still fits one frame.
    fn chunk_payload_capacity(&self) -> Result<usize, ResidencyError> {
        self.validate()?;
        Ok(self.max_message_bytes - DELTA_FRAME_OVERHEAD)
    }

    fn check_counts(&self, delta: &ResidencyDelta) -> Result<(), ResidencyError> {
        let checks = [
            (
                ResidencyBudgetKind::Sectors,
                self.max_sectors,
                delta.sector_count(),
            ),
            (
                ResidencyBudgetKind::Trees,
                self.max_trees,
                delta.tree_count(),
            ),
            (
                ResidencyBudgetKind::Bindings,
                self.max_bindings,
                delta.binding_count(),
            ),
            (
                ResidencyBudgetKind::Variants,
                self.max_variants,
                delta.variant_count(),
            ),
        ];
        for (kind, limit, requested) in checks {
            if requested > limit {
                return Err(ResidencyError::BudgetExceeded {
                    kind,
                    limit,
                    requested,
                });
            }
        }
        Ok(())
    }
}

impl Default for ResidencyBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A key that appears in a canonical residency list.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidencyKey {
    /// A resident sector key.
    Sector(SectorId),
    /// A registered scene tree key.
    Tree(SceneTreeKey),
}

/// Failures raised by the residency delta codec, budgets, and application.
///
/// Every variant is explicit: malformed input is never reported as an empty
/// delta, and a version mismatch is never reported as success.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ResidencyError {
    /// The input ended before the requested field.
    UnexpectedEof,
    /// The four-byte residency marker is wrong.
    InvalidMagic([u8; 4]),
    /// The residency protocol version is not supported.
    UnsupportedVersion(u8),
    /// The frame kind is not supported.
    UnsupportedKind(u8),
    /// A declared length does not match the available bytes.
    InvalidLength,
    /// A length cannot be represented on this platform.
    LengthOverflow,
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
        /// Smallest usable byte limit.
        minimum: usize,
    },
    /// A budget limit is zero.
    EmptyBudget(ResidencyBudgetKind),
    /// A declared count exceeds its budget.
    BudgetExceeded {
        /// Budget that was exceeded.
        kind: ResidencyBudgetKind,
        /// Configured limit.
        limit: usize,
        /// Count declared by the delta or requested by the caller.
        requested: usize,
    },
    /// The declared target does not follow the declared base.
    InvalidVersionSpan {
        /// Declared base version.
        base: ResidencyVersion,
        /// Declared target version.
        target: ResidencyVersion,
    },
    /// A chunk count outside `1..=`[`MAX_RESIDENCY_CHUNKS`].
    InvalidChunkCount(u16),
    /// A chunk index outside `1..=total`.
    InvalidChunkIndex {
        /// Declared chunk index.
        index: u16,
        /// Declared chunk total.
        total: u16,
    },
    /// The chunk trailer checksum does not match the chunk bytes.
    ChunkChecksumMismatch {
        /// Checksum stored in the frame.
        expected: u32,
        /// Checksum computed over the received bytes.
        actual: u32,
    },
    /// Two chunks of one delta disagree about the delta header.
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
    /// A canonical list repeats a key.
    DuplicateKey(ResidencyKey),
    /// A canonical list is not strictly ascending.
    NotCanonical(ResidencyKey),
    /// A key appears in two mutually exclusive lists.
    ConflictingKey(ResidencyKey),
    /// A sector removal names a sector the receiver does not hold.
    RemoveUnknownSector(SectorId),
    /// A sector addition names a sector the receiver already holds.
    AddResidentSector(SectorId),
    /// A tree removal names a tree the receiver does not hold.
    RemoveUnknownTree(SceneTreeKey),
    /// A tree registration names a tree the receiver already holds.
    AddRegisteredTree(SceneTreeKey),
    /// A rebinding or variant update names an unregistered tree.
    UnknownTree(SceneTreeKey),
    /// The scene residency contract rejected a variant.
    Scene(SceneSegmentError),
    /// The persistence override codec rejected a variant payload.
    Codec(CodecError),
    /// The compaction layer rejected a delta body.
    Compression(DeltaCodecError),
    /// An allocation failed before any bytes were published.
    AllocationFailed,
}

/// One registered scene tree of a resident set.
///
/// `bindings` is canonical: strictly ascending by packed entity id with each
/// entity bound to at most one local instance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResidentTree {
    key: SceneTreeKey,
    variant: Option<InstanceVariant>,
    bindings: Vec<EntityBinding>,
}

impl ResidentTree {
    /// Creates a resident tree from its registration state.
    ///
    /// # Errors
    ///
    /// Returns [`ResidencyError::DuplicateKey`] when two bindings name the same
    /// entity.
    pub fn new(
        key: SceneTreeKey,
        variant: Option<InstanceVariant>,
        bindings: Vec<EntityBinding>,
    ) -> Result<Self, ResidencyError> {
        let mut canonical = bindings;
        canonical.sort_unstable_by_key(|binding| binding.entity);
        for pair in canonical.windows(2) {
            if pair[0].entity == pair[1].entity {
                return Err(ResidencyError::DuplicateKey(ResidencyKey::Tree(key)));
            }
        }
        Ok(Self {
            key,
            variant,
            bindings: canonical,
        })
    }

    /// Returns the tree identity.
    pub const fn key(&self) -> SceneTreeKey {
        self.key
    }

    /// Returns the current variant state, when the tree carries one.
    pub fn variant(&self) -> Option<&InstanceVariant> {
        self.variant.as_ref()
    }

    /// Returns the entity bindings in canonical entity order.
    pub fn bindings(&self) -> &[EntityBinding] {
        &self.bindings
    }
}

/// The complete resident set of one replication generation.
///
/// The state is canonical by construction: sectors iterate in `(level, x, y, z)`
/// order and trees in `(template, id)` order.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ResidencyState {
    version: ResidencyVersion,
    sectors: BTreeSet<SectorId>,
    trees: BTreeMap<SceneTreeKey, ResidentTree>,
}

impl ResidencyState {
    /// Creates an empty resident set at the given version.
    pub const fn empty(version: ResidencyVersion) -> Self {
        Self {
            version,
            sectors: BTreeSet::new(),
            trees: BTreeMap::new(),
        }
    }

    /// Creates a resident set from canonical inputs.
    ///
    /// # Errors
    ///
    /// Returns [`ResidencyError::DuplicateKey`] for a repeated key and
    /// [`ResidencyError::NotCanonical`] when the input is not strictly
    /// ascending by key.
    pub fn new(
        version: ResidencyVersion,
        mut sectors: Vec<SectorId>,
        mut trees: Vec<ResidentTree>,
    ) -> Result<Self, ResidencyError> {
        check_sector_order(sectors.as_slice())?;
        check_tree_order(
            trees
                .iter()
                .map(ResidentTree::key)
                .collect::<Vec<_>>()
                .as_slice(),
        )?;
        sectors.sort_unstable();
        trees.sort_unstable_by_key(ResidentTree::key);
        let mut sector_set = BTreeSet::new();
        for sector in sectors {
            sector_set.insert(sector);
        }
        let mut tree_map = BTreeMap::new();
        for tree in trees {
            tree_map.insert(tree.key, tree);
        }
        Ok(Self {
            version,
            sectors: sector_set,
            trees: tree_map,
        })
    }

    /// Returns the generation this state represents.
    pub const fn version(&self) -> ResidencyVersion {
        self.version
    }

    /// Returns the resident sectors in canonical key order.
    pub fn sectors(&self) -> impl Iterator<Item = SectorId> + '_ {
        self.sectors.iter().copied()
    }

    /// Returns the registered trees in canonical key order.
    pub fn trees(&self) -> impl Iterator<Item = &ResidentTree> + '_ {
        self.trees.values()
    }

    /// Returns how many sectors are resident.
    pub fn sector_count(&self) -> usize {
        self.sectors.len()
    }

    /// Returns how many trees are registered.
    pub fn tree_count(&self) -> usize {
        self.trees.len()
    }

    /// Returns how many entity bindings the whole set carries.
    pub fn binding_count(&self) -> usize {
        self.trees
            .values()
            .map(|tree| tree.bindings.len())
            .sum::<usize>()
    }

    /// Returns whether `sector` is resident.
    pub fn contains_sector(&self, sector: SectorId) -> bool {
        self.sectors.contains(&sector)
    }

    /// Returns the registration state of one tree.
    pub fn tree(&self, key: SceneTreeKey) -> Option<&ResidentTree> {
        self.trees.get(&key)
    }

    /// Decides whether a delta can be applied to this state.
    ///
    /// The gate distinguishes every outcome the caller must be able to act on:
    /// apply, replay, stale, and "obtain a full snapshot".
    pub fn gate(&self, delta: &ResidencyDelta) -> ResidencyGate {
        match delta_common::gate_decision(self.version.0, delta.base().0, delta.target().0) {
            GateDecision::Apply => ResidencyGate::Apply,
            GateDecision::AlreadyCurrent => ResidencyGate::AlreadyCurrent,
            GateDecision::Stale => ResidencyGate::Stale,
            GateDecision::RequiresFullResync(ResyncReason::BehindBase) => {
                ResidencyGate::RequiresFullResync(ResyncCause::BehindBase)
            }
            GateDecision::RequiresFullResync(ResyncReason::CrossGeneration) => {
                ResidencyGate::RequiresFullResync(ResyncCause::CrossGeneration)
            }
        }
    }

    /// Applies one validated delta atomically.
    ///
    /// The state is mutated only when every check and every op succeeds, so a
    /// rejected delta leaves the receiver byte-identical to its previous state.
    ///
    /// # Errors
    ///
    /// Returns a structural error when the delta contradicts this state: an
    /// unknown removal, a repeated addition, or a binding/variant op that names
    /// an unregistered tree.
    pub fn apply(
        &mut self,
        delta: &ResidencyDelta,
    ) -> Result<ResidencyApplyOutcome, ResidencyError> {
        match self.gate(delta) {
            ResidencyGate::Apply => {}
            ResidencyGate::AlreadyCurrent => {
                return Ok(ResidencyApplyOutcome::AlreadyCurrent {
                    version: self.version,
                });
            }
            ResidencyGate::Stale => {
                return Ok(ResidencyApplyOutcome::Stale {
                    current: self.version,
                    target: delta.target(),
                });
            }
            ResidencyGate::RequiresFullResync(cause) => {
                return Ok(ResidencyApplyOutcome::ResyncRequired {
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
            next.sectors.clear();
            next.trees.clear();
        }
        for sector in delta.sector_removals().iter().copied() {
            if !next.sectors.remove(&sector) {
                return Err(ResidencyError::RemoveUnknownSector(sector));
            }
        }
        for sector in delta.sector_additions().iter().copied() {
            if !next.sectors.insert(sector) {
                return Err(ResidencyError::AddResidentSector(sector));
            }
        }
        for key in delta.tree_removals().iter().copied() {
            if next.trees.remove(&key).is_none() {
                return Err(ResidencyError::RemoveUnknownTree(key));
            }
        }
        for key in delta.tree_registrations().iter().copied() {
            let tree = ResidentTree::new(key, None, Vec::new())?;
            if next.trees.insert(key, tree).is_some() {
                return Err(ResidencyError::AddRegisteredTree(key));
            }
        }
        for rebinding in delta.tree_rebindings() {
            let tree = next
                .trees
                .get_mut(&rebinding.key())
                .ok_or(ResidencyError::UnknownTree(rebinding.key()))?;
            tree.bindings = rebinding.bindings().to_vec();
        }
        for update in delta.variant_updates() {
            let tree = next
                .trees
                .get_mut(&update.key())
                .ok_or(ResidencyError::UnknownTree(update.key()))?;
            tree.variant = update.variant().cloned();
        }
        next.version = delta.target();
        let changed = delta.op_count();
        *self = next;
        Ok(ResidencyApplyOutcome::Applied {
            from,
            to: delta.target(),
            changed,
        })
    }
}

/// Result of gating one delta against a receiver's current generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidencyGate {
    /// The receiver sits exactly on the delta's base; apply it.
    Apply,
    /// The receiver already sits on the delta's target; the delta is a replay.
    AlreadyCurrent,
    /// The receiver is ahead of the delta; the delta must be dropped.
    Stale,
    /// The receiver cannot use this delta and must request a full snapshot.
    RequiresFullResync(ResyncCause),
}

/// Why an incremental delta cannot be applied.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResyncCause {
    /// The receiver's generation predates the delta's base.
    BehindBase,
    /// The receiver's generation falls strictly inside `(base, target)`.
    CrossGeneration,
}

/// Outcome of applying one delta to a [`ResidencyState`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidencyApplyOutcome {
    /// The state advanced from `from` to `to` after applying `changed` ops.
    Applied {
        /// Generation the receiver held before the delta.
        from: ResidencyVersion,
        /// Generation the receiver holds after the delta.
        to: ResidencyVersion,
        /// Number of delta ops applied.
        changed: usize,
    },
    /// The delta was already applied; the state was not touched.
    AlreadyCurrent {
        /// Generation the receiver holds.
        version: ResidencyVersion,
    },
    /// The delta predates the receiver's generation; the state was not touched.
    Stale {
        /// Generation the receiver holds.
        current: ResidencyVersion,
        /// Target generation of the dropped delta.
        target: ResidencyVersion,
    },
    /// The receiver is missing a generation and needs a full snapshot.
    ResyncRequired {
        /// Generation the receiver holds.
        current: ResidencyVersion,
        /// Base generation of the unusable delta.
        base: ResidencyVersion,
        /// Target generation of the unusable delta.
        target: ResidencyVersion,
        /// Why the delta cannot be applied.
        cause: ResyncCause,
    },
}

/// A tree's full binding set, replacing whatever the receiver held.
///
/// Replacement (rather than an add/remove pair) is what makes a rebinding
/// idempotent: replaying it converges on the same set regardless of order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TreeRebinding {
    key: SceneTreeKey,
    bindings: Vec<EntityBinding>,
}

impl TreeRebinding {
    /// Creates one binding replacement.
    ///
    /// # Errors
    ///
    /// Returns [`ResidencyError::DuplicateKey`] when two bindings name the same
    /// entity.
    pub fn new(key: SceneTreeKey, bindings: Vec<EntityBinding>) -> Result<Self, ResidencyError> {
        let mut canonical = bindings;
        canonical.sort_unstable_by_key(|binding| binding.entity);
        for pair in canonical.windows(2) {
            if pair[0].entity == pair[1].entity {
                return Err(ResidencyError::DuplicateKey(ResidencyKey::Tree(key)));
            }
        }
        Ok(Self {
            key,
            bindings: canonical,
        })
    }

    /// Returns the rebound tree.
    pub const fn key(&self) -> SceneTreeKey {
        self.key
    }

    /// Returns the replacement bindings in canonical entity order.
    pub fn bindings(&self) -> &[EntityBinding] {
        &self.bindings
    }
}

/// A tree's variant assignment, or an explicit clear.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TreeVariantUpdate {
    key: SceneTreeKey,
    variant: Option<InstanceVariant>,
}

impl TreeVariantUpdate {
    /// Creates a variant assignment or clear for one tree.
    pub const fn new(key: SceneTreeKey, variant: Option<InstanceVariant>) -> Self {
        Self { key, variant }
    }

    /// Returns the updated tree.
    pub const fn key(&self) -> SceneTreeKey {
        self.key
    }

    /// Returns the new variant state; `None` clears the tree's variant.
    pub fn variant(&self) -> Option<&InstanceVariant> {
        self.variant.as_ref()
    }
}

/// The six canonical sections of a residency delta body.
///
/// The sections are grouped into one value so a constructor call stays readable
/// and matches the body layout, whose header declares exactly these six counts
/// in this order. Every section is a list, and each list must be strictly
/// ascending by its key; [`ResidencyDelta::new`] enforces that.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ResidencyDeltaSections {
    /// Added sectors, strictly ascending by `(level, x, y, z)`.
    pub sector_additions: Vec<SectorId>,
    /// Removed sectors, strictly ascending by `(level, x, y, z)`.
    pub sector_removals: Vec<SectorId>,
    /// Registered trees, strictly ascending by `(template, id)`.
    pub tree_registrations: Vec<SceneTreeKey>,
    /// Removed trees, strictly ascending by `(template, id)`.
    pub tree_removals: Vec<SceneTreeKey>,
    /// Binding replacements, strictly ascending by `(template, id)`.
    pub tree_rebindings: Vec<TreeRebinding>,
    /// Variant assignments and clears, strictly ascending by `(template, id)`.
    pub variant_updates: Vec<TreeVariantUpdate>,
}

/// A canonical, versioned residency delta.
///
/// Construct with [`ResidencyDelta::new`] (canonical inputs), derive with
/// [`ResidencyDelta::between`] (server-side diff), or decode with
/// [`ResidencyDelta::decode_body`]. All three paths reject non-canonical
/// ordering and repeated keys.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResidencyDelta {
    base: ResidencyVersion,
    target: ResidencyVersion,
    sections: ResidencyDeltaSections,
}

impl ResidencyDelta {
    /// Creates a delta from canonical inputs.
    ///
    /// # Errors
    ///
    /// Returns [`ResidencyError::InvalidVersionSpan`] when `target` does not
    /// follow `base`, [`ResidencyError::DuplicateKey`] or
    /// [`ResidencyError::NotCanonical`] for non-canonical lists, and
    /// [`ResidencyError::ConflictingKey`] when a key appears in two mutually
    /// exclusive lists.
    pub fn new(
        base: ResidencyVersion,
        target: ResidencyVersion,
        sections: ResidencyDeltaSections,
    ) -> Result<Self, ResidencyError> {
        if target <= base {
            return Err(ResidencyError::InvalidVersionSpan { base, target });
        }
        check_sector_order(sections.sector_additions.as_slice())?;
        check_sector_order(sections.sector_removals.as_slice())?;
        check_tree_order(sections.tree_registrations.as_slice())?;
        check_tree_order(sections.tree_removals.as_slice())?;
        check_tree_order(
            sections
                .tree_rebindings
                .iter()
                .map(TreeRebinding::key)
                .collect::<Vec<_>>()
                .as_slice(),
        )?;
        check_tree_order(
            sections
                .variant_updates
                .iter()
                .map(TreeVariantUpdate::key)
                .collect::<Vec<_>>()
                .as_slice(),
        )?;
        for sector in sections.sector_additions.as_slice() {
            if sections.sector_removals.binary_search(sector).is_ok() {
                return Err(ResidencyError::ConflictingKey(ResidencyKey::Sector(
                    *sector,
                )));
            }
        }
        for key in sections.tree_registrations.as_slice() {
            if sections.tree_removals.binary_search(key).is_ok() {
                return Err(ResidencyError::ConflictingKey(ResidencyKey::Tree(*key)));
            }
        }
        Ok(Self {
            base,
            target,
            sections,
        })
    }

    /// Returns the delta sections in canonical order.
    pub fn sections(&self) -> &ResidencyDeltaSections {
        &self.sections
    }

    /// Derives the delta that turns `from` into `to`.
    ///
    /// The result is canonical and minimal per category: a tree whose bindings
    /// differ produces exactly one replacement entry, and a tree whose variant
    /// differs produces exactly one variant entry (including a clear).
    ///
    /// # Errors
    ///
    /// Returns [`ResidencyError::InvalidVersionSpan`] when `to` does not carry a
    /// newer generation than `from`.
    pub fn between(from: &ResidencyState, to: &ResidencyState) -> Result<Self, ResidencyError> {
        if to.version() <= from.version() {
            return Err(ResidencyError::InvalidVersionSpan {
                base: from.version(),
                target: to.version(),
            });
        }
        let sector_removals = from
            .sectors
            .difference(&to.sectors)
            .copied()
            .collect::<Vec<_>>();
        let sector_additions = to
            .sectors
            .difference(&from.sectors)
            .copied()
            .collect::<Vec<_>>();
        let mut tree_registrations = Vec::new();
        let mut tree_removals = Vec::new();
        let mut tree_rebindings = Vec::new();
        let mut variant_updates = Vec::new();
        for (key, tree) in &to.trees {
            match from.trees.get(key) {
                Some(previous) => {
                    if previous.bindings != tree.bindings {
                        tree_rebindings.push(TreeRebinding {
                            key: *key,
                            bindings: tree.bindings.clone(),
                        });
                    }
                    if previous.variant != tree.variant {
                        variant_updates.push(TreeVariantUpdate {
                            key: *key,
                            variant: tree.variant.clone(),
                        });
                    }
                }
                None => {
                    tree_registrations.push(*key);
                    if !tree.bindings.is_empty() {
                        tree_rebindings.push(TreeRebinding {
                            key: *key,
                            bindings: tree.bindings.clone(),
                        });
                    }
                    if tree.variant.is_some() {
                        variant_updates.push(TreeVariantUpdate {
                            key: *key,
                            variant: tree.variant.clone(),
                        });
                    }
                }
            }
        }
        for key in from.trees.keys() {
            if !to.trees.contains_key(key) {
                tree_removals.push(*key);
            }
        }
        Self::new(
            from.version(),
            to.version(),
            ResidencyDeltaSections {
                sector_additions,
                sector_removals,
                tree_registrations,
                tree_removals,
                tree_rebindings,
                variant_updates,
            },
        )
    }

    /// Returns the generation this delta applies to.
    pub const fn base(&self) -> ResidencyVersion {
        self.base
    }

    /// Returns the generation this delta produces.
    pub const fn target(&self) -> ResidencyVersion {
        self.target
    }

    /// Returns whether this delta is a full snapshot (`base` is empty).
    ///
    /// A full snapshot is an absolute statement of the resident set, which is
    /// why applying it first clears the receiver.
    pub const fn is_full_snapshot(&self) -> bool {
        self.base.0 == ResidencyVersion::EMPTY.0
    }

    /// Returns the added sectors in canonical order.
    pub fn sector_additions(&self) -> &[SectorId] {
        &self.sections.sector_additions
    }

    /// Returns the removed sectors in canonical order.
    pub fn sector_removals(&self) -> &[SectorId] {
        &self.sections.sector_removals
    }

    /// Returns the registered trees in canonical order.
    pub fn tree_registrations(&self) -> &[SceneTreeKey] {
        &self.sections.tree_registrations
    }

    /// Returns the removed trees in canonical order.
    pub fn tree_removals(&self) -> &[SceneTreeKey] {
        &self.sections.tree_removals
    }

    /// Returns the binding replacements in canonical tree order.
    pub fn tree_rebindings(&self) -> &[TreeRebinding] {
        &self.sections.tree_rebindings
    }

    /// Returns the variant assignments and clears in canonical tree order.
    pub fn variant_updates(&self) -> &[TreeVariantUpdate] {
        &self.sections.variant_updates
    }

    /// Returns the number of sector ops.
    pub fn sector_count(&self) -> usize {
        self.sections.sector_additions.len() + self.sections.sector_removals.len()
    }

    /// Returns the number of tree registration/removal ops.
    pub fn tree_count(&self) -> usize {
        self.sections.tree_registrations.len() + self.sections.tree_removals.len()
    }

    /// Returns the number of bindings carried by replacement entries.
    pub fn binding_count(&self) -> usize {
        self.sections
            .tree_rebindings
            .iter()
            .map(|rebinding| rebinding.bindings.len())
            .sum::<usize>()
    }

    /// Returns the number of variant entries, including clears.
    pub fn variant_count(&self) -> usize {
        self.sections.variant_updates.len()
    }

    /// Returns the total number of ops in this delta.
    pub fn op_count(&self) -> usize {
        self.sector_count()
            + self.tree_count()
            + self.sections.tree_rebindings.len()
            + self.sections.variant_updates.len()
    }

    /// Returns whether the delta carries no ops at all.
    pub fn is_empty(&self) -> bool {
        self.op_count() == 0
    }

    /// Checks this delta against a replication budget.
    ///
    /// # Errors
    ///
    /// Returns an [`ResidencyError::EmptyBudget`],
    /// [`ResidencyError::MessageTooSmall`], or
    /// [`ResidencyError::BudgetExceeded`] error. No bytes are produced.
    pub fn validate(&self, budget: &ResidencyBudget) -> Result<(), ResidencyError> {
        budget.check_counts(self)?;
        let body = self.encode_body()?;
        if body.len() > budget.max_message_bytes {
            return Err(ResidencyError::BudgetExceeded {
                kind: ResidencyBudgetKind::MessageBytes,
                limit: budget.max_message_bytes,
                requested: body.len(),
            });
        }
        Ok(())
    }

    /// Encodes the delta into one or more canonical chunk frames.
    ///
    /// `max_chunk_body` caps the payload of a single chunk; the byte budget caps
    /// both the reassembled message and every chunk frame. When the body fits,
    /// exactly one frame is produced.
    ///
    /// # Errors
    ///
    /// Returns a budget error without producing any frame when the message or
    /// any count exceeds its limit, and
    /// [`ResidencyError::BudgetExceeded`] with
    /// [`ResidencyBudgetKind::MessageBytes`] when the body needs more than
    /// [`MAX_RESIDENCY_CHUNKS`] chunks.
    pub fn encode_frames(
        &self,
        budget: &ResidencyBudget,
        max_chunk_body: usize,
    ) -> Result<Vec<Vec<u8>>, ResidencyError> {
        self.validate(budget)?;
        let body = self.encode_body()?;
        let capacity = budget.chunk_payload_capacity()?.min(max_chunk_body.max(1));
        let chunk_total = body.len().div_ceil(capacity).max(1);
        let chunk_total =
            u16::try_from(chunk_total).map_err(|_| ResidencyError::BudgetExceeded {
                kind: ResidencyBudgetKind::MessageBytes,
                limit: budget.max_message_bytes,
                requested: body.len(),
            })?;
        if chunk_total > MAX_RESIDENCY_CHUNKS {
            return Err(ResidencyError::BudgetExceeded {
                kind: ResidencyBudgetKind::MessageBytes,
                limit: budget.max_message_bytes,
                requested: body.len(),
            });
        }
        let checksum = checksum32(&body);
        let mut frames = Vec::new();
        frames
            .try_reserve_exact(usize::from(chunk_total))
            .map_err(|_| ResidencyError::AllocationFailed)?;
        for chunk_index in 1..=chunk_total {
            let start = usize::from(chunk_index - 1) * capacity;
            let end = body.len().min(start + capacity);
            let payload = body.get(start..end).ok_or(ResidencyError::InvalidLength)?;
            let frame = delta_common::encode_chunk(
                &ENVELOPE,
                ChunkFrameHeader {
                    version: RESIDENCY_PROTOCOL_VERSION,
                    base: self.base.0,
                    target: self.target.0,
                    total: chunk_total,
                    index: chunk_index,
                    body_bytes: body.len(),
                    body_checksum: checksum,
                    payload,
                },
                MAX_RESIDENCY_CHUNKS,
            )?;
            if frame.len() > budget.max_message_bytes {
                return Err(ResidencyError::MessageTooLarge {
                    bytes: frame.len(),
                    limit: budget.max_message_bytes,
                });
            }
            frames.push(frame);
        }
        Ok(frames)
    }

    /// Encodes the compact delta body (without chunk framing).
    ///
    /// The compact body is the protocol version two body: it is what
    /// [`Self::encode_frames`] frames, what [`Self::validate`] measures, and what
    /// the bandwidth ledger prices. The compaction is record-local and
    /// deterministic, so the same delta always produces the same bytes and one
    /// operation always contributes the same byte count wherever it sits in the
    /// body.
    ///
    /// # Errors
    ///
    /// Returns [`ResidencyError::Compression`] when the compaction layer rejects
    /// the raw body, plus every error [`Self::encode_body_v1`] can raise.
    pub fn encode_body(&self) -> Result<Vec<u8>, ResidencyError> {
        let raw = self.encode_body_v1()?;
        compact_encode(BodySchema::Residency, &raw).map_err(ResidencyError::Compression)
    }

    /// Encodes the version one flat delta body (without chunk framing).
    ///
    /// This is the layout a version one peer expects: every record fixed width,
    /// every tree key 24 bytes, every coordinate 8 bytes. It is kept because the
    /// protocol still accepts version one frames on decode, and because the
    /// compaction layer is defined as a transformation of exactly this body.
    ///
    /// # Errors
    ///
    /// Returns [`ResidencyError::LengthOverflow`] when a count or a variant
    /// payload cannot be represented, [`ResidencyError::Codec`] when the
    /// persistence override codec rejects a variant, and
    /// [`ResidencyError::AllocationFailed`] when the body cannot be allocated.
    pub fn encode_body_v1(&self) -> Result<Vec<u8>, ResidencyError> {
        let mut body = Vec::new();
        body.try_reserve_exact(self.raw_body_capacity_hint())
            .map_err(|_| ResidencyError::AllocationFailed)?;
        for count in [
            self.sections.sector_removals.len(),
            self.sections.sector_additions.len(),
            self.sections.tree_removals.len(),
            self.sections.tree_registrations.len(),
            self.sections.tree_rebindings.len(),
            self.sections.variant_updates.len(),
        ] {
            put_u16(
                &mut body,
                u16::try_from(count).map_err(|_| ResidencyError::LengthOverflow)?,
            );
        }
        for sector in &self.sections.sector_removals {
            put_sector(&mut body, *sector);
        }
        for sector in &self.sections.sector_additions {
            put_sector(&mut body, *sector);
        }
        for key in &self.sections.tree_removals {
            put_tree_key(&mut body, *key);
        }
        for key in &self.sections.tree_registrations {
            put_tree_key(&mut body, *key);
        }
        for rebinding in &self.sections.tree_rebindings {
            put_tree_key(&mut body, rebinding.key);
            put_u16(
                &mut body,
                u16::try_from(rebinding.bindings.len())
                    .map_err(|_| ResidencyError::LengthOverflow)?,
            );
            for binding in &rebinding.bindings {
                put_u64(&mut body, binding.entity);
                put_u64(&mut body, binding.local.0);
            }
        }
        for update in &self.sections.variant_updates {
            put_tree_key(&mut body, update.key);
            match &update.variant {
                None => body.push(0),
                Some(variant) => {
                    body.push(1);
                    match variant.persistent() {
                        None => body.push(0),
                        Some(persistent) => {
                            body.push(1);
                            put_u128(&mut body, persistent.0);
                        }
                    }
                    body.push(variant.tier());
                    let overrides =
                        encode_delta(variant.overrides()).map_err(ResidencyError::Codec)?;
                    put_u32(
                        &mut body,
                        u32::try_from(overrides.len())
                            .map_err(|_| ResidencyError::LengthOverflow)?,
                    );
                    body.extend_from_slice(&overrides);
                }
            }
        }
        Ok(body)
    }

    /// Returns the exact byte length of the fixed-width portion of the body.
    ///
    /// Variant override payloads are excluded because their size is only known
    /// once the persistence override codec has run; the value is used to size
    /// the body buffer in a single allocation.
    fn raw_body_capacity_hint(&self) -> usize {
        let variant_fixed = self.sections.variant_updates.len() * (TREE_BYTES + 3);
        BODY_SECTION_COUNT * 2
            + self.sector_count() * SECTOR_BYTES
            + self.tree_count() * TREE_BYTES
            + self.binding_count() * (TREE_BYTES + BINDING_BYTES)
            + variant_fixed
    }

    /// Decodes a compact delta body under the given header and budget.
    ///
    /// The compact body is expanded first and then validated by exactly the
    /// version one parser, so compaction cannot admit anything the flat body
    /// would reject.
    ///
    /// # Errors
    ///
    /// Returns [`ResidencyError::Compression`] when the compact body is damaged,
    /// not canonical, or over the decode budget, plus every error
    /// [`Self::decode_body_v1`] can raise.
    pub fn decode_body(
        body: &[u8],
        base: ResidencyVersion,
        target: ResidencyVersion,
        budget: &ResidencyBudget,
    ) -> Result<Self, ResidencyError> {
        let codec_budget = budget.codec_budget();
        let raw = compact_decode(BodySchema::Residency, body, &codec_budget)
            .map_err(ResidencyError::Compression)?;
        Self::decode_body_v1(&raw, base, target, budget)
    }

    /// Decodes a version one flat delta body under the given header and budget.
    ///
    /// Every declared count is checked against the budget before the
    /// corresponding bytes are read.
    ///
    /// # Errors
    ///
    /// Returns [`ResidencyError::UnexpectedEof`] for a truncated body,
    /// [`ResidencyError::BudgetExceeded`] for an over-budget count, a
    /// canonicalisation error for unordered or repeated keys, and
    /// [`ResidencyError::Codec`]/[`ResidencyError::Scene`] when a variant is
    /// rejected by the persistence contracts.
    pub fn decode_body_v1(
        body: &[u8],
        base: ResidencyVersion,
        target: ResidencyVersion,
        budget: &ResidencyBudget,
    ) -> Result<Self, ResidencyError> {
        let mut reader = ByteReader::new(body);
        let mut counts = [0_u16; BODY_SECTION_COUNT];
        for (index, count) in counts.iter_mut().enumerate() {
            *count = reader.u16()?;
            let limit = match index {
                0 | 1 => budget.max_sectors(),
                2 | 3 => budget.max_trees(),
                4 => budget.max_bindings(),
                _ => budget.max_variants(),
            };
            if usize::from(*count) > limit {
                let kind = match index {
                    0 | 1 => ResidencyBudgetKind::Sectors,
                    2 | 3 => ResidencyBudgetKind::Trees,
                    4 => ResidencyBudgetKind::Bindings,
                    _ => ResidencyBudgetKind::Variants,
                };
                return Err(ResidencyError::BudgetExceeded {
                    kind,
                    limit,
                    requested: usize::from(*count),
                });
            }
        }
        let mut sector_removals = read_sectors(&mut reader, counts[0])?;
        let mut sector_additions = read_sectors(&mut reader, counts[1])?;
        let mut tree_removals = read_trees(&mut reader, counts[2])?;
        let mut tree_registrations = read_trees(&mut reader, counts[3])?;
        let mut tree_rebindings = Vec::new();
        tree_rebindings
            .try_reserve_exact(usize::from(counts[4]))
            .map_err(|_| ResidencyError::AllocationFailed)?;
        for _ in 0..counts[4] {
            let key = read_tree(&mut reader)?;
            let binding_count = reader.u16()?;
            if usize::from(binding_count) > budget.max_bindings() {
                return Err(ResidencyError::BudgetExceeded {
                    kind: ResidencyBudgetKind::Bindings,
                    limit: budget.max_bindings(),
                    requested: usize::from(binding_count),
                });
            }
            let mut bindings = Vec::new();
            bindings
                .try_reserve_exact(usize::from(binding_count))
                .map_err(|_| ResidencyError::AllocationFailed)?;
            for _ in 0..binding_count {
                let entity = reader.u64()?;
                let local = reader.u64()?;
                bindings.push(EntityBinding::new(entity, LocalInstanceId(local)));
            }
            tree_rebindings.push(TreeRebinding::new(key, bindings)?);
        }
        let mut variant_updates = Vec::new();
        variant_updates
            .try_reserve_exact(usize::from(counts[5]))
            .map_err(|_| ResidencyError::AllocationFailed)?;
        for _ in 0..counts[5] {
            let key = read_tree(&mut reader)?;
            let present = reader.u8()?;
            let variant = match present {
                0 => None,
                1 => Some(read_variant(&mut reader)?),
                other => return Err(ResidencyError::UnsupportedKind(other)),
            };
            variant_updates.push(TreeVariantUpdate::new(key, variant));
        }
        reader.finish()?;
        sector_removals.sort_unstable();
        sector_additions.sort_unstable();
        tree_removals.sort_unstable();
        tree_registrations.sort_unstable();
        Self::new(
            base,
            target,
            ResidencyDeltaSections {
                sector_additions,
                sector_removals,
                tree_registrations,
                tree_removals,
                tree_rebindings,
                variant_updates,
            },
        )
    }
}

/// One chunk of a canonical residency delta.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResidencyDeltaChunk {
    format: BodyFormat,
    base: ResidencyVersion,
    target: ResidencyVersion,
    index: u16,
    total: u16,
    body_bytes: usize,
    body_checksum: u32,
    payload: Vec<u8>,
}

impl ResidencyDeltaChunk {
    /// Creates one chunk of a delta message.
    ///
    /// # Errors
    ///
    /// Returns [`ResidencyError::InvalidChunkCount`] or
    /// [`ResidencyError::InvalidChunkIndex`] when the index/total pair is
    /// outside one message, and [`ResidencyError::InvalidVersionSpan`] when the
    /// target does not follow the base.
    pub fn new(
        base: ResidencyVersion,
        target: ResidencyVersion,
        index: u16,
        total: u16,
        body_bytes: usize,
        body_checksum: u32,
        payload: Vec<u8>,
    ) -> Result<Self, ResidencyError> {
        if total == 0 || total > MAX_RESIDENCY_CHUNKS {
            return Err(ResidencyError::InvalidChunkCount(total));
        }
        if index == 0 || index > total {
            return Err(ResidencyError::InvalidChunkIndex { index, total });
        }
        if target <= base {
            return Err(ResidencyError::InvalidVersionSpan { base, target });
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
    ///
    /// # Errors
    ///
    /// Nothing; the accessor exists so a receiver can prove it agrees with the
    /// declared protocol version before decoding.
    pub const fn format(&self) -> BodyFormat {
        self.format
    }

    /// Returns the generation this delta applies to.
    pub const fn base(&self) -> ResidencyVersion {
        self.base
    }

    /// Returns the generation this delta produces.
    pub const fn target(&self) -> ResidencyVersion {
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

/// A client request for a full residency snapshot.
///
/// The server answers with a snapshot delta whose base is
/// [`ResidencyVersion::EMPTY`], which any client generation can apply.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResidencyResyncRequest {
    have: ResidencyVersion,
}

impl ResidencyResyncRequest {
    /// Creates a request stating the generation the client holds.
    pub const fn new(have: ResidencyVersion) -> Self {
        Self { have }
    }

    /// Returns the generation the client holds.
    pub const fn have(&self) -> ResidencyVersion {
        self.have
    }
}

/// One standalone residency frame.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ResidencyFrame {
    /// One chunk of a residency delta.
    DeltaChunk(ResidencyDeltaChunk),
    /// A request for a full snapshot.
    ResyncRequest(ResidencyResyncRequest),
}

/// Encodes one residency frame.
///
/// The frame is self-describing: marker, protocol version, frame kind, delta
/// versions, chunk position, body length and checksum, and a trailer checksum
/// over the whole frame. A single flipped bit anywhere in the frame is
/// detected.
///
/// # Errors
///
/// Returns a budget, span, or chunk-index error, and never returns a partial
/// frame.
pub fn encode_frame(
    frame: &ResidencyFrame,
    budget: &ResidencyBudget,
) -> Result<Vec<u8>, ResidencyError> {
    let bytes = match frame {
        ResidencyFrame::DeltaChunk(chunk) => delta_common::encode_chunk(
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
            MAX_RESIDENCY_CHUNKS,
        )?,
        ResidencyFrame::ResyncRequest(request) => {
            delta_common::encode_resync(&ENVELOPE, request.have.0)?
        }
    };
    if bytes.len() > budget.max_message_bytes() {
        return Err(ResidencyError::MessageTooLarge {
            bytes: bytes.len(),
            limit: budget.max_message_bytes(),
        });
    }
    Ok(bytes)
}

/// Decodes one residency frame under the given budget.
///
/// The byte budget, marker, version, kind, chunk position, and trailer checksum
/// are all validated before the payload is copied.
///
/// # Errors
///
/// Returns an explicit error for every malformed input; a damaged frame is
/// never interpreted as an empty delta.
pub fn decode_frame(
    bytes: &[u8],
    budget: &ResidencyBudget,
) -> Result<ResidencyFrame, ResidencyError> {
    match delta_common::decode_frame(
        &ENVELOPE,
        bytes,
        budget.max_message_bytes(),
        MAX_RESIDENCY_CHUNKS,
    )? {
        SharedFrame::Chunk(chunk) => {
            let format = BodyFormat::from_protocol_version(chunk.version)
                .ok_or(ResidencyError::UnsupportedVersion(chunk.version))?;
            Ok(ResidencyFrame::DeltaChunk(
                ResidencyDeltaChunk::new(
                    ResidencyVersion(chunk.base),
                    ResidencyVersion(chunk.target),
                    chunk.index,
                    chunk.total,
                    chunk.body_bytes,
                    chunk.body_checksum,
                    chunk.payload,
                )
                .map(|chunk| chunk.with_format(format))?,
            ))
        }
        SharedFrame::Resync { have } => Ok(ResidencyFrame::ResyncRequest(
            ResidencyResyncRequest::new(ResidencyVersion(have)),
        )),
    }
}

impl From<DeltaFrameError> for ResidencyError {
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
                base: ResidencyVersion(base),
                target: ResidencyVersion(target),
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

/// Result of feeding one chunk into a [`ResidencyChunkAssembler`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ResidencyAssembly {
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
    Complete(ResidencyDelta),
}

/// Reassembles a chunked residency delta.
///
/// The assembler accepts out-of-order chunks, absorbs byte-identical
/// duplicates, rejects a conflicting duplicate, and never yields a partial
/// delta: [`ResidencyAssembly::Complete`] is returned only for a body whose
/// length and checksum match the chunk header. A gap simply keeps returning
/// [`ResidencyAssembly::NeedMore`] with the missing indexes so the caller can
/// request retransmission.
#[derive(Clone, Debug)]
pub struct ResidencyChunkAssembler {
    budget: ResidencyBudget,
    buffer: ChunkBuffer,
}

impl ResidencyChunkAssembler {
    /// Creates an assembler that enforces `budget` on the reassembled message.
    pub const fn new(budget: ResidencyBudget) -> Self {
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
    /// Returns [`ResidencyError::ChunkHeaderMismatch`] when a chunk disagrees
    /// with the message header, [`ResidencyError::ConflictingChunk`] when an
    /// index is repeated with different bytes, and
    /// [`ResidencyError::BodyLengthMismatch`],
    /// [`ResidencyError::BodyChecksumMismatch`], or a decode error when the
    /// reassembled body does not match what the header declared.
    pub fn push(
        &mut self,
        chunk: ResidencyDeltaChunk,
    ) -> Result<ResidencyAssembly, ResidencyError> {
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
            ChunkAccept::NeedMore => Ok(ResidencyAssembly::NeedMore {
                received: self.buffer.received(),
                total: key.total,
                missing: self.buffer.missing(),
            }),
            ChunkAccept::Duplicate { index } => Ok(ResidencyAssembly::Duplicate { index }),
            ChunkAccept::Complete => {
                let body = self.buffer.assemble()?;
                let format = chunk.format();
                let delta = match format {
                    BodyFormat::Raw => ResidencyDelta::decode_body_v1(
                        &body,
                        ResidencyVersion(key.base),
                        ResidencyVersion(key.target),
                        &self.budget,
                    ),
                    BodyFormat::Compact => ResidencyDelta::decode_body(
                        &body,
                        ResidencyVersion(key.base),
                        ResidencyVersion(key.target),
                        &self.budget,
                    ),
                }?;
                self.buffer.reset();
                Ok(ResidencyAssembly::Complete(delta))
            }
        }
    }
}

fn read_variant(reader: &mut ByteReader<'_>) -> Result<InstanceVariant, ResidencyError> {
    let persistent = match reader.u8()? {
        0 => None,
        1 => Some(PersistentId(reader.u128()?)),
        other => return Err(ResidencyError::UnsupportedKind(other)),
    };
    let tier = reader.u8()?;
    let overrides_len =
        usize::try_from(reader.u32()?).map_err(|_| ResidencyError::LengthOverflow)?;
    let bytes = reader.take(overrides_len)?;
    let overrides: OverrideDelta = decode_delta(bytes).map_err(ResidencyError::Codec)?;
    InstanceVariant::new(persistent, tier, overrides).map_err(ResidencyError::Scene)
}

fn read_sectors(reader: &mut ByteReader<'_>, count: u16) -> Result<Vec<SectorId>, ResidencyError> {
    let mut sectors = Vec::new();
    sectors
        .try_reserve_exact(usize::from(count))
        .map_err(|_| ResidencyError::AllocationFailed)?;
    for _ in 0..count {
        sectors.push(SectorId::new(
            reader.u8()?,
            reader.i64()?,
            reader.i64()?,
            reader.i64()?,
        ));
    }
    Ok(sectors)
}

fn read_trees(
    reader: &mut ByteReader<'_>,
    count: u16,
) -> Result<Vec<SceneTreeKey>, ResidencyError> {
    let mut trees = Vec::new();
    trees
        .try_reserve_exact(usize::from(count))
        .map_err(|_| ResidencyError::AllocationFailed)?;
    for _ in 0..count {
        trees.push(read_tree(reader)?);
    }
    Ok(trees)
}

fn read_tree(reader: &mut ByteReader<'_>) -> Result<SceneTreeKey, ResidencyError> {
    Ok(read_tree_key(reader)?)
}

fn check_sector_order(sectors: &[SectorId]) -> Result<(), ResidencyError> {
    for pair in sectors.windows(2) {
        match pair[0].cmp(&pair[1]) {
            core::cmp::Ordering::Less => {}
            core::cmp::Ordering::Equal => {
                return Err(ResidencyError::DuplicateKey(ResidencyKey::Sector(pair[0])));
            }
            core::cmp::Ordering::Greater => {
                return Err(ResidencyError::NotCanonical(ResidencyKey::Sector(pair[1])));
            }
        }
    }
    Ok(())
}

fn check_tree_order(trees: &[SceneTreeKey]) -> Result<(), ResidencyError> {
    for pair in trees.windows(2) {
        match pair[0].cmp(&pair[1]) {
            core::cmp::Ordering::Less => {}
            core::cmp::Ordering::Equal => {
                return Err(ResidencyError::DuplicateKey(ResidencyKey::Tree(pair[0])));
            }
            core::cmp::Ordering::Greater => {
                return Err(ResidencyError::NotCanonical(ResidencyKey::Tree(pair[1])));
            }
        }
    }
    Ok(())
}

fn put_sector(bytes: &mut Vec<u8>, sector: SectorId) {
    bytes.push(sector.level);
    delta_common::put_i64(bytes, sector.x);
    delta_common::put_i64(bytes, sector.y);
    delta_common::put_i64(bytes, sector.z);
}

#[cfg(test)]
#[path = "../text/unit/residency_delta_tests.rs"]
mod residency_delta_tests;
