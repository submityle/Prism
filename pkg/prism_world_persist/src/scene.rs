//! Durable snapshot of the resident scene state.
//!
//! A [`SceneResidencySnapshot`] records which sectors and which scene trees
//! were resident when a checkpoint was committed, together with the engine
//! entity numbering, the local-instance mapping, the variant state, and the
//! generation of every entry.
//!
//! The types here mirror the engine-side scene and ECS identities by value
//! (`StableGuid`, `SectorId`, `Entity`) instead of importing them. This crate
//! is a dependency of `prism_world`, so importing the scene crates back would
//! form a cycle; the mirrored layout is the stable on-disk identity, and the
//! engine keeps ownership of what it means.
//!
//! Reading a snapshot never needs the template provider: the structure is
//! fully described by the bytes. The provider only takes part in
//! [`RestoredSceneResidency::require_templates`], which turns a template that
//! is no longer present into an explicit error instead of a dropped tree.

use alloc::vec::Vec;
use core::fmt;

use crate::format::UnsupportedVersion;
use crate::types::{OverrideDelta, OverrideValue, PersistentId};
use crate::CodecError;

/// Largest encoded scene segment accepted by the checkpoint store.
///
/// The scene segment is stored beside the snapshot frame inside one
/// generation file, so this bound is independent of, and below, the
/// generation byte budget.
pub const MAX_SCENE_SEGMENT_BYTES: u64 = 4 * 1024 * 1024;

/// Largest number of resident sectors recorded by one scene segment.
pub const MAX_SCENE_SECTORS: u32 = 4_096;

/// Largest number of scene trees recorded by one scene segment.
pub const MAX_SCENE_TREES: u32 = 4_096;

/// Largest number of entity bindings recorded by one scene segment.
pub const MAX_SCENE_ENTITY_BINDINGS: u32 = 262_144;

/// Largest residency tier value understood by this codec version.
pub const MAX_INSTANCE_TIER: u8 = 3;

/// Stable identity of a scene tree template.
///
/// Mirrors `prism_asset::StableGuid`; the provider is the only authority that
/// can turn it back into geometry.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct TemplateId(pub u128);

/// Identity of one resident world sector.
///
/// Mirrors `prism_world_stream::SectorId`; the level and signed grid
/// coordinates are the stable identity.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct SectorKey {
    /// Level of detail the sector belongs to.
    pub level: u8,
    /// Signed grid coordinate on the X axis.
    pub x: i64,
    /// Signed grid coordinate on the Y axis.
    pub y: i64,
    /// Signed grid coordinate on the Z axis.
    pub z: i64,
}

impl SectorKey {
    /// Creates a sector identity from its level and grid coordinates.
    pub const fn new(level: u8, x: i64, y: i64, z: i64) -> Self {
        Self { level, x, y, z }
    }
}

/// Identity of one scene tree: its template plus the engine-assigned id.
///
/// Mirrors `prism_world::SceneTreeKey`.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct SceneTreeKey {
    /// Template the tree was instanced from.
    pub template: TemplateId,
    /// Per-template instance id assigned by the scene ledger.
    pub id: u64,
}

impl SceneTreeKey {
    /// Creates a tree identity from its template and instance id.
    pub const fn new(template: TemplateId, id: u64) -> Self {
        Self { template, id }
    }
}

/// Local instance id inside one scene tree.
///
/// This is the id the tree's own instances were spawned with; it is stable
/// across process restarts, unlike the ECS entity that currently carries it.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct LocalInstanceId(pub u64);

/// Mapping from an engine entity to the local instance it hosts.
///
/// `entity` stores `Entity::to_bits()` of the engine handle: the low 32 bits
/// are the slot index and the high 32 bits the non-zero slot generation. The
/// packed value, not the handle, is the persisted identity, so a restart can
/// remap the entity while the local id stays stable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EntityBinding {
    /// Packed engine entity bits.
    pub entity: u64,
    /// Local instance hosted by that entity.
    pub local: LocalInstanceId,
}

impl EntityBinding {
    /// Creates one entity-to-instance binding.
    pub const fn new(entity: u64, local: LocalInstanceId) -> Self {
        Self { entity, local }
    }

    /// Returns the ECS entity id of the binding.
    ///
    /// The id is also the identity key the physics segment uses for its bodies,
    /// which is what lets the two segments cross-check their entity sets
    /// without relying on payload order.
    pub const fn entity(&self) -> u64 {
        self.entity
    }

    /// Returns the local instance id of the binding.
    pub const fn local(&self) -> LocalInstanceId {
        self.local
    }
}

/// Persisted variant state of one scene tree.
///
/// `overrides` reuses the canonical [`OverrideDelta`] representation, so the
/// variant values keep exactly the identity, ordering, and validation rules
/// the rest of the persistence layer already uses. A deletion tombstone is
/// rejected: a snapshot describes live values, not pending removals.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstanceVariant {
    persistent: Option<PersistentId>,
    tier: u8,
    overrides: OverrideDelta,
}

impl InstanceVariant {
    /// Creates a validated variant state.
    ///
    /// # Errors
    ///
    /// Returns [`SceneSegmentError::InvalidTier`] when `tier` exceeds
    /// [`MAX_INSTANCE_TIER`], and [`SceneSegmentError::DeleteOverride`] when an
    /// override value is a deletion tombstone.
    pub fn new(
        persistent: Option<PersistentId>,
        tier: u8,
        overrides: OverrideDelta,
    ) -> Result<Self, SceneSegmentError> {
        if tier > MAX_INSTANCE_TIER {
            return Err(SceneSegmentError::InvalidTier(tier));
        }
        if overrides
            .iter()
            .any(|change| matches!(change.value, OverrideValue::Delete))
        {
            return Err(SceneSegmentError::DeleteOverride);
        }
        Ok(Self {
            persistent,
            tier,
            overrides,
        })
    }

    /// Returns the persistent identity the variant overrides, when it has one.
    pub const fn persistent(&self) -> Option<PersistentId> {
        self.persistent
    }

    /// Returns the residency tier the tree was rendered at.
    pub const fn tier(&self) -> u8 {
        self.tier
    }

    /// Returns the canonical override values carried by the variant.
    pub const fn overrides(&self) -> &OverrideDelta {
        &self.overrides
    }
}

/// One resident sector and the generation it was streamed at.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SectorResidency {
    sector: SectorKey,
    generation: u64,
}

impl SectorResidency {
    /// Creates one sector residency entry.
    pub const fn new(sector: SectorKey, generation: u64) -> Self {
        Self { sector, generation }
    }

    /// Returns the sector identity.
    pub const fn sector(self) -> SectorKey {
        self.sector
    }

    /// Returns the streaming generation of the resident sector.
    pub const fn generation(self) -> u64 {
        self.generation
    }
}

/// One resident scene tree with its identity, mapping, and variant state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneTreeSnapshot {
    key: SceneTreeKey,
    generation: u64,
    root: Option<u64>,
    instances: u32,
    variant: Option<InstanceVariant>,
    bindings: Vec<EntityBinding>,
}

impl SceneTreeSnapshot {
    /// Creates a validated tree entry.
    ///
    /// `root` is the packed `Entity::to_bits()` of the tree root entity, or
    /// `None` while the tree has no live root. `bindings` must be ordered by
    /// ascending entity bits and must not bind more entities than `instances`.
    ///
    /// # Errors
    ///
    /// Returns [`SceneSegmentError::InvalidEntity`] for a packed handle whose
    /// slot generation is zero, [`SceneSegmentError::EntityConflict`] for a
    /// repeated entity, [`SceneSegmentError::NotCanonical`] for unsorted
    /// bindings, and [`SceneSegmentError::EntityMappingIncomplete`] when the
    /// mapping is larger than the instance count.
    pub fn new(
        key: SceneTreeKey,
        generation: u64,
        root: Option<u64>,
        instances: u32,
        variant: Option<InstanceVariant>,
        bindings: Vec<EntityBinding>,
    ) -> Result<Self, SceneSegmentError> {
        if let Some(root) = root {
            validate_entity(root)?;
        }
        let mut previous: Option<u64> = None;
        let mut local_seen = 0_u64;
        for binding in &bindings {
            validate_entity(binding.entity)?;
            if let Some(previous) = previous {
                if binding.entity == previous {
                    return Err(SceneSegmentError::EntityConflict(binding.entity));
                }
                if binding.entity < previous {
                    return Err(SceneSegmentError::NotCanonical);
                }
            }
            previous = Some(binding.entity);
            local_seen |= 1_u64 << (binding.local.0 % u64::BITS as u64);
        }
        let _ = local_seen;
        if bindings.len() > instances as usize {
            return Err(SceneSegmentError::EntityMappingIncomplete {
                tree: key,
                instances,
                bindings: bindings.len() as u32,
            });
        }
        Ok(Self {
            key,
            generation,
            root,
            instances,
            variant,
            bindings,
        })
    }

    /// Returns the tree identity.
    pub const fn key(&self) -> SceneTreeKey {
        self.key
    }

    /// Returns the tree's in-memory generation at commit time.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the packed root entity bits, when the tree has a live root.
    pub const fn root(&self) -> Option<u64> {
        self.root
    }

    /// Returns how many instances the tree hosted.
    pub const fn instances(&self) -> u32 {
        self.instances
    }

    /// Returns the persisted variant state, when the tree has one.
    pub const fn variant(&self) -> Option<&InstanceVariant> {
        self.variant.as_ref()
    }

    /// Returns the entity-to-local-instance mapping in ascending entity order.
    pub fn bindings(&self) -> &[EntityBinding] {
        &self.bindings
    }

    /// Returns the local instance id bound to `entity`, when it is mapped.
    pub fn local_for(&self, entity: u64) -> Option<LocalInstanceId> {
        self.bindings
            .binary_search_by_key(&entity, |binding| binding.entity)
            .ok()
            .map(|index| self.bindings[index].local)
    }
}

/// Encoded scene segment returned by a checkpoint generation.
///
/// Construction validates canonical ordering and the per-tree invariants, so
/// a snapshot that exists always describes a well-formed resident scene. The
/// instance mapping may be partial (a tree can be resident while some
/// instances are still streaming); [`Self::restore`] reports that explicitly.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneResidencySnapshot {
    sequence: u64,
    sectors: Vec<SectorResidency>,
    trees: Vec<SceneTreeSnapshot>,
}

impl SceneResidencySnapshot {
    /// Creates a validated scene snapshot.
    ///
    /// `sectors` must be strictly ascending by [`SectorKey`] and `trees`
    /// strictly ascending by [`SceneTreeKey`], so the encoding is canonical
    /// and two equal scenes always produce identical bytes.
    ///
    /// # Errors
    ///
    /// Returns [`SceneSegmentError::DuplicateSector`],
    /// [`SceneSegmentError::DuplicateTree`], or [`SceneSegmentError::NotCanonical`]
    /// when the inputs are not in canonical order.
    pub fn new(
        sequence: u64,
        sectors: Vec<SectorResidency>,
        trees: Vec<SceneTreeSnapshot>,
    ) -> Result<Self, SceneSegmentError> {
        for pair in sectors.windows(2) {
            match pair[0].sector.cmp(&pair[1].sector) {
                core::cmp::Ordering::Less => {}
                core::cmp::Ordering::Equal => {
                    return Err(SceneSegmentError::DuplicateSector(pair[0].sector));
                }
                core::cmp::Ordering::Greater => return Err(SceneSegmentError::NotCanonical),
            }
        }
        for pair in trees.windows(2) {
            match pair[0].key.cmp(&pair[1].key) {
                core::cmp::Ordering::Less => {}
                core::cmp::Ordering::Equal => {
                    return Err(SceneSegmentError::DuplicateTree(pair[0].key));
                }
                core::cmp::Ordering::Greater => return Err(SceneSegmentError::NotCanonical),
            }
        }
        Ok(Self {
            sequence,
            sectors,
            trees,
        })
    }

    /// Returns the checkpoint sequence this scene segment belongs to.
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Returns the resident sectors in canonical order.
    pub fn sectors(&self) -> &[SectorResidency] {
        &self.sectors
    }

    /// Returns the resident scene trees in canonical order.
    pub fn trees(&self) -> &[SceneTreeSnapshot] {
        &self.trees
    }

    /// Returns how many sectors the snapshot records.
    pub fn sector_count(&self) -> usize {
        self.sectors.len()
    }

    /// Returns how many trees the snapshot records.
    pub fn tree_count(&self) -> usize {
        self.trees.len()
    }

    /// Returns whether the snapshot records neither a sector nor a tree.
    pub fn is_empty(&self) -> bool {
        self.sectors.is_empty() && self.trees.is_empty()
    }

    /// Returns the residency entry of `sector`, when it is recorded.
    pub fn sector(&self, sector: SectorKey) -> Option<SectorResidency> {
        self.sectors
            .binary_search_by_key(&sector, |entry| entry.sector)
            .ok()
            .map(|index| self.sectors[index])
    }

    /// Returns the recorded tree, when it is resident.
    pub fn tree(&self, key: SceneTreeKey) -> Option<&SceneTreeSnapshot> {
        self.trees
            .binary_search_by_key(&key, |tree| tree.key)
            .ok()
            .map(|index| &self.trees[index])
    }

    /// Returns the total number of recorded entity bindings.
    pub fn binding_count(&self) -> u64 {
        self.trees
            .iter()
            .map(|tree| tree.bindings.len() as u64)
            .fold(0, u64::saturating_add)
    }

    /// Validates the snapshot against the sequence recovery resumed at.
    ///
    /// This is the non-provider restore path: it checks that the scene segment
    /// belongs to exactly the checkpoint that was loaded and that every tree's
    /// instance mapping is complete, then hands back the structure a caller
    /// rebuilds its ledger from. No template lookup happens here.
    ///
    /// # Errors
    ///
    /// Returns [`SceneSegmentError::StaleSequence`] when the segment predates
    /// `replay_sequence`, [`SceneSegmentError::SequenceMismatch`] when it
    /// postdates it, and [`SceneSegmentError::EntityMappingIncomplete`] when a
    /// tree declares more instances than it maps.
    pub fn restore(
        &self,
        replay_sequence: u64,
    ) -> Result<RestoredSceneResidency, SceneSegmentError> {
        if self.sequence < replay_sequence {
            return Err(SceneSegmentError::StaleSequence {
                found: self.sequence,
                expected: replay_sequence,
            });
        }
        if self.sequence > replay_sequence {
            return Err(SceneSegmentError::SequenceMismatch {
                scene: self.sequence,
                checkpoint: replay_sequence,
            });
        }
        for tree in &self.trees {
            if tree.bindings.len() != tree.instances as usize {
                return Err(SceneSegmentError::EntityMappingIncomplete {
                    tree: tree.key,
                    instances: tree.instances,
                    bindings: tree.bindings.len() as u32,
                });
            }
        }
        Ok(RestoredSceneResidency {
            snapshot: self.clone(),
            replay_sequence,
        })
    }
}

/// A scene snapshot validated against the checkpoint recovery resumed at.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RestoredSceneResidency {
    snapshot: SceneResidencySnapshot,
    replay_sequence: u64,
}

impl RestoredSceneResidency {
    /// Returns the checkpoint sequence the structure was validated against.
    pub const fn replay_sequence(&self) -> u64 {
        self.replay_sequence
    }

    /// Returns the sequence recorded by the scene segment itself.
    pub const fn sequence(&self) -> u64 {
        self.snapshot.sequence
    }

    /// Returns the resident sectors in canonical order.
    pub fn sectors(&self) -> &[SectorResidency] {
        &self.snapshot.sectors
    }

    /// Returns the resident trees in canonical order.
    pub fn trees(&self) -> &[SceneTreeSnapshot] {
        &self.snapshot.trees
    }

    /// Returns the recorded tree, when it is resident.
    pub fn tree(&self, key: SceneTreeKey) -> Option<&SceneTreeSnapshot> {
        self.snapshot.tree(key)
    }

    /// Returns the underlying snapshot.
    pub const fn snapshot(&self) -> &SceneResidencySnapshot {
        &self.snapshot
    }

    /// Consumes the restored structure and returns the raw snapshot.
    pub fn into_snapshot(self) -> SceneResidencySnapshot {
        self.snapshot
    }

    /// Requires the template of every restored tree to be resolvable.
    ///
    /// The provider is the geometry authority and is consulted only here, so a
    /// structural restore still works while assets are still loading, and a
    /// tree whose template disappeared fails loudly instead of vanishing.
    ///
    /// # Errors
    ///
    /// Returns [`SceneSegmentError::TemplateMissing`] for the first unresolvable
    /// template in canonical tree order.
    pub fn require_templates(
        &self,
        provider: &dyn SceneTemplatePresence,
    ) -> Result<(), SceneSegmentError> {
        for tree in &self.snapshot.trees {
            if !provider.contains_template(tree.key.template) {
                return Err(SceneSegmentError::TemplateMissing(tree.key.template));
            }
        }
        Ok(())
    }

    /// Validates recorded generations against the caller's ledger floor.
    ///
    /// A scene segment is a *floor*, not the live truth: journal replay may
    /// advance a tree or sector past it. Anything recorded below the expected
    /// generation is stale and is rejected instead of being applied over newer
    /// live state.
    ///
    /// # Errors
    ///
    /// Returns [`SceneSegmentError::StaleSequence`] when the whole segment
    /// predates the expectation, [`SceneSegmentError::MissingSector`] or
    /// [`SceneSegmentError::MissingTree`] when the expectation names an entry
    /// the segment does not record, and the corresponding stale-generation
    /// variants when a recorded generation is below its floor.
    pub fn validate_generations(
        &self,
        expectation: &SceneGenerationExpectation,
    ) -> Result<(), SceneSegmentError> {
        if self.replay_sequence < expectation.sequence {
            return Err(SceneSegmentError::StaleSequence {
                found: self.replay_sequence,
                expected: expectation.sequence,
            });
        }
        for (sector, expected) in &expectation.sectors {
            let Some(entry) = self.snapshot.sector(*sector) else {
                return Err(SceneSegmentError::MissingSector(*sector));
            };
            if entry.generation() < *expected {
                return Err(SceneSegmentError::StaleSectorGeneration {
                    sector: *sector,
                    found: entry.generation(),
                    expected: *expected,
                });
            }
        }
        for (key, expected) in &expectation.trees {
            let Some(tree) = self.snapshot.tree(*key) else {
                return Err(SceneSegmentError::MissingTree(*key));
            };
            if tree.generation() < *expected {
                return Err(SceneSegmentError::StaleTreeGeneration {
                    key: *key,
                    found: tree.generation(),
                    expected: *expected,
                });
            }
        }
        Ok(())
    }
}

/// Minimal template presence check used by the restore path.
///
/// Implemented by the asset or scene host that owns the template database; it
/// answers only whether a template can still be rebuilt, never how.
pub trait SceneTemplatePresence {
    /// Returns whether `template` can be resolved by the provider.
    fn contains_template(&self, template: TemplateId) -> bool;
}

impl SceneTemplatePresence for alloc::collections::BTreeMap<TemplateId, ()> {
    fn contains_template(&self, template: TemplateId) -> bool {
        self.contains_key(&template)
    }
}

/// Generations the caller's live ledger already reached.
///
/// Entries must be in canonical (strictly ascending) order; the constructor
/// enforces it so equality of byte layouts stays meaningful.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneGenerationExpectation {
    sequence: u64,
    sectors: Vec<(SectorKey, u64)>,
    trees: Vec<(SceneTreeKey, u64)>,
}

impl SceneGenerationExpectation {
    /// Creates a validated generation floor.
    ///
    /// # Errors
    ///
    /// Returns [`SceneSegmentError::NotCanonical`] when an entry list is not
    /// strictly ascending.
    pub fn new(
        sequence: u64,
        sectors: Vec<(SectorKey, u64)>,
        trees: Vec<(SceneTreeKey, u64)>,
    ) -> Result<Self, SceneSegmentError> {
        if !is_strictly_ascending(sectors.iter().map(|(sector, _)| *sector)) {
            return Err(SceneSegmentError::NotCanonical);
        }
        if !is_strictly_ascending(trees.iter().map(|(key, _)| *key)) {
            return Err(SceneSegmentError::NotCanonical);
        }
        Ok(Self {
            sequence,
            sectors,
            trees,
        })
    }

    /// Returns the sequence the segment must cover at least.
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Returns the per-sector generation floors.
    pub fn sectors(&self) -> &[(SectorKey, u64)] {
        &self.sectors
    }

    /// Returns the per-tree generation floors.
    pub fn trees(&self) -> &[(SceneTreeKey, u64)] {
        &self.trees
    }
}

/// Which scene-segment budget was exceeded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SceneBudgetKind {
    /// Encoded scene-segment bytes.
    Bytes,
    /// Recorded sectors.
    Sectors,
    /// Recorded trees.
    Trees,
    /// Recorded entity bindings.
    EntityBindings,
}

impl fmt::Display for SceneBudgetKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Bytes => "bytes",
            Self::Sectors => "sectors",
            Self::Trees => "trees",
            Self::EntityBindings => "entity bindings",
        })
    }
}

/// Fail-closed limits applied to one scene segment.
///
/// All four limits are checked before anything is written to disk, so a
/// rejected segment leaves the checkpoint directory exactly as it was.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SceneSegmentBudget {
    max_bytes: u64,
    max_sectors: u32,
    max_trees: u32,
    max_bindings: u32,
}

impl SceneSegmentBudget {
    /// Largest segment [`Self::DEFAULT`] accepts.
    pub const DEFAULT: Self = Self {
        max_bytes: MAX_SCENE_SEGMENT_BYTES,
        max_sectors: MAX_SCENE_SECTORS,
        max_trees: MAX_SCENE_TREES,
        max_bindings: MAX_SCENE_ENTITY_BINDINGS,
    };

    /// Creates a budget with explicit limits.
    pub const fn new(max_bytes: u64, max_sectors: u32, max_trees: u32, max_bindings: u32) -> Self {
        Self {
            max_bytes,
            max_sectors,
            max_trees,
            max_bindings,
        }
    }

    /// Returns the encoded byte limit of one scene segment.
    pub const fn max_bytes(self) -> u64 {
        self.max_bytes
    }

    /// Returns the sector-count limit.
    pub const fn max_sectors(self) -> u32 {
        self.max_sectors
    }

    /// Returns the tree-count limit.
    pub const fn max_trees(self) -> u32 {
        self.max_trees
    }

    /// Returns the total entity-binding limit.
    pub const fn max_bindings(self) -> u32 {
        self.max_bindings
    }

    /// Checks the encoded length of one scene segment.
    ///
    /// # Errors
    ///
    /// Returns [`SceneSegmentError::BudgetExceeded`] with
    /// [`SceneBudgetKind::Bytes`] when `bytes` is over the limit.
    pub fn check_frame_bytes(self, bytes: u64) -> Result<(), SceneSegmentError> {
        if bytes > self.max_bytes {
            return Err(SceneSegmentError::BudgetExceeded {
                kind: SceneBudgetKind::Bytes,
                used: bytes,
                max: self.max_bytes,
            });
        }
        Ok(())
    }

    /// Checks the entry counts of one scene segment.
    ///
    /// # Errors
    ///
    /// Returns [`SceneSegmentError::BudgetExceeded`] naming the first exceeded
    /// count in `sectors`, `trees`, `bindings` order.
    pub fn check_counts(
        self,
        sectors: u64,
        trees: u64,
        bindings: u64,
    ) -> Result<(), SceneSegmentError> {
        if sectors > u64::from(self.max_sectors) {
            return Err(SceneSegmentError::BudgetExceeded {
                kind: SceneBudgetKind::Sectors,
                used: sectors,
                max: u64::from(self.max_sectors),
            });
        }
        if trees > u64::from(self.max_trees) {
            return Err(SceneSegmentError::BudgetExceeded {
                kind: SceneBudgetKind::Trees,
                used: trees,
                max: u64::from(self.max_trees),
            });
        }
        if bindings > u64::from(self.max_bindings) {
            return Err(SceneSegmentError::BudgetExceeded {
                kind: SceneBudgetKind::EntityBindings,
                used: bindings,
                max: u64::from(self.max_bindings),
            });
        }
        Ok(())
    }

    /// Checks a snapshot's entry counts against this budget.
    ///
    /// # Errors
    ///
    /// Returns [`SceneSegmentError::BudgetExceeded`] naming the exceeded count.
    pub fn check_snapshot(
        self,
        snapshot: &SceneResidencySnapshot,
    ) -> Result<(), SceneSegmentError> {
        self.check_counts(
            snapshot.sector_count() as u64,
            snapshot.tree_count() as u64,
            snapshot.binding_count(),
        )
    }
}

impl Default for SceneSegmentBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Failures of encoding, decoding, or restoring a scene segment.
///
/// The variants are deliberately distinct: a caller can tell a damaged frame
/// from a stale generation from a missing template, which is what makes the
/// restore path fail closed without dropping resident scene state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SceneSegmentError {
    /// The input is shorter than the requested field.
    UnexpectedEof,
    /// The four-byte scene-segment marker is wrong.
    InvalidMagic,
    /// The scene-segment format version is not one this build can read.
    ///
    /// The payload names the found version, the supported range, and whether
    /// the segment is too old or comes from a newer build, so a segment that
    /// was written by a newer Prism is refused instead of downgraded.
    UnsupportedVersion(UnsupportedVersion),
    /// The declared payload is larger than the budget.
    PayloadTooLarge {
        /// Declared payload length.
        bytes: u64,
        /// Configured maximum.
        max: u64,
    },
    /// The segment CRC-32 does not match the payload.
    ChecksumMismatch {
        /// CRC stored in the frame.
        expected: u32,
        /// CRC computed from the payload.
        actual: u32,
    },
    /// Extra bytes follow a complete segment.
    TrailingBytes,
    /// A length could not be represented by the wire format.
    LengthOverflow,
    /// The variant-presence flag is not zero or one.
    InvalidVariantFlag(u8),
    /// A boolean field is not zero or one.
    InvalidBoolean(u8),
    /// The residency tier is outside [`MAX_INSTANCE_TIER`].
    InvalidTier(u8),
    /// A packed entity handle has a zero slot generation.
    InvalidEntity(u64),
    /// Two bindings name the same engine entity.
    EntityConflict(u64),
    /// A persisted override value is a deletion tombstone.
    DeleteOverride,
    /// Entries are not in canonical (strictly ascending) order.
    NotCanonical,
    /// The same sector is recorded twice.
    DuplicateSector(SectorKey),
    /// The same scene tree is recorded twice.
    DuplicateTree(SceneTreeKey),
    /// The scene segment and its checkpoint cover different sequences.
    SequenceMismatch {
        /// Sequence recorded by the scene segment.
        scene: u64,
        /// Sequence covered by the checkpoint snapshot.
        checkpoint: u64,
    },
    /// One of the scene-segment budgets was exceeded.
    BudgetExceeded {
        /// Budget that was exceeded.
        kind: SceneBudgetKind,
        /// Measured usage.
        used: u64,
        /// Configured maximum.
        max: u64,
    },
    /// A tree declares more instances than it maps to engine entities.
    EntityMappingIncomplete {
        /// Tree whose mapping is incomplete.
        tree: SceneTreeKey,
        /// Declared instance count.
        instances: u32,
        /// Recorded binding count.
        bindings: u32,
    },
    /// A restored tree names a template the provider cannot resolve.
    TemplateMissing(TemplateId),
    /// The expectation names a sector the segment does not record.
    MissingSector(SectorKey),
    /// The expectation names a tree the segment does not record.
    MissingTree(SceneTreeKey),
    /// The recorded sequence is older than the expected one.
    StaleSequence {
        /// Recorded sequence.
        found: u64,
        /// Expected floor.
        expected: u64,
    },
    /// A recorded sector generation is older than the expected one.
    StaleSectorGeneration {
        /// Sector that regressed.
        sector: SectorKey,
        /// Recorded generation.
        found: u64,
        /// Expected floor.
        expected: u64,
    },
    /// A recorded tree generation is older than the expected one.
    StaleTreeGeneration {
        /// Tree that regressed.
        key: SceneTreeKey,
        /// Recorded generation.
        found: u64,
        /// Expected floor.
        expected: u64,
    },
    /// The embedded snapshot frame failed the versioned codec.
    Codec(CodecError),
}

impl fmt::Display for SceneSegmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => formatter.write_str("scene segment ended unexpectedly"),
            Self::InvalidMagic => formatter.write_str("scene segment marker is not PWS1"),
            Self::UnsupportedVersion(unsupported) => fmt::Display::fmt(unsupported, formatter),
            Self::PayloadTooLarge { bytes, max } => {
                write!(
                    formatter,
                    "scene segment payload of {bytes} bytes exceeds {max}"
                )
            }
            Self::ChecksumMismatch { expected, actual } => write!(
                formatter,
                "scene segment checksum {actual:#010x} does not match {expected:#010x}"
            ),
            Self::TrailingBytes => formatter.write_str("trailing bytes after the scene segment"),
            Self::LengthOverflow => {
                formatter.write_str("scene segment length is not representable")
            }
            Self::InvalidVariantFlag(flag) => {
                write!(formatter, "variant flag {flag} is not zero or one")
            }
            Self::InvalidBoolean(value) => write!(formatter, "boolean {value} is not zero or one"),
            Self::InvalidTier(tier) => write!(formatter, "residency tier {tier} is out of range"),
            Self::InvalidEntity(bits) => {
                write!(
                    formatter,
                    "entity handle {bits:#018x} has no slot generation"
                )
            }
            Self::EntityConflict(entity) => {
                write!(formatter, "entity {entity:#018x} is bound more than once")
            }
            Self::DeleteOverride => {
                formatter.write_str("a scene variant override cannot be a deletion")
            }
            Self::NotCanonical => formatter.write_str("scene snapshot entries are not canonical"),
            Self::DuplicateSector(sector) => {
                write!(formatter, "sector {sector:?} is recorded twice")
            }
            Self::DuplicateTree(key) => write!(formatter, "scene tree {key:?} is recorded twice"),
            Self::SequenceMismatch { scene, checkpoint } => write!(
                formatter,
                "scene segment covers sequence {scene} but the checkpoint covers {checkpoint}"
            ),
            Self::BudgetExceeded { kind, used, max } => {
                write!(
                    formatter,
                    "scene segment {kind} {used} exceeds the {max} budget"
                )
            }
            Self::EntityMappingIncomplete {
                tree,
                instances,
                bindings,
            } => write!(
                formatter,
                "scene tree {tree:?} declares {instances} instances but maps {bindings}"
            ),
            Self::TemplateMissing(template) => {
                write!(formatter, "scene template {:?} is unknown", template)
            }
            Self::MissingSector(sector) => {
                write!(formatter, "scene segment does not record sector {sector:?}")
            }
            Self::MissingTree(key) => {
                write!(formatter, "scene segment does not record tree {key:?}")
            }
            Self::StaleSequence { found, expected } => {
                write!(formatter, "scene sequence {found} is older than {expected}")
            }
            Self::StaleSectorGeneration {
                sector,
                found,
                expected,
            } => write!(
                formatter,
                "sector {sector:?} generation {found} is older than {expected}"
            ),
            Self::StaleTreeGeneration {
                key,
                found,
                expected,
            } => write!(
                formatter,
                "scene tree {key:?} generation {found} is older than {expected}"
            ),
            Self::Codec(error) => write!(formatter, "scene segment codec error: {error:?}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for SceneSegmentError {}

impl From<CodecError> for SceneSegmentError {
    fn from(error: CodecError) -> Self {
        Self::Codec(error)
    }
}

/// Rejects packed entity handles whose slot generation is zero.
fn validate_entity(bits: u64) -> Result<(), SceneSegmentError> {
    if bits >> 32 == 0 {
        Err(SceneSegmentError::InvalidEntity(bits))
    } else {
        Ok(())
    }
}

/// Returns whether `items` is strictly ascending.
fn is_strictly_ascending<T: Ord>(items: impl Iterator<Item = T>) -> bool {
    let mut previous: Option<T> = None;
    for item in items {
        if let Some(previous) = previous.as_ref()
            && item <= *previous
        {
            return false;
        }
        previous = Some(item);
    }
    true
}
