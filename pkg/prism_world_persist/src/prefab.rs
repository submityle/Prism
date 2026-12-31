//! Prefab override residency: which instance carries which field override.
//!
//! A checkpoint generation restores the world state, the scene residency, and
//! the rigid-body runtime. It used to lose one more thing: every *prefab
//! override* — the per-instance field edits authored on top of a prefab
//! template, plus the structural edits that add or remove entities and
//! components inside an instance. After a restart those edits were gone and the
//! instances came back as their template's pristine default, which silently
//! reverts gameplay tuning and re-shows a designer's hand-edited values.
//!
//! This module is the in-memory, validated form of that data. It owns no scene,
//! ECS, or template type: the layout is mirrored here because the dependency
//! direction is `prism_world` → `prism_world_persist`, so this crate cannot
//! name [`prism_scene`]'s override types. The mirror is deliberate and narrow —
//! the wire form and the scene crate's in-memory form are converted at the
//! boundary, exactly like [`crate::OverrideDelta`] mirrors the world's delta.
//!
//! # Identity, not array position
//!
//! An override set is keyed by the **ECS entity** that hosts the instance, the
//! same key [`crate::EntityBinding`] uses. Two sets therefore never align by the
//! order they happen to sit in the payload: the encoder writes instances in
//! strictly ascending entity order and the decoder rebuilds that order, so a
//! permuted or duplicated payload is rejected as
//! [`PrefabSegmentError::NotCanonical`] or
//! [`PrefabSegmentError::DuplicateInstance`] instead of silently reattaching a
//! designer's edits to a different instance.
//!
//! Each instance also stores the scene's local instance id beside the entity, so
//! the two numbers are cross-checked on restore: an entity that the scene now
//! maps to a different local instance is
//! [`PrefabSegmentError::InstanceLocalMismatch`], not a silent overwrite. An
//! override that names an entity the scene does not map at all is
//! [`PrefabSegmentError::UnmappedInstance`] — an explicit error, never a
//! dropped entry. Together with the sequence agreement this is the three-way
//! consistency rule: snapshot sequence, scene sequence, and override sequence
//! must be one number, and every overridden instance must be one the scene maps.
//!
//! # Validated, canonical, and bounded before any write
//!
//! [`PrefabOverrideSet::new`] canonicalizes and validates in one pass: instances
//! sort by entity, field overrides sort by `(target, component, path)`, and a
//! duplicate key is [`PrefabSegmentError::DuplicateProperty`]. The strict
//! constructor [`PrefabOverrideSet::from_canonical`] accepts only input that is
//! already canonical and reports [`PrefabSegmentError::NotCanonical`] otherwise;
//! the decoder uses it so a payload whose order was tampered with is refused
//! instead of quietly repaired.
//!
//! [`PrefabSegmentBudget`] bounds three dimensions — instance count, encoded
//! bytes, and validation work — and every comparison is strict: a value equal to
//! the limit is accepted, one unit above it is rejected. The checkpoint store
//! runs all of them before it creates its directory, so a rejected segment
//! leaves the checkpoint directory untouched.
//!
//! # What is deliberately not persisted
//!
//! The *override layer stack* metadata (per-layer source, rank, generation) is
//! not part of this segment. A restart needs the merged result — which instance
//! carries which value — and the layer stack is re-derived from the prefab
//! template and the instance's authored data by the scene crate, which is what
//! `retain_override_set` / `merge_override_layers` exist for. Persisting the
//! provenance would duplicate authored content in the runtime archive and let
//! the two disagree. Structural ops, by contrast, *are* persisted: they are the
//! only record of an entity or component that exists solely inside an instance.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::codec::CodecError;
use crate::format::{FormatTag, FormatVersion, UnsupportedVersion, VersionRange};
use crate::scene::{LocalInstanceId, SceneResidencySnapshot, SceneSegmentError};

/// Largest encoded override segment accepted by [`PrefabSegmentBudget::DEFAULT`].
pub const MAX_PREFAB_SEGMENT_BYTES: u64 = 4 * 1024 * 1024;

/// Largest overridden-instance count accepted by
/// [`PrefabSegmentBudget::DEFAULT`].
///
/// The limit matches the scene segment's entity-binding budget: an override set
/// never covers more instances than the scene it belongs to can bind.
pub const MAX_PREFAB_INSTANCES: u32 = 262_144;

/// Largest validation-work count accepted by
/// [`PrefabSegmentBudget::DEFAULT`].
///
/// Work is charged per instance, per field override, and per structural op, so
/// the limit bounds the decoded item count before the decoder walks it.
pub const MAX_PREFAB_CHECK_WORK: u64 = 8_000_000;

/// Validation work charged for one overridden instance.
pub const PREFAB_WORK_PER_INSTANCE: u64 = 2;

/// Validation work charged for one field override.
///
/// A property passes three independent checks: the component id, the target
/// entity, and the field-path canonicality.
pub const PREFAB_WORK_PER_PROPERTY: u64 = 3;

/// Validation work charged for one structural op.
pub const PREFAB_WORK_PER_STRUCTURAL: u64 = 4;

/// First template-local entity id of the reserved (structural) segment.
///
/// Base-template entities occupy `0..RESERVED_LOCAL_BASE`; entities created by
/// a [`PrefabStructuralOp::AddEntity`] live above it, so a base re-bake that
/// reorders base entities cannot make an added entity collide with one.
pub const RESERVED_LOCAL_BASE: u32 = 0x8000_0000;

/// One decoded override value.
///
/// The variants mirror the scene crate's value enum one for one. Floating point
/// values keep their exact IEEE-754 bit pattern, so a restored value is the
/// stored value and two encodes of the same set are byte-identical.
///
/// Equality is **bitwise** for `F32`/`F64` (including NaN payloads), which is
/// what makes [`Eq`] sound for a type that carries floats: this type models the
/// bytes on disk, not an arithmetic comparison, so `NaN == NaN` here means "the
/// same bits were stored and read back".
#[derive(Clone, Debug)]
pub enum PrefabValue {
    /// A boolean field.
    Bool(bool),
    /// A signed 64-bit integer field.
    I64(i64),
    /// An unsigned 64-bit integer field.
    U64(u64),
    /// A 32-bit float field, compared and stored by bit pattern.
    F32(f32),
    /// A 64-bit float field, compared and stored by bit pattern.
    F64(f64),
    /// A UTF-8 string field.
    Str(String),
    /// An opaque byte field.
    Bytes(Vec<u8>),
}

impl PrefabValue {
    /// Returns the one-byte wire tag of the value.
    pub const fn tag(&self) -> u8 {
        match self {
            Self::Bool(_) => VALUE_BOOL,
            Self::I64(_) => VALUE_I64,
            Self::U64(_) => VALUE_U64,
            Self::F32(_) => VALUE_F32,
            Self::F64(_) => VALUE_F64,
            Self::Str(_) => VALUE_STR,
            Self::Bytes(_) => VALUE_BYTES,
        }
    }
}

impl PartialEq for PrefabValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bool(left), Self::Bool(right)) => left == right,
            (Self::I64(left), Self::I64(right)) => left == right,
            (Self::U64(left), Self::U64(right)) => left == right,
            (Self::F32(left), Self::F32(right)) => left.to_bits() == right.to_bits(),
            (Self::F64(left), Self::F64(right)) => left.to_bits() == right.to_bits(),
            (Self::Str(left), Self::Str(right)) => left == right,
            (Self::Bytes(left), Self::Bytes(right)) => left == right,
            _ => false,
        }
    }
}

impl Eq for PrefabValue {}

/// Wire tag of a [`PrefabValue::Bool`].
pub(crate) const VALUE_BOOL: u8 = 1;
/// Wire tag of a [`PrefabValue::I64`].
pub(crate) const VALUE_I64: u8 = 2;
/// Wire tag of a [`PrefabValue::U64`].
pub(crate) const VALUE_U64: u8 = 3;
/// Wire tag of a [`PrefabValue::F32`].
pub(crate) const VALUE_F32: u8 = 4;
/// Wire tag of a [`PrefabValue::F64`].
pub(crate) const VALUE_F64: u8 = 5;
/// Wire tag of a [`PrefabValue::Str`].
pub(crate) const VALUE_STR: u8 = 6;
/// Wire tag of a [`PrefabValue::Bytes`].
pub(crate) const VALUE_BYTES: u8 = 7;

/// One segment of a field path.
///
/// The encoding mirrors the scene crate's path segments: a named member or a
/// collection index, so `pose.position.1` and `tags.0` are the same two-segment
/// shapes on both sides of the boundary.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum PrefabFieldSegment {
    /// A named member.
    Name(Box<str>),
    /// A zero-based index into a collection.
    Index(u32),
}

/// Wire tag of a [`PrefabFieldSegment::Name`].
pub(crate) const SEGMENT_NAME: u8 = 0;
/// Wire tag of a [`PrefabFieldSegment::Index`].
pub(crate) const SEGMENT_INDEX: u8 = 1;

/// A path to one field inside a component, in canonical segment order.
///
/// The path is the addressing half of an override: the component id says which
/// struct, the path says which member of it. It is stored as segments rather
/// than as text so a name that happens to be numeric cannot be confused with an
/// index, and so the decoded path is exactly the encoded one.
#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct PrefabFieldPath {
    segments: Vec<PrefabFieldSegment>,
}

impl PrefabFieldPath {
    /// Creates an empty path.
    pub const fn new() -> Self {
        Self {
            segments: Vec::new(),
        }
    }

    /// Creates a path from its segments.
    pub fn from_segments(segments: Vec<PrefabFieldSegment>) -> Self {
        Self { segments }
    }

    /// Parses a canonical dotted path.
    ///
    /// An empty string is the empty path. A segment made only of ASCII digits is
    /// an index; anything else is a name. An empty interior segment, or an index
    /// that does not fit a `u32`, makes the text unparseable and returns `None`.
    pub fn parse(text: &str) -> Option<Self> {
        if text.is_empty() {
            return Some(Self::new());
        }
        let mut segments = Vec::new();
        for part in text.split('.') {
            if part.is_empty() {
                return None;
            }
            if part.bytes().all(|byte| byte.is_ascii_digit()) {
                let index: u32 = part.parse().ok()?;
                segments.push(PrefabFieldSegment::Index(index));
            } else {
                segments.push(PrefabFieldSegment::Name(part.into()));
            }
        }
        Some(Self { segments })
    }

    /// Returns the segments in order.
    pub fn segments(&self) -> &[PrefabFieldSegment] {
        &self.segments
    }

    /// Returns the number of segments.
    pub fn len(&self) -> usize {
        self.segments.len()
    }

    /// Returns whether the path addresses no field at all.
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// Appends one segment.
    pub fn push(&mut self, segment: PrefabFieldSegment) {
        self.segments.push(segment);
    }

    /// Returns the canonical dotted text form.
    pub fn to_canonical_string(&self) -> String {
        let mut text = String::new();
        for (index, segment) in self.segments.iter().enumerate() {
            if index > 0 {
                text.push('.');
            }
            match segment {
                PrefabFieldSegment::Name(name) => text.push_str(name),
                PrefabFieldSegment::Index(value) => {
                    let mut buffer = String::new();
                    let digits = decimal_digits(*value, &mut buffer);
                    text.push_str(digits);
                }
            }
        }
        text
    }

    /// Checks that the path is non-empty and that every segment can be written
    /// as canonical text without ambiguity.
    ///
    /// A name segment must be non-empty, must not contain the `.` separator, and
    /// must not be all ASCII digits: such a name would re-parse as an index, so
    /// the text form would no longer identify the same field.
    ///
    /// # Errors
    ///
    /// Returns [`PrefabSegmentError::EmptyFieldPath`] for the empty path and
    /// [`PrefabSegmentError::NotCanonicalPath`] for a segment that cannot be
    /// written back unambiguously.
    pub fn validate(&self) -> Result<(), PrefabSegmentError> {
        if self.segments.is_empty() {
            return Err(PrefabSegmentError::EmptyFieldPath);
        }
        for segment in &self.segments {
            let PrefabFieldSegment::Name(name) = segment else {
                continue;
            };
            if name.is_empty()
                || name.contains('.')
                || name.bytes().all(|byte| byte.is_ascii_digit())
            {
                return Err(PrefabSegmentError::NotCanonicalPath);
            }
        }
        Ok(())
    }
}

/// Writes `value` in decimal into `buffer` and returns it.
///
/// The crate is `no_std`, so it cannot call `u32::to_string`; this is the one
/// place a decimal conversion is needed and it allocates nothing extra.
fn decimal_digits(value: u32, buffer: &mut String) -> &str {
    if value == 0 {
        buffer.push('0');
        return buffer.as_str();
    }
    let mut digits = [0u8; 10];
    let mut cursor = digits.len();
    let mut remaining = value;
    while remaining > 0 {
        cursor -= 1;
        digits[cursor] = b'0' + (remaining % 10) as u8;
        remaining /= 10;
    }
    for digit in &digits[cursor..] {
        buffer.push(char::from(*digit));
    }
    buffer.as_str()
}

/// One field override inside an instance.
///
/// `target` is a template-local entity id: a base entity in
/// `0..RESERVED_LOCAL_BASE`, or an entity this instance adds through
/// [`PrefabStructuralOp::AddEntity`]. `component` is the scene crate's 64-bit
/// component type id and `path` addresses one field of it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefabPropertyOverride {
    target: u32,
    component: u64,
    path: PrefabFieldPath,
    value: PrefabValue,
}

impl PrefabPropertyOverride {
    /// Creates one field override.
    pub const fn new(
        target: u32,
        component: u64,
        path: PrefabFieldPath,
        value: PrefabValue,
    ) -> Self {
        Self {
            target,
            component,
            path,
            value,
        }
    }

    /// Returns the template-local entity the override applies to.
    pub const fn target(&self) -> u32 {
        self.target
    }

    /// Returns the component type id the override applies to.
    pub const fn component(&self) -> u64 {
        self.component
    }

    /// Returns the path to the overridden field.
    pub const fn path(&self) -> &PrefabFieldPath {
        &self.path
    }

    /// Returns the overridden value.
    pub const fn value(&self) -> &PrefabValue {
        &self.value
    }
}

/// One structural override inside an instance.
///
/// The variants mirror the scene crate's structural ops: an added entity carries
/// its parent, its component signature, and its serialized component data, and a
/// component add or remove names its target and component.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PrefabStructuralOp {
    /// Adds an entity to the instance, in the reserved local-id segment.
    AddEntity {
        /// Local id of the added entity; dense from [`RESERVED_LOCAL_BASE`].
        local: u32,
        /// Local id of the parent entity.
        parent: u32,
        /// Component signature, sorted and deduplicated.
        archetype: Vec<u64>,
        /// Serialized component data of the added entity.
        data: Vec<u8>,
    },
    /// Removes an entity from the instance.
    RemoveEntity {
        /// Local id of the removed entity.
        local: u32,
    },
    /// Adds a component to an entity of the instance.
    AddComponent {
        /// Local id of the target entity.
        target: u32,
        /// Component type id to add.
        component: u64,
        /// Serialized component data.
        data: Vec<u8>,
    },
    /// Removes a component from an entity of the instance.
    RemoveComponent {
        /// Local id of the target entity.
        target: u32,
        /// Component type id to remove.
        component: u64,
    },
}

impl PrefabStructuralOp {
    /// Returns the one-byte wire tag of the op.
    pub const fn tag(&self) -> u8 {
        match self {
            Self::AddEntity { .. } => OP_ADD_ENTITY,
            Self::RemoveEntity { .. } => OP_REMOVE_ENTITY,
            Self::AddComponent { .. } => OP_ADD_COMPONENT,
            Self::RemoveComponent { .. } => OP_REMOVE_COMPONENT,
        }
    }

    /// Returns the local entity the op acts on.
    pub const fn target(&self) -> u32 {
        match self {
            Self::AddEntity { local, .. } | Self::RemoveEntity { local } => *local,
            Self::AddComponent { target, .. } | Self::RemoveComponent { target, .. } => *target,
        }
    }
}

/// Wire tag of a [`PrefabStructuralOp::AddEntity`].
pub(crate) const OP_ADD_ENTITY: u8 = 1;
/// Wire tag of a [`PrefabStructuralOp::RemoveEntity`].
pub(crate) const OP_REMOVE_ENTITY: u8 = 2;
/// Wire tag of a [`PrefabStructuralOp::AddComponent`].
pub(crate) const OP_ADD_COMPONENT: u8 = 3;
/// Wire tag of a [`PrefabStructuralOp::RemoveComponent`].
pub(crate) const OP_REMOVE_COMPONENT: u8 = 4;

/// The overrides authored on one scene instance.
///
/// The instance is identified by its ECS entity, and the scene's local instance
/// id is stored beside it so the two can be cross-checked on restore.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefabOverrideEntry {
    entity: u64,
    local: LocalInstanceId,
    properties: Vec<PrefabPropertyOverride>,
    structural: Vec<PrefabStructuralOp>,
}

impl PrefabOverrideEntry {
    /// Creates a validated, canonical entry.
    ///
    /// Field overrides are sorted by `(target, component, path)`, so two entries
    /// that differ only in insertion order encode identically.
    ///
    /// # Errors
    ///
    /// Returns [`PrefabSegmentError::InvalidEntity`] for an entity that is not a
    /// packable engine handle, [`PrefabSegmentError::EmptyInstance`] when the
    /// entry carries neither a field override nor a structural op, and the
    /// structural and field-override rejections listed on
    /// [`Self::from_canonical`].
    pub fn new(
        entity: u64,
        local: LocalInstanceId,
        mut properties: Vec<PrefabPropertyOverride>,
        structural: Vec<PrefabStructuralOp>,
    ) -> Result<Self, PrefabSegmentError> {
        properties.sort_by(property_order);
        Self::assemble(entity, local, properties, structural)
    }

    /// Creates an entry that must already be canonical.
    ///
    /// The decoder uses this entry point: input whose field overrides are not in
    /// ascending `(target, component, path)` order is
    /// [`PrefabSegmentError::NotCanonical`], and a repeated key is
    /// [`PrefabSegmentError::DuplicateProperty`]. Neither is repaired.
    ///
    /// # Errors
    ///
    /// See [`PrefabSegmentError`] for the complete list.
    pub fn from_canonical(
        entity: u64,
        local: LocalInstanceId,
        properties: Vec<PrefabPropertyOverride>,
        structural: Vec<PrefabStructuralOp>,
    ) -> Result<Self, PrefabSegmentError> {
        Self::assemble(entity, local, properties, structural)
    }

    /// Validates and stores the parts, requiring canonical field order.
    fn assemble(
        entity: u64,
        local: LocalInstanceId,
        properties: Vec<PrefabPropertyOverride>,
        structural: Vec<PrefabStructuralOp>,
    ) -> Result<Self, PrefabSegmentError> {
        if !is_valid_entity(entity) {
            return Err(PrefabSegmentError::InvalidEntity(entity));
        }
        if properties.is_empty() && structural.is_empty() {
            return Err(PrefabSegmentError::EmptyInstance { entity });
        }
        let base = local
            .index_as_u32()
            .ok_or(PrefabSegmentError::InvalidLocal(u32::MAX))?;
        let added = validate_structural(&structural, base)?;
        for pair in properties.windows(2) {
            let order = property_order(&pair[0], &pair[1]);
            if order == core::cmp::Ordering::Equal {
                return Err(PrefabSegmentError::DuplicateProperty {
                    entity,
                    target: pair[0].target,
                    component: pair[0].component,
                });
            }
            if order == core::cmp::Ordering::Greater {
                return Err(PrefabSegmentError::NotCanonical);
            }
        }
        for property in &properties {
            if property.component == 0 {
                return Err(PrefabSegmentError::InvalidComponent(entity));
            }
            property.path.validate()?;
            if property.target != base && added.binary_search(&property.target).is_err() {
                return Err(PrefabSegmentError::ForeignTarget {
                    entity,
                    target: property.target,
                });
            }
        }
        Ok(Self {
            entity,
            local,
            properties,
            structural,
        })
    }

    /// Returns the ECS entity that hosts the instance.
    pub const fn entity(&self) -> u64 {
        self.entity
    }

    /// Returns the scene's local instance id for that entity.
    pub const fn local(&self) -> LocalInstanceId {
        self.local
    }

    /// Returns the field overrides, in canonical order.
    pub fn properties(&self) -> &[PrefabPropertyOverride] {
        &self.properties
    }

    /// Returns the structural overrides, in application order.
    pub fn structural(&self) -> &[PrefabStructuralOp] {
        &self.structural
    }

    /// Returns the validation work this entry charges.
    pub fn work(&self) -> u64 {
        PREFAB_WORK_PER_INSTANCE
            .saturating_add(
                u64::try_from(self.properties.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(PREFAB_WORK_PER_PROPERTY),
            )
            .saturating_add(
                u64::try_from(self.structural.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(PREFAB_WORK_PER_STRUCTURAL),
            )
    }
}

/// Orders two field overrides by their addressing key.
fn property_order(
    left: &PrefabPropertyOverride,
    right: &PrefabPropertyOverride,
) -> core::cmp::Ordering {
    left.target
        .cmp(&right.target)
        .then_with(|| left.component.cmp(&right.component))
        .then_with(|| left.path.cmp(&right.path))
}

/// Validates the structural ops of one instance and returns the added locals.
///
/// Added entities must be dense from [`RESERVED_LOCAL_BASE`], so a payload that
/// skips an offset, repeats one, or places an added entity in the base segment
/// is rejected. Every parent and every component target must be the instance's
/// base local or an entity this entry already added, which keeps the op list
/// applicable in order without referencing an entity nobody created. Repeated
/// removes and repeated component adds are rejected because the scene crate's
/// own validator rejects them.
fn validate_structural(
    structural: &[PrefabStructuralOp],
    base: u32,
) -> Result<Vec<u32>, PrefabSegmentError> {
    let mut added: Vec<u32> = Vec::new();
    let mut removed: Vec<u32> = Vec::new();
    let mut added_components: Vec<(u32, u64)> = Vec::new();
    let mut removed_components: Vec<(u32, u64)> = Vec::new();
    let is_live = |target: u32, added: &[u32], removed: &[u32]| {
        (target == base || added.binary_search(&target).is_ok())
            && removed.binary_search(&target).is_err()
    };
    for op in structural {
        match op {
            PrefabStructuralOp::AddEntity {
                local,
                parent,
                archetype,
                ..
            } => {
                let offset =
                    u32::try_from(added.len()).map_err(|_| PrefabSegmentError::LengthOverflow)?;
                let expected = RESERVED_LOCAL_BASE
                    .checked_add(offset)
                    .ok_or(PrefabSegmentError::LengthOverflow)?;
                if *local != expected {
                    return Err(PrefabSegmentError::ReservedNotDense {
                        expected,
                        found: *local,
                    });
                }
                if *parent != base && added.binary_search(parent).is_err() {
                    return Err(PrefabSegmentError::StructuralParentMissing { parent: *parent });
                }
                if removed.binary_search(parent).is_ok() {
                    return Err(PrefabSegmentError::StructuralParentMissing { parent: *parent });
                }
                for pair in archetype.windows(2) {
                    if pair[0] >= pair[1] {
                        return Err(PrefabSegmentError::NotCanonical);
                    }
                }
                added.push(*local);
            }
            PrefabStructuralOp::RemoveEntity { local } => {
                if !is_live(*local, &added, &removed) {
                    return Err(PrefabSegmentError::StructuralTargetMissing { target: *local });
                }
                if removed.binary_search(local).is_ok() {
                    return Err(PrefabSegmentError::DuplicateRemoveEntity { local: *local });
                }
                let position = removed.partition_point(|known| known < local);
                removed.insert(position, *local);
            }
            PrefabStructuralOp::AddComponent {
                target, component, ..
            } => {
                if !is_live(*target, &added, &removed) {
                    return Err(PrefabSegmentError::StructuralTargetMissing { target: *target });
                }
                if *component == 0 {
                    return Err(PrefabSegmentError::InvalidComponent(0));
                }
                let key = (*target, *component);
                if added_components.binary_search(&key).is_ok() {
                    return Err(PrefabSegmentError::DuplicateAddComponent {
                        target: *target,
                        component: *component,
                    });
                }
                let position = added_components.partition_point(|known| known < &key);
                added_components.insert(position, key);
            }
            PrefabStructuralOp::RemoveComponent { target, component } => {
                if !is_live(*target, &added, &removed) {
                    return Err(PrefabSegmentError::StructuralTargetMissing { target: *target });
                }
                if *component == 0 {
                    return Err(PrefabSegmentError::InvalidComponent(0));
                }
                let key = (*target, *component);
                if removed_components.binary_search(&key).is_ok() {
                    return Err(PrefabSegmentError::DuplicateRemoveComponent {
                        target: *target,
                        component: *component,
                    });
                }
                let position = removed_components.partition_point(|known| known < &key);
                removed_components.insert(position, key);
            }
        }
    }
    Ok(added)
}

/// Returns whether `entity` is a packable engine handle.
///
/// The packed value is `slot | generation << 32`, so a value that needs more
/// than 32 bits above the slot cannot be a handle and is rejected rather than
/// truncated onto a different entity.
const fn is_valid_entity(entity: u64) -> bool {
    entity != 0 && (entity >> 32) != 0
}

/// The prefab overrides restored from one checkpoint generation.
///
/// The set is the whole persisted unit: the sequence it covers plus one entry
/// per overridden instance, in strictly ascending entity order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefabOverrideSet {
    sequence: u64,
    entries: Vec<PrefabOverrideEntry>,
}

impl PrefabOverrideSet {
    /// Creates a validated, canonical set.
    ///
    /// Entries are sorted by entity, so two sets that differ only in insertion
    /// order encode identically. An empty entry list is valid and encodes a set
    /// that covers `sequence` with no overrides at all, which is what a scene
    /// without any authored edit produces.
    ///
    /// # Errors
    ///
    /// Returns [`PrefabSegmentError::DuplicateInstance`] for a repeated entity
    /// and the entry rejections listed on [`PrefabOverrideEntry::new`].
    pub fn new(
        sequence: u64,
        mut entries: Vec<PrefabOverrideEntry>,
    ) -> Result<Self, PrefabSegmentError> {
        entries.sort_by_key(PrefabOverrideEntry::entity);
        Self::assemble(sequence, entries)
    }

    /// Creates a set whose entries must already be in ascending entity order.
    ///
    /// The decoder uses this entry point: a payload whose instances are out of
    /// order is [`PrefabSegmentError::NotCanonical`] and is not re-sorted, so a
    /// permuted payload cannot be read as a different-but-valid archive.
    ///
    /// # Errors
    ///
    /// Returns [`PrefabSegmentError::NotCanonical`] or
    /// [`PrefabSegmentError::DuplicateInstance`] for non-ascending input.
    pub fn from_canonical(
        sequence: u64,
        entries: Vec<PrefabOverrideEntry>,
    ) -> Result<Self, PrefabSegmentError> {
        Self::assemble(sequence, entries)
    }

    /// Validates and stores the parts, requiring canonical instance order.
    fn assemble(
        sequence: u64,
        entries: Vec<PrefabOverrideEntry>,
    ) -> Result<Self, PrefabSegmentError> {
        for pair in entries.windows(2) {
            match pair[0].entity.cmp(&pair[1].entity) {
                core::cmp::Ordering::Equal => {
                    return Err(PrefabSegmentError::DuplicateInstance {
                        entity: pair[0].entity,
                    });
                }
                core::cmp::Ordering::Greater => return Err(PrefabSegmentError::NotCanonical),
                core::cmp::Ordering::Less => {}
            }
        }
        Ok(Self { sequence, entries })
    }

    /// Creates an empty set covering `sequence`.
    pub const fn empty(sequence: u64) -> Self {
        Self {
            sequence,
            entries: Vec::new(),
        }
    }

    /// Returns the checkpoint sequence this set belongs to.
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Returns the instance entries, in ascending entity order.
    pub fn entries(&self) -> &[PrefabOverrideEntry] {
        &self.entries
    }

    /// Returns the number of overridden instances.
    pub fn entry_count(&self) -> u32 {
        u32::try_from(self.entries.len()).unwrap_or(u32::MAX)
    }

    /// Returns the total number of field overrides.
    pub fn property_count(&self) -> u64 {
        self.entries.iter().fold(0u64, |total, entry| {
            total.saturating_add(u64::try_from(entry.properties().len()).unwrap_or(u64::MAX))
        })
    }

    /// Returns the total number of structural ops.
    pub fn structural_count(&self) -> u64 {
        self.entries.iter().fold(0u64, |total, entry| {
            total.saturating_add(u64::try_from(entry.structural().len()).unwrap_or(u64::MAX))
        })
    }

    /// Returns whether no instance carries an override.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the entry for `entity`, when it carries overrides.
    pub fn entry(&self, entity: u64) -> Option<&PrefabOverrideEntry> {
        self.entries
            .binary_search_by_key(&entity, PrefabOverrideEntry::entity)
            .ok()
            .map(|index| &self.entries[index])
    }

    /// Returns the validation work this set charges.
    pub fn work(&self) -> u64 {
        self.entries
            .iter()
            .fold(0u64, |total, entry| total.saturating_add(entry.work()))
    }

    /// Checks the set against the scene it was saved with.
    ///
    /// This is the three-way consistency rule in one place: the sequences must
    /// agree, every overridden instance must be one the scene maps, and the
    /// scene must map it to the same local instance id the set recorded. A
    /// disagreement is an error with the offending entity in it, never a
    /// dropped entry.
    ///
    /// # Errors
    ///
    /// Returns [`PrefabSegmentError::SequenceMismatch`],
    /// [`PrefabSegmentError::InstanceCountExceeded`],
    /// [`PrefabSegmentError::UnmappedInstance`], or
    /// [`PrefabSegmentError::InstanceLocalMismatch`].
    pub fn validate_against_scene(
        &self,
        scene: &SceneResidencySnapshot,
    ) -> Result<(), PrefabSegmentError> {
        if self.sequence != scene.sequence() {
            return Err(PrefabSegmentError::SequenceMismatch {
                prefab: self.sequence,
                checkpoint: scene.sequence(),
            });
        }
        let instances = u64::from(self.entry_count());
        if instances > scene.binding_count() {
            return Err(PrefabSegmentError::InstanceCountExceeded {
                instances,
                bindings: scene.binding_count(),
            });
        }
        for entry in &self.entries {
            let Some(local) = scene_local(scene, entry.entity) else {
                return Err(PrefabSegmentError::UnmappedInstance {
                    entity: entry.entity,
                });
            };
            if local != entry.local {
                return Err(PrefabSegmentError::InstanceLocalMismatch {
                    entity: entry.entity,
                    stored: entry.local.0,
                    scene: local.0,
                });
            }
        }
        Ok(())
    }

    /// Checks that this set resumes at `replay_sequence`.
    ///
    /// A set older than the replay point is [`PrefabSegmentError::StaleSequence`]
    /// — the caller asked to resume past it — while a set that covers a
    /// different, newer sequence is [`PrefabSegmentError::SequenceMismatch`].
    ///
    /// # Errors
    ///
    /// See the variants above.
    pub fn restore(&self, replay_sequence: u64) -> Result<(), PrefabSegmentError> {
        if self.sequence < replay_sequence {
            return Err(PrefabSegmentError::StaleSequence {
                found: self.sequence,
                expected: replay_sequence,
            });
        }
        if self.sequence > replay_sequence {
            return Err(PrefabSegmentError::SequenceMismatch {
                prefab: self.sequence,
                checkpoint: replay_sequence,
            });
        }
        Ok(())
    }
}

/// Resolves the instance one entity hosts anywhere in the scene mapping.
///
/// Bindings live per tree, so an entity is looked up across the whole mapping
/// rather than against one tree: an override names an instance, not a tree.
fn scene_local(scene: &SceneResidencySnapshot, entity: u64) -> Option<LocalInstanceId> {
    scene.trees().iter().find_map(|tree| tree.local_for(entity))
}

/// Which budget dimension rejected an override segment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefabBudgetKind {
    /// The overridden-instance count.
    Instances,
    /// The encoded frame length.
    Bytes,
    /// The validation work.
    CheckWork,
}

impl fmt::Display for PrefabBudgetKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Instances => "prefab override instances",
            Self::Bytes => "prefab override segment bytes",
            Self::CheckWork => "prefab override check work",
        })
    }
}

/// Fail-closed limits applied to one override segment.
///
/// All three comparisons are strict: a usage equal to the limit is accepted and
/// one unit above it is rejected. The checks run before anything is written, so
/// a rejected segment never touches the checkpoint directory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrefabSegmentBudget {
    max_instances: u32,
    max_bytes: u64,
    max_check_work: u64,
}

impl PrefabSegmentBudget {
    /// The default limits of a checkpoint generation.
    pub const DEFAULT: Self = Self {
        max_instances: MAX_PREFAB_INSTANCES,
        max_bytes: MAX_PREFAB_SEGMENT_BYTES,
        max_check_work: MAX_PREFAB_CHECK_WORK,
    };

    /// Creates an explicit budget.
    pub const fn new(max_instances: u32, max_bytes: u64, max_check_work: u64) -> Self {
        Self {
            max_instances,
            max_bytes,
            max_check_work,
        }
    }

    /// Returns the instance-count limit.
    pub const fn max_instances(self) -> u32 {
        self.max_instances
    }

    /// Returns the encoded-frame byte limit.
    pub const fn max_bytes(self) -> u64 {
        self.max_bytes
    }

    /// Returns the validation-work limit.
    pub const fn max_check_work(self) -> u64 {
        self.max_check_work
    }

    /// Checks the overridden-instance count against the limit.
    ///
    /// # Errors
    ///
    /// Returns [`PrefabSegmentError::BudgetExceeded`] with
    /// [`PrefabBudgetKind::Instances`] when `instances` is one above the limit.
    pub fn check_instances(self, instances: u32) -> Result<(), PrefabSegmentError> {
        if u64::from(instances) > u64::from(self.max_instances) {
            return Err(PrefabSegmentError::BudgetExceeded {
                kind: PrefabBudgetKind::Instances,
                used: u64::from(instances),
                max: u64::from(self.max_instances),
            });
        }
        Ok(())
    }

    /// Checks one encoded frame length against the byte limit.
    ///
    /// # Errors
    ///
    /// Returns [`PrefabSegmentError::BudgetExceeded`] with
    /// [`PrefabBudgetKind::Bytes`].
    pub fn check_frame_bytes(self, bytes: u64) -> Result<(), PrefabSegmentError> {
        if bytes > self.max_bytes {
            return Err(PrefabSegmentError::BudgetExceeded {
                kind: PrefabBudgetKind::Bytes,
                used: bytes,
                max: self.max_bytes,
            });
        }
        Ok(())
    }

    /// Checks one validation-work count against the work limit.
    ///
    /// # Errors
    ///
    /// Returns [`PrefabSegmentError::BudgetExceeded`] with
    /// [`PrefabBudgetKind::CheckWork`].
    pub fn check_work(self, work: u64) -> Result<(), PrefabSegmentError> {
        if work > self.max_check_work {
            return Err(PrefabSegmentError::BudgetExceeded {
                kind: PrefabBudgetKind::CheckWork,
                used: work,
                max: self.max_check_work,
            });
        }
        Ok(())
    }

    /// Checks the instance count and the validation work of one set.
    ///
    /// The byte dimension is checked by the encoder once the frame length is
    /// known, still before the value leaves the codec.
    ///
    /// # Errors
    ///
    /// Returns the instance-count or work rejection, whichever is hit first.
    pub fn check_snapshot(self, set: &PrefabOverrideSet) -> Result<(), PrefabSegmentError> {
        self.check_instances(set.entry_count())?;
        self.check_work(set.work())
    }
}

/// Why an override segment was rejected, written, or read.
///
/// The variants carry the offending identity and integer quantities, never a
/// float and never an unprintable blob, so the error type stays `Eq` and a test
/// can assert on it exactly.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PrefabSegmentError {
    /// The frame ended before the declared payload did.
    UnexpectedEof,
    /// The frame marker was not the override marker.
    InvalidMagic,
    /// The frame version is not readable by this build.
    UnsupportedVersion(UnsupportedVersion),
    /// The declared payload length is above the segment byte budget.
    PayloadTooLarge {
        /// Declared payload length in bytes.
        bytes: u64,
        /// Configured maximum in bytes.
        max: u64,
    },
    /// The payload checksum did not match the trailing CRC-32.
    ChecksumMismatch {
        /// Checksum stored in the frame.
        expected: u32,
        /// Checksum computed over the payload.
        actual: u32,
    },
    /// Bytes remained after the last frame the generation declares.
    TrailingBytes,
    /// A length or count did not fit its encoded width.
    LengthOverflow,
    /// A boolean flag byte was neither `0` nor `1`.
    InvalidBoolean(u8),
    /// A value tag is not defined by this codec version.
    InvalidValueTag(u8),
    /// A structural-op tag is not defined by this codec version.
    InvalidOpTag(u8),
    /// A field-path segment tag is not defined by this codec version.
    InvalidSegmentTag(u8),
    /// A string field was not valid UTF-8.
    InvalidUtf8,
    /// An instance entity was zero or was not a packable engine handle.
    InvalidEntity(u64),
    /// A stored local instance id does not fit the scene's 32-bit local space.
    InvalidLocal(u32),
    /// An entry carried neither a field override nor a structural op.
    EmptyInstance {
        /// Entity of the empty entry.
        entity: u64,
    },
    /// A field override addressed no field because its path was empty.
    EmptyFieldPath,
    /// A field-path segment cannot be written back unambiguously.
    NotCanonicalPath,
    /// A component type id was zero.
    InvalidComponent(u64),
    /// Two entries named the same instance entity.
    DuplicateInstance {
        /// The repeated entity.
        entity: u64,
    },
    /// The entries, field overrides, or structural lists were not canonical.
    NotCanonical,
    /// One instance carried the same field override twice.
    DuplicateProperty {
        /// Entity of the offending instance.
        entity: u64,
        /// Local entity the repeated override targets.
        target: u32,
        /// Component type id the repeated override targets.
        component: u64,
    },
    /// A field override targeted an entity this instance does not host.
    ForeignTarget {
        /// Entity of the offending instance.
        entity: u64,
        /// Local entity the override targets.
        target: u32,
    },
    /// An added entity was not in the dense reserved segment.
    ReservedNotDense {
        /// The local id the op should have used.
        expected: u32,
        /// The local id the op used.
        found: u32,
    },
    /// A structural op named a parent that is not live at that point.
    StructuralParentMissing {
        /// The missing parent local id.
        parent: u32,
    },
    /// A structural op named an entity that is not live at that point.
    StructuralTargetMissing {
        /// The missing target local id.
        target: u32,
    },
    /// An entity was removed twice.
    DuplicateRemoveEntity {
        /// The repeated local id.
        local: u32,
    },
    /// A component was added to one entity twice.
    DuplicateAddComponent {
        /// Local entity of the repeated add.
        target: u32,
        /// The repeated component type id.
        component: u64,
    },
    /// A component was removed from one entity twice.
    DuplicateRemoveComponent {
        /// Local entity of the repeated remove.
        target: u32,
        /// The repeated component type id.
        component: u64,
    },
    /// The set belonged to a different checkpoint sequence.
    SequenceMismatch {
        /// Sequence stored in the override segment.
        prefab: u64,
        /// Sequence the snapshot or scene frame claims.
        checkpoint: u64,
    },
    /// The set is older than the replay sequence it was offered for.
    StaleSequence {
        /// Sequence stored in the override segment.
        found: u64,
        /// Sequence the replay resumes at.
        expected: u64,
    },
    /// One of the three budget dimensions was exceeded.
    BudgetExceeded {
        /// Which dimension rejected the segment.
        kind: PrefabBudgetKind,
        /// Measured usage.
        used: u64,
        /// Configured maximum.
        max: u64,
    },
    /// An overridden instance is not mapped by the scene segment.
    UnmappedInstance {
        /// The unmapped entity.
        entity: u64,
    },
    /// The set carries more overridden instances than the scene maps entities.
    InstanceCountExceeded {
        /// Overridden-instance count.
        instances: u64,
        /// Mapped entity count in the scene segment.
        bindings: u64,
    },
    /// The scene maps the entity to a different local instance than the set does.
    InstanceLocalMismatch {
        /// The entity whose mapping disagrees.
        entity: u64,
        /// Local instance id stored in the override segment.
        stored: u64,
        /// Local instance id the scene segment maps.
        scene: u64,
    },
    /// An override segment was offered without the scene segment it must align to.
    ///
    /// Instance identity is only provable against the scene's entity mapping, so
    /// a generation that carries overrides but no mapping is refused instead of
    /// being restored onto instances nobody can confirm.
    SceneRequired,
    /// The snapshot or scene frame around the override segment failed.
    Scene(SceneSegmentError),
    /// The snapshot frame or a primitive encoding failed.
    Codec(CodecError),
}

impl fmt::Display for PrefabSegmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => formatter.write_str("prefab override segment ended unexpectedly"),
            Self::InvalidMagic => {
                formatter.write_str("prefab override segment has an invalid frame marker")
            }
            Self::UnsupportedVersion(unsupported) => write!(formatter, "{unsupported}"),
            Self::PayloadTooLarge { bytes, max } => write!(
                formatter,
                "prefab override payload of {bytes} bytes exceeds the {max}-byte budget",
            ),
            Self::ChecksumMismatch { expected, actual } => write!(
                formatter,
                "prefab override payload checksum mismatch: frame says {expected:#010x}, computed {actual:#010x}",
            ),
            Self::TrailingBytes => {
                formatter.write_str("prefab override segment is followed by unexpected bytes")
            }
            Self::LengthOverflow => {
                formatter.write_str("prefab override segment length overflowed its width")
            }
            Self::InvalidBoolean(byte) => {
                write!(formatter, "prefab override boolean flag {byte} is not 0 or 1")
            }
            Self::InvalidValueTag(tag) => {
                write!(formatter, "prefab override value tag {tag} is not defined")
            }
            Self::InvalidOpTag(tag) => {
                write!(formatter, "prefab override structural-op tag {tag} is not defined")
            }
            Self::InvalidSegmentTag(tag) => {
                write!(formatter, "prefab override field-path segment tag {tag} is not defined")
            }
            Self::InvalidUtf8 => formatter.write_str("prefab override string is not valid UTF-8"),
            Self::InvalidEntity(entity) => {
                write!(formatter, "prefab override instance {entity} is not a valid entity")
            }
            Self::InvalidLocal(local) => {
                write!(formatter, "prefab override local instance {local} is out of range")
            }
            Self::EmptyInstance { entity } => write!(
                formatter,
                "prefab override instance {entity} carries no override at all",
            ),
            Self::EmptyFieldPath => {
                formatter.write_str("prefab override field path addresses no field")
            }
            Self::NotCanonicalPath => {
                formatter.write_str("prefab override field path segment is not canonical")
            }
            Self::InvalidComponent(component) => {
                write!(formatter, "prefab override component id {component} is zero")
            }
            Self::DuplicateInstance { entity } => {
                write!(formatter, "prefab override instance {entity} appears twice")
            }
            Self::NotCanonical => formatter.write_str(
                "prefab override entries, field overrides, or structural lists are not canonical",
            ),
            Self::DuplicateProperty {
                entity,
                target,
                component,
            } => write!(
                formatter,
                "prefab override instance {entity} repeats the field path on entity {target} component {component}",
            ),
            Self::ForeignTarget { entity, target } => write!(
                formatter,
                "prefab override instance {entity} targets entity {target}, which it does not host",
            ),
            Self::ReservedNotDense { expected, found } => write!(
                formatter,
                "prefab override added entity {found} is not the expected dense id {expected}",
            ),
            Self::StructuralParentMissing { parent } => write!(
                formatter,
                "prefab override structural op names parent {parent}, which is not live",
            ),
            Self::StructuralTargetMissing { target } => write!(
                formatter,
                "prefab override structural op names entity {target}, which is not live",
            ),
            Self::DuplicateRemoveEntity { local } => {
                write!(formatter, "prefab override removes entity {local} twice")
            }
            Self::DuplicateAddComponent { target, component } => write!(
                formatter,
                "prefab override adds component {component} to entity {target} twice",
            ),
            Self::DuplicateRemoveComponent { target, component } => write!(
                formatter,
                "prefab override removes component {component} from entity {target} twice",
            ),
            Self::SequenceMismatch { prefab, checkpoint } => write!(
                formatter,
                "prefab override segment covers sequence {prefab} but the checkpoint covers {checkpoint}",
            ),
            Self::StaleSequence { found, expected } => write!(
                formatter,
                "prefab override segment covers sequence {found} but the replay resumes at {expected}",
            ),
            Self::BudgetExceeded { kind, used, max } => {
                write!(formatter, "{kind} budget exceeded: {used} > {max}")
            }
            Self::UnmappedInstance { entity } => write!(
                formatter,
                "prefab override instance {entity} is not present in the scene segment's entity mapping",
            ),
            Self::InstanceCountExceeded {
                instances,
                bindings,
            } => write!(
                formatter,
                "prefab override segment covers {instances} instances but the scene maps {bindings} entities",
            ),
            Self::InstanceLocalMismatch {
                entity,
                stored,
                scene,
            } => write!(
                formatter,
                "prefab override instance {entity} records local {stored} but the scene maps local {scene}",
            ),
            Self::SceneRequired => formatter.write_str(
                "prefab override segment requires a scene segment to prove its instance identity",
            ),
            Self::Scene(error) => write!(formatter, "{error}"),
            Self::Codec(error) => write!(formatter, "{error:?}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for PrefabSegmentError {}

impl From<CodecError> for PrefabSegmentError {
    fn from(error: CodecError) -> Self {
        Self::Codec(error)
    }
}

impl From<SceneSegmentError> for PrefabSegmentError {
    fn from(error: SceneSegmentError) -> Self {
        Self::Scene(error)
    }
}

/// Builds the version rejection for an override frame version.
///
/// The function states the `TooOld` / `FromNewer` distinction in exactly one
/// place: a version above the layout this build writes comes from a newer build
/// and is never downgraded, while a version below the first override layout that
/// was ever written is too old to interpret.
pub(crate) fn unsupported_prefab_version(
    layout: FormatVersion,
    found: FormatVersion,
) -> PrefabSegmentError {
    let reason = if found > layout {
        crate::format::VersionRejection::FromNewer
    } else {
        crate::format::VersionRejection::TooOld
    };
    PrefabSegmentError::UnsupportedVersion(UnsupportedVersion::new(
        FormatTag::Prefab,
        found,
        VersionRange::new(layout, layout),
        reason,
    ))
}

/// Returns the local id of `local` as a `u32`, when the scene id fits.
impl LocalInstanceId {
    /// Returns the local instance id narrowed to the scene's 32-bit space.
    ///
    /// The scene segment stores local ids as `u64`, so narrowing is fallible in
    /// principle; the override segment keeps the same narrowing in one place so
    /// a value that cannot address a template-local entity is rejected rather
    /// than truncated.
    fn index_as_u32(self) -> Option<u32> {
        u32::try_from(self.0).ok()
    }
}
