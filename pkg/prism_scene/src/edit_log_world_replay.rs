//! Replays recorded edits into a real [`World`], and compares a world back
//! against a [`SceneEditState`].
//!
//! [`crate::edit_log`] keeps component values as opaque, caller-canonicalized
//! bytes and replays them onto a pure-data state, because `prism_ecs::Component`
//! historically offered no encoding hook. `prism_ecs::component_codec` closes
//! that gap: a registered codec turns a component value into exactly one byte
//! string and back. This module uses those codecs to run the same record against
//! a real world and to prove the result equals the source world component by
//! component, byte by byte.
//!
//! Three properties are load bearing:
//!
//! 1. **One byte string per value.** Every write goes through
//!    [`ComponentCodec::verify`], which decodes the bytes, re-encodes the value
//!    and compares the two byte strings. Input that is not already canonical is
//!    rejected with the offset of the first difference; there is no tolerant
//!    parse. That is the same rule [`crate::edit_log`] enforces on its own wire
//!    form, applied here to component payloads.
//! 2. **No partial writes.** [`prepare_state_apply`] resolves bindings,
//!    component ids, budgets and canonicality against a shared borrow of the
//!    world and produces a plan; only [`PreparedStateApply::apply`] takes
//!    `&mut World`. A rejected plan therefore leaves the world untouched, down
//!    to `World::entity_count()`. This mirrors
//!    [`crate::entity_update::prepare_scene_tree`] and its apply counterpart.
//!    The plan is a *difference*: slots the state holds are installed, slots the
//!    world holds but the state does not are removed, slots that already agree
//!    are left alone. Applying the same state twice therefore performs no
//!    writes the second time.
//! 3. **Comparison is byte exact and ordered.** [`diff_states`] walks both
//!    states in `(instance, component)` order, so a difference report is itself
//!    deterministic: same inputs, same entries, same order.
//!
//! # What this module does not do
//!
//! A component codec only describes component payloads. The other three
//! [`EditOp`] variants — override sets, structural instance deltas and variant
//! anchors — are not component bytes, so they are folded into the state by
//! [`crate::edit_log::replay`] but never written into the world here.
//! [`ApplyReport::skipped_entries`] counts how many state entries were left for
//! the scene layer instead of quietly dropping them. Entity lifecycle (spawning
//! an instance for a new `instance` id) is the caller's job too: this module
//! binds ids to entities through [`WorldBindings`] and reports an unbound id as
//! [`WorldReplayError::UnboundInstance`] rather than allocating anything.

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use core::fmt;

use prism_ecs::component::ComponentId;
use prism_ecs::component_codec::{first_difference, CanonicalCodecError, ComponentCodec};
use prism_ecs::entity::Entity;
use prism_ecs::world::World;

use crate::edit_log::{
    replay, EditLogBudget, EditLogBudgetKind, EditLogError, EditOp, RecordedUnit, SceneEditState,
};

/// Maps the record's stable `instance` ids to entities in a live world.
///
/// The record format deliberately carries integer ids, not ECS handles, so that
/// a log written in one process can be replayed in another. This table is the
/// one piece of process-local state a replay needs: which live entity each id
/// names *here*.
///
/// Bindings are kept in a `BTreeMap`, so iteration order is the id order and that
/// order is part of every report this module produces.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorldBindings {
    entities: BTreeMap<u64, Entity>,
}

impl WorldBindings {
    /// Creates an empty table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Binds `instance` to `entity`, returning the entity it replaced.
    pub fn insert(&mut self, instance: u64, entity: Entity) -> Option<Entity> {
        self.entities.insert(instance, entity)
    }

    /// The entity bound to `instance`.
    #[must_use]
    pub fn get(&self, instance: u64) -> Option<Entity> {
        self.entities.get(&instance).copied()
    }

    /// Drops the binding for `instance`, returning the entity it named.
    pub fn remove(&mut self, instance: u64) -> Option<Entity> {
        self.entities.remove(&instance)
    }

    /// How many ids are bound.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entities.len()
    }

    /// Whether no id is bound.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    /// Every binding, ascending by instance id.
    pub fn iter(&self) -> impl Iterator<Item = (u64, Entity)> + '_ {
        self.entities
            .iter()
            .map(|(&instance, &entity)| (instance, entity))
    }
}

/// A rejected world replay or world/state comparison.
///
/// Variants are grouped by the layer that raised them: binding, component
/// identity, canonicality, budget, then the record layer itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorldReplayError {
    /// The record names an instance id this table does not bind.
    UnboundInstance {
        /// The unbound instance id.
        instance: u64,
    },
    /// The bound entity for `instance` is not live in the world.
    DeadEntity {
        /// Instance id from the record.
        instance: u64,
        /// The entity the table bound to it.
        entity: Entity,
    },
    /// The record names a component id that has no canonical codec, or whose id
    /// does not fit a [`ComponentId`].
    UnknownComponent {
        /// The component id from the record.
        component: u64,
    },
    /// The component has a codec, but the value the world holds cannot be
    /// encoded (for example a non-finite float, or a hook that returns `None`).
    NotEncodable {
        /// Instance id from the record.
        instance: u64,
        /// Component id from the record.
        component: u64,
    },
    /// The bytes are not a well-formed encoding of the component type.
    Malformed {
        /// Instance id from the record.
        instance: u64,
        /// Component id from the record.
        component: u64,
    },
    /// The bytes are well formed but not the unique spelling of that value.
    NonCanonical {
        /// Instance id from the record.
        instance: u64,
        /// Component id from the record.
        component: u64,
        /// Offset of the first byte that differs from the canonical spelling.
        offset: usize,
    },
    /// The codec belongs to a different component type than the record claims.
    TypeMismatch {
        /// Instance id from the record.
        instance: u64,
        /// Component id from the record.
        component: u64,
    },
    /// A budget was exhausted before the work was performed.
    Budget {
        /// Which budget ran out.
        kind: EditLogBudgetKind,
        /// The configured ceiling.
        limit: u64,
        /// The request that exceeded it.
        requested: u64,
    },
    /// The record layer rejected the input before any world access.
    Record(EditLogError),
}

impl fmt::Display for WorldReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnboundInstance { instance } => {
                write!(f, "instance {instance} has no world binding")
            }
            Self::DeadEntity { instance, entity } => {
                write!(f, "instance {instance} binds dead entity {entity:?}")
            }
            Self::UnknownComponent { component } => {
                write!(f, "component {component} has no canonical codec")
            }
            Self::NotEncodable {
                instance,
                component,
            } => write!(
                f,
                "component {component} of instance {instance} has no canonical encoding"
            ),
            Self::Malformed {
                instance,
                component,
            } => write!(
                f,
                "component {component} of instance {instance} is not a well-formed encoding"
            ),
            Self::NonCanonical {
                instance,
                component,
                offset,
            } => write!(
                f,
                "component {component} of instance {instance} is not canonical at byte {offset}"
            ),
            Self::TypeMismatch {
                instance,
                component,
            } => write!(
                f,
                "component {component} of instance {instance} decodes to another type"
            ),
            Self::Budget {
                kind,
                limit,
                requested,
            } => write!(
                f,
                "world replay budget `{}` exceeded: limit {limit}, requested {requested}",
                kind.label()
            ),
            Self::Record(error) => write!(f, "record rejected: {error}"),
        }
    }
}

impl core::error::Error for WorldReplayError {}

impl From<EditLogError> for WorldReplayError {
    fn from(error: EditLogError) -> Self {
        Self::Record(error)
    }
}

/// The codec registered for `component` in this world's registry.
fn component_codec(world: &World, component: u64) -> Result<ComponentCodec, WorldReplayError> {
    let index =
        u32::try_from(component).map_err(|_| WorldReplayError::UnknownComponent { component })?;
    let id = ComponentId::new(index);
    world
        .components()
        .canonical_codec(id)
        .cloned()
        .ok_or(WorldReplayError::UnknownComponent { component })
}

/// Turns a codec failure into a world-replay failure carrying its slot.
fn codec_error(
    error: CanonicalCodecError,
    instance: u64,
    component: u64,
    entity: Entity,
) -> WorldReplayError {
    match error {
        CanonicalCodecError::Unregistered { .. } => {
            WorldReplayError::UnknownComponent { component }
        }
        CanonicalCodecError::NotEncodable { .. } => WorldReplayError::NotEncodable {
            instance,
            component,
        },
        CanonicalCodecError::TypeMismatch { .. } => WorldReplayError::TypeMismatch {
            instance,
            component,
        },
        CanonicalCodecError::Malformed { .. } => WorldReplayError::Malformed {
            instance,
            component,
        },
        CanonicalCodecError::NonCanonical { offset, .. } => WorldReplayError::NonCanonical {
            instance,
            component,
            offset,
        },
        CanonicalCodecError::DeadEntity { .. } => WorldReplayError::DeadEntity { instance, entity },
    }
}

/// The three-dimensional [`EditLogBudget`], charged as a replay proceeds.
///
/// Every charge happens *before* the work it pays for, so a refused plan stops at
/// the first slot it cannot afford instead of finishing and failing afterwards.
struct Ledger {
    budget: EditLogBudget,
    units: u64,
    bytes: u64,
    work: u64,
}

impl Ledger {
    fn new(budget: EditLogBudget) -> Self {
        Self {
            budget,
            units: 0,
            bytes: 0,
            work: 0,
        }
    }

    /// Charges one slot against `units`.
    fn unit(&mut self) -> Result<(), WorldReplayError> {
        self.units = self.units.saturating_add(1);
        if self.units > self.budget.max_units {
            return Err(WorldReplayError::Budget {
                kind: EditLogBudgetKind::Units,
                limit: self.budget.max_units,
                requested: self.units,
            });
        }
        Ok(())
    }

    /// Charges `add` bytes against `bytes`.
    fn bytes(&mut self, add: u64) -> Result<(), WorldReplayError> {
        self.bytes = self.bytes.saturating_add(add);
        if self.bytes > self.budget.max_bytes {
            return Err(WorldReplayError::Budget {
                kind: EditLogBudgetKind::Bytes,
                limit: self.budget.max_bytes,
                requested: self.bytes,
            });
        }
        Ok(())
    }

    /// Charges one term against `work`.
    fn work(&mut self) -> Result<(), WorldReplayError> {
        self.work = self.work.saturating_add(1);
        if self.work > self.budget.max_work {
            return Err(WorldReplayError::Budget {
                kind: EditLogBudgetKind::Work,
                limit: self.budget.max_work,
                requested: self.work,
            });
        }
        Ok(())
    }
}

/// Appends every canonical slot the bound entities hold to `state`.
fn encode_into_state(
    state: &mut SceneEditState,
    world: &World,
    bindings: &WorldBindings,
    ledger: &mut Ledger,
) -> Result<(), WorldReplayError> {
    for (instance, entity) in bindings.iter() {
        if !world.contains(entity) {
            return Err(WorldReplayError::DeadEntity { instance, entity });
        }
        for codec in world.components().canonical_codecs() {
            ledger.work()?;
            let component = u64::from(codec.component().index());
            match codec.encode_entity(world, entity) {
                Ok(None) => {}
                Ok(Some(encoded)) => {
                    ledger.unit()?;
                    ledger.bytes(encoded.len() as u64)?;
                    state.apply(&EditOp::Value {
                        instance,
                        component,
                        forward: Some(encoded),
                        inverse: None,
                    });
                }
                Err(error) => return Err(codec_error(error, instance, component, entity)),
            }
        }
    }
    Ok(())
}

/// Encodes the bound entities into a declarative [`SceneEditState`].
///
/// Only components with a canonical codec appear in the result: a component that
/// declares none is outside the record's domain and is left out rather than
/// guessed at. A present component whose value cannot be encoded is an error
/// ([`WorldReplayError::NotEncodable`]), never a hole in the state that would
/// later read as "absent".
///
/// The state is the bridge between a live world and a record: encode a world,
/// replay a log onto it, encode the result, and the two states compare byte for
/// byte. That is how [`diff_state_against_world`] checks a replay.
///
/// # Errors
/// Returns an error for an unbound instance, a dead bound entity, an
/// unencodable value, or an exhausted budget. No partially built state escapes:
/// the state is local until the call returns.
pub fn state_from_world(
    world: &World,
    bindings: &WorldBindings,
    budget: EditLogBudget,
) -> Result<SceneEditState, WorldReplayError> {
    let mut state = SceneEditState::new();
    let mut ledger = Ledger::new(budget);
    encode_into_state(&mut state, world, bindings, &mut ledger)?;
    Ok(state)
}

/// One validated write: install these bytes, or remove the component.
#[derive(Clone, Debug)]
struct PreparedWrite {
    entity: Entity,
    instance: u64,
    component: u64,
    codec: ComponentCodec,
    bytes: Option<Vec<u8>>,
}

/// A validated plan that makes a world hold exactly a state's component slots.
///
/// Created by [`prepare_state_apply`], which performs every check that can fail
/// against a shared borrow of the world. Holding the plan therefore proves the
/// writes were accepted; [`Self::apply`] takes `&mut World` only to install them.
#[derive(Clone, Debug)]
pub struct PreparedStateApply {
    writes: Box<[PreparedWrite]>,
    bytes: u64,
    skipped_entries: u32,
}

impl PreparedStateApply {
    /// How many component slots the plan installs or removes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.writes.len()
    }

    /// Whether the world already holds the state, so applying writes nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.writes.is_empty()
    }

    /// Total canonical bytes the plan installs.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// State entries the plan deliberately does not write, because they are not
    /// component payloads: override sets, instance deltas and variant anchors.
    #[must_use]
    pub fn skipped_entries(&self) -> u32 {
        self.skipped_entries
    }

    /// The `(instance, component)` slots the plan touches, ascending.
    pub fn targets(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.writes
            .iter()
            .map(|write| (write.instance, write.component))
    }

    /// Installs the plan.
    ///
    /// Writes run in `(instance, component)` order, so the same plan against the
    /// same world always performs the same writes in the same sequence. The plan
    /// carries the codecs it validated against, so a later re-registration cannot
    /// change what a prepared plan writes.
    #[must_use]
    pub fn apply(self, world: &mut World) -> ApplyReport {
        let mut report = ApplyReport::default();
        for write in self.writes.iter() {
            match &write.bytes {
                Some(bytes) => match write.codec.apply(world, write.entity, bytes) {
                    Ok(()) => {
                        report.written += 1;
                        report.bytes = report.bytes.saturating_add(bytes.len() as u64);
                    }
                    // The world no longer holds this entity, or holds it under a
                    // different component type. Only reachable if the world was
                    // mutated between `prepare` and `apply`; counted, not hidden.
                    Err(_) => report.failed += 1,
                },
                None => {
                    if write.codec.remove(world, write.entity) {
                        report.removed += 1;
                    } else {
                        report.absent += 1;
                    }
                }
            }
        }
        report.skipped_entries = self.skipped_entries;
        report
    }
}

/// What one [`PreparedStateApply::apply`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApplyReport {
    /// Component slots installed with canonical bytes.
    pub written: u32,
    /// Component slots the plan removed that were present.
    pub removed: u32,
    /// Removal slots whose component was already absent.
    pub absent: u32,
    /// Writes the world refused, which requires it to have changed after the
    /// plan was validated.
    pub failed: u32,
    /// Canonical bytes installed.
    pub bytes: u64,
    /// State entries this module does not write (overrides, instances, anchors),
    /// left for the scene layer.
    pub skipped_entries: u32,
}

impl ApplyReport {
    /// Whether every write landed and nothing was refused.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.failed == 0
    }
}

/// Validates making `world` hold exactly `state`, without touching it.
///
/// The plan is the difference between the two: a slot only the state holds is
/// installed, a slot only the world holds is removed, and a slot both hold with
/// identical bytes needs no write. Every installed payload is verified to be the
/// unique canonical spelling of its value before the plan exists.
///
/// Budgets are charged as the plan is built — encoding the world, verifying each
/// payload, and each resulting write — so a refused plan has performed no world
/// write and allocated no state.
///
/// # Errors
/// Returns [`WorldReplayError::UnboundInstance`], `DeadEntity`,
/// `UnknownComponent`, `Malformed`, `NonCanonical`, `TypeMismatch` or `Budget`.
pub fn prepare_state_apply(
    state: &SceneEditState,
    world: &World,
    bindings: &WorldBindings,
    budget: EditLogBudget,
) -> Result<PreparedStateApply, WorldReplayError> {
    let mut ledger = Ledger::new(budget);
    let mut current = SceneEditState::new();
    encode_into_state(&mut current, world, bindings, &mut ledger)?;

    let mut expected: BTreeMap<(u64, u64), &[u8]> = BTreeMap::new();
    for (instance, component, bytes) in state.values() {
        expected.insert((instance, component), bytes);
    }
    let mut actual: BTreeMap<(u64, u64), &[u8]> = BTreeMap::new();
    for (instance, component, bytes) in current.values() {
        actual.insert((instance, component), bytes);
    }
    let mut keys: BTreeSet<(u64, u64)> = BTreeSet::new();
    keys.extend(expected.keys().copied());
    keys.extend(actual.keys().copied());

    let mut writes: Vec<PreparedWrite> = Vec::new();
    let mut bytes = 0u64;
    for (instance, component) in keys {
        match (
            expected.get(&(instance, component)),
            actual.get(&(instance, component)),
        ) {
            (Some(wanted), Some(have)) if *wanted == *have => continue,
            (Some(wanted), _) => {
                ledger.unit()?;
                ledger.bytes(wanted.len() as u64)?;
                ledger.work()?;
                let entity = bindings
                    .get(instance)
                    .ok_or(WorldReplayError::UnboundInstance { instance })?;
                let codec = component_codec(world, component)?;
                codec
                    .verify(wanted)
                    .map_err(|error| codec_error(error, instance, component, entity))?;
                bytes = bytes.saturating_add(wanted.len() as u64);
                writes.push(PreparedWrite {
                    entity,
                    instance,
                    component,
                    codec,
                    bytes: Some((*wanted).to_vec()),
                });
            }
            (None, Some(_)) => {
                ledger.unit()?;
                ledger.work()?;
                let entity = bindings
                    .get(instance)
                    .ok_or(WorldReplayError::UnboundInstance { instance })?;
                let codec = component_codec(world, component)?;
                writes.push(PreparedWrite {
                    entity,
                    instance,
                    component,
                    codec,
                    bytes: None,
                });
            }
            (None, None) => {}
        }
    }
    let skipped_entries =
        state.override_count() as u32 + state.instance_count() as u32 + state.anchor_count() as u32;
    Ok(PreparedStateApply {
        writes: writes.into_boxed_slice(),
        bytes,
        skipped_entries,
    })
}

/// Replays `units` onto `baseline` and makes `world` hold the result.
///
/// Composition of [`replay`] (the record layer's forward fold) and
/// [`prepare_state_apply`]: the replay must first produce a state, which is then
/// validated in full before a single component is written. A failure in either
/// half leaves the world untouched.
///
/// Returns the applied report together with the replayed state, so a caller can
/// diff it against the state it expected without replaying twice.
///
/// # Errors
/// Returns [`WorldReplayError::Record`] for a rejected record sequence (including
/// non-increasing unit ids), and the errors of [`prepare_state_apply`].
pub fn replay_units_into_world(
    world: &mut World,
    bindings: &WorldBindings,
    baseline: &SceneEditState,
    units: &[RecordedUnit],
    budget: EditLogBudget,
) -> Result<(ApplyReport, SceneEditState), WorldReplayError> {
    let state = replay(baseline, units)?;
    let prepared = prepare_state_apply(&state, world, bindings, budget)?;
    let report = prepared.apply(world);
    Ok((report, state))
}

/// How one slot differs between two states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffKind {
    /// The slot exists only in the expected state.
    Missing,
    /// The slot exists only in the actual state.
    Unexpected,
    /// Both sides hold bytes, and the bytes differ.
    Bytes,
}

impl DiffKind {
    /// The stable label used in reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Missing => "missing",
            Self::Unexpected => "unexpected",
            Self::Bytes => "bytes",
        }
    }
}

/// One differing component slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateDiffEntry {
    /// Instance id the slot belongs to.
    pub instance: u64,
    /// Component id of the slot.
    pub component: u64,
    /// What kind of difference this is.
    pub kind: DiffKind,
    /// For [`DiffKind::Bytes`], the first byte that differs; for
    /// [`DiffKind::Missing`], the length of the expected bytes; otherwise `0`.
    pub offset: usize,
    /// Length of the expected bytes, or `0` when the slot is unexpected.
    pub expected_len: usize,
    /// Length of the actual bytes, or `0` when the slot is missing.
    pub actual_len: usize,
}

impl fmt::Display for StateDiffEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "instance {} component {} {} at byte {} (expected {} bytes, actual {} bytes)",
            self.instance,
            self.component,
            self.kind.label(),
            self.offset,
            self.expected_len,
            self.actual_len
        )
    }
}

/// Every component slot that differs between two states, in slot order.
///
/// Only component-value slots are compared. Override sets, instance deltas and
/// variant anchors are not component bytes and are compared by the scene layer
/// that owns their semantics.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StateDiff {
    entries: Box<[StateDiffEntry]>,
}

impl StateDiff {
    /// The differing slots, ascending by `(instance, component)`.
    #[must_use]
    pub fn entries(&self) -> &[StateDiffEntry] {
        &self.entries
    }

    /// How many slots differ.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the two states hold identical component slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl fmt::Display for StateDiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} differing component slot(s)", self.entries.len())?;
        for entry in self.entries.iter() {
            write!(f, "\n  {entry}")?;
        }
        Ok(())
    }
}

/// Compares two states slot by slot, byte by byte.
///
/// Both sides are walked in `(instance, component)` order, so the report is a
/// deterministic function of the two states — not of how either was built.
///
/// Absent and present-but-empty are different: a slot only one side holds is
/// [`DiffKind::Missing`] or [`DiffKind::Unexpected`], never an empty comparison.
#[must_use]
pub fn diff_states(expected: &SceneEditState, actual: &SceneEditState) -> StateDiff {
    let mut expected_slots: BTreeMap<(u64, u64), &[u8]> = BTreeMap::new();
    for (instance, component, bytes) in expected.values() {
        expected_slots.insert((instance, component), bytes);
    }
    let mut actual_slots: BTreeMap<(u64, u64), &[u8]> = BTreeMap::new();
    for (instance, component, bytes) in actual.values() {
        actual_slots.insert((instance, component), bytes);
    }
    let mut entries: Vec<StateDiffEntry> = Vec::new();
    for (&(instance, component), &expected_bytes) in expected_slots.iter() {
        match actual_slots.get(&(instance, component)) {
            None => entries.push(StateDiffEntry {
                instance,
                component,
                kind: DiffKind::Missing,
                offset: expected_bytes.len(),
                expected_len: expected_bytes.len(),
                actual_len: 0,
            }),
            Some(&actual_bytes) => {
                if expected_bytes != actual_bytes {
                    entries.push(StateDiffEntry {
                        instance,
                        component,
                        kind: DiffKind::Bytes,
                        offset: first_difference(expected_bytes, actual_bytes),
                        expected_len: expected_bytes.len(),
                        actual_len: actual_bytes.len(),
                    });
                }
            }
        }
    }
    for (&(instance, component), &actual_bytes) in actual_slots.iter() {
        if expected_slots.contains_key(&(instance, component)) {
            continue;
        }
        entries.push(StateDiffEntry {
            instance,
            component,
            kind: DiffKind::Unexpected,
            offset: 0,
            expected_len: 0,
            actual_len: actual_bytes.len(),
        });
    }
    entries.sort_unstable_by_key(|entry| (entry.instance, entry.component));
    StateDiff {
        entries: entries.into_boxed_slice(),
    }
}

/// Encodes `world` and compares it against `state`.
///
/// This is the equivalence check the record layer cannot perform on its own:
/// replay a log into a world, then ask whether that world holds exactly the state
/// the record describes. Any difference names the instance, the component, the
/// kind of difference and the byte offset.
///
/// # Errors
/// Returns the errors of [`state_from_world`].
pub fn diff_state_against_world(
    state: &SceneEditState,
    world: &World,
    bindings: &WorldBindings,
    budget: EditLogBudget,
) -> Result<StateDiff, WorldReplayError> {
    let actual = state_from_world(world, bindings, budget)?;
    Ok(diff_states(state, &actual))
}

/// Whether `world` holds exactly `state`, component by component.
///
/// # Errors
/// Returns the errors of [`state_from_world`].
pub fn world_matches_state(
    state: &SceneEditState,
    world: &World,
    bindings: &WorldBindings,
    budget: EditLogBudget,
) -> Result<bool, WorldReplayError> {
    Ok(diff_state_against_world(state, world, bindings, budget)?.is_empty())
}
