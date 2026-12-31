//! Edit transactions and a bounded undo/redo journal (design §16).
//!
//! # What this module is for
//!
//! Every write path in this crate has the same shape: validate against
//! `&World`, then commit at one infallible point. An editor needs the same
//! guarantee one level up, because a drag gesture is not one write but a dozen:
//! the whole gesture must land or not, and it must be reversible as a whole.
//! [`EditHistory`] provides exactly that — [`EditHistory::begin`],
//! [`EditHistory::apply`], [`EditHistory::commit`] and
//! [`EditHistory::rollback`] — on top of the existing single-point write
//! primitives ([`ComponentWrite`], [`spawn_nested_typed`],
//! [`despawn_tree`](SceneTreeSpawn::despawn_tree),
//! [`apply_prepared_hot_reload`]).
//!
//! # Commands carry their own inverse
//!
//! An [`EditCommand`] is built *before* it is applied and against a `&World`, so
//! every value the inverse needs is read at that moment and baked into the
//! command: the previous component value, the previous anchor [`SceneInstance`],
//! the live tree handle. Undo never re-scans the world to guess what the old
//! state was, and redo never re-derives the edit; both directions are captured
//! operations that can be replayed in a loop.
//!
//! # Reversibility is part of the type
//!
//! An edit that has no exact inverse cannot be expressed as a
//! [`ReversibleEdit`]: its field is private and
//! [`EditCommand::into_reversible`] is the only constructor. So
//! [`EditHistory::apply`] — whose parameter is a `ReversibleEdit` — cannot even
//! be *called* with such an edit. The escape hatch is explicit and loud:
//! [`EditHistory::apply_barrier`] applies a non-reversible edit and clears both
//! stacks first, and the returned [`BarrierReceipt`] reports
//! `reversibility: Irreversible(..)`.
//!
//! # Budgets are fail-closed
//!
//! Four limits are checked *before* the first byte of the edit is written:
//! commands per transaction, undo depth, bytes per command and total bytes (see
//! [`EditLimits`]). A violation returns [`EditError::Budget`] and leaves the
//! world — and, when it happens mid-transaction, every already-applied step —
//! untouched, because [`EditHistory::apply`] aborts the open transaction on any
//! failure.
//!
//! # Determinism
//!
//! Nothing here iterates a hash map, reads the clock or depends on allocation
//! addresses; the same command sequence built against two equal worlds performs
//! the same writes in the same order.

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::mem::size_of;

use prism_asset::StableGuid;
use prism_ecs::component::{Component, ComponentId};
use prism_ecs::entity::Entity;
use prism_ecs::world::World;

use crate::edit_log::{EditLogError, EditRecord, RecordedUnit};
use crate::entity_update::ComponentWrite;
use crate::instance::SceneInstance;
use crate::nested_cascade::InstanceVariant;
use crate::nested_runtime::{
    spawn_nested_typed, NestedSceneProvider, NestedSpawnLimits, SceneTreeSpawn,
};
use crate::template_hot_reload::{apply_prepared_hot_reload, PreparedReload};

/// Bytes a component edit is charged for, on top of its payload copies.
///
/// The figure is a deterministic policy constant, not a measurement: an edit
/// journal must be able to refuse an edit before allocating it, and
/// `size_of`-based accounting is the only kind that is stable across machines.
const COMPONENT_EDIT_OVERHEAD: usize = 64;
/// Bytes an instance insert or removal is charged for, beyond its handles.
const INSTANCE_EDIT_OVERHEAD: usize = 96;
/// Bytes a variant switch is charged for, on top of its two anchors.
const VARIANT_EDIT_OVERHEAD: usize = 32;
/// Bytes one prepared reload item is charged for.
const RELOAD_ITEM_BYTES: usize = 128;

/// What kind of edit a command performs.
///
/// The kind is reported in receipts and errors, so a caller can tell a refused
/// component write from a refused instance spawn without matching on payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditKind {
    /// A typed component write (or removal) on a live entity.
    ComponentWrite,
    /// An instance spawn.
    InstanceInsert,
    /// An instance removal.
    InstanceRemove,
    /// A variant switch on a live instance anchor.
    VariantSwitch,
    /// A prepared template hot reload.
    TemplateReload,
}

/// Why an edit has no exact inverse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrreversibleReason {
    /// The edit needs a provider result the caller did not supply — for example
    /// an [`InstanceRestorer`] for a removal, which is the only thing that can
    /// rebuild the tree from its descriptor.
    ExternalProvider,
    /// The edit consumes a type-erased prepared payload (a
    /// [`PreparedReload`]) whose forward direction cannot be inverted at all.
    TypeErasedPayload,
}

/// Whether, and how exactly, an edit can be undone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reversibility {
    /// The inverse restores every value *and* every entity handle.
    Exact,
    /// The inverse restores content, but entities the edit created come back
    /// with fresh handles: a spawn/despawn pair cannot resurrect a handle the
    /// allocator already retired.
    IdentityChanging,
    /// No inverse exists; only [`EditHistory::apply_barrier`] accepts such an
    /// edit, and it clears the journal first.
    Irreversible(IrreversibleReason),
}

/// One of the four fail-closed edit budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetScope {
    /// [`EditLimits::max_commands_per_transaction`].
    CommandsPerTransaction,
    /// [`EditLimits::max_undo_units`].
    UndoDepth,
    /// [`EditLimits::max_command_bytes`].
    CommandBytes,
    /// [`EditLimits::max_total_bytes`].
    TotalBytes,
}

/// What to do when a unit would push the undo stack past its depth or byte
/// budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverflowPolicy {
    /// Refuse the edit before it is written (the default, and the only policy
    /// that can never lose history silently).
    Reject,
    /// Evict the oldest undo units until the new unit fits, and report the
    /// eviction count in the [`CommitReceipt`].
    EvictOldest,
}

/// The four fail-closed limits of an edit journal, plus the overflow policy.
///
/// The byte limits count *policy* bytes, not allocator bytes: each command
/// charges a fixed overhead plus the payload sizes it captures (see the
/// `*_OVERHEAD` constants in this module). A zero limit refuses everything, which
/// is a legal configuration and is how a caller disables a feature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EditLimits {
    /// Maximum number of commands a single transaction may apply.
    pub max_commands_per_transaction: usize,
    /// Maximum number of undo units kept on the undo stack.
    pub max_undo_units: usize,
    /// Maximum charged bytes of a single command.
    pub max_command_bytes: usize,
    /// Maximum charged bytes of the undo *and* redo stacks together.
    pub max_total_bytes: usize,
    /// What to do when a unit does not fit the depth or byte budget.
    pub overflow: OverflowPolicy,
}

impl Default for EditLimits {
    fn default() -> Self {
        Self {
            max_commands_per_transaction: 64,
            max_undo_units: 128,
            max_command_bytes: 1 << 20,
            max_total_bytes: 8 << 20,
            overflow: OverflowPolicy::Reject,
        }
    }
}

/// Why an edit could not be built, applied, undone or redone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EditError {
    /// The operation needs an open transaction and there is none.
    NoTransaction,
    /// The operation needs a closed journal and a transaction is open.
    TransactionOpen,
    /// The journal is poisoned: an inverse step reported no change, so the
    /// world no longer matches either stack and both have been dropped.
    Poisoned,
    /// There is no undo unit to undo.
    NothingToUndo,
    /// There is no redo unit to redo.
    NothingToRedo,
    /// The command targets an entity the world does not contain.
    NoSuchEntity(Entity),
    /// The command targets a component the entity does not carry.
    NoSuchComponent {
        /// The entity that was inspected.
        entity: Entity,
        /// The component type that was expected on it.
        component: ComponentId,
    },
    /// A scene tree has no live root to anchor the edit on.
    NoSuchInstance,
    /// The component type has never been registered in the world, so no write
    /// for it can be prepared.
    UnregisteredComponent,
    /// The nested provider could not resolve the requested template.
    ProviderUnavailable,
    /// The world drifted away from the state the command was built against.
    Diverged(EditKind),
    /// A budget refused the edit before anything was written.
    Budget {
        /// Which of the four budgets refused it.
        scope: BudgetScope,
        /// The configured limit.
        limit: usize,
        /// What the edit would have needed.
        requested: usize,
    },
    /// The edit has no exact inverse and cannot enter the journal.
    Irreversible {
        /// The edit kind that was refused.
        kind: EditKind,
        /// Why it has no inverse.
        reason: IrreversibleReason,
    },
    /// A captured operation reported that the world did not change, so the
    /// surrounding transaction (or the journal) was abandoned.
    Rejected {
        /// The edit kind whose operation was refused.
        kind: EditKind,
    },
}

/// One captured world operation.
///
/// Reversible edits use [`Op::Repeat`] in *both* directions, so undo and redo
/// can each run any number of times without re-reading the world. Only a
/// barrier edit (irreversible, applied through
/// [`EditHistory::apply_barrier`]) uses [`Op::Once`].
enum Op {
    /// Runs at most once; used only by irreversible edits.
    Once(Box<dyn FnOnce(&mut World) -> bool>),
    /// Runs any number of times.
    Repeat(Box<dyn FnMut(&mut World) -> bool>),
}

impl Op {
    /// Runs the operation once, handing it back when it can run again.
    fn invoke(self, world: &mut World) -> (bool, Option<Self>) {
        match self {
            Self::Repeat(mut run) => {
                let ok = run(world);
                (ok, Some(Self::Repeat(run)))
            }
            Self::Once(run) => (run(world), None),
        }
    }

    /// Runs the operation in place; a one-shot operation reports no change.
    fn repeat(&mut self, world: &mut World) -> bool {
        match self {
            Self::Repeat(run) => run(world),
            Self::Once(_) => false,
        }
    }
}

/// An edit that has been validated and captured, ready to be written.
struct PreparedEdit {
    kind: EditKind,
    forward: Op,
    inverse: Option<Op>,
    bytes: usize,
    reversibility: Reversibility,
    /// The declarative record the command carried, if any.
    ///
    /// It travels with the prepared edit rather than staying on the command so
    /// that the recorded form of a unit is captured at *prepare* time, next to
    /// the closures that describe the same transition.
    record: Option<EditRecord>,
    /// Whatever the forward run produced and the journal cannot remember.
    ///
    /// A reversible edit produces nothing the journal needs to report (its
    /// inverse already describes the world), but a barrier run of a reload
    /// produces the refreshed tree handles. Dropping those would leave live
    /// entities no handle points at, so the barrier collects them here and hands
    /// them back in its receipt.
    products: Option<Box<dyn FnOnce() -> Vec<SceneTreeSpawn>>>,
}

/// One reversible command, ready to be handed to [`EditHistory::apply`].
///
/// The struct has no public constructor: [`EditCommand::into_reversible`] is the
/// only way to obtain one, which is what makes "an edit in this journal is
/// reversible" a property of the type rather than of a flag.
pub struct ReversibleEdit {
    command: EditCommand,
}

impl ReversibleEdit {
    /// The kind of edit this command performs.
    #[must_use]
    pub fn kind(&self) -> EditKind {
        self.command.kind()
    }

    /// Whether the inverse is exact or merely content-preserving.
    ///
    /// Never [`Reversibility::Irreversible`]: that case cannot produce a
    /// `ReversibleEdit` in the first place.
    #[must_use]
    pub fn reversibility(&self) -> Reversibility {
        self.command.reversibility()
    }
}

/// An edit that was refused by [`EditCommand::into_reversible`].
///
/// The command is handed back rather than dropped, because an irreversible edit
/// may own a prepared payload whose staged generation would otherwise leak:
/// call [`discard`](IrreversibleEdit::discard) to release it, or
/// [`into_command`](IrreversibleEdit::into_command) to run it through
/// [`EditHistory::apply_barrier`].
pub struct IrreversibleEdit {
    kind: EditKind,
    reason: IrreversibleReason,
    // Boxed: the payload is only ever handed back to the caller, so keeping it
    // out of line keeps the `Err` arm of `into_reversible` small.
    command: Box<EditCommand>,
}

impl core::fmt::Debug for IrreversibleEdit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IrreversibleEdit")
            .field("kind", &self.kind)
            .field("reason", &self.reason)
            .finish()
    }
}

impl IrreversibleEdit {
    /// The kind of edit that was refused.
    #[must_use]
    pub fn kind(&self) -> EditKind {
        self.kind
    }

    /// Why no exact inverse can be constructed.
    #[must_use]
    pub fn reason(&self) -> IrreversibleReason {
        self.reason
    }

    /// The refusal as an [`EditError::Irreversible`], for callers that only
    /// report.
    #[must_use]
    pub fn as_error(&self) -> EditError {
        EditError::Irreversible {
            kind: self.kind,
            reason: self.reason,
        }
    }

    /// Returns the edit so it can be run through
    /// [`EditHistory::apply_barrier`].
    #[must_use]
    pub fn into_command(self) -> EditCommand {
        *self.command
    }

    /// Releases everything the refused edit still owns, leaving the world
    /// untouched.
    ///
    /// This is the zero-change path after a refusal: a prepared reload holds a
    /// staged generation that would leak into
    /// [`abandoned_nested_stage_leaks`](crate::nested_runtime::abandoned_nested_stage_leaks)
    /// if it were simply dropped. The call returns the trees it reclaimed, so a
    /// caller can keep working with them.
    pub fn discard(self, world: &mut World) -> Vec<SceneTreeSpawn> {
        match self.command.body {
            CommandBody::Reload(edit) => edit.prepared.discard(world),
            CommandBody::Remove(edit) => {
                let taken = edit.slot.borrow_mut().take();
                taken.into_iter().collect()
            }
            CommandBody::Component(_) | CommandBody::Insert(_) | CommandBody::Variant(_) => {
                Vec::new()
            }
        }
    }
}

/// Rebuilds a scene tree from the descriptor of a removed instance.
///
/// A removal cannot be undone from the world alone: the entities are gone and
/// their `Entity` handles cannot be recycled, so the tree has to be created
/// again from its [`SceneInstance`] descriptor. Only the caller knows how —
/// which template, which provider, which override replay — so it supplies the
/// recipe and this crate records it in the command. Without a restorer the
/// removal is [`Reversibility::Irreversible`] and cannot be applied reversibly
/// at all.
pub trait InstanceRestorer {
    /// Re-creates the tree `instance` describes.
    ///
    /// Must return `None` on failure instead of panicking, and must be callable
    /// repeatedly: `undo` runs it after every `redo` of the same removal.
    fn restore(&self, world: &mut World, instance: &SceneInstance) -> Option<SceneTreeSpawn>;
}

/// Writes one type-erased component value through [`ComponentWrite`].
///
/// Every component edit in this module goes through this helper, so the journal
/// reuses the single-point write primitive `EntityUpdate` commits with instead
/// of touching the world behind its back.
fn write_value<C: Component + Clone>(world: &mut World, entity: Entity, value: Option<&C>) -> bool {
    match value {
        Some(value) => {
            let Some(write) = ComponentWrite::insert::<C>(world, value.clone()) else {
                return false;
            };
            write.apply(world, entity)
        }
        None => {
            let Some(write) = ComponentWrite::remove::<C>(world) else {
                return false;
            };
            write.apply(world, entity)
        }
    }
}

/// Probes whether `entity` carries `C`, without naming `C` at the call site.
fn has_component<C: Component>(world: &World, entity: Entity) -> bool {
    world.has::<C>(entity)
}

/// The bytes a component edit is charged for.
fn component_edit_bytes<C: Component>() -> usize {
    COMPONENT_EDIT_OVERHEAD
        .saturating_add(size_of::<C>().saturating_mul(2))
        .saturating_add(size_of::<Entity>())
}

/// The bytes an instance edit is charged for.
fn instance_edit_bytes(restorer: bool) -> usize {
    let base = INSTANCE_EDIT_OVERHEAD
        .saturating_add(size_of::<SceneTreeSpawn>())
        .saturating_add(size_of::<SceneInstance>());
    if restorer {
        base.saturating_add(size_of::<SceneInstance>())
    } else {
        base
    }
}

/// A typed component write (or removal) on one live entity.
struct ComponentEdit {
    target: Entity,
    component: ComponentId,
    was_present: bool,
    probe: fn(&World, Entity) -> bool,
    forward: Op,
    inverse: Op,
    bytes: usize,
}

/// An instance spawn from a re-openable provider.
struct InsertEdit {
    template: StableGuid,
    validate: Box<dyn Fn() -> bool>,
    forward: Op,
    inverse: Op,
    bytes: usize,
}

/// An instance removal, optionally with the recipe needed to undo it.
struct RemoveEdit {
    root: Entity,
    has_restorer: bool,
    /// The live tree handle the removal owns until it runs.
    slot: Rc<RefCell<Option<SceneTreeSpawn>>>,
    forward: Op,
    inverse: Option<Op>,
    bytes: usize,
}

/// A variant switch on one live instance anchor.
struct VariantEdit {
    target: Entity,
    forward: Op,
    inverse: Op,
    bytes: usize,
}

/// A prepared template hot reload, which has no inverse at all.
struct ReloadEdit {
    prepared: PreparedReload,
}

/// The payload of an [`EditCommand`].
enum CommandBody {
    Component(ComponentEdit),
    Insert(InsertEdit),
    Remove(RemoveEdit),
    Variant(VariantEdit),
    Reload(Box<ReloadEdit>),
}

/// One editor edit, in the form the journal accepts.
///
/// Commands are built against a `&World` and capture everything their inverse
/// needs; see the module documentation. Build one with
/// [`set_component`](EditCommand::set_component),
/// [`clear_component`](EditCommand::clear_component),
/// [`insert_instance`](EditCommand::insert_instance),
/// [`remove_instance`](EditCommand::remove_instance),
/// [`switch_variant`](EditCommand::switch_variant) or
/// [`apply_hot_reload`](EditCommand::apply_hot_reload).
pub struct EditCommand {
    body: CommandBody,
    /// The declarative description of this command, when the caller supplied
    /// one.
    ///
    /// The journal's own record of an edit is a pair of closures, which cannot
    /// cross a process boundary. A command that carries an
    /// [`EditRecord`](crate::edit_log::EditRecord) can therefore be written to
    /// the edit log and replayed later; a command without one is still a valid
    /// in-memory edit, but the unit it ends up in is reported as unrecorded by
    /// [`EditHistory::recorded_units`].
    record: Option<EditRecord>,
}

impl EditCommand {
    /// Wraps a command body with no persistable record.
    fn new(body: CommandBody) -> Self {
        Self { body, record: None }
    }

    /// Attaches the declarative record that makes this command persistable.
    ///
    /// The record describes the same transition as the command's closures. The
    /// journal does not cross-check the two — a caller that describes a
    /// different transition gets a log that replays to a different state — so
    /// the pairing belongs in the same expression that builds the command.
    ///
    /// A record is optional because a reload has no exact inverse to describe.
    /// [`EditHistory::recorded_units`] refuses such a unit rather than writing a
    /// half-described one.
    #[must_use]
    pub fn with_record(mut self, record: EditRecord) -> Self {
        self.record = Some(record);
        self
    }

    /// The declarative record attached to this command, if any.
    #[must_use]
    pub fn recorded(&self) -> Option<&EditRecord> {
        self.record.as_ref()
    }

    /// Sets component `C` on `entity` to `value`, remembering the old value.
    ///
    /// The old value is read here, while the command is built, so the inverse is
    /// an exact write-back and not a guess. When the entity does not carry `C`
    /// yet, the inverse is a removal.
    ///
    /// # Errors
    /// Returns [`EditError::UnregisteredComponent`] when `C` was never registered
    /// in `world`, and [`EditError::NoSuchEntity`] when `entity` is not live.
    pub fn set_component<C: Component + Clone>(
        world: &World,
        entity: Entity,
        value: C,
    ) -> Result<Self, EditError> {
        let component = world
            .components()
            .id_of::<C>()
            .ok_or(EditError::UnregisteredComponent)?;
        if !world.contains(entity) {
            return Err(EditError::NoSuchEntity(entity));
        }
        let previous = world.get::<C>(entity).cloned();
        let was_present = previous.is_some();
        let forward = Op::Repeat(Box::new(move |world: &mut World| {
            write_value::<C>(world, entity, Some(&value))
        }));
        let inverse = Op::Repeat(Box::new(move |world: &mut World| {
            write_value::<C>(world, entity, previous.as_ref())
        }));
        Ok(Self::new(CommandBody::Component(ComponentEdit {
            target: entity,
            component,
            was_present,
            probe: has_component::<C>,
            forward,
            inverse,
            bytes: component_edit_bytes::<C>(),
        })))
    }

    /// Removes component `C` from `entity`, remembering the removed value.
    ///
    /// # Errors
    /// Returns [`EditError::UnregisteredComponent`] when `C` was never registered
    /// in `world`, [`EditError::NoSuchEntity`] when `entity` is not live, and
    /// [`EditError::NoSuchComponent`] when the entity does not carry `C` (there
    /// would be nothing to undo).
    pub fn clear_component<C: Component + Clone>(
        world: &World,
        entity: Entity,
    ) -> Result<Self, EditError> {
        let component = world
            .components()
            .id_of::<C>()
            .ok_or(EditError::UnregisteredComponent)?;
        if !world.contains(entity) {
            return Err(EditError::NoSuchEntity(entity));
        }
        let Some(previous) = world.get::<C>(entity).cloned() else {
            return Err(EditError::NoSuchComponent { entity, component });
        };
        let forward = Op::Repeat(Box::new(move |world: &mut World| {
            write_value::<C>(world, entity, None)
        }));
        let inverse = Op::Repeat(Box::new(move |world: &mut World| {
            write_value::<C>(world, entity, Some(&previous))
        }));
        Ok(Self::new(CommandBody::Component(ComponentEdit {
            target: entity,
            component,
            was_present: true,
            probe: has_component::<C>,
            forward,
            inverse,
            bytes: component_edit_bytes::<C>(),
        })))
    }

    /// Spawns one nested instance of `template` through `provider`.
    ///
    /// The provider is kept, because a redo has to spawn again: a spawn cannot be
    /// replayed from a captured tree handle, only re-requested. The undo side
    /// despawns whichever tree the last run produced (recorded in a shared
    /// slot), so undo, redo and undo again all stay correct.
    ///
    /// The edit is [`Reversibility::IdentityChanging`]: the content comes back on
    /// undo but the handles are new.
    ///
    /// # Errors
    /// Returns [`EditError::ProviderUnavailable`] when `provider` cannot resolve
    /// `template`.
    pub fn insert_instance<P: NestedSceneProvider + 'static>(
        template: StableGuid,
        provider: P,
        limits: NestedSpawnLimits,
    ) -> Result<Self, EditError> {
        if provider.template(template).is_none() {
            return Err(EditError::ProviderUnavailable);
        }
        let provider = Rc::new(provider);
        let slot: Rc<RefCell<Option<SceneTreeSpawn>>> = Rc::new(RefCell::new(None));
        let probe = Rc::clone(&provider);
        let validate = Box::new(move || probe.template(template).is_some());
        let spawner = Rc::clone(&provider);
        let spawn_slot = Rc::clone(&slot);
        let forward = Op::Repeat(Box::new(move |world: &mut World| {
            let Some(scene) = spawner.template(template) else {
                return false;
            };
            let Ok(plan) = spawner.typed_plan(template) else {
                return false;
            };
            match spawn_nested_typed(world, scene, plan, &*spawner, limits) {
                Ok(tree) => {
                    *spawn_slot.borrow_mut() = Some(tree);
                    true
                }
                Err(_) => false,
            }
        }));
        let despawn_slot = Rc::clone(&slot);
        let inverse = Op::Repeat(Box::new(move |world: &mut World| {
            let taken = despawn_slot.borrow_mut().take();
            let Some(tree) = taken else {
                return false;
            };
            let _ = tree.despawn_tree(world);
            true
        }));
        Ok(Self::new(CommandBody::Insert(InsertEdit {
            template,
            validate,
            forward,
            inverse,
            bytes: instance_edit_bytes(false),
        })))
    }

    /// Removes one live scene tree, optionally recording how to rebuild it.
    ///
    /// With `restorer` the edit is [`Reversibility::IdentityChanging`] and can be
    /// applied and undone. Without it the removal has no inverse — nothing in the
    /// world remembers the template or provider that could recreate the tree — so
    /// [`into_reversible`](EditCommand::into_reversible) refuses it with
    /// [`IrreversibleReason::ExternalProvider`].
    ///
    /// # Errors
    /// Returns [`EditError::NoSuchInstance`] when the tree's root is not a live
    /// entity carrying a [`SceneInstance`].
    pub fn remove_instance(
        world: &World,
        tree: SceneTreeSpawn,
        restorer: Option<Box<dyn InstanceRestorer>>,
    ) -> Result<Self, EditError> {
        let Some(root) = tree.root.root else {
            return Err(EditError::NoSuchInstance);
        };
        let Some(instance) = world.get::<SceneInstance>(root).cloned() else {
            return Err(EditError::NoSuchInstance);
        };
        let slot: Rc<RefCell<Option<SceneTreeSpawn>>> = Rc::new(RefCell::new(Some(tree)));
        let forward_slot = Rc::clone(&slot);
        let forward = Op::Repeat(Box::new(move |world: &mut World| {
            // Validate the tree the slot holds *now*, not the handle captured at
            // construction time: after an undo the restorer handed back a fresh
            // tree, and the original root is long retired.
            let taken = forward_slot.borrow_mut().take();
            let Some(tree) = taken else {
                return false;
            };
            let Some(live) = tree.root.root else {
                return false;
            };
            if !world.contains(live) {
                return false;
            }
            let _ = tree.despawn_tree(world);
            true
        }));
        let has_restorer = restorer.is_some();
        let inverse = restorer.map(|restorer| {
            let restore_slot = Rc::clone(&slot);
            Op::Repeat(Box::new(move |world: &mut World| {
                let Some(tree) = restorer.restore(world, &instance) else {
                    return false;
                };
                *restore_slot.borrow_mut() = Some(tree);
                true
            }))
        });
        Ok(Self::new(CommandBody::Remove(RemoveEdit {
            root,
            has_restorer,
            slot,
            forward,
            inverse,
            bytes: instance_edit_bytes(has_restorer),
        })))
    }

    /// Switches the variant of the instance anchored at `target`.
    ///
    /// A variant is exactly the anchor state this crate defines it as — the
    /// override set, the persistent id and the residency tier (see
    /// [`InstanceVariant`]) — so the switch is one component write on the root
    /// and its inverse is the old anchor, bit for bit. Replaying the new
    /// overrides onto the live entities is deliberately *not* part of this
    /// command: that replay is provider-dependent (`override_replay`) and would
    /// not be exactly invertible.
    ///
    /// # Errors
    /// Returns [`EditError::NoSuchInstance`] when `target` does not carry a
    /// [`SceneInstance`].
    pub fn switch_variant(
        world: &World,
        target: Entity,
        variant: InstanceVariant,
    ) -> Result<Self, EditError> {
        let Some(previous) = world.get::<SceneInstance>(target).cloned() else {
            return Err(EditError::NoSuchInstance);
        };
        let mut next = previous.clone();
        next.overrides = variant.overrides;
        next.persistent = variant.persistent;
        next.tier = variant.tier;
        let forward = Op::Repeat(Box::new(move |world: &mut World| {
            world.insert(target, next.clone())
        }));
        let inverse = Op::Repeat(Box::new(move |world: &mut World| {
            world.insert(target, previous.clone())
        }));
        Ok(Self::new(CommandBody::Variant(VariantEdit {
            target,
            forward,
            inverse,
            bytes: size_of::<SceneInstance>()
                .saturating_mul(2)
                .saturating_add(VARIANT_EDIT_OVERHEAD),
        })))
    }

    /// Wraps a prepared template hot reload as an edit.
    ///
    /// A reload is a type-erased migration of live components; it has no inverse
    /// by construction, so the edit is
    /// [`Reversibility::Irreversible`] with
    /// [`IrreversibleReason::TypeErasedPayload`] and only
    /// [`EditHistory::apply_barrier`] will run it.
    #[must_use]
    pub fn apply_hot_reload(prepared: PreparedReload) -> Self {
        Self::new(CommandBody::Reload(Box::new(ReloadEdit { prepared })))
    }

    /// The kind of edit this command performs.
    #[must_use]
    pub fn kind(&self) -> EditKind {
        match &self.body {
            CommandBody::Component(_) => EditKind::ComponentWrite,
            CommandBody::Insert(_) => EditKind::InstanceInsert,
            CommandBody::Remove(_) => EditKind::InstanceRemove,
            CommandBody::Variant(_) => EditKind::VariantSwitch,
            CommandBody::Reload(_) => EditKind::TemplateReload,
        }
    }

    /// Whether the inverse of this command is exact, identity-changing or
    /// missing.
    ///
    /// This is the static (payload-independent) answer, which is what
    /// [`into_reversible`](EditCommand::into_reversible) refuses on. A command
    /// that claims to be reversible can still fail its prepare stage — a drifted
    /// world, an unavailable provider — and report
    /// [`EditError::Irreversible`] there instead.
    #[must_use]
    pub fn reversibility(&self) -> Reversibility {
        match &self.body {
            CommandBody::Component(_) | CommandBody::Variant(_) => Reversibility::Exact,
            CommandBody::Insert(_) => Reversibility::IdentityChanging,
            CommandBody::Remove(edit) => {
                if edit.has_restorer {
                    Reversibility::IdentityChanging
                } else {
                    Reversibility::Irreversible(IrreversibleReason::ExternalProvider)
                }
            }
            CommandBody::Reload(_) => {
                Reversibility::Irreversible(IrreversibleReason::TypeErasedPayload)
            }
        }
    }

    /// Proves the edit reversible, or hands back the reason it is not.
    ///
    /// # Errors
    /// Returns the command wrapped in an [`IrreversibleEdit`] when
    /// [`reversibility`](EditCommand::reversibility) is
    /// [`Reversibility::Irreversible`].
    pub fn into_reversible(self) -> Result<ReversibleEdit, IrreversibleEdit> {
        match self.reversibility() {
            Reversibility::Irreversible(reason) => Err(IrreversibleEdit {
                kind: self.kind(),
                reason,
                command: Box::new(self),
            }),
            Reversibility::Exact | Reversibility::IdentityChanging => {
                Ok(ReversibleEdit { command: self })
            }
        }
    }

    /// Validates the command against `world` and captures its operations.
    ///
    /// Runs entirely on `&World`: nothing is written here, so a refused edit
    /// leaves the world (and any open transaction) exactly as it was.
    fn into_prepared(self, world: &World) -> Result<PreparedEdit, EditError> {
        let record = self.record;
        match self.body {
            CommandBody::Component(edit) => {
                if !world.contains(edit.target) {
                    return Err(EditError::NoSuchEntity(edit.target));
                }
                if (edit.probe)(world, edit.target) != edit.was_present {
                    return Err(EditError::Diverged(EditKind::ComponentWrite));
                }
                let _ = edit.component;
                Ok(PreparedEdit {
                    kind: EditKind::ComponentWrite,
                    forward: edit.forward,
                    inverse: Some(edit.inverse),
                    bytes: edit.bytes,
                    record,
                    reversibility: Reversibility::Exact,
                    products: None,
                })
            }
            CommandBody::Insert(edit) => {
                if !(edit.validate)() {
                    return Err(EditError::ProviderUnavailable);
                }
                let _ = edit.template;
                Ok(PreparedEdit {
                    kind: EditKind::InstanceInsert,
                    forward: edit.forward,
                    inverse: Some(edit.inverse),
                    bytes: edit.bytes,
                    record,
                    reversibility: Reversibility::IdentityChanging,
                    products: None,
                })
            }
            CommandBody::Remove(edit) => {
                if !world.contains(edit.root) {
                    return Err(EditError::NoSuchEntity(edit.root));
                }
                let Some(inverse) = edit.inverse else {
                    return Err(EditError::Irreversible {
                        kind: EditKind::InstanceRemove,
                        reason: IrreversibleReason::ExternalProvider,
                    });
                };
                Ok(PreparedEdit {
                    kind: EditKind::InstanceRemove,
                    forward: edit.forward,
                    inverse: Some(inverse),
                    bytes: edit.bytes,
                    record,
                    reversibility: Reversibility::IdentityChanging,
                    products: None,
                })
            }
            CommandBody::Variant(edit) => {
                if !world.contains(edit.target) {
                    return Err(EditError::NoSuchEntity(edit.target));
                }
                Ok(PreparedEdit {
                    kind: EditKind::VariantSwitch,
                    forward: edit.forward,
                    inverse: Some(edit.inverse),
                    bytes: edit.bytes,
                    record,
                    reversibility: Reversibility::Exact,
                    products: None,
                })
            }
            CommandBody::Reload(edit) => {
                let bytes = edit.prepared.len().saturating_mul(RELOAD_ITEM_BYTES);
                let prepared = edit.prepared;
                let produced: Rc<RefCell<Vec<SceneTreeSpawn>>> = Rc::new(RefCell::new(Vec::new()));
                let forward_produced = Rc::clone(&produced);
                let forward =
                    Op::Once(Box::new(
                        move |world: &mut World| match apply_prepared_hot_reload(world, prepared) {
                            Ok((trees, _report)) => {
                                *forward_produced.borrow_mut() = trees;
                                true
                            }
                            Err(_) => false,
                        },
                    ));
                let products = Box::new(move || produced.borrow_mut().split_off(0));
                Ok(PreparedEdit {
                    kind: EditKind::TemplateReload,
                    forward,
                    inverse: None,
                    bytes,
                    reversibility: Reversibility::Irreversible(
                        IrreversibleReason::TypeErasedPayload,
                    ),
                    record,
                    products: Some(products),
                })
            }
        }
    }
}

/// One applied command inside an undo unit.
struct Step {
    kind: EditKind,
    forward: Op,
    inverse: Op,
    reversibility: Reversibility,
    /// The declarative record of this step, if the command carried one.
    record: Option<EditRecord>,
}

/// One undo unit: the commands of a single transaction.
struct EditUnit {
    id: u64,
    steps: Vec<Step>,
    bytes: usize,
}

impl EditUnit {
    /// The unit's reversibility is the weakest of its steps.
    fn reversibility(&self) -> Reversibility {
        let mut result = Reversibility::Exact;
        for step in &self.steps {
            match step.reversibility {
                Reversibility::Irreversible(reason) => {
                    return Reversibility::Irreversible(reason);
                }
                Reversibility::IdentityChanging => result = Reversibility::IdentityChanging,
                Reversibility::Exact => {}
            }
        }
        result
    }
}

/// What [`EditHistory::commit`] recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitReceipt {
    /// The id of the recorded undo unit, or `None` when the transaction was
    /// empty and nothing was recorded.
    pub unit: Option<u64>,
    /// How many commands the unit groups.
    pub commands: usize,
    /// The charged bytes of the unit.
    pub bytes: usize,
    /// How many older undo units were evicted to make room.
    pub evicted: usize,
    /// How many redo units the new edit invalidated.
    pub dropped_redo: usize,
}

/// What [`EditHistory::rollback`] reverted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RollbackReceipt {
    /// How many commands were reverted.
    pub commands: usize,
    /// The charged bytes of the discarded unit.
    pub bytes: usize,
}

/// What [`EditHistory::undo`] reverted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UndoReceipt {
    /// The id of the reverted unit.
    pub unit: u64,
    /// How many commands were reverted.
    pub commands: usize,
    /// The charged bytes of the unit.
    pub bytes: usize,
    /// How exact the revert was.
    pub reversibility: Reversibility,
}

/// What [`EditHistory::redo`] re-applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RedoReceipt {
    /// The id of the re-applied unit.
    pub unit: u64,
    /// How many commands were re-applied.
    pub commands: usize,
    /// The charged bytes of the unit.
    pub bytes: usize,
    /// How exact a later undo of this unit will be.
    pub reversibility: Reversibility,
}

/// What [`EditHistory::apply_barrier`] ran and what it threw away.
#[derive(Debug)]
pub struct BarrierReceipt {
    /// The kind of edit that was run.
    pub kind: EditKind,
    /// Always [`Reversibility::Irreversible`] for a reload; a reversible command
    /// may also be forced through the barrier, and then reports its own
    /// reversibility — with no journal entry to undo it.
    pub reversibility: Reversibility,
    /// How many undo units the barrier cleared before running.
    pub cleared_undo: usize,
    /// How many redo units the barrier cleared before running.
    pub cleared_redo: usize,
    /// The trees the run produced.
    ///
    /// A reload yields the refreshed handles of every instance it touched; a
    /// component, instance or variant edit yields nothing. The journal dropped
    /// its own history to run this edit, so these handles are the only way to
    /// keep working with what the edit created.
    pub reloaded: Vec<SceneTreeSpawn>,
}

/// What [`EditHistory::clear`] dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClearReceipt {
    /// How many units were dropped from both stacks.
    pub units: usize,
    /// The charged bytes that became free.
    pub bytes: usize,
}

/// A bounded, reversible edit journal.
///
/// # Transactions
///
/// [`begin`](EditHistory::begin) opens a unit, [`apply`](EditHistory::apply) adds
/// one command to it, and [`commit`](EditHistory::commit) turns the whole unit
/// into a single undo step — one drag gesture, one `undo`. Any failure inside
/// `apply` aborts the transaction: every command already applied is reverted
/// (newest first) and the world returns to the state it had at `begin`, so a
/// refused transaction is a zero-change transaction.
///
/// # Undo and redo
///
/// [`undo`](EditHistory::undo) replays the captured inverse operations, newest
/// first; [`redo`](EditHistory::redo) replays the captured forward ones. If an
/// inverse reports no change, the journal is *poisoned* — both stacks are
/// dropped, because neither can be trusted any more — and the call returns
/// [`EditError::Rejected`]. Recording a new edit clears the redo stack.
///
/// A single-command edit can be applied with
/// [`apply_standalone`](EditHistory::apply_standalone), which is exactly
/// `begin` + `apply` + `commit`.
///
/// # Limits
///
/// See [`EditLimits`]: commands per transaction, undo depth, bytes per command
/// and total bytes, all checked before a write.
pub struct EditHistory {
    limits: EditLimits,
    undo: Vec<EditUnit>,
    redo: Vec<EditUnit>,
    total_bytes: usize,
    next_id: u64,
    open: Option<EditUnit>,
    poisoned: bool,
}

impl Default for EditHistory {
    fn default() -> Self {
        Self::new(EditLimits::default())
    }
}

impl EditHistory {
    /// Creates an empty journal with `limits`.
    #[must_use]
    pub fn new(limits: EditLimits) -> Self {
        Self {
            limits,
            undo: Vec::new(),
            redo: Vec::new(),
            total_bytes: 0,
            next_id: 0,
            open: None,
            poisoned: false,
        }
    }

    /// The configured limits.
    #[must_use]
    pub fn limits(&self) -> EditLimits {
        self.limits
    }

    /// The number of undo units on the undo stack.
    #[must_use]
    pub fn undo_units(&self) -> usize {
        self.undo.len()
    }

    /// The number of units on the redo stack.
    #[must_use]
    pub fn redo_units(&self) -> usize {
        self.redo.len()
    }

    /// The undo stack in persistable form, oldest unit first.
    ///
    /// This is the bridge from the live journal to
    /// [`edit_log`](crate::edit_log): each unit's steps carry the declarative
    /// record their command was built with, and the unit id the journal assigned
    /// at commit. Encode the result with
    /// [`encode_record`](crate::edit_log::encode_record) to append it to the edit
    /// log.
    ///
    /// Only the undo stack is described. A unit on the redo stack has already
    /// been undone, so the state a replay must reach is the one *after* the last
    /// undo unit — writing a redo unit would produce a log whose forward fold
    /// describes a state the world no longer holds.
    ///
    /// # Errors
    /// Returns [`EditLogError::UnrecordedUnit`] when any step of any unit was
    /// built without [`EditCommand::with_record`]. The refusal is per unit and
    /// whole-log: a partially described history cannot be replayed, so the
    /// journal reports the first unit that cannot be written rather than
    /// silently skipping it.
    pub fn recorded_units(&self) -> Result<Vec<RecordedUnit>, EditLogError> {
        let mut units = Vec::with_capacity(self.undo.len());
        for unit in &self.undo {
            let mut ops = Vec::with_capacity(unit.steps.len());
            for step in &unit.steps {
                let Some(record) = step.record.as_ref() else {
                    return Err(EditLogError::UnrecordedUnit { unit: unit.id });
                };
                ops.extend_from_slice(record.ops());
            }
            units.push(RecordedUnit::new(unit.id, ops)?);
        }
        Ok(units)
    }

    /// The charged bytes of both stacks together.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// The charged bytes of the undo stack alone.
    ///
    /// Reported separately from [`total_bytes`](EditHistory::total_bytes) so an
    /// editor can show how much of its budget the history actually holds.
    #[must_use]
    pub fn undo_bytes(&self) -> usize {
        let mut total = 0usize;
        for unit in &self.undo {
            total = total.saturating_add(unit.bytes);
        }
        total
    }

    /// Whether [`undo`](EditHistory::undo) would succeed.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.poisoned && self.open.is_none() && !self.undo.is_empty()
    }

    /// Whether [`redo`](EditHistory::redo) would succeed.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.poisoned && self.open.is_none() && !self.redo.is_empty()
    }

    /// Whether a transaction is open.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// Whether an inverse step reported no change and dropped the journal.
    ///
    /// A poisoned journal refuses every further edit until it is replaced: the
    /// world no longer matches either stack, so replaying anything would be a
    /// guess.
    #[must_use]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Opens a transaction whose commands become one undo unit.
    ///
    /// The depth budget is checked here, before the first command, so a full undo
    /// stack refuses the transaction instead of failing at commit time.
    ///
    /// # Errors
    /// Returns [`EditError::Poisoned`] on a poisoned journal,
    /// [`EditError::TransactionOpen`] when one is already open, and
    /// [`EditError::Budget`] with [`BudgetScope::UndoDepth`] when the unit could
    /// not be recorded.
    pub fn begin(&mut self) -> Result<(), EditError> {
        if self.poisoned {
            return Err(EditError::Poisoned);
        }
        if self.open.is_some() {
            return Err(EditError::TransactionOpen);
        }
        if self.limits.overflow == OverflowPolicy::Reject {
            let requested = self.undo.len() + 1;
            if requested > self.limits.max_undo_units {
                return Err(EditError::Budget {
                    scope: BudgetScope::UndoDepth,
                    limit: self.limits.max_undo_units,
                    requested,
                });
            }
        }
        self.open = Some(EditUnit {
            id: self.next_id,
            steps: Vec::new(),
            bytes: 0,
        });
        Ok(())
    }

    /// Applies one command to the open transaction.
    ///
    /// The command is validated and its inverse captured first (no writes), then
    /// the four budgets are checked (no writes), then the forward direction runs.
    /// Any failure — including a command that reports no change — aborts the
    /// whole transaction, reverting the steps already applied.
    ///
    /// # Errors
    /// Returns [`EditError::NoTransaction`] when no transaction is open, the
    /// budget, drift or provider errors of the command's prepare stage, and
    /// [`EditError::Rejected`] when the forward operation reported no change.
    pub fn apply(&mut self, world: &mut World, edit: ReversibleEdit) -> Result<(), EditError> {
        if let Err(error) = self.apply_inner(world, edit) {
            let _ = self.rollback(world);
            return Err(error);
        }
        Ok(())
    }

    /// Applies one command as its own undo unit.
    ///
    /// # Errors
    /// Returns whatever [`begin`](EditHistory::begin),
    /// [`apply`](EditHistory::apply) or [`commit`](EditHistory::commit) returns;
    /// the transaction is rolled back if the commit is refused.
    pub fn apply_standalone(
        &mut self,
        world: &mut World,
        edit: ReversibleEdit,
    ) -> Result<CommitReceipt, EditError> {
        self.begin()?;
        self.apply(world, edit)?;
        match self.commit() {
            Ok(receipt) => Ok(receipt),
            Err(error) => {
                let _ = self.rollback(world);
                Err(error)
            }
        }
    }

    /// Closes the open transaction and records it as one undo unit.
    ///
    /// Recording a unit invalidates the redo stack: the branch it described no
    /// longer exists.
    ///
    /// # Errors
    /// Returns [`EditError::Poisoned`] on a poisoned journal,
    /// [`EditError::NoTransaction`] when none is open, and
    /// [`EditError::Budget`] when the unit does not fit (which `begin` and
    /// `apply` normally rule out first).
    pub fn commit(&mut self) -> Result<CommitReceipt, EditError> {
        if self.poisoned {
            return Err(EditError::Poisoned);
        }
        let Some(open) = self.open.as_ref() else {
            return Err(EditError::NoTransaction);
        };
        let commands = open.steps.len();
        let bytes = open.bytes;
        if commands == 0 {
            self.open = None;
            return Ok(CommitReceipt {
                unit: None,
                commands: 0,
                bytes: 0,
                evicted: 0,
                dropped_redo: 0,
            });
        }
        let depth = self.undo.len() + 1;
        let total = self.total_bytes.saturating_add(bytes);
        match self.limits.overflow {
            OverflowPolicy::Reject => {
                if depth > self.limits.max_undo_units {
                    return Err(EditError::Budget {
                        scope: BudgetScope::UndoDepth,
                        limit: self.limits.max_undo_units,
                        requested: depth,
                    });
                }
                if total > self.limits.max_total_bytes {
                    return Err(EditError::Budget {
                        scope: BudgetScope::TotalBytes,
                        limit: self.limits.max_total_bytes,
                        requested: total,
                    });
                }
            }
            OverflowPolicy::EvictOldest => {}
        }
        let mut evicted = 0usize;
        while self.undo.len() + 1 > self.limits.max_undo_units && !self.undo.is_empty() {
            self.evict_oldest(&mut evicted);
        }
        while self
            .total_bytes
            .saturating_add(bytes)
            .saturating_sub(self.redo_bytes())
            > self.limits.max_total_bytes
            && !self.undo.is_empty()
        {
            self.evict_oldest(&mut evicted);
        }
        let Some(unit) = self.open.take() else {
            return Err(EditError::NoTransaction);
        };
        let dropped_redo = self.redo.len();
        let dropped_bytes = self.redo_bytes();
        self.redo.clear();
        self.total_bytes = self.total_bytes.saturating_sub(dropped_bytes);
        self.total_bytes = self.total_bytes.saturating_add(unit.bytes);
        self.undo.push(unit);
        self.next_id = self.next_id.wrapping_add(1);
        Ok(CommitReceipt {
            unit: Some(self.next_id.wrapping_sub(1)),
            commands,
            bytes,
            evicted,
            dropped_redo,
        })
    }

    /// Reverts every command of the open transaction, newest first.
    ///
    /// This is the same path [`apply`](EditHistory::apply) takes when it fails,
    /// exposed for callers that decide to abandon a gesture. Rollback uses the
    /// captured inverses, so it cannot fail for a reason the forward direction
    /// had not already ruled out; if an inverse nevertheless reports no change,
    /// the journal is poisoned and [`EditError::Rejected`] is returned.
    ///
    /// # Errors
    /// Returns [`EditError::NoTransaction`] when none is open, and
    /// [`EditError::Rejected`] when an inverse reported no change.
    pub fn rollback(&mut self, world: &mut World) -> Result<RollbackReceipt, EditError> {
        let Some(mut unit) = self.open.take() else {
            return Err(EditError::NoTransaction);
        };
        let bytes = unit.bytes;
        let mut reverted = 0usize;
        while let Some(mut step) = unit.steps.pop() {
            if !step.inverse.repeat(world) {
                self.poison();
                return Err(EditError::Rejected { kind: step.kind });
            }
            reverted += 1;
        }
        Ok(RollbackReceipt {
            commands: reverted,
            bytes,
        })
    }

    /// Reverts the newest undo unit and moves it to the redo stack.
    ///
    /// # Errors
    /// Returns [`EditError::Poisoned`] on a poisoned journal,
    /// [`EditError::TransactionOpen`] while a transaction is open,
    /// [`EditError::NothingToUndo`] on an empty stack, and
    /// [`EditError::Rejected`] when an inverse reported no change.
    pub fn undo(&mut self, world: &mut World) -> Result<UndoReceipt, EditError> {
        if self.poisoned {
            return Err(EditError::Poisoned);
        }
        if self.open.is_some() {
            return Err(EditError::TransactionOpen);
        }
        let Some(mut unit) = self.undo.pop() else {
            return Err(EditError::NothingToUndo);
        };
        let commands = unit.steps.len();
        let bytes = unit.bytes;
        let reversibility = unit.reversibility();
        let id = unit.id;
        // Replay in place, newest first: the unit keeps its steps so `redo` can
        // replay the forward direction.
        for step in unit.steps.iter_mut().rev() {
            if !step.inverse.repeat(world) {
                let kind = step.kind;
                self.poison();
                return Err(EditError::Rejected { kind });
            }
        }
        self.redo.push(unit);
        Ok(UndoReceipt {
            unit: id,
            commands,
            bytes,
            reversibility,
        })
    }

    /// Re-applies the newest redo unit and moves it back to the undo stack.
    ///
    /// # Errors
    /// Returns [`EditError::Poisoned`] on a poisoned journal,
    /// [`EditError::TransactionOpen`] while a transaction is open,
    /// [`EditError::NothingToRedo`] on an empty stack, and
    /// [`EditError::Rejected`] when a forward operation reported no change.
    pub fn redo(&mut self, world: &mut World) -> Result<RedoReceipt, EditError> {
        if self.poisoned {
            return Err(EditError::Poisoned);
        }
        if self.open.is_some() {
            return Err(EditError::TransactionOpen);
        }
        let Some(mut unit) = self.redo.pop() else {
            return Err(EditError::NothingToRedo);
        };
        let commands = unit.steps.len();
        let bytes = unit.bytes;
        let reversibility = unit.reversibility();
        let id = unit.id;
        for step in &mut unit.steps {
            if !step.forward.repeat(world) {
                self.poison();
                return Err(EditError::Rejected { kind: step.kind });
            }
        }
        self.undo.push(unit);
        Ok(RedoReceipt {
            unit: id,
            commands,
            bytes,
            reversibility,
        })
    }

    /// Runs one command outside the journal, clearing both stacks first.
    ///
    /// This is the only entry point for an irreversible edit. The stacks are
    /// cleared *before* the command runs, because the run may leave the world in
    /// a state no recorded inverse describes (a reload that migrates half the
    /// batch and then fails, for instance). Validation still happens first, so a
    /// refused barrier leaves both stacks and the world untouched.
    ///
    /// # Errors
    /// Returns [`EditError::Poisoned`], [`EditError::TransactionOpen`], the
    /// prepare errors of the command, and [`EditError::Rejected`] when the
    /// forward operation reported no change.
    pub fn apply_barrier(
        &mut self,
        world: &mut World,
        command: EditCommand,
    ) -> Result<BarrierReceipt, EditError> {
        if self.poisoned {
            return Err(EditError::Poisoned);
        }
        if self.open.is_some() {
            return Err(EditError::TransactionOpen);
        }
        let prepared = command.into_prepared(world)?;
        let PreparedEdit {
            kind,
            forward,
            reversibility,
            products,
            ..
        } = prepared;
        let cleared_undo = self.undo.len();
        let cleared_redo = self.redo.len();
        self.undo.clear();
        self.redo.clear();
        self.total_bytes = 0;
        let (ran, _) = forward.invoke(world);
        if !ran {
            return Err(EditError::Rejected { kind });
        }
        let reloaded = products.map_or_else(Vec::new, |collect| collect());
        Ok(BarrierReceipt {
            kind,
            reversibility,
            cleared_undo,
            cleared_redo,
            reloaded,
        })
    }

    /// Drops both stacks and frees their charged bytes.
    ///
    /// An open transaction is left open: it is not history yet. A poisoned
    /// journal is not revived either, since the world is still unexplained.
    pub fn clear(&mut self) -> ClearReceipt {
        let units = self.undo.len() + self.redo.len();
        let bytes = self.total_bytes;
        self.undo.clear();
        self.redo.clear();
        self.total_bytes = 0;
        ClearReceipt { units, bytes }
    }

    /// Applies one command, assuming the caller already validated the journal
    /// state.
    fn apply_inner(&mut self, world: &mut World, edit: ReversibleEdit) -> Result<(), EditError> {
        if self.poisoned {
            return Err(EditError::Poisoned);
        }
        let Some(open) = self.open.as_ref() else {
            return Err(EditError::NoTransaction);
        };
        let requested_commands = open.steps.len() + 1;
        let open_bytes = open.bytes;
        let prepared = edit.command.into_prepared(world)?;
        let PreparedEdit {
            kind,
            forward,
            inverse,
            bytes,
            reversibility,
            record,
            ..
        } = prepared;
        let Some(inverse) = inverse else {
            return Err(EditError::Irreversible {
                kind,
                reason: IrreversibleReason::TypeErasedPayload,
            });
        };
        if requested_commands > self.limits.max_commands_per_transaction {
            return Err(EditError::Budget {
                scope: BudgetScope::CommandsPerTransaction,
                limit: self.limits.max_commands_per_transaction,
                requested: requested_commands,
            });
        }
        if bytes > self.limits.max_command_bytes {
            return Err(EditError::Budget {
                scope: BudgetScope::CommandBytes,
                limit: self.limits.max_command_bytes,
                requested: bytes,
            });
        }
        let committed = self
            .total_bytes
            .saturating_add(open_bytes)
            .saturating_add(bytes);
        let total_enforced =
            self.limits.overflow == OverflowPolicy::Reject || bytes > self.limits.max_total_bytes;
        if total_enforced && committed > self.limits.max_total_bytes {
            return Err(EditError::Budget {
                scope: BudgetScope::TotalBytes,
                limit: self.limits.max_total_bytes,
                requested: committed,
            });
        }
        let (ran, forward) = forward.invoke(world);
        let Some(forward) = forward else {
            return Err(EditError::Rejected { kind });
        };
        if !ran {
            return Err(EditError::Rejected { kind });
        }
        let Some(unit) = self.open.as_mut() else {
            return Err(EditError::NoTransaction);
        };
        unit.steps.push(Step {
            kind,
            forward,
            inverse,
            reversibility,
            record,
        });
        unit.bytes = unit.bytes.saturating_add(bytes);
        Ok(())
    }

    /// The charged bytes of the redo stack.
    fn redo_bytes(&self) -> usize {
        let mut total = 0usize;
        for unit in &self.redo {
            total = total.saturating_add(unit.bytes);
        }
        total
    }

    /// Drops the oldest undo unit.
    fn evict_oldest(&mut self, evicted: &mut usize) {
        if self.undo.is_empty() {
            return;
        }
        let dropped = self.undo.remove(0);
        self.total_bytes = self.total_bytes.saturating_sub(dropped.bytes);
        *evicted += 1;
    }

    /// Drops both stacks and marks the journal unusable.
    fn poison(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.total_bytes = 0;
        self.poisoned = true;
    }
}
