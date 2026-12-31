//! Runtime scene → replayable template export (PRST write-back).
//!
//! The bake pipeline only ran one way: authored content → [`InstantiationPlan`]
//! → PRST bytes → live scene. A live scene that had been mutated in place
//! (entity updates, migration, cascade rebuilds, edit-history rollback,
//! structural or property overrides) could not be turned back into a template,
//! so hot reload and save-file replay had nothing to replay.
//!
//! This module closes that loop. It reads a live [`SceneTreeSpawn`] plus the
//! [`World`] it owns and writes a [`SceneTemplate`] whose PRST bytes are consumed
//! by the *existing* [`decode_template`](crate::decode_template) /
//! [`decode_template_view`](crate::decode_template_view) readers. The only
//! acceptance test that matters — instantiate the decoded template from zero and
//! compare it field by field against the world that was exported — is enforced
//! twice: once as a per-export wire round-trip self-check, and once by the unit
//! tests in `text/unit/export.rs`.
//!
//! # Export scope
//!
//! * Every *live* local the tree's remap still maps — base segment first in
//!   ascending id order, then structural-override entities in ascending
//!   reserved-offset order — renumbered densely from local `0`.
//! * One [`ArchetypeGroup`] per distinct component set, with column payloads
//!   written through a caller-registered [`ComponentEncoder`].
//! * Entity-valued component fields as [`FieldSlot`]s (see [`EntityField`]).
//! * The `ChildOf` hierarchy as a flat `(child, parent)` edge list.
//! * Nested slots, the dependency closure and each child instance's own
//!   template, recursively.
//! * Residency tiers and the local name table, from the [`ExportRequest`].
//! * Overrides *as data*: a property override is already in the live component
//!   value, a structural `AddEntity` is a live reserved local, `AddComponent` is
//!   in the entity's live component set and `RemoveEntity` is a remap tombstone
//!   that is skipped. Exporting a variant instance therefore bakes the variant,
//!   which is what "override round-trip" means for replay.
//!
//! # Refusal conditions
//!
//! Nothing is dropped silently. A component the world does not expose to
//! reflection, a reflected component with no registered encoder, a
//! shared-component binding, a relation kind other than `ChildOf`, a stale or
//! tombstoned local that is still mapped, a multi-parent / foreign-parent /
//! missing-parent hierarchy edge, and an entity-valued field pointing outside
//! the instance are all returned as a structured [`ExportError`] naming the
//! instance local, the component and (where applicable) the byte offset.
//!
//! # Determinism
//!
//! Group order is the canonical ascending order of each group's sorted
//! `ComponentTypeId` signature, group members are ascending locals, columns
//! follow the sorted signature, field slots follow group/column/row/offset
//! order, hierarchy edges are ascending child ids, and nested slots are (root,
//! template) ascending. No hash iteration, no world archetype order and no
//! entity allocation order can reach the output, so two exports of the same
//! logical scene are byte-identical and renumbering the *source* entities in an
//! equivalent way does not change a single byte.
//!
//! # Budgets
//!
//! [`ExportLimits`] bounds three dimensions — entities, column bytes and work —
//! and each is checked by a preflight pass that **allocates nothing at all**,
//! before the first output buffer is reserved. One unit over is refused with
//! [`ExportError::ResourceLimit`].

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use prism_asset::StableGuid;
use prism_ecs::component::{Component, ComponentId};
use prism_ecs::entity::Entity;
use prism_ecs::hierarchy::ChildOf;
use prism_ecs::world::World;
use prism_reflect::{Reflect, StableTypeId};

use crate::identity::{LocalEntityId, NameTable};
use crate::materialize::RowLayout;
use crate::nested_runtime::SceneTreeSpawn;
use crate::overrides::{ArchetypeSignature, ComponentTypeId};
use crate::plan::{ArchetypeGroup, Column, FieldSlot, InstantiationPlan, PlanError};
use crate::residency::ResidencyPlan;
use crate::template::{NestedSlot, SceneTemplate, TemplateError};
use crate::template_codec::{
    decode_template, encode_template, TemplateCodecError, TemplateDecodeLimits,
};
use crate::SCENE_TEMPLATE_SCHEMA;

/// Caller-defined stable encoder error code.
///
/// Carried verbatim in [`ExportError::Encode`], exactly like
/// [`MaterializeFailure`](crate::MaterializeFailure) on the read path, so an
/// application can surface its own diagnostics without this crate knowing them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExportFailure(pub u32);

/// One entity-valued field inside a component row.
///
/// The live component stores a full [`Entity`] handle in eight bytes. A plan
/// cannot carry live handles, so the exported row stores the target's
/// template-local id in the low four bytes and zeroes the high four — the same
/// ABI [`materialize_plan`](crate::materialize_plan) reads back when it resolves
/// a [`FieldSlot`]. An encoder therefore only declares *where* a handle lives;
/// the exporter rewrites it and emits the slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct EntityField {
    /// Byte offset of the eight-byte handle within one row.
    pub byte_offset: u32,
}

impl EntityField {
    /// Bytes a live entity handle occupies in a row.
    pub const WIDTH: u32 = 8;

    /// Declares an entity handle at `byte_offset`.
    #[must_use]
    pub const fn new(byte_offset: u32) -> Self {
        Self { byte_offset }
    }
}

type EncodeFn = Box<dyn Fn(&dyn Reflect, &mut [u8]) -> Result<usize, RowFailure> + Send + Sync>;

/// Why a single row could not be written.
enum RowFailure {
    /// The value's concrete type is not the type the encoder was registered for.
    TypeMismatch,
    /// The application encoder rejected the value with its own stable code.
    Rejected(u32),
    /// The encoder produced a row of the wrong length.
    Width { found: usize },
}

/// Safe encoder for one component type: a fixed row layout plus a row writer.
///
/// The writer fills one row and reports how many bytes it produced. The exporter
/// refuses a writer whose length disagrees with [`RowLayout::size`], so a column
/// can never silently disagree with the layout a materializer reads it with.
pub struct ComponentEncoder {
    layout: RowLayout,
    reflected_type: StableTypeId,
    entity_fields: Box<[EntityField]>,
    encode: EncodeFn,
}

impl ComponentEncoder {
    /// Creates an encoder for `T`.
    ///
    /// `encode` fills exactly one row of `layout.size` bytes and returns the
    /// count it wrote. `entity_fields` names the entity-valued slots the
    /// exporter must translate into template-local ids.
    pub fn new<T>(
        layout: RowLayout,
        encode: impl Fn(&T, &mut [u8]) -> Result<usize, ExportFailure> + Send + Sync + 'static,
        entity_fields: impl Into<Box<[EntityField]>>,
    ) -> Self
    where
        T: Reflect + 'static,
    {
        Self {
            layout,
            reflected_type: StableTypeId::of_type::<T>(),
            entity_fields: entity_fields.into(),
            encode: Box::new(move |value, row| match value.as_any().downcast_ref::<T>() {
                Some(value) => {
                    encode(value, row).map_err(|failure| RowFailure::Rejected(failure.0))
                }
                None => Err(RowFailure::TypeMismatch),
            }),
        }
    }

    /// Creates an encoder for a component with no entity-valued fields.
    pub fn without_entity_fields<T>(
        layout: RowLayout,
        encode: impl Fn(&T, &mut [u8]) -> Result<usize, ExportFailure> + Send + Sync + 'static,
    ) -> Self
    where
        T: Reflect + 'static,
    {
        Self::new(layout, encode, Vec::new())
    }

    /// The row layout this encoder writes.
    #[must_use]
    pub fn layout(&self) -> RowLayout {
        self.layout
    }

    /// The reflected type this encoder accepts.
    #[must_use]
    pub fn reflected_type(&self) -> StableTypeId {
        self.reflected_type
    }

    /// The entity-valued field offsets, ascending.
    #[must_use]
    pub fn entity_fields(&self) -> &[EntityField] {
        &self.entity_fields
    }

    fn write_row(&self, value: &dyn Reflect, row: &mut [u8]) -> Result<(), RowFailure> {
        row.fill(0);
        let written = (self.encode)(value, row)?;
        if written != self.layout.size {
            return Err(RowFailure::Width { found: written });
        }
        Ok(())
    }
}

impl core::fmt::Debug for ComponentEncoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ComponentEncoder")
            .field("layout", &self.layout)
            .field("reflected_type", &self.reflected_type)
            .field("entity_fields", &self.entity_fields)
            .finish_non_exhaustive()
    }
}

/// Why an encoder could not be registered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderRegistrationError {
    /// The component already has an encoder.
    DuplicateEncoder {
        /// The duplicated component.
        component: ComponentTypeId,
    },
    /// The row layout cannot describe a real row: zero size, zero or
    /// non-power-of-two alignment, or a size that is not a whole number of rows.
    InvalidRowLayout {
        /// The offending component.
        component: ComponentTypeId,
    },
    /// An entity field lies outside the row or is not four-byte aligned.
    InvalidEntityField {
        /// The offending component.
        component: ComponentTypeId,
        /// The declared offset.
        byte_offset: u32,
        /// The row size it must fit in.
        row_size: usize,
    },
    /// The same offset is declared twice.
    DuplicateEntityField {
        /// The offending component.
        component: ComponentTypeId,
        /// The duplicated offset.
        byte_offset: u32,
    },
    /// Entity fields were not declared in ascending offset order.
    EntityFieldOrder {
        /// The offending component.
        component: ComponentTypeId,
        /// Previous declared offset.
        previous: u32,
        /// Offset that broke the order.
        current: u32,
    },
}

impl core::fmt::Display for EncoderRegistrationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::DuplicateEncoder { component } => {
                write!(f, "duplicate encoder for component {:#x}", component.raw())
            }
            Self::InvalidRowLayout { component } => {
                write!(f, "invalid row layout for component {:#x}", component.raw())
            }
            Self::InvalidEntityField {
                component,
                byte_offset,
                row_size,
            } => write!(
                f,
                "entity field at {byte_offset} does not fit a {row_size}-byte row of component {:#x}",
                component.raw()
            ),
            Self::DuplicateEntityField {
                component,
                byte_offset,
            } => write!(
                f,
                "duplicate entity field at {byte_offset} for component {:#x}",
                component.raw()
            ),
            Self::EntityFieldOrder {
                component,
                previous,
                current,
            } => write!(
                f,
                "entity fields of component {:#x} are not ascending: {previous} then {current}",
                component.raw()
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for EncoderRegistrationError {}

/// The scene-side encoder registry: `ComponentTypeId` → row writer.
///
/// The exact mirror of [`MaterializerRegistry`](crate::MaterializerRegistry) on
/// the read path — same layout contract, same duplicate-registration refusal —
/// so one scene can be exported and materialized through one shared row ABI.
/// Entries are kept sorted by component id, which makes lookup a binary search
/// and iteration deterministic.
#[derive(Debug, Default)]
pub struct TemplateEncoderRegistry {
    entries: Vec<(ComponentTypeId, ComponentEncoder)>,
}

impl TemplateEncoderRegistry {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers one encoder.
    ///
    /// # Errors
    ///
    /// Returns [`EncoderRegistrationError`] for a duplicate component, an
    /// unusable row layout, or entity fields that are misaligned, out of bounds,
    /// duplicated or not ascending.
    pub fn register(
        &mut self,
        component: ComponentTypeId,
        encoder: ComponentEncoder,
    ) -> Result<(), EncoderRegistrationError> {
        let layout = encoder.layout;
        if layout.size == 0
            || layout.alignment == 0
            || !layout.alignment.is_power_of_two()
            || !layout.size.is_multiple_of(layout.alignment)
        {
            return Err(EncoderRegistrationError::InvalidRowLayout { component });
        }
        let mut previous: Option<u32> = None;
        for field in encoder.entity_fields.iter() {
            let end = u64::from(field.byte_offset) + u64::from(EntityField::WIDTH);
            if !field.byte_offset.is_multiple_of(4) || end > layout.size as u64 {
                return Err(EncoderRegistrationError::InvalidEntityField {
                    component,
                    byte_offset: field.byte_offset,
                    row_size: layout.size,
                });
            }
            if let Some(previous) = previous {
                if previous == field.byte_offset {
                    return Err(EncoderRegistrationError::DuplicateEntityField {
                        component,
                        byte_offset: field.byte_offset,
                    });
                }
                if previous > field.byte_offset {
                    return Err(EncoderRegistrationError::EntityFieldOrder {
                        component,
                        previous,
                        current: field.byte_offset,
                    });
                }
            }
            previous = Some(field.byte_offset);
        }
        match self
            .entries
            .binary_search_by_key(&component, |(key, _)| *key)
        {
            Ok(_) => Err(EncoderRegistrationError::DuplicateEncoder { component }),
            Err(index) => {
                self.entries.insert(index, (component, encoder));
                Ok(())
            }
        }
    }

    /// Registers a component encoded as its `prism_reflect` binary payload.
    ///
    /// The read side is
    /// [`MaterializerRegistry::register_reflect_binary`](crate::MaterializerRegistry::register_reflect_binary),
    /// so `layout` must equal the encoding length of *every* value; a
    /// variable-width payload is refused at export time with
    /// [`ExportError::RowWidthMismatch`] instead of being truncated.
    ///
    /// # Errors
    ///
    /// Same as [`register`](Self::register).
    pub fn register_reflect_binary<T>(
        &mut self,
        component: ComponentTypeId,
        layout: RowLayout,
    ) -> Result<(), EncoderRegistrationError>
    where
        T: Component + Reflect,
    {
        let encoder = ComponentEncoder::without_entity_fields::<T>(layout, |value, row| {
            let payload = prism_reflect::to_binary(value as &dyn Reflect)
                .map_err(|_| ExportFailure(u32::MAX))?;
            let length = payload.len();
            // A payload that does not fit is reported by length, not truncated:
            // the exporter turns a length mismatch into a structured refusal.
            if let Some(destination) = row.get_mut(..length) {
                destination.copy_from_slice(&payload);
            }
            Ok(length)
        });
        self.register(component, encoder)
    }

    /// The encoder registered for `component`.
    #[must_use]
    pub fn get(&self, component: ComponentTypeId) -> Option<&ComponentEncoder> {
        self.entries
            .binary_search_by_key(&component, |(key, _)| *key)
            .ok()
            .map(|index| &self.entries[index].1)
    }

    /// The component and encoder registered for a reflected type.
    #[must_use]
    pub fn find_reflected(
        &self,
        reflected: StableTypeId,
    ) -> Option<(ComponentTypeId, &ComponentEncoder)> {
        self.entries
            .iter()
            .find(|(_, encoder)| encoder.reflected_type == reflected)
            .map(|(component, encoder)| (*component, encoder))
    }

    /// Every registered component, in ascending component id order.
    pub fn iter(&self) -> impl Iterator<Item = (ComponentTypeId, &ComponentEncoder)> + '_ {
        self.entries
            .iter()
            .map(|(component, encoder)| (*component, encoder))
    }

    /// Number of registered encoders.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no encoder is registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The widest row any registered encoder writes.
    #[must_use]
    pub fn widest_row(&self) -> usize {
        self.entries
            .iter()
            .map(|(_, encoder)| encoder.layout.size)
            .max()
            .unwrap_or(0)
    }
}

/// Checked resource budgets for one export transaction.
///
/// The first three fields bound one exported template (each level of the tree is
/// measured separately); the last two bound the recursion over nested child
/// trees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExportLimits {
    /// Maximum live entities in one exported template.
    pub max_entities: usize,
    /// Maximum total column bytes in one exported template.
    pub max_column_bytes: usize,
    /// Maximum inspected entities plus component rows plus relation edges in one
    /// exported template.
    pub max_work: usize,
    /// Maximum scene instances across the whole tree, root included.
    pub max_instances: usize,
    /// Maximum nested edges below the root template.
    pub max_depth: usize,
}

impl Default for ExportLimits {
    fn default() -> Self {
        Self {
            max_entities: 1_000_000,
            max_column_bytes: 256 * 1024 * 1024,
            max_work: 16_000_000,
            max_instances: 4096,
            max_depth: 64,
        }
    }
}

/// Everything the world cannot tell the exporter by itself.
///
/// Identity, content schema, name table and residency annotations are authored
/// metadata rather than world state, so the caller supplies them for the root
/// level. A nested level is exported under its own template identity with an
/// empty name/tier table: those annotations belong to that template's own bake,
/// which the nested provider owns, and inventing them here would fabricate
/// authoring data.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportRequest {
    /// Identity of the exported root template.
    pub guid: StableGuid,
    /// Semantic content schema written into the template.
    pub schema: u32,
    /// Template-local name table for the root level.
    pub names: NameTable,
    /// Residency annotations for the root level.
    pub tiers: ResidencyPlan,
    /// Budgets and recursion bounds.
    pub limits: ExportLimits,
}

impl ExportRequest {
    /// A request for `guid` with the current schema and default budgets.
    #[must_use]
    pub fn new(guid: StableGuid) -> Self {
        Self {
            guid,
            schema: SCENE_TEMPLATE_SCHEMA,
            names: NameTable::new(),
            tiers: ResidencyPlan::new(),
            limits: ExportLimits::default(),
        }
    }

    /// Replaces the content schema.
    #[must_use]
    pub fn with_schema(mut self, schema: u32) -> Self {
        self.schema = schema;
        self
    }

    /// Replaces the name table.
    #[must_use]
    pub fn with_names(mut self, names: NameTable) -> Self {
        self.names = names;
        self
    }

    /// Replaces the residency plan.
    #[must_use]
    pub fn with_tiers(mut self, tiers: ResidencyPlan) -> Self {
        self.tiers = tiers;
        self
    }

    /// Replaces the budgets.
    #[must_use]
    pub fn with_limits(mut self, limits: ExportLimits) -> Self {
        self.limits = limits;
        self
    }

    fn nested(&self, guid: StableGuid) -> Self {
        Self {
            guid,
            schema: self.schema,
            names: NameTable::new(),
            tiers: ResidencyPlan::new(),
            limits: self.limits,
        }
    }
}

/// Measured cost of one export transaction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExportStats {
    /// Live entities of the root template.
    pub entities: usize,
    /// Component rows written for the root template.
    pub component_rows: usize,
    /// Column bytes written for the root template.
    pub column_bytes: usize,
    /// Preflight work units consumed by the root template.
    pub work: usize,
    /// Archetype groups of the root template.
    pub groups: usize,
    /// Nested slots on the root template.
    pub nested: usize,
    /// Scene instances across the whole tree, root included.
    pub instances: usize,
    /// PRST bytes of the root template.
    pub template_bytes: usize,
}

/// One exported nested instance.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportedChild {
    /// Parent-local slot root the child instance hangs under.
    pub slot_root: LocalEntityId,
    /// Child template identity.
    pub template: StableGuid,
    /// The child instance's own export, recursively.
    pub export: ExportedTemplate,
}

/// A live scene tree re-encoded as replayable templates.
#[derive(Clone, PartialEq)]
pub struct ExportedTemplate {
    template: SceneTemplate,
    bytes: Vec<u8>,
    children: Box<[ExportedChild]>,
    stats: ExportStats,
}

impl ExportedTemplate {
    /// The validated root template.
    #[must_use]
    pub fn template(&self) -> &SceneTemplate {
        &self.template
    }

    /// The PRST bytes [`decode_template`](crate::decode_template) accepts.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Nested child exports, ascending slot root.
    #[must_use]
    pub fn children(&self) -> &[ExportedChild] {
        &self.children
    }

    /// Measured cost of this export.
    #[must_use]
    pub fn stats(&self) -> ExportStats {
        self.stats
    }

    /// Live entities of the root template.
    #[must_use]
    pub fn entity_count(&self) -> u32 {
        self.template.entity_count()
    }

    /// Scene instances across the whole tree, root included.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.stats.instances
    }

    /// Looks up an exported child by its parent-local slot root.
    #[must_use]
    pub fn child_at(&self, slot_root: LocalEntityId) -> Option<&ExportedChild> {
        self.children
            .iter()
            .find(|child| child.slot_root == slot_root)
    }
}

impl core::fmt::Debug for ExportedTemplate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ExportedTemplate")
            .field("guid", &self.template.guid)
            .field("entities", &self.template.entity_count())
            .field("template_bytes", &self.bytes.len())
            .field("children", &self.children.len())
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

/// Why a live scene could not be exported.
///
/// Every variant is structured so a caller can build a diagnostic instead of
/// parsing a string. World-side variants name a [`ComponentId`] — the component
/// id the ECS assigned — while encode-side variants name the
/// [`ComponentTypeId`] the registry is keyed by. `local` is always the
/// *instance* local, i.e. the id in the tree's own remap, not the renumbered
/// template-local id (which the same entity may map to differently after
/// tombstones are compacted).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExportError {
    /// A budget of [`ExportLimits`] was exceeded.
    ResourceLimit {
        /// Budget family: `entities`, `column_bytes` or `work`.
        kind: &'static str,
        /// Configured maximum.
        limit: usize,
        /// Measured value.
        found: usize,
    },
    /// The requested template identity was nil.
    NilGuid,
    /// The requested content schema was zero.
    InvalidSchema {
        /// The rejected schema.
        schema: u32,
    },
    /// The nested recursion went deeper than [`ExportLimits::max_depth`].
    DepthLimit {
        /// Template that could not be entered.
        template: StableGuid,
        /// Requested depth, measured in child edges.
        depth: usize,
    },
    /// The tree has more instances than [`ExportLimits::max_instances`].
    InstanceLimit {
        /// Configured maximum.
        limit: usize,
        /// Instance index that was refused.
        found: usize,
    },
    /// A mapped local no longer resolves to a live entity.
    StaleEntity {
        /// The mapped local.
        local: LocalEntityId,
    },
    /// A component the entity carries has no reflected adapter, so it has no
    /// encodable value and exporting would silently drop it.
    NonReflectComponent {
        /// The owning instance local.
        local: LocalEntityId,
        /// The refused world component.
        component: ComponentId,
    },
    /// A reflected component has no registered encoder.
    UnregisteredComponent {
        /// The owning instance local.
        local: LocalEntityId,
        /// The refused world component.
        component: ComponentId,
    },
    /// The registry's encoder and the world's reflect adapter disagree about a
    /// component, so the row would be written from the wrong type.
    EncoderTypeMismatch {
        /// The owning instance local.
        local: LocalEntityId,
        /// The offending world component.
        component: ComponentId,
    },
    /// The entity carries a shared-component binding, which is not a row column
    /// and has no template representation.
    SharedComponent {
        /// The owning instance local.
        local: LocalEntityId,
        /// The bound component.
        component: ComponentId,
    },
    /// The entity participates in a relation other than `ChildOf`.
    UnsupportedRelation {
        /// The participating instance local.
        local: LocalEntityId,
        /// The relation component id.
        relation: ComponentId,
    },
    /// The encoder rejected the value with an application-defined code.
    Encode {
        /// The owning instance local.
        local: LocalEntityId,
        /// The component being encoded.
        component: ComponentTypeId,
        /// Caller-defined stable code.
        code: u32,
    },
    /// The encoder produced a row whose length differs from the layout, so the
    /// column would disagree with what a materializer reads.
    RowWidthMismatch {
        /// The owning instance local.
        local: LocalEntityId,
        /// The component being encoded.
        component: ComponentTypeId,
        /// Declared row size.
        expected: usize,
        /// Bytes the encoder produced.
        found: usize,
    },
    /// An entity-valued field points at an entity outside this instance (or at a
    /// dead handle), so it has no template-local id.
    UnresolvedEntityField {
        /// The owning instance local.
        local: LocalEntityId,
        /// The component carrying the field.
        component: ComponentTypeId,
        /// Offset of the field in the row.
        byte_offset: u32,
    },
    /// One entity has more than one parent, which a flat `(child, parent)` edge
    /// list cannot express.
    MultipleParents {
        /// The child instance local.
        local: LocalEntityId,
        /// First parent.
        first: LocalEntityId,
        /// Second parent.
        second: LocalEntityId,
    },
    /// A hierarchy edge leaves the instance.
    ForeignParent {
        /// The child instance local.
        local: LocalEntityId,
        /// The parent's raw entity bits, which no local maps to.
        parent: u64,
    },
    /// A non-root entity has no parent, so the exported plan would be
    /// disconnected.
    MissingParent {
        /// The orphaned instance local.
        local: LocalEntityId,
    },
    /// Local zero carries a parent.
    RootHasParent {
        /// The parent instance local.
        parent: LocalEntityId,
    },
    /// A nested slot root is not a live local of the parent template.
    UnknownSlotRoot {
        /// The unusable slot root.
        root: LocalEntityId,
    },
    /// Two nested children claim the same slot root.
    DuplicateSlotRoot {
        /// The duplicated slot root.
        root: LocalEntityId,
    },
    /// A nested child template identity is nil.
    NilNestedTemplate {
        /// The offending slot root.
        root: LocalEntityId,
    },
    /// A nested child template is the parent template itself.
    SelfNestedTemplate {
        /// The offending slot root.
        root: LocalEntityId,
    },
    /// A name in the request targets a local that is not exported.
    UnknownNameTarget {
        /// The unusable instance local.
        local: LocalEntityId,
    },
    /// A residency annotation targets a local that is not exported.
    UnknownTierTarget {
        /// The unusable instance local.
        local: LocalEntityId,
    },
    /// The assembled template failed semantic validation.
    InvalidTemplate(TemplateError),
    /// The assembled plan failed structural validation.
    InvalidPlan(PlanError),
    /// The PRST encoder rejected the template.
    Codec(TemplateCodecError),
    /// The PRST round-trip self-check did not reproduce the assembled template.
    WireRoundTripMismatch,
    /// A scratch or output buffer could not be reserved.
    AllocationFailed,
}

impl core::fmt::Display for ExportError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ResourceLimit {
                kind,
                limit,
                found,
            } => write!(f, "export {kind} budget exceeded: {found} > {limit}"),
            Self::NilGuid => write!(f, "export template guid is nil"),
            Self::InvalidSchema { schema } => write!(f, "export schema {schema} is invalid"),
            Self::DepthLimit { template, depth } => write!(
                f,
                "export depth {depth} exceeds the budget entering {template:?}"
            ),
            Self::InstanceLimit { limit, found } => {
                write!(f, "export instance {found} exceeds the budget {limit}")
            }
            Self::StaleEntity { local } => {
                write!(f, "export local {local:?} no longer resolves to a live entity")
            }
            Self::NonReflectComponent { local, component } => write!(
                f,
                "export local {local:?} carries component {} that is not registered for reflection",
                component.index()
            ),
            Self::UnregisteredComponent { local, component } => write!(
                f,
                "export local {local:?} carries component {} with no registered encoder",
                component.index()
            ),
            Self::EncoderTypeMismatch { local, component } => write!(
                f,
                "export local {local:?} has a registry/reflect disagreement on component {}",
                component.index()
            ),
            Self::SharedComponent { local, component } => write!(
                f,
                "export local {local:?} carries shared component {}",
                component.index()
            ),
            Self::UnsupportedRelation { local, relation } => write!(
                f,
                "export local {local:?} participates in unsupported relation {}",
                relation.index()
            ),
            Self::Encode {
                local,
                component,
                code,
            } => write!(
                f,
                "export encoder rejected component {:#x} of local {local:?} with code {code}",
                component.raw()
            ),
            Self::RowWidthMismatch {
                local,
                component,
                expected,
                found,
            } => write!(
                f,
                "export encoder wrote {found} bytes for component {:#x} of local {local:?}, layout expects {expected}",
                component.raw()
            ),
            Self::UnresolvedEntityField {
                local,
                component,
                byte_offset,
            } => write!(
                f,
                "export entity field at {byte_offset} of component {:#x} on local {local:?} points outside the instance",
                component.raw()
            ),
            Self::MultipleParents {
                local,
                first,
                second,
            } => write!(
                f,
                "export local {local:?} has two parents {first:?} and {second:?}"
            ),
            Self::ForeignParent { local, parent } => write!(
                f,
                "export local {local:?} is parented by a foreign entity {parent:#x}"
            ),
            Self::MissingParent { local } => write!(f, "export local {local:?} has no parent"),
            Self::RootHasParent { parent } => {
                write!(f, "export root is parented by local {parent:?}")
            }
            Self::UnknownSlotRoot { root } => {
                write!(f, "export nested slot root {root:?} is not a live local")
            }
            Self::DuplicateSlotRoot { root } => {
                write!(f, "export nested slot root {root:?} is claimed twice")
            }
            Self::NilNestedTemplate { root } => {
                write!(f, "export nested slot {root:?} has a nil template")
            }
            Self::SelfNestedTemplate { root } => {
                write!(f, "export nested slot {root:?} names its own template")
            }
            Self::UnknownNameTarget { local } => {
                write!(f, "export name target {local:?} is not exported")
            }
            Self::UnknownTierTarget { local } => {
                write!(f, "export tier target {local:?} is not exported")
            }
            Self::InvalidTemplate(error) => {
                write!(f, "export produced an invalid template: {error:?}")
            }
            Self::InvalidPlan(error) => write!(f, "export produced an invalid plan: {error:?}"),
            Self::Codec(error) => write!(f, "export PRST encoding failed: {error:?}"),
            Self::WireRoundTripMismatch => {
                write!(f, "export PRST round-trip did not reproduce the template")
            }
            Self::AllocationFailed => write!(f, "export scratch allocation failed"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ExportError {}

impl From<TemplateError> for ExportError {
    fn from(error: TemplateError) -> Self {
        Self::InvalidTemplate(error)
    }
}

impl From<PlanError> for ExportError {
    fn from(error: PlanError) -> Self {
        Self::InvalidPlan(error)
    }
}

impl From<TemplateCodecError> for ExportError {
    fn from(error: TemplateCodecError) -> Self {
        Self::Codec(error)
    }
}

/// Exports a live scene tree back into replayable templates.
///
/// The returned bytes are what the existing PRST readers consume, and the
/// returned [`ExportStats`] record exactly what the three budgets measured.
///
/// # Errors
///
/// Returns [`ExportError::ResourceLimit`] when a budget is exceeded, and the
/// structural or registration variants of [`ExportError`] when the world holds
/// content the template format cannot represent faithfully.
pub fn export_scene_template(
    world: &World,
    tree: &SceneTreeSpawn,
    request: &ExportRequest,
    encoders: &TemplateEncoderRegistry,
) -> Result<ExportedTemplate, ExportError> {
    let mut instances = 0usize;
    export_level(world, tree, request, encoders, 0, &mut instances)
}

/// Preflight measurements, computed without allocating.
#[derive(Clone, Copy, Debug, Default)]
struct Measured {
    entities: usize,
    component_rows: usize,
    edges: usize,
    column_bytes: usize,
}

impl Measured {
    fn work(&self) -> usize {
        self.entities
            .saturating_add(self.component_rows)
            .saturating_add(self.edges)
    }
}

/// One archetype group under construction: the registry keys that form its
/// signature, the world components they stand for, and its members.
struct GroupBuild {
    signature: Vec<ComponentTypeId>,
    components: Vec<ComponentId>,
    locals: Vec<LocalEntityId>,
}

fn export_level(
    world: &World,
    tree: &SceneTreeSpawn,
    request: &ExportRequest,
    encoders: &TemplateEncoderRegistry,
    depth: usize,
    instances: &mut usize,
) -> Result<ExportedTemplate, ExportError> {
    if request.guid.is_nil() {
        return Err(ExportError::NilGuid);
    }
    if request.schema == 0 {
        return Err(ExportError::InvalidSchema {
            schema: request.schema,
        });
    }
    let limits = request.limits;
    if depth > limits.max_depth {
        return Err(ExportError::DepthLimit {
            template: request.guid,
            depth,
        });
    }
    let instance_index = *instances;
    *instances = instances.saturating_add(1);
    if *instances > limits.max_instances {
        return Err(ExportError::InstanceLimit {
            limit: limits.max_instances,
            found: instance_index,
        });
    }

    // Phase 1 — measure everything the budgets bound. This pass allocates
    // nothing, so a rejected export never reserved an output buffer.
    let measured = measure_level(world, tree, encoders)?;
    check_budgets(measured, limits)?;
    if measured.entities > LocalEntityId::RESERVED_BASE as usize {
        // A plan addresses locals by `u32`, so the base segment is the hard
        // ceiling even when the caller's budget is larger.
        return Err(ExportError::ResourceLimit {
            kind: "entities",
            limit: LocalEntityId::RESERVED_BASE as usize,
            found: measured.entities,
        });
    }

    // Phase 2 — assign dense template-local ids in canonical order.
    let pairs = live_entities(world, tree)?;
    let mut by_bits: BTreeMap<u64, LocalEntityId> = BTreeMap::new();
    let mut by_local: BTreeMap<LocalEntityId, LocalEntityId> = BTreeMap::new();
    for (index, (local, entity)) in pairs.iter().enumerate() {
        let new_local = LocalEntityId::new(index as u32);
        by_bits.insert(entity.to_bits(), new_local);
        by_local.insert(*local, new_local);
    }

    // Phase 3 — group by sorted component signature. The `BTreeMap` key order is
    // the canonical group order, so neither world archetype order nor allocation
    // order can influence the output.
    let mut builds: BTreeMap<Vec<ComponentTypeId>, GroupBuild> = BTreeMap::new();
    let mut signature: Vec<ComponentTypeId> = Vec::new();
    let mut components: Vec<ComponentId> = Vec::new();
    let mut sorted: Vec<(ComponentTypeId, ComponentId)> = Vec::new();
    for (index, (local, entity)) in pairs.iter().enumerate() {
        signature.clear();
        components.clear();
        sorted.clear();
        for &component in archetype_components(world, *entity, *local)?.iter() {
            let reflected =
                world
                    .reflect_stable_id(component)
                    .ok_or(ExportError::NonReflectComponent {
                        local: *local,
                        component,
                    })?;
            let (key, _) =
                encoders
                    .find_reflected(reflected)
                    .ok_or(ExportError::UnregisteredComponent {
                        local: *local,
                        component,
                    })?;
            sorted.push((key, component));
        }
        // The signature and the world components must stay index-aligned: the
        // column loop below zips them, so both are ordered by the registry key,
        // not by the world's own component-id order.
        sorted.sort_unstable_by_key(|(key, _)| *key);
        for &(key, component) in sorted.iter() {
            signature.push(key);
            components.push(component);
        }
        let entry = builds
            .entry(signature.clone())
            .or_insert_with(|| GroupBuild {
                signature: signature.clone(),
                components: components.clone(),
                locals: Vec::new(),
            });
        entry.locals.push(LocalEntityId::new(index as u32));
    }

    // Phase 4 — write one column per signature entry, row by row.
    let mut row: Vec<u8> = Vec::new();
    row.try_reserve_exact(encoders.widest_row())
        .map_err(|_| ExportError::AllocationFailed)?;
    let mut groups: Vec<ArchetypeGroup> = Vec::new();
    groups
        .try_reserve_exact(builds.len())
        .map_err(|_| ExportError::AllocationFailed)?;
    let mut field_slots: Vec<FieldSlot> = Vec::new();
    field_slots
        .try_reserve_exact(measured.component_rows)
        .map_err(|_| ExportError::AllocationFailed)?;

    for (group_index, build) in builds.values().enumerate() {
        let rows = build.locals.len();
        let mut columns: Vec<Column> = Vec::new();
        columns
            .try_reserve_exact(build.signature.len())
            .map_err(|_| ExportError::AllocationFailed)?;
        for (column_index, (key, world_component)) in build
            .signature
            .iter()
            .zip(build.components.iter())
            .enumerate()
        {
            let block_local = build
                .locals
                .first()
                .copied()
                .unwrap_or(LocalEntityId::new(0));
            let encoder = encoders.get(*key).ok_or(ExportError::EncoderTypeMismatch {
                local: block_local,
                component: *world_component,
            })?;
            let size = encoder.layout().size;
            let capacity = rows.checked_mul(size).ok_or(ExportError::ResourceLimit {
                kind: "column_bytes",
                limit: usize::MAX,
                found: usize::MAX,
            })?;
            let mut blob: Vec<u8> = Vec::new();
            blob.try_reserve_exact(capacity)
                .map_err(|_| ExportError::AllocationFailed)?;
            for &new_local in build.locals.iter() {
                let (local, entity) = pairs[new_local.index() as usize];
                let value = world.get_reflect(entity, encoder.reflected_type()).ok_or(
                    ExportError::NonReflectComponent {
                        local,
                        component: *world_component,
                    },
                )?;
                row.resize(size, 0);
                encoder
                    .write_row(value, &mut row)
                    .map_err(|failure| match failure {
                        RowFailure::TypeMismatch => ExportError::EncoderTypeMismatch {
                            local,
                            component: *world_component,
                        },
                        RowFailure::Rejected(code) => ExportError::Encode {
                            local,
                            component: *key,
                            code,
                        },
                        RowFailure::Width { found } => ExportError::RowWidthMismatch {
                            local,
                            component: *key,
                            expected: size,
                            found,
                        },
                    })?;
                for field in encoder.entity_fields() {
                    let offset = field.byte_offset as usize;
                    let end = offset + EntityField::WIDTH as usize;
                    // Registration proved `end <= size` and `row.len() == size`,
                    // so the slice is exactly eight bytes.
                    let mut bits = [0u8; 8];
                    bits.copy_from_slice(&row[offset..end]);
                    let Some(&target) = by_bits.get(&u64::from_le_bytes(bits)) else {
                        return Err(ExportError::UnresolvedEntityField {
                            local,
                            component: *key,
                            byte_offset: field.byte_offset,
                        });
                    };
                    row[offset..offset + 4].copy_from_slice(&target.index().to_le_bytes());
                    row[offset + 4..end].fill(0);
                    field_slots.push(FieldSlot {
                        local: new_local,
                        group: group_index as u32,
                        column: column_index as u32,
                        byte_offset: field.byte_offset,
                    });
                }
                blob.extend_from_slice(&row);
            }
            columns.push(Column::new(*key, blob));
        }
        groups.push(ArchetypeGroup::new(
            ArchetypeSignature::new(build.signature.clone()),
            build.locals.to_vec().into_boxed_slice(),
            columns.into_boxed_slice(),
        ));
    }

    // Phase 5 — flat hierarchy, ascending child id.
    let hierarchy = hierarchy_edges(world, &pairs, &by_bits, depth)?;

    // Phase 6 — nested slots, recursing into each child instance.
    let mut children: Vec<ExportedChild> = Vec::new();
    children
        .try_reserve_exact(tree.children.len())
        .map_err(|_| ExportError::AllocationFailed)?;
    for child in tree.children.iter() {
        let Some(&slot_root) = by_local.get(&child.slot_root) else {
            return Err(ExportError::UnknownSlotRoot {
                root: child.slot_root,
            });
        };
        if child.template.is_nil() {
            return Err(ExportError::NilNestedTemplate { root: slot_root });
        }
        if child.template == request.guid {
            return Err(ExportError::SelfNestedTemplate { root: slot_root });
        }
        if children
            .iter()
            .any(|existing| existing.slot_root == slot_root)
        {
            return Err(ExportError::DuplicateSlotRoot { root: slot_root });
        }
        let export = export_level(
            world,
            &child.tree,
            &request.nested(child.template),
            encoders,
            depth + 1,
            instances,
        )?;
        children.push(ExportedChild {
            slot_root,
            template: child.template,
            export,
        });
    }
    children.sort_unstable_by_key(|child| (child.slot_root, child.template));

    let mut nested: Vec<NestedSlot> = Vec::new();
    nested
        .try_reserve_exact(children.len())
        .map_err(|_| ExportError::AllocationFailed)?;
    let mut dependencies: Vec<StableGuid> = Vec::new();
    dependencies
        .try_reserve_exact(children.len())
        .map_err(|_| ExportError::AllocationFailed)?;
    for child in children.iter() {
        nested.push(NestedSlot::new(child.slot_root, child.template));
        dependencies.push(child.template);
    }
    dependencies.sort_unstable();
    dependencies.dedup();

    // Phase 7 — authoring metadata, translated into the new numbering.
    let mut names = NameTable::new();
    for (name, local) in request.names.iter() {
        let Some(&mapped) = by_local.get(&local) else {
            return Err(ExportError::UnknownNameTarget { local });
        };
        names.insert(name, mapped);
    }
    let mut tiers = ResidencyPlan::new();
    for (local, tier) in request.tiers.iter() {
        let Some(&mapped) = by_local.get(&local) else {
            return Err(ExportError::UnknownTierTarget { local });
        };
        tiers.set(mapped, tier);
    }

    let plan = InstantiationPlan {
        entity_count: pairs.len() as u32,
        groups: groups.into_boxed_slice(),
        entity_valued_fields: field_slots.into_boxed_slice(),
        hierarchy: hierarchy.into_boxed_slice(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    };
    plan.validate()?;

    let template = SceneTemplate {
        guid: request.guid,
        schema: request.schema,
        plan,
        names,
        nested: nested.into_boxed_slice(),
        tiers,
        deps: dependencies.into_boxed_slice(),
    };
    template.validate()?;

    let bytes = encode_template(&template)?;
    // Self-check: the emitted bytes must decode back to exactly this template.
    // Cheap insurance that "exported ⇒ replayable" holds for every export, not
    // only for the ones a test happens to cover.
    let decoded = decode_template(&bytes, TemplateDecodeLimits::default())?;
    if decoded != template {
        return Err(ExportError::WireRoundTripMismatch);
    }

    let instances_in_tree = 1 + children
        .iter()
        .map(|child| child.export.stats.instances)
        .sum::<usize>();
    Ok(ExportedTemplate {
        stats: ExportStats {
            entities: measured.entities,
            component_rows: measured.component_rows,
            column_bytes: measured.column_bytes,
            work: measured.work(),
            groups: template.plan.groups.len(),
            nested: template.nested.len(),
            instances: instances_in_tree,
            template_bytes: bytes.len(),
        },
        template,
        bytes,
        children: children.into_boxed_slice(),
    })
}

/// Checks the three measured budgets, in the documented order.
fn check_budgets(measured: Measured, limits: ExportLimits) -> Result<(), ExportError> {
    if measured.entities > limits.max_entities {
        return Err(ExportError::ResourceLimit {
            kind: "entities",
            limit: limits.max_entities,
            found: measured.entities,
        });
    }
    if measured.column_bytes > limits.max_column_bytes {
        return Err(ExportError::ResourceLimit {
            kind: "column_bytes",
            limit: limits.max_column_bytes,
            found: measured.column_bytes,
        });
    }
    let work = measured.work();
    if work > limits.max_work {
        return Err(ExportError::ResourceLimit {
            kind: "work",
            limit: limits.max_work,
            found: work,
        });
    }
    Ok(())
}

/// The live components of one instance entity, rejecting unrepresentable ones.
fn archetype_components<'w>(
    world: &'w World,
    entity: Entity,
    local: LocalEntityId,
) -> Result<&'w [ComponentId], ExportError> {
    let location = world
        .entities()
        .location(entity)
        .ok_or(ExportError::StaleEntity { local })?;
    if location.is_empty() {
        return Err(ExportError::StaleEntity { local });
    }
    let archetype = world
        .archetypes()
        .get(location.archetype_id)
        .ok_or(ExportError::StaleEntity { local })?;
    if let Some(binding) = archetype.shared_bindings().first() {
        return Err(ExportError::SharedComponent {
            local,
            component: binding.0,
        });
    }
    Ok(archetype.components().ids())
}

/// Measures one level without allocating.
fn measure_level(
    world: &World,
    tree: &SceneTreeSpawn,
    encoders: &TemplateEncoderRegistry,
) -> Result<Measured, ExportError> {
    let mut measured = Measured::default();
    let child_of = world.components().id_of::<ChildOf>();
    for (local, entity) in tree.root.remap().entities() {
        if tree.root.resolve(local).is_none() {
            // Structural-override tombstone: the entity is no longer part of the
            // instance, so it is not part of the exported template either.
            continue;
        }
        let components = archetype_components(world, entity, local)?;
        measured.entities = measured.entities.saturating_add(1);
        for &component in components {
            let reflected = world
                .reflect_stable_id(component)
                .ok_or(ExportError::NonReflectComponent { local, component })?;
            let (_, encoder) = encoders
                .find_reflected(reflected)
                .ok_or(ExportError::UnregisteredComponent { local, component })?;
            if world.reflect_component_id(reflected) != Some(component) {
                return Err(ExportError::NonReflectComponent { local, component });
            }
            measured.component_rows = measured.component_rows.saturating_add(1);
            measured.column_bytes = measured.column_bytes.saturating_add(encoder.layout().size);
        }
        for (relation, _kind) in world.relations().iter_kinds() {
            let index = world.relations().index();
            let outgoing = index.targets(relation, entity).len();
            let incoming = index.sources(relation, entity).len();
            measured.edges = measured
                .edges
                .saturating_add(outgoing)
                .saturating_add(incoming);
            if Some(relation) != child_of && (outgoing > 0 || incoming > 0) {
                return Err(ExportError::UnsupportedRelation { local, relation });
            }
        }
    }
    Ok(measured)
}

/// Every live `(instance local, entity)` pair in canonical order.
fn live_entities(
    world: &World,
    tree: &SceneTreeSpawn,
) -> Result<Vec<(LocalEntityId, Entity)>, ExportError> {
    let remap = tree.root.remap();
    let mut pairs: Vec<(LocalEntityId, Entity)> = Vec::new();
    pairs
        .try_reserve_exact(remap.base_len() + remap.reserved_len())
        .map_err(|_| ExportError::AllocationFailed)?;
    for (local, entity) in remap.entities() {
        if tree.root.resolve(local).is_none() {
            continue;
        }
        if world
            .entities()
            .location(entity)
            .is_none_or(prism_ecs::entity::EntityLocation::is_empty)
        {
            return Err(ExportError::StaleEntity { local });
        }
        pairs.push((local, entity));
    }
    Ok(pairs)
}

/// Flat `(child, parent)` edges in ascending child-local order.
///
/// `depth` matters for exactly one case: a nested instance's root is attached to
/// its parent's slot root by a `ChildOf` edge that belongs to the *parent*
/// instance. That edge is not part of this template — the nested runtime
/// re-creates it from [`NestedSlot::root`](crate::NestedSlot) — so it is skipped
/// here instead of being refused as a foreign parent.
fn hierarchy_edges(
    world: &World,
    pairs: &[(LocalEntityId, Entity)],
    by_bits: &BTreeMap<u64, LocalEntityId>,
    depth: usize,
) -> Result<Vec<(LocalEntityId, LocalEntityId)>, ExportError> {
    let mut edges: Vec<(LocalEntityId, LocalEntityId)> = Vec::new();
    edges
        .try_reserve_exact(pairs.len().saturating_sub(1))
        .map_err(|_| ExportError::AllocationFailed)?;
    for (index, (local, entity)) in pairs.iter().enumerate() {
        let new_local = LocalEntityId::new(index as u32);
        match world.relation_targets::<ChildOf>(*entity) {
            [] => {
                if index == 0 {
                    continue;
                }
                return Err(ExportError::MissingParent { local: *local });
            }
            [parent] => {
                let internal = by_bits.get(&parent.to_bits()).copied();
                if index == 0 {
                    match internal {
                        Some(parent_new) => {
                            return Err(ExportError::RootHasParent { parent: parent_new });
                        }
                        // Below the root level the instance root's parent is the
                        // parent instance's slot root, which the nested runtime
                        // re-creates; it is not an edge of this template.
                        None if depth > 0 => continue,
                        None => {
                            return Err(ExportError::ForeignParent {
                                local: *local,
                                parent: parent.to_bits(),
                            });
                        }
                    }
                }
                match internal {
                    Some(parent_new) => edges.push((new_local, parent_new)),
                    None => {
                        return Err(ExportError::ForeignParent {
                            local: *local,
                            parent: parent.to_bits(),
                        });
                    }
                }
            }
            [first, second, ..] => {
                return Err(ExportError::MultipleParents {
                    local: *local,
                    first: by_bits
                        .get(&first.to_bits())
                        .copied()
                        .unwrap_or(LocalEntityId::new(0)),
                    second: by_bits
                        .get(&second.to_bits())
                        .copied()
                        .unwrap_or(LocalEntityId::new(0)),
                });
            }
        }
    }
    Ok(edges)
}
