//! Layered per-field override composition for nested instances (design §7.3, §13).
//!
//! The crate already had two override granularities: a whole typed value written
//! through a reflect [`FieldPath`], and a whole-set "keep it or drop it"
//! decision at rebuild time. Neither can express the nested-prefab layering the
//! design promises — *"the instance overrides these two bytes of this
//! component, the parent prefab overrides those four, everything else keeps
//! following the template"*.
//!
//! This module adds exactly that layer, without touching the PRST wire format:
//! one sparse field is `(target local entity, component type id, byte span
//! inside one component row)`. `PRST` columns carry no row width, so the row
//! ABI stays where it already lives (the materializer's `RowLayout`, mirrored
//! into [`ComponentLayout`]) and no new field-name table has to be baked into
//! the template.
//!
//! # Rules, written down once
//!
//! - **Priority is the rank, not the container order.** A stack may arrive in
//!   any order; it is sorted by [`LayerRank`] internally, so two orderings of
//!   the same layers produce byte-identical results.
//! - **Sources are ordered.** Every layer declares an [`OverrideSource`]: the
//!   instance outranks every parent prefab, and a parent prefab outranks the
//!   template defaults. A stack whose ranks contradict that ladder is rejected.
//! - **Higher layers win per byte.** A higher-layer span overwrites exactly the
//!   bytes it declares; bytes it does not declare keep the lower layer's value
//!   (partial overlap therefore trims the lower field instead of erasing it).
//! - **Same-layer conflicts are errors, never last-write-wins.** Two writes to
//!   the same span, an overlapping second write, or an out-of-order entry list
//!   is [`PrefabOverrideError`], not a silent `BTreeMap` insert.
//! - **Every span is validated before a single byte is produced:** inside the
//!   component row width, aligned to the component's field alignment, and
//!   accepted by the component's declared row-validation hook.
//! - **Four budgets, all fail-closed before the first write:** layers, entries,
//!   encoded bytes, and work. Any rejection returns `Err` with an empty output.
//!
//! # Where it plugs in
//!
//! - [`merge_override_layers`] resolves a layer stack against one
//!   [`OverridePlan`] and returns the flat, disjoint write set plus an
//!   [`OverrideReport`].
//! - [`retain_across_plans`] is the rebuild/hot-reload migration step: fields
//!   whose span still maps onto the new layout keep their exact bytes, the rest
//!   are dropped *individually* and reported, instead of the whole set being
//!   thrown away.
//! - [`encode_override_layers`] / [`decode_override_layers`] give the layer
//!   stack a stable, canonical byte encoding with a layout fingerprint, so a
//!   captured override set is reproducible and decodable back to an equal value.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::identity::LocalEntityId;
use crate::overrides::{
    fnv1a_64, ComponentTypeId, OverrideSet, OverrideValue, PropertyOverride, StructuralOp,
    FNV64_PRIME,
};
use crate::path::FieldPath;
use crate::plan::{ArchetypeGroup, InstantiationPlan};

/// Magic of the stable override-layer encoding.
pub const OVERRIDE_MAGIC: [u8; 4] = *b"OVRD";

/// Wire format version of [`OVERRIDE_MAGIC`] payloads.
///
/// A reader rejects any other version instead of guessing: the encoding is small
/// and canonical, so a version bump is a deliberate migration, not a negotiation.
pub const OVERRIDE_FORMAT_VERSION: u16 = 1;

/// Generation a row layout starts at when the caller declares no other one.
///
/// One generation is one baked row ABI. Overrides captured against generation
/// *N* are only merged into a plan of generation *N*: a byte span is meaningless
/// under a different row layout, so a stale layer is skipped (and reported)
/// rather than applied to whatever field now happens to live at that offset.
pub const DEFAULT_GENERATION: u32 = 1;

/// Header bytes of one encoded layer stack: magic, version, padding, layout
/// fingerprint, entity count, generation, layer count, padding.
const STACK_HEADER_BYTES: u64 = 32;
/// Header bytes of one encoded layer block.
const LAYER_HEADER_BYTES: u64 = 16;
/// Header bytes of one encoded field entry (`local`, `component`, `start`, `len`).
const ENTRY_HEADER_BYTES: u64 = 20;
/// Merge steps charged for one layer visit.
const WORK_PER_LAYER: u64 = 1;
/// Merge steps charged for one field entry (canonical-order check + span check).
const WORK_PER_ENTRY: u64 = 2;
/// Extra merge steps charged when the entry also runs a row-validation hook.
const WORK_PER_VALIDATED_ENTRY: u64 = 1;

/// Priority of one override layer inside a layer stack.
///
/// Larger ranks win. Ranks are explicit rather than positional so that the
/// caller's container order can never change the merged result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LayerRank(u32);

impl LayerRank {
    /// Wraps an explicit rank.
    #[must_use]
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// The raw rank.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Which layer of the prefab ladder an override layer comes from.
///
/// The ladder is *instance > parent prefab > template default* (design §7.3).
/// Consecutive layers ordered by [`LayerRank`] must not step back down that
/// ladder: an instance-level write can never be outranked by a prefab default,
/// and any such stack is rejected instead of silently resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OverrideSource {
    /// Sparse defaults declared by the template that owns the columns.
    TemplateDefault,
    /// Overrides authored on a prefab (or prefab variant) between instance and
    /// template.
    Prefab,
    /// Overrides authored on the live instance itself.
    Instance,
}

impl OverrideSource {
    /// Ladder position; the instance ladder is the highest.
    const fn ladder(self) -> u8 {
        match self {
            Self::TemplateDefault => 0,
            Self::Prefab => 1,
            Self::Instance => 2,
        }
    }

    /// The encoding tag of this source.
    const fn tag(self) -> u8 {
        self.ladder()
    }

    /// Decodes an encoding tag.
    const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::TemplateDefault),
            1 => Some(Self::Prefab),
            2 => Some(Self::Instance),
            _ => None,
        }
    }
}

/// Checked budgets for one merge, encode, or decode call (design §7.4 fail-closed).
///
/// All four dimensions are checked before the first output byte exists, so a
/// rejected call never leaves a half-built write set behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverrideBudgets {
    /// Maximum layers in one stack (`PRST`-independent, a policy ceiling).
    pub max_layers: usize,
    /// Maximum declared field entries across all layers.
    pub max_entries: u64,
    /// Maximum canonical encoded bytes across all layers.
    pub max_bytes: u64,
    /// Maximum merge steps (layer visits + entry checks + validator hooks +
    /// per-boundary winner scans).
    pub max_work: u64,
}

impl Default for OverrideBudgets {
    fn default() -> Self {
        Self {
            max_layers: 256,
            max_entries: 1 << 20,
            max_bytes: 64 * 1024 * 1024,
            max_work: 8 << 20,
        }
    }
}

impl OverrideBudgets {
    /// Builds an explicit budget set.
    #[must_use]
    pub const fn new(max_layers: usize, max_entries: u64, max_bytes: u64, max_work: u64) -> Self {
        Self {
            max_layers,
            max_entries,
            max_bytes,
            max_work,
        }
    }
}

/// Running accounting for the four budget dimensions.
#[derive(Clone, Copy, Debug, Default)]
struct BudgetTracker {
    layers: u64,
    entries: u64,
    bytes: u64,
    work: u64,
}

impl BudgetTracker {
    fn reserve_layers(
        &mut self,
        count: usize,
        budgets: &OverrideBudgets,
    ) -> Result<(), PrefabOverrideError> {
        self.layers = self.layers.saturating_add(count as u64);
        if self.layers > budgets.max_layers as u64 {
            return Err(PrefabOverrideError::LayerBudgetExceeded {
                layers: self.layers,
                limit: budgets.max_layers as u64,
            });
        }
        Ok(())
    }

    fn reserve_entries(
        &mut self,
        count: u64,
        budgets: &OverrideBudgets,
    ) -> Result<(), PrefabOverrideError> {
        self.entries = self.entries.saturating_add(count);
        if self.entries > budgets.max_entries {
            return Err(PrefabOverrideError::EntryBudgetExceeded {
                entries: self.entries,
                limit: budgets.max_entries,
            });
        }
        Ok(())
    }

    fn reserve_bytes(
        &mut self,
        count: u64,
        budgets: &OverrideBudgets,
    ) -> Result<(), PrefabOverrideError> {
        self.bytes = self.bytes.saturating_add(count);
        if self.bytes > budgets.max_bytes {
            return Err(PrefabOverrideError::ByteBudgetExceeded {
                bytes: self.bytes,
                limit: budgets.max_bytes,
            });
        }
        Ok(())
    }

    fn reserve_work(
        &mut self,
        count: u64,
        budgets: &OverrideBudgets,
    ) -> Result<(), PrefabOverrideError> {
        self.work = self.work.saturating_add(count);
        if self.work > budgets.max_work {
            return Err(PrefabOverrideError::WorkBudgetExceeded {
                work: self.work,
                limit: budgets.max_work,
            });
        }
        Ok(())
    }
}

/// Row ABI of one component plus its optional declared row-validation hook.
///
/// `row_width` and `alignment` mirror the materializer's `RowLayout` on purpose:
/// an instance that is materialized with one ABI and overridden with another is
/// a bug this type refuses to express. The hook exists so a component can reuse
/// *its own* declared validation (the same one the materializer/bake side runs)
/// instead of this module growing a second, weaker validator.
#[derive(Clone, Copy)]
pub struct ComponentLayout {
    component: ComponentTypeId,
    row_width: u32,
    alignment: u32,
    row_validator: Option<fn(&[u8]) -> Result<(), u32>>,
}

impl PartialEq for ComponentLayout {
    fn eq(&self, other: &Self) -> bool {
        if self.component != other.component
            || self.row_width != other.row_width
            || self.alignment != other.alignment
        {
            return false;
        }
        match (self.row_validator, other.row_validator) {
            (None, None) => true,
            // `fn_addr_eq` is the sanctioned comparison: plain `==` on function
            // pointers warns because addresses are not unique across codegen
            // units.
            (Some(left), Some(right)) => core::ptr::fn_addr_eq(left, right),
            _ => false,
        }
    }
}

impl Eq for ComponentLayout {}

impl fmt::Debug for ComponentLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComponentLayout")
            .field("component", &self.component)
            .field("row_width", &self.row_width)
            .field("alignment", &self.alignment)
            .field("has_row_validator", &self.row_validator.is_some())
            .finish()
    }
}

impl ComponentLayout {
    /// Declares `row_width` bytes per row and an `alignment`-byte field
    /// alignment for `component`.
    #[must_use]
    pub const fn new(component: ComponentTypeId, row_width: u32, alignment: u32) -> Self {
        Self {
            component,
            row_width,
            alignment,
            row_validator: None,
        }
    }

    /// Installs the component's own row-validation hook.
    ///
    /// The hook receives exactly the declared span bytes of one field and
    /// returns an application-defined failure code when it rejects them.
    #[must_use]
    pub const fn with_row_validator(mut self, validator: fn(&[u8]) -> Result<(), u32>) -> Self {
        self.row_validator = Some(validator);
        self
    }

    /// The component this layout describes.
    #[must_use]
    pub const fn component(&self) -> ComponentTypeId {
        self.component
    }

    /// Bytes consumed by one row of this component.
    #[must_use]
    pub const fn row_width(&self) -> u32 {
        self.row_width
    }

    /// Field alignment of this component's row.
    #[must_use]
    pub const fn alignment(&self) -> u32 {
        self.alignment
    }

    /// Whether a row-validation hook is installed.
    #[must_use]
    pub const fn has_row_validator(&self) -> bool {
        self.row_validator.is_some()
    }

    /// Runs the declared hook, if any.
    fn validate_row(&self, payload: &[u8]) -> Result<(), u32> {
        match self.row_validator {
            Some(validator) => validator(payload),
            None => Ok(()),
        }
    }
}

/// The target layout one layer stack is resolved against.
///
/// This is the piece `PRST` cannot supply: the wire format has no row width, so
/// the caller (materializer registry, bake, or export encoder registry) states
/// the row ABI once and every span is checked against it. [`Self::from_plan`]
/// takes the entity set from an [`InstantiationPlan`]; layouts are then added
/// with [`Self::add_layout`] and cross-checked with [`Self::verify_plan`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OverridePlan {
    entity_count: u32,
    generation: u32,
    layouts: BTreeMap<u64, ComponentLayout>,
    declared_locals: Option<BTreeMap<u32, LocalEntityId>>,
}

impl OverridePlan {
    /// Declares a plan with `entity_count` local entities and an explicit
    /// generation.
    #[must_use]
    pub fn new_with_generation(entity_count: u32, generation: u32) -> Self {
        Self {
            entity_count,
            generation,
            layouts: BTreeMap::new(),
            declared_locals: None,
        }
    }

    /// Declares a plan with `entity_count` local entities at
    /// [`DEFAULT_GENERATION`].
    #[must_use]
    pub fn new(entity_count: u32) -> Self {
        Self::new_with_generation(entity_count, DEFAULT_GENERATION)
    }

    /// Takes the entity set and generation-agnostic shape from a baked plan.
    ///
    /// Row widths are deliberately *not* derived here: the plan does not carry
    /// them, and inventing a width from `blob.len() / locals.len()` would make
    /// every span "valid" against a guessed ABI. Callers add real layouts with
    /// [`Self::add_layout`] and can cross-check them with [`Self::verify_plan`].
    #[must_use]
    pub fn from_plan(plan: &InstantiationPlan) -> Self {
        let mut locals = BTreeMap::new();
        for group in plan.groups.iter() {
            for local in group.locals.iter() {
                let _ = locals.insert(local.0, *local);
            }
        }
        Self {
            entity_count: plan.entity_count,
            generation: DEFAULT_GENERATION,
            layouts: BTreeMap::new(),
            declared_locals: Some(locals),
        }
    }

    /// Sets the row-layout generation.
    #[must_use]
    pub const fn with_generation(mut self, generation: u32) -> Self {
        self.generation = generation;
        self
    }

    /// Declares one component's row ABI.
    ///
    /// Rejects a duplicate component, a zero row width, and a zero alignment:
    /// each of those would make span validation meaningless.
    pub fn add_layout(&mut self, layout: ComponentLayout) -> Result<(), PrefabOverrideError> {
        let component = layout.component();
        if layout.row_width() == 0 {
            return Err(PrefabOverrideError::ZeroRowWidth { component });
        }
        if layout.alignment() == 0 {
            return Err(PrefabOverrideError::ZeroRowAlignment { component });
        }
        match self.layouts.insert(component.raw(), layout) {
            Some(_) => Err(PrefabOverrideError::DuplicateComponentLayout { component }),
            None => Ok(()),
        }
    }

    /// Restricts valid override targets to the given local entities.
    ///
    /// Without this, a target is valid when `local.0 < entity_count`.
    pub fn declare_local(&mut self, local: LocalEntityId) {
        self.declared_locals
            .get_or_insert_with(BTreeMap::new)
            .insert(local.0, local);
    }

    /// Number of local entities this plan declares.
    #[must_use]
    pub const fn entity_count(&self) -> u32 {
        self.entity_count
    }

    /// The row-layout generation.
    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// Number of declared component layouts.
    #[must_use]
    pub fn layout_count(&self) -> usize {
        self.layouts.len()
    }

    /// Looks up one component's row ABI.
    #[must_use]
    pub fn layout(&self, component: ComponentTypeId) -> Option<&ComponentLayout> {
        self.layouts.get(&component.raw())
    }

    /// Whether `local` may be targeted by an override.
    #[must_use]
    pub fn contains_local(&self, local: LocalEntityId) -> bool {
        match &self.declared_locals {
            Some(locals) => locals.contains_key(&local.0),
            None => local.0 < self.entity_count,
        }
    }

    /// Layout fingerprint: generation, entity count, and every declared
    /// component's `(row width, alignment, validator presence)`.
    ///
    /// Stable across runs and across component registration order (layouts live
    /// in a `BTreeMap`). Payload *schema* drift is not covered here on purpose —
    /// that is what the row-validation hook and [`retain_across_plans`] are for.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let mut hash = fnv1a_64(b"prism_scene.override_layout");
        hash = mix(hash, u64::from(self.generation));
        hash = mix(hash, u64::from(self.entity_count));
        hash = mix(hash, self.layouts.len() as u64);
        for (component, layout) in &self.layouts {
            hash = mix(hash, *component);
            hash = mix(hash, u64::from(layout.row_width()));
            hash = mix(hash, u64::from(layout.alignment()));
            hash = mix(hash, u64::from(layout.has_row_validator()));
        }
        hash
    }

    /// Cross-checks every declared layout against the plan's columns.
    ///
    /// This is the only place a row width can be *derived* from `PRST` data
    /// (`blob.len() / locals.len()`), and it is used as a consistency check
    /// only: a column whose blob is not a whole number of rows, or whose derived
    /// row width disagrees with the declared one, means the override ABI and the
    /// baked column came from different bakes.
    pub fn verify_plan(&self, plan: &InstantiationPlan) -> Result<(), PrefabOverrideError> {
        if plan.entity_count != self.entity_count {
            return Err(PrefabOverrideError::EntityCountMismatch {
                declared: self.entity_count,
                plan: plan.entity_count,
            });
        }
        for group in plan.groups.iter() {
            self.verify_group(group)?;
        }
        Ok(())
    }

    fn verify_group(&self, group: &ArchetypeGroup) -> Result<(), PrefabOverrideError> {
        let rows = group.len() as u64;
        for column in group.columns.iter() {
            let bytes = column.byte_len() as u64;
            if rows == 0 {
                if bytes == 0 {
                    continue;
                }
                return Err(PrefabOverrideError::ColumnRemainder {
                    component: column.component,
                    bytes,
                    locals: group.len(),
                });
            }
            if !bytes.is_multiple_of(rows) {
                return Err(PrefabOverrideError::ColumnRemainder {
                    component: column.component,
                    bytes,
                    locals: group.len(),
                });
            }
            let derived = bytes / rows;
            if let Some(layout) = self.layout(column.component)
                && u64::from(layout.row_width()) != derived
            {
                return Err(PrefabOverrideError::PlanRowWidthMismatch {
                    component: column.component,
                    row_width: layout.row_width(),
                    derived,
                });
            }
        }
        Ok(())
    }
}

/// One sparse field write: `payload` replaces `[start, start + len)` of
/// `target`'s `component` row.
///
/// The payload is the authoritative divergence snapshot *and* the patch source:
/// the effective value of the span is "the template row bytes with this span
/// overwritten". Keeping one authoritative form avoids the classic
/// double-representation bug (an in-place patch whose staged bytes silently
/// disagree with the stored value).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerEntry {
    target: LocalEntityId,
    component: ComponentTypeId,
    start: u32,
    payload: Vec<u8>,
}

impl LayerEntry {
    /// Builds one field write.
    ///
    /// Rejects an empty span (a zero-width write is not an override) and a span
    /// that would overflow the `u32` row-offset space.
    pub fn new(
        target: LocalEntityId,
        component: ComponentTypeId,
        start: u32,
        payload: Vec<u8>,
    ) -> Result<Self, PrefabOverrideError> {
        if payload.is_empty() {
            return Err(PrefabOverrideError::EmptyFieldSpan {
                target,
                component,
                start,
            });
        }
        let len = u32::try_from(payload.len()).map_err(|_| PrefabOverrideError::FieldTooLarge {
            target,
            component,
            start,
            len: payload.len(),
        })?;
        if u64::from(start) + u64::from(len) > u64::from(u32::MAX) {
            return Err(PrefabOverrideError::SpanOverflow {
                target,
                component,
                start,
                len,
            });
        }
        Ok(Self {
            target,
            component,
            start,
            payload,
        })
    }

    /// The overridden entity (template-local).
    #[must_use]
    pub const fn target(&self) -> LocalEntityId {
        self.target
    }

    /// The overridden component.
    #[must_use]
    pub const fn component(&self) -> ComponentTypeId {
        self.component
    }

    /// Byte offset of the span inside one component row.
    #[must_use]
    pub const fn start(&self) -> u32 {
        self.start
    }

    /// Byte length of the span.
    #[must_use]
    pub fn len(&self) -> u32 {
        self.payload.len() as u32
    }

    /// Whether the span is empty (never true for a constructed entry).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.payload.is_empty()
    }

    /// End of the span, exclusive, in `u64` so a validated span cannot wrap.
    #[must_use]
    pub fn end(&self) -> u64 {
        u64::from(self.start) + self.payload.len() as u64
    }

    /// The replacement bytes.
    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    /// Canonical order key: `(target, component, start)`.
    fn order_key(&self) -> (u32, u64, u32) {
        (self.target.0, self.component.raw(), self.start)
    }
}

/// One layer of the prefab ladder: an ordered, sparse write set for one source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverrideLayer {
    source: OverrideSource,
    rank: LayerRank,
    generation: u32,
    entries: Vec<LayerEntry>,
}

impl OverrideLayer {
    /// Builds a layer at [`DEFAULT_GENERATION`].
    ///
    /// `entries` must be in canonical order — ascending `(target, component,
    /// start)`, pairwise disjoint. That is a caller contract, not something this
    /// module quietly fixes: sorting here would hide an authoring bug behind an
    /// `O(n log n)` pass on every merge.
    #[must_use]
    pub const fn new(source: OverrideSource, rank: LayerRank, entries: Vec<LayerEntry>) -> Self {
        Self {
            source,
            rank,
            generation: DEFAULT_GENERATION,
            entries,
        }
    }

    /// Sets the row-layout generation this layer was authored against.
    #[must_use]
    pub const fn with_generation(mut self, generation: u32) -> Self {
        self.generation = generation;
        self
    }

    /// The layer's source rung on the prefab ladder.
    #[must_use]
    pub const fn source(&self) -> OverrideSource {
        self.source
    }

    /// The layer's priority; larger wins.
    #[must_use]
    pub const fn rank(&self) -> LayerRank {
        self.rank
    }

    /// The row-layout generation this layer was authored against.
    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// The layer's field writes, in canonical order.
    #[must_use]
    pub fn entries(&self) -> &[LayerEntry] {
        &self.entries
    }

    /// Number of declared field writes.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Canonical encoded size of this layer block.
    #[must_use]
    pub fn encoded_size(&self) -> u64 {
        let mut size = LAYER_HEADER_BYTES;
        for entry in &self.entries {
            size = size.saturating_add(ENTRY_HEADER_BYTES + u64::from(entry.len()));
        }
        size
    }

    /// Sorts the entries into canonical order.
    ///
    /// Provided as an explicit, opt-in step for callers that build entries from
    /// an unordered source (a property map, a decoded delta). Merging still
    /// rejects overlaps afterwards; this only fixes the order.
    pub fn canonicalize(&mut self) {
        self.entries.sort_by_key(LayerEntry::order_key);
    }
}

/// One merged field write: the winning layer's bytes for a half-open row span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergedFieldOverride {
    target: LocalEntityId,
    component: ComponentTypeId,
    start: u32,
    payload: Vec<u8>,
    layer: LayerRank,
    source: OverrideSource,
}

impl MergedFieldOverride {
    /// Builds one merged write from already-validated parts.
    ///
    /// Callers normally obtain these from [`merge_override_layers`]; this
    /// constructor exists so an adapter can materialise a span write it holds in
    /// another form without going back through a layer.
    #[must_use]
    pub fn new(
        target: LocalEntityId,
        component: ComponentTypeId,
        start: u32,
        payload: Vec<u8>,
        layer: LayerRank,
        source: OverrideSource,
    ) -> Self {
        Self {
            target,
            component,
            start,
            payload,
            layer,
            source,
        }
    }

    /// The overridden entity (template-local).
    #[must_use]
    pub const fn target(&self) -> LocalEntityId {
        self.target
    }

    /// The overridden component.
    #[must_use]
    pub const fn component(&self) -> ComponentTypeId {
        self.component
    }

    /// Byte offset of the span inside one component row.
    #[must_use]
    pub const fn start(&self) -> u32 {
        self.start
    }

    /// Byte length of the span.
    #[must_use]
    pub fn len(&self) -> u32 {
        self.payload.len() as u32
    }

    /// Whether the span is empty (never true for a merged entry).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.payload.is_empty()
    }

    /// End of the span, exclusive.
    #[must_use]
    pub fn end(&self) -> u64 {
        u64::from(self.start) + self.payload.len() as u64
    }

    /// The winning bytes.
    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    /// The rank of the layer that won this span.
    #[must_use]
    pub const fn layer(&self) -> LayerRank {
        self.layer
    }

    /// The source of the layer that won this span.
    #[must_use]
    pub const fn source(&self) -> OverrideSource {
        self.source
    }

    /// Canonical order key: `(target, component, start)`.
    fn order_key(&self) -> (u32, u64, u32) {
        (self.target.0, self.component.raw(), self.start)
    }
}

/// Per-layer outcome inside an [`OverrideReport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverrideLayerStat {
    rank: LayerRank,
    source: OverrideSource,
    generation: u32,
    declared: u64,
    hit: u64,
    trimmed: u64,
    shadowed: u64,
    skipped: u64,
    hit_bytes: u64,
    obsolete: bool,
}

impl OverrideLayerStat {
    /// The layer's priority.
    #[must_use]
    pub const fn rank(&self) -> LayerRank {
        self.rank
    }

    /// The layer's source.
    #[must_use]
    pub const fn source(&self) -> OverrideSource {
        self.source
    }

    /// The generation the layer was authored against.
    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// Field writes declared by the layer.
    #[must_use]
    pub const fn declared(&self) -> u64 {
        self.declared
    }

    /// Fields that own every one of their bytes in the merged set.
    #[must_use]
    pub const fn hit(&self) -> u64 {
        self.hit
    }

    /// Fields partially covered by a higher layer (they keep the rest).
    #[must_use]
    pub const fn trimmed(&self) -> u64 {
        self.trimmed
    }

    /// Fields fully covered by a higher layer.
    #[must_use]
    pub const fn shadowed(&self) -> u64 {
        self.shadowed
    }

    /// Fields dropped during validation (see [`OverrideReport::dropped`]).
    #[must_use]
    pub const fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Bytes this layer owns in the merged set.
    #[must_use]
    pub const fn hit_bytes(&self) -> u64 {
        self.hit_bytes
    }

    /// Whether the whole layer was skipped because its generation is stale.
    ///
    /// A stale layer is skipped as a unit: byte spans from another row ABI are
    /// meaningless, so applying them to whatever field now lives at that offset
    /// is exactly the silent corruption this module exists to prevent.
    #[must_use]
    pub const fn is_obsolete(&self) -> bool {
        self.obsolete
    }
}

/// Why one field write did not survive validation or merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropReason {
    /// The target local entity is not part of the plan.
    UnknownTarget,
    /// The component has no declared row layout in the plan.
    UnknownComponent,
    /// The span does not fit inside the component row.
    FieldOutOfBounds {
        /// Row width of the target layout.
        row_width: u32,
    },
    /// The span start is not aligned to the component's field alignment.
    UnalignedField {
        /// Alignment of the target layout.
        alignment: u32,
    },
    /// The component's declared row-validation hook rejected the span bytes.
    ValidatorRejected {
        /// Application-defined failure code returned by the hook.
        code: u32,
    },
}

impl DropReason {
    /// Number of distinct reasons, for callers that keep a fixed histogram.
    ///
    /// A report that counts drops per reason needs a dense index space; this is
    /// the length of that space, and [`DropReason::index`] is always below it.
    pub const COUNT: usize = 5;

    /// Dense index of this reason in `0..DropReason::COUNT`.
    ///
    /// The mapping is a pure function of the variant (never of its payload), so
    /// [`DropReason::FieldOutOfBounds`] with any row width shares one bucket.
    /// Two histograms built from the same drops therefore compare equal bit for
    /// bit without hashing.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::UnknownTarget => 0,
            Self::UnknownComponent => 1,
            Self::FieldOutOfBounds { .. } => 2,
            Self::UnalignedField { .. } => 3,
            Self::ValidatorRejected { .. } => 4,
        }
    }
}

/// One field write that was dropped, with the layer it came from and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DroppedField {
    rank: LayerRank,
    source: OverrideSource,
    target: LocalEntityId,
    component: ComponentTypeId,
    start: u32,
    len: u32,
    reason: DropReason,
}

impl DroppedField {
    /// The rank of the layer that declared the field.
    #[must_use]
    pub const fn rank(&self) -> LayerRank {
        self.rank
    }

    /// The source of the layer that declared the field.
    #[must_use]
    pub const fn source(&self) -> OverrideSource {
        self.source
    }

    /// The overridden entity (template-local).
    #[must_use]
    pub const fn target(&self) -> LocalEntityId {
        self.target
    }

    /// The overridden component.
    #[must_use]
    pub const fn component(&self) -> ComponentTypeId {
        self.component
    }

    /// Byte offset of the dropped span.
    #[must_use]
    pub const fn start(&self) -> u32 {
        self.start
    }

    /// Byte length of the dropped span.
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.len
    }

    /// Whether the dropped span has zero width.
    ///
    /// A merged span is never empty, so this is only meaningful for values built
    /// through [`MergedFieldOverride::new`] by an adapter.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Why the field was dropped.
    #[must_use]
    pub const fn reason(&self) -> DropReason {
        self.reason
    }
}

/// What one merge did: per-layer hit counts, every dropped field with its
/// reason, and the layers that were skipped wholesale.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OverrideReport {
    layout_fingerprint: u64,
    entity_count: u32,
    generation: u32,
    layers: Vec<OverrideLayerStat>,
    dropped: Vec<DroppedField>,
    obsolete_layers: Vec<LayerRank>,
    declared_entries: u64,
    hit_entries: u64,
    trimmed_entries: u64,
    shadowed_entries: u64,
    skipped_entries: u64,
    hit_bytes: u64,
    encoded_bytes: u64,
}

impl OverrideReport {
    /// Fingerprint of the layout the stack was merged against.
    #[must_use]
    pub const fn layout_fingerprint(&self) -> u64 {
        self.layout_fingerprint
    }

    /// Entity count of the layout the stack was merged against.
    #[must_use]
    pub const fn entity_count(&self) -> u32 {
        self.entity_count
    }

    /// Generation of the layout the stack was merged against.
    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// Per-layer statistics, in ascending rank order.
    #[must_use]
    pub fn layers(&self) -> &[OverrideLayerStat] {
        &self.layers
    }

    /// Every field that was dropped, in canonical order.
    #[must_use]
    pub fn dropped(&self) -> &[DroppedField] {
        &self.dropped
    }

    /// Layers skipped because their generation did not match.
    #[must_use]
    pub fn obsolete_layers(&self) -> &[LayerRank] {
        &self.obsolete_layers
    }

    /// Total field writes declared by the stack.
    #[must_use]
    pub const fn declared_entries(&self) -> u64 {
        self.declared_entries
    }

    /// Fields that own all of their bytes in the merged set.
    #[must_use]
    pub const fn hit_entries(&self) -> u64 {
        self.hit_entries
    }

    /// Fields partially covered by a higher layer.
    #[must_use]
    pub const fn trimmed_entries(&self) -> u64 {
        self.trimmed_entries
    }

    /// Fields fully covered by a higher layer.
    #[must_use]
    pub const fn shadowed_entries(&self) -> u64 {
        self.shadowed_entries
    }

    /// Fields dropped during validation.
    #[must_use]
    pub const fn skipped_entries(&self) -> u64 {
        self.skipped_entries
    }

    /// Number of layers skipped because their generation did not match.
    #[must_use]
    pub fn obsolete_layer_count(&self) -> usize {
        self.obsolete_layers.len()
    }

    /// Total bytes owned by the merged set.
    #[must_use]
    pub const fn hit_bytes(&self) -> u64 {
        self.hit_bytes
    }

    /// Canonical encoded size of the input layer stack.
    #[must_use]
    pub const fn encoded_bytes(&self) -> u64 {
        self.encoded_bytes
    }
}

/// A resolved override set: disjoint, canonically ordered, per-byte winners.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MergedOverrides {
    entries: Vec<MergedFieldOverride>,
    report: OverrideReport,
}

impl MergedOverrides {
    /// The merged writes, in canonical order and pairwise disjoint per
    /// `(target, component)`.
    #[must_use]
    pub fn entries(&self) -> &[MergedFieldOverride] {
        &self.entries
    }

    /// What the merge did.
    #[must_use]
    pub const fn report(&self) -> &OverrideReport {
        &self.report
    }

    /// Number of merged writes.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing survived.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The merged writes targeting `target`, in canonical order.
    pub fn entries_for(
        &self,
        target: LocalEntityId,
    ) -> impl Iterator<Item = &MergedFieldOverride> + '_ {
        self.entries
            .iter()
            .filter(move |entry| entry.target == target)
    }

    /// Carries this merged set across a layout change.
    #[must_use]
    pub fn retain(&self, plan: &OverridePlan) -> RetainOutcome {
        retain_across_plans(&self.entries, plan)
    }

    /// Rebuilds a typed [`OverrideSet`] from the merged writes.
    ///
    /// Every span must be declared in `metadata`; an undeclared span is an
    /// error, never a silently skipped field.
    ///
    /// # Errors
    ///
    /// Returns [`OverridePayloadError`] when a span has no declared field or its
    /// bytes do not decode as the declared kind.
    pub fn to_override_set(
        &self,
        metadata: &FieldMetadata,
    ) -> Result<OverrideSet, OverridePayloadError> {
        metadata.to_override_set(&self.entries)
    }
}

/// Outcome of carrying override fields across a layout change.
///
/// This is the per-field replacement for "the layout changed, drop the whole
/// set": fields whose byte span still maps onto the new layout keep their exact
/// bytes (bit for bit), everything else is dropped individually and reported.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RetainOutcome {
    entries: Vec<MergedFieldOverride>,
    dropped: Vec<DroppedField>,
}

impl RetainOutcome {
    /// Fields that survived, in canonical order and byte-identical to their
    /// merged form.
    #[must_use]
    pub fn entries(&self) -> &[MergedFieldOverride] {
        &self.entries
    }

    /// Fields that could not be mapped, with the reason for each.
    #[must_use]
    pub fn dropped(&self) -> &[DroppedField] {
        &self.dropped
    }

    /// Number of surviving fields.
    #[must_use]
    pub fn retained_count(&self) -> usize {
        self.entries.len()
    }

    /// Number of dropped fields.
    #[must_use]
    pub fn dropped_count(&self) -> usize {
        self.dropped.len()
    }

    /// Whether nothing survived (the case the old whole-set rule always took).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Splits into the surviving fields and the drop list.
    #[must_use]
    pub fn into_parts(self) -> (Vec<MergedFieldOverride>, Vec<DroppedField>) {
        (self.entries, self.dropped)
    }

    /// Rebuilds a typed [`OverrideSet`] through the caller's field metadata.
    ///
    /// This is the drop-in replacement for the rebuild path that currently
    /// discards the whole set: the returned set carries exactly the retained
    /// fields, and every dropped field is still visible in [`Self::dropped`].
    pub fn to_override_set(
        &self,
        metadata: &FieldMetadata,
    ) -> Result<OverrideSet, OverridePayloadError> {
        metadata.to_override_set(&self.entries)
    }
}

/// The reflected type of one byte span (design §7.1 `ReflectValue`).
///
/// Fixed-width kinds must match the span length exactly; `Str`/`Bytes` are
/// length-flexible so an aggregate override still round-trips.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
    /// `bool`, one byte (`0` or `1`).
    Bool,
    /// `i64`, eight little-endian bytes.
    I64,
    /// `u64`, eight little-endian bytes.
    U64,
    /// `f32`, four little-endian bytes.
    F32,
    /// `f64`, eight little-endian bytes.
    F64,
    /// UTF-8 string.
    Str,
    /// Opaque aggregate bytes.
    Bytes,
}

impl FieldKind {
    /// Fixed span width, or `None` for length-flexible kinds.
    #[must_use]
    pub const fn width(self) -> Option<usize> {
        match self {
            Self::Bool => Some(1),
            Self::I64 | Self::U64 | Self::F64 => Some(8),
            Self::F32 => Some(4),
            Self::Str | Self::Bytes => None,
        }
    }

    /// The kind of one override value.
    #[must_use]
    pub const fn of(value: &OverrideValue) -> Self {
        match value {
            OverrideValue::Bool(_) => Self::Bool,
            OverrideValue::I64(_) => Self::I64,
            OverrideValue::U64(_) => Self::U64,
            OverrideValue::F32(_) => Self::F32,
            OverrideValue::F64(_) => Self::F64,
            OverrideValue::Str(_) => Self::Str,
            OverrideValue::Bytes(_) => Self::Bytes,
        }
    }

    fn decode(self, bytes: &[u8]) -> Result<OverrideValue, OverridePayloadError> {
        let value = match self {
            Self::Bool => match bytes {
                [0] => OverrideValue::Bool(false),
                [1] => OverrideValue::Bool(true),
                _ => return Err(OverridePayloadError::InvalidScalar { kind: self }),
            },
            Self::I64 => OverrideValue::I64(i64::from_le_bytes(array(bytes)?)),
            Self::U64 => OverrideValue::U64(u64::from_le_bytes(array(bytes)?)),
            Self::F32 => OverrideValue::F32(f32::from_le_bytes(array(bytes)?)),
            Self::F64 => OverrideValue::F64(f64::from_le_bytes(array(bytes)?)),
            Self::Str => OverrideValue::Str(String::from(
                core::str::from_utf8(bytes).map_err(|_| OverridePayloadError::InvalidUtf8)?,
            )),
            Self::Bytes => OverrideValue::Bytes(bytes.to_vec()),
        };
        Ok(value)
    }

    fn encode(self, value: &OverrideValue) -> Result<Vec<u8>, OverridePayloadError> {
        if Self::of(value) != self {
            return Err(OverridePayloadError::KindMismatch {
                declared: self,
                value: Self::of(value),
            });
        }
        let bytes = match value {
            OverrideValue::Bool(inner) => {
                if *inner {
                    alloc::vec![1]
                } else {
                    alloc::vec![0]
                }
            }
            OverrideValue::I64(inner) => inner.to_le_bytes().to_vec(),
            OverrideValue::U64(inner) => inner.to_le_bytes().to_vec(),
            OverrideValue::F32(inner) => inner.to_le_bytes().to_vec(),
            OverrideValue::F64(inner) => inner.to_le_bytes().to_vec(),
            OverrideValue::Str(inner) => inner.as_bytes().to_vec(),
            OverrideValue::Bytes(inner) => inner.clone(),
        };
        Ok(bytes)
    }
}

fn array<const N: usize>(bytes: &[u8]) -> Result<[u8; N], OverridePayloadError> {
    <[u8; N]>::try_from(bytes).map_err(|_| OverridePayloadError::WidthMismatch {
        expected: N,
        actual: bytes.len(),
    })
}

/// One declared field of a component: its row span plus the reflected path it
/// maps to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredField {
    component: ComponentTypeId,
    start: u32,
    len: u32,
    path: FieldPath,
    kind: FieldKind,
}

impl DeclaredField {
    /// Declares a field at `[start, start + len)` of `component`.
    #[must_use]
    pub const fn new(
        component: ComponentTypeId,
        start: u32,
        len: u32,
        path: FieldPath,
        kind: FieldKind,
    ) -> Self {
        Self {
            component,
            start,
            len,
            path,
            kind,
        }
    }

    /// The component owning the field.
    #[must_use]
    pub const fn component(&self) -> ComponentTypeId {
        self.component
    }

    /// Byte offset of the field inside one component row.
    #[must_use]
    pub const fn start(&self) -> u32 {
        self.start
    }

    /// Byte length of the field.
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.len
    }

    /// Whether the field has no bytes (never true for a valid declaration).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The reflected path the field maps to.
    #[must_use]
    pub const fn path(&self) -> &FieldPath {
        &self.path
    }

    /// The reflected kind of the field.
    #[must_use]
    pub const fn kind(&self) -> FieldKind {
        self.kind
    }
}

/// The `(component, span) -> reflected path` table that lets a byte-level
/// override set be turned back into typed [`PropertyOverride`]s and vice versa.
///
/// The table is caller-supplied on purpose: this crate has no materializer
/// registry of its own, and inventing one here would duplicate the reflect
/// schema the materializer already owns. Lookups are linear over the declared
/// fields of the component (typically a few dozen).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FieldMetadata {
    fields: Vec<DeclaredField>,
}

impl FieldMetadata {
    /// An empty table.
    #[must_use]
    pub fn new() -> Self {
        Self { fields: Vec::new() }
    }

    /// Declares one field.
    ///
    /// Rejects a duplicate `(component, path)`, a duplicate `(component, span)`,
    /// a zero-width field, and a fixed-width kind whose width disagrees with the
    /// declared span.
    pub fn add(&mut self, field: DeclaredField) -> Result<(), OverridePayloadError> {
        if field.len == 0 {
            return Err(OverridePayloadError::EmptyDeclaredField {
                component: field.component,
                start: field.start,
            });
        }
        if let Some(width) = field.kind.width()
            && width != field.len as usize
        {
            return Err(OverridePayloadError::WidthMismatch {
                expected: width,
                actual: field.len as usize,
            });
        }
        let path_key = field.path.to_canonical_string();
        if self.fields.iter().any(|existing| {
            existing.component == field.component && existing.path.to_canonical_string() == path_key
        }) {
            return Err(OverridePayloadError::DuplicateDeclaredField {
                component: field.component,
            });
        }
        if self.fields.iter().any(|existing| {
            existing.component == field.component
                && existing.start == field.start
                && existing.len == field.len
        }) {
            return Err(OverridePayloadError::DuplicateDeclaredSpan {
                component: field.component,
                start: field.start,
                len: field.len,
            });
        }
        self.fields.push(field);
        Ok(())
    }

    /// The declared fields.
    #[must_use]
    pub fn fields(&self) -> &[DeclaredField] {
        &self.fields
    }

    /// Number of declared fields.
    #[must_use]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// Whether nothing is declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    fn field_for_span(
        &self,
        component: ComponentTypeId,
        start: u32,
        len: u32,
    ) -> Option<&DeclaredField> {
        self.fields
            .iter()
            .find(|field| field.component == component && field.start == start && field.len == len)
    }

    fn field_for_path(
        &self,
        component: ComponentTypeId,
        path: &FieldPath,
    ) -> Option<&DeclaredField> {
        self.fields
            .iter()
            .find(|field| field.component == component && &field.path == path)
    }

    /// Turns merged span writes into typed [`PropertyOverride`]s.
    ///
    /// Every span must be declared; an undeclared span is an error rather than a
    /// silently skipped field, because skipping it would resurrect exactly the
    /// "user's edit silently disappeared" failure this module removes.
    pub fn to_override_set(
        &self,
        entries: &[MergedFieldOverride],
    ) -> Result<OverrideSet, OverridePayloadError> {
        let mut set = OverrideSet::new();
        for entry in entries {
            let field = self
                .field_for_span(entry.component(), entry.start(), entry.len())
                .ok_or(OverridePayloadError::MissingFieldMetadata {
                    component: entry.component(),
                    start: entry.start(),
                    len: entry.len(),
                })?;
            let value = field.kind.decode(entry.payload())?;
            set.set_property(PropertyOverride::new(
                entry.target(),
                entry.component(),
                field.path.clone(),
                value,
            ));
        }
        Ok(set)
    }

    /// Turns typed [`PropertyOverride`]s into flat span writes.
    ///
    /// The result is tagged as one instance-sourced layer at rank `u32::MAX`, so
    /// it is the highest layer of any stack it is merged with — which is what a
    /// live instance's own delta is.
    pub fn from_override_set(
        &self,
        set: &OverrideSet,
    ) -> Result<Vec<MergedFieldOverride>, OverridePayloadError> {
        let mut entries = Vec::with_capacity(set.property_count());
        for property in set.properties() {
            let field = self
                .field_for_path(property.component, &property.path)
                .ok_or(OverridePayloadError::MissingFieldMetadata {
                    component: property.component,
                    start: 0,
                    len: 0,
                })?;
            let payload = field.kind.encode(&property.value)?;
            if payload.len() != field.len as usize {
                return Err(OverridePayloadError::WidthMismatch {
                    expected: field.len as usize,
                    actual: payload.len(),
                });
            }
            entries.push(MergedFieldOverride::new(
                property.target,
                property.component,
                field.start,
                payload,
                LayerRank::new(u32::MAX),
                OverrideSource::Instance,
            ));
        }
        entries.sort_by_key(MergedFieldOverride::order_key);
        Ok(entries)
    }
}

/// Layered override failures (design §7.1: structured, no stringly errors).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrefabOverrideError {
    /// The stack has more layers than the `u32` encoding can represent.
    LayerCountOverflow {
        /// Declared layer count.
        layers: usize,
    },
    /// Two layers declared the same rank, so their order is ambiguous.
    DuplicateLayerRank {
        /// The duplicated rank.
        rank: LayerRank,
    },
    /// A layer outranks another but declares a lower-priority source.
    SourcePriorityViolation {
        /// Rank of the offending layer.
        rank: LayerRank,
        /// Source of the offending layer.
        source: OverrideSource,
        /// Rank of the previous (lower) layer.
        previous_rank: LayerRank,
        /// Source of the previous (lower) layer.
        previous_source: OverrideSource,
    },
    /// The layer budget rejected the stack.
    LayerBudgetExceeded {
        /// Layers accounted.
        layers: u64,
        /// Configured limit.
        limit: u64,
    },
    /// The entry budget rejected the stack.
    EntryBudgetExceeded {
        /// Entries accounted.
        entries: u64,
        /// Configured limit.
        limit: u64,
    },
    /// The byte budget rejected the stack.
    ByteBudgetExceeded {
        /// Bytes accounted.
        bytes: u64,
        /// Configured limit.
        limit: u64,
    },
    /// The work budget rejected the merge.
    WorkBudgetExceeded {
        /// Work accounted.
        work: u64,
        /// Configured limit.
        limit: u64,
    },
    /// A component layout was declared twice.
    DuplicateComponentLayout {
        /// The duplicated component.
        component: ComponentTypeId,
    },
    /// A component layout declared a zero row width.
    ZeroRowWidth {
        /// The offending component.
        component: ComponentTypeId,
    },
    /// A component layout declared a zero alignment.
    ZeroRowAlignment {
        /// The offending component.
        component: ComponentTypeId,
    },
    /// A field write had an empty span.
    EmptyFieldSpan {
        /// The overridden entity.
        target: LocalEntityId,
        /// The overridden component.
        component: ComponentTypeId,
        /// Span start.
        start: u32,
    },
    /// A field write's payload cannot be addressed with `u32` lengths.
    FieldTooLarge {
        /// The overridden entity.
        target: LocalEntityId,
        /// The overridden component.
        component: ComponentTypeId,
        /// Span start.
        start: u32,
        /// Declared payload length.
        len: usize,
    },
    /// A field write's span would overflow the `u32` row-offset space.
    SpanOverflow {
        /// The overridden entity.
        target: LocalEntityId,
        /// The overridden component.
        component: ComponentTypeId,
        /// Span start.
        start: u32,
        /// Span length.
        len: u32,
    },
    /// A layer's entries are not in canonical order.
    UnorderedField {
        /// The layer's rank.
        layer: LayerRank,
        /// The offending entity.
        target: LocalEntityId,
        /// The offending component.
        component: ComponentTypeId,
        /// Span start that broke the order.
        start: u32,
        /// The previous span start.
        previous_start: u32,
    },
    /// One layer wrote the same span twice.
    DuplicateField {
        /// The layer's rank.
        layer: LayerRank,
        /// The overridden entity.
        target: LocalEntityId,
        /// The overridden component.
        component: ComponentTypeId,
        /// Span start.
        start: u32,
        /// Span length.
        len: u32,
    },
    /// One layer wrote two overlapping spans.
    OverlappingField {
        /// The layer's rank.
        layer: LayerRank,
        /// The overridden entity.
        target: LocalEntityId,
        /// The overridden component.
        component: ComponentTypeId,
        /// Span start.
        start: u32,
        /// Span length.
        len: u32,
    },
    /// A span did not fit inside the component row.
    FieldOutOfBounds {
        /// The layer's rank.
        layer: LayerRank,
        /// The overridden entity.
        target: LocalEntityId,
        /// The overridden component.
        component: ComponentTypeId,
        /// Span start.
        start: u32,
        /// Span length.
        len: u32,
        /// Row width of the layout.
        row_width: u32,
    },
    /// A span start was not aligned to the component's field alignment.
    UnalignedField {
        /// The layer's rank.
        layer: LayerRank,
        /// The overridden entity.
        target: LocalEntityId,
        /// The overridden component.
        component: ComponentTypeId,
        /// Span start.
        start: u32,
        /// Alignment of the layout.
        alignment: u32,
    },
    /// The component's row-validation hook rejected the span bytes.
    ValidatorRejected {
        /// The layer's rank.
        layer: LayerRank,
        /// The overridden entity.
        target: LocalEntityId,
        /// The overridden component.
        component: ComponentTypeId,
        /// Span start.
        start: u32,
        /// Span length.
        len: u32,
        /// Application-defined failure code.
        code: u32,
    },
    /// A plan's entity count disagrees with the target plan.
    EntityCountMismatch {
        /// Declared count.
        declared: u32,
        /// Plan count.
        plan: u32,
    },
    /// A column blob is not a whole number of rows.
    ColumnRemainder {
        /// The column's component.
        component: ComponentTypeId,
        /// Blob bytes.
        bytes: u64,
        /// Rows in the group.
        locals: usize,
    },
    /// A declared row width disagrees with the width derived from the column.
    PlanRowWidthMismatch {
        /// The column's component.
        component: ComponentTypeId,
        /// Declared row width.
        row_width: u32,
        /// Row width derived from `blob.len() / locals.len()`.
        derived: u64,
    },
    /// The encoded payload ended before the structure did.
    DecodeEof {
        /// Byte offset the reader wanted to read at.
        offset: u64,
    },
    /// The encoded payload does not start with [`OVERRIDE_MAGIC`].
    BadMagic {
        /// The four bytes found instead.
        found: [u8; 4],
    },
    /// The encoded payload uses an unsupported format version.
    UnsupportedFormatVersion {
        /// Version found in the payload.
        found: u16,
        /// Version this build writes.
        supported: u16,
    },
    /// A reserved header field was not zero.
    NonZeroReserved {
        /// Byte offset of the reserved field.
        offset: u64,
    },
    /// A layer carried an unknown source tag.
    BadSourceTag {
        /// The tag found.
        tag: u8,
    },
    /// The encoded payload has bytes left after the last layer.
    TrailingBytes {
        /// Number of unconsumed bytes.
        bytes: usize,
    },
    /// The stored layout fingerprint does not match the target plan.
    FingerprintMismatch {
        /// Fingerprint of the target plan.
        plan: u64,
        /// Fingerprint stored in the payload.
        stored: u64,
    },
}

/// Failures converting between typed overrides and row spans.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OverridePayloadError {
    /// No declared field matches the requested span.
    MissingFieldMetadata {
        /// The component looked up.
        component: ComponentTypeId,
        /// Span start looked up.
        start: u32,
        /// Span length looked up.
        len: u32,
    },
    /// The declared span length disagrees with the kind's width.
    WidthMismatch {
        /// Expected width in bytes.
        expected: usize,
        /// Actual width in bytes.
        actual: usize,
    },
    /// The declared kind disagrees with the value's kind.
    KindMismatch {
        /// Kind declared by the field metadata.
        declared: FieldKind,
        /// Kind of the value.
        value: FieldKind,
    },
    /// A scalar payload was not a valid value of its kind.
    InvalidScalar {
        /// The kind being decoded.
        kind: FieldKind,
    },
    /// A string payload was not valid UTF-8.
    InvalidUtf8,
    /// A declared field had an empty span.
    EmptyDeclaredField {
        /// The component of the field.
        component: ComponentTypeId,
        /// Span start of the field.
        start: u32,
    },
    /// Two declared fields share `(component, path)`.
    DuplicateDeclaredField {
        /// The component of the field.
        component: ComponentTypeId,
    },
    /// Two declared fields share `(component, span)`.
    DuplicateDeclaredSpan {
        /// The component of the field.
        component: ComponentTypeId,
        /// Span start of the field.
        start: u32,
        /// Span length of the field.
        len: u32,
    },
}

/// A decoded override layer stack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedLayers {
    layers: Vec<OverrideLayer>,
    plan_fingerprint: u64,
    entity_count: u32,
    generation: u32,
}

impl DecodedLayers {
    /// The decoded layers, in payload order.
    #[must_use]
    pub fn layers(&self) -> &[OverrideLayer] {
        &self.layers
    }

    /// Consumes the container and returns the layers.
    #[must_use]
    pub fn into_layers(self) -> Vec<OverrideLayer> {
        self.layers
    }

    /// The layout fingerprint stored in the payload.
    #[must_use]
    pub const fn plan_fingerprint(&self) -> u64 {
        self.plan_fingerprint
    }

    /// The entity count stored in the payload.
    #[must_use]
    pub const fn entity_count(&self) -> u32 {
        self.entity_count
    }

    /// The generation stored in the payload.
    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// Whether the payload was written against exactly this layout.
    #[must_use]
    pub fn matches_plan(&self, plan: &OverridePlan) -> bool {
        self.plan_fingerprint == plan.fingerprint()
    }

    /// Requires the payload to have been written against exactly this layout.
    ///
    /// Decoding never silently reinterprets byte spans under a different ABI.
    /// When the layouts differ, run [`retain_across_plans`] over a merge of the
    /// old stack instead: it maps each field explicitly and reports what moved.
    pub fn require_plan(&self, plan: &OverridePlan) -> Result<(), PrefabOverrideError> {
        let plan_fingerprint = plan.fingerprint();
        if plan_fingerprint == self.plan_fingerprint {
            Ok(())
        } else {
            Err(PrefabOverrideError::FingerprintMismatch {
                plan: plan_fingerprint,
                stored: self.plan_fingerprint,
            })
        }
    }
}

/// Mixes one `u64` into an FNV-1a hash.
fn mix(hash: u64, value: u64) -> u64 {
    (hash ^ value).wrapping_mul(FNV64_PRIME)
}

/// Returns the layer indices in ascending rank order.
///
/// Also enforces the two stack-level rules that make priority unambiguous: ranks
/// are unique, and a higher rank never steps back down the source ladder.
fn canonical_layer_order(layers: &[OverrideLayer]) -> Result<Vec<usize>, PrefabOverrideError> {
    if layers.len() > u32::MAX as usize {
        return Err(PrefabOverrideError::LayerCountOverflow {
            layers: layers.len(),
        });
    }
    let mut order: Vec<usize> = (0..layers.len()).collect();
    order.sort_by_key(|&index| layers[index].rank());
    let mut previous: Option<(LayerRank, OverrideSource)> = None;
    for &index in &order {
        let layer = &layers[index];
        if let Some((rank, source)) = previous {
            if rank == layer.rank() {
                return Err(PrefabOverrideError::DuplicateLayerRank { rank: layer.rank() });
            }
            if layer.source().ladder() < source.ladder() {
                return Err(PrefabOverrideError::SourcePriorityViolation {
                    rank: layer.rank(),
                    source: layer.source(),
                    previous_rank: rank,
                    previous_source: source,
                });
            }
        }
        previous = Some((layer.rank(), layer.source()));
    }
    Ok(order)
}

/// Validates one layer's canonical entry order and pairwise disjointness.
fn validate_layer_entries(layer: &OverrideLayer) -> Result<(), PrefabOverrideError> {
    let mut previous: Option<(&LayerEntry, u64)> = None;
    for entry in layer.entries() {
        if let Some((prev, prev_end)) = previous {
            let same_target_component =
                prev.target() == entry.target() && prev.component() == entry.component();
            if same_target_component && prev.start() == entry.start() {
                if prev.len() == entry.len() {
                    return Err(PrefabOverrideError::DuplicateField {
                        layer: layer.rank(),
                        target: entry.target(),
                        component: entry.component(),
                        start: entry.start(),
                        len: entry.len(),
                    });
                }
                return Err(PrefabOverrideError::OverlappingField {
                    layer: layer.rank(),
                    target: entry.target(),
                    component: entry.component(),
                    start: entry.start(),
                    len: entry.len(),
                });
            }
            if same_target_component && prev_end > u64::from(entry.start()) {
                return Err(PrefabOverrideError::OverlappingField {
                    layer: layer.rank(),
                    target: entry.target(),
                    component: entry.component(),
                    start: entry.start(),
                    len: entry.len(),
                });
            }
            if entry.order_key() < prev.order_key() {
                return Err(PrefabOverrideError::UnorderedField {
                    layer: layer.rank(),
                    target: entry.target(),
                    component: entry.component(),
                    start: entry.start(),
                    previous_start: prev.start(),
                });
            }
        }
        previous = Some((entry, entry.end()));
    }
    Ok(())
}

/// The single span check shared by merge and retention.
fn check_span(
    plan: &OverridePlan,
    target: LocalEntityId,
    component: ComponentTypeId,
    start: u32,
    payload: &[u8],
) -> Result<(), DropReason> {
    if !plan.contains_local(target) {
        return Err(DropReason::UnknownTarget);
    }
    let Some(layout) = plan.layout(component) else {
        return Err(DropReason::UnknownComponent);
    };
    let end = u64::from(start) + payload.len() as u64;
    if end > u64::from(layout.row_width()) {
        return Err(DropReason::FieldOutOfBounds {
            row_width: layout.row_width(),
        });
    }
    if layout.alignment() > 1 && !start.is_multiple_of(layout.alignment()) {
        return Err(DropReason::UnalignedField {
            alignment: layout.alignment(),
        });
    }
    layout
        .validate_row(payload)
        .map_err(|code| DropReason::ValidatorRejected { code })
}

impl DropReason {
    /// Promotes a malformed span into a hard error.
    ///
    /// Returns `None` for unknown target/component: that means "this override
    /// does not apply to this instance", which is normal after a template edit,
    /// so merge drops the field and reports it instead of failing the rebuild.
    fn into_error(
        self,
        layer: LayerRank,
        target: LocalEntityId,
        component: ComponentTypeId,
        start: u32,
        len: u32,
    ) -> Option<PrefabOverrideError> {
        let error = match self {
            Self::UnknownTarget | Self::UnknownComponent => return None,
            Self::FieldOutOfBounds { row_width } => PrefabOverrideError::FieldOutOfBounds {
                layer,
                target,
                component,
                start,
                len,
                row_width,
            },
            Self::UnalignedField { alignment } => PrefabOverrideError::UnalignedField {
                layer,
                target,
                component,
                start,
                alignment,
            },
            Self::ValidatorRejected { code } => PrefabOverrideError::ValidatorRejected {
                layer,
                target,
                component,
                start,
                len,
                code,
            },
        };
        Some(error)
    }
}

impl PrefabOverrideError {
    /// Short, stable machine-readable code for diagnostics.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::LayerCountOverflow { .. } => "override/layer_count",
            Self::DuplicateLayerRank { .. } => "override/duplicate_rank",
            Self::SourcePriorityViolation { .. } => "override/source_priority",
            Self::LayerBudgetExceeded { .. } => "override/budget_layers",
            Self::EntryBudgetExceeded { .. } => "override/budget_entries",
            Self::ByteBudgetExceeded { .. } => "override/budget_bytes",
            Self::WorkBudgetExceeded { .. } => "override/budget_work",
            Self::DuplicateComponentLayout { .. } => "override/duplicate_layout",
            Self::ZeroRowWidth { .. } => "override/zero_row_width",
            Self::ZeroRowAlignment { .. } => "override/zero_alignment",
            Self::EmptyFieldSpan { .. } => "override/empty_span",
            Self::FieldTooLarge { .. } => "override/field_too_large",
            Self::SpanOverflow { .. } => "override/span_overflow",
            Self::UnorderedField { .. } => "override/unordered",
            Self::DuplicateField { .. } => "override/duplicate_field",
            Self::OverlappingField { .. } => "override/overlapping_field",
            Self::FieldOutOfBounds { .. } => "override/out_of_bounds",
            Self::UnalignedField { .. } => "override/unaligned",
            Self::ValidatorRejected { .. } => "override/validator",
            Self::EntityCountMismatch { .. } => "override/entity_count",
            Self::ColumnRemainder { .. } => "override/column_remainder",
            Self::PlanRowWidthMismatch { .. } => "override/row_width",
            Self::DecodeEof { .. } => "override/decode_eof",
            Self::BadMagic { .. } => "override/decode_magic",
            Self::UnsupportedFormatVersion { .. } => "override/decode_version",
            Self::NonZeroReserved { .. } => "override/decode_reserved",
            Self::BadSourceTag { .. } => "override/decode_source",
            Self::TrailingBytes { .. } => "override/decode_trailing",
            Self::FingerprintMismatch { .. } => "override/fingerprint",
        }
    }
}

impl OverridePayloadError {
    /// Short, stable machine-readable code for diagnostics.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::MissingFieldMetadata { .. } => "override/missing_metadata",
            Self::WidthMismatch { .. } => "override/width_mismatch",
            Self::KindMismatch { .. } => "override/kind_mismatch",
            Self::InvalidScalar { .. } => "override/invalid_scalar",
            Self::InvalidUtf8 => "override/invalid_utf8",
            Self::EmptyDeclaredField { .. } => "override/empty_declared",
            Self::DuplicateDeclaredField { .. } => "override/duplicate_declared",
            Self::DuplicateDeclaredSpan { .. } => "override/duplicate_span",
        }
    }
}

/// One validated candidate write inside a merge group.
struct Candidate<'a> {
    entry: &'a LayerEntry,
    order: usize,
    layer_index: usize,
}

/// One painted byte range of a merge group and the candidate that owns it.
struct Segment {
    start: u32,
    len: u32,
    owner: usize,
}

/// Running per-layer accumulator for [`OverrideReport`].
#[derive(Clone, Copy, Debug, Default)]
struct LayerAccum {
    declared: u64,
    hit: u64,
    trimmed: u64,
    shadowed: u64,
    skipped: u64,
    hit_bytes: u64,
    obsolete: bool,
}

/// Resolves a layer stack against one target layout.
///
/// The result is per-byte exact: a higher layer overwrites only the bytes it
/// declares, a lower layer keeps whatever a higher layer left uncovered, and the
/// output is canonically ordered with pairwise disjoint spans per
/// `(target, component)`.
///
/// # Errors
///
/// Rejects (before producing any output) a duplicate layer rank, a stack whose
/// ranks contradict the `instance > prefab > default` ladder, any budget
/// overflow, an entry list that is not in canonical order, a same-layer
/// duplicate/overlap, a span outside its component row, a misaligned span, and a
/// span rejected by the component's row-validation hook. An override that
/// targets an entity or component the layout does not have is *not* an error: it
/// is dropped and reported in [`OverrideReport::dropped`].
pub fn merge_override_layers(
    plan: &OverridePlan,
    layers: &[OverrideLayer],
    budgets: OverrideBudgets,
) -> Result<MergedOverrides, PrefabOverrideError> {
    let order = canonical_layer_order(layers)?;
    let mut tracker = BudgetTracker::default();
    tracker.reserve_layers(layers.len(), &budgets)?;

    let mut encoded_bytes: u64 = 0;
    for layer in layers {
        tracker.reserve_entries(layer.entry_count() as u64, &budgets)?;
        encoded_bytes = encoded_bytes.saturating_add(layer.encoded_size());
        tracker.reserve_bytes(layer.encoded_size(), &budgets)?;
    }

    let mut accum = alloc::vec![LayerAccum::default(); layers.len()];
    let mut groups: BTreeMap<(u32, u64), Vec<Candidate<'_>>> = BTreeMap::new();
    let mut dropped: Vec<DroppedField> = Vec::new();
    let mut obsolete_layers: Vec<LayerRank> = Vec::new();

    for (position, &layer_index) in order.iter().enumerate() {
        let layer = &layers[layer_index];
        tracker.reserve_work(WORK_PER_LAYER, &budgets)?;
        if layer.generation() != plan.generation() {
            accum[layer_index].obsolete = true;
            accum[layer_index].declared = layer.entry_count() as u64;
            accum[layer_index].skipped = layer.entry_count() as u64;
            obsolete_layers.push(layer.rank());
            continue;
        }
        validate_layer_entries(layer)?;
        for entry in layer.entries() {
            let validated = plan
                .layout(entry.component())
                .is_some_and(ComponentLayout::has_row_validator);
            let work = WORK_PER_ENTRY
                + if validated {
                    WORK_PER_VALIDATED_ENTRY
                } else {
                    0
                };
            tracker.reserve_work(work, &budgets)?;
            accum[layer_index].declared += 1;
            match check_span(
                plan,
                entry.target(),
                entry.component(),
                entry.start(),
                entry.payload(),
            ) {
                Ok(()) => groups
                    .entry((entry.target().0, entry.component().raw()))
                    .or_default()
                    .push(Candidate {
                        entry,
                        order: position,
                        layer_index,
                    }),
                Err(reason) => {
                    if let Some(error) = reason.into_error(
                        layer.rank(),
                        entry.target(),
                        entry.component(),
                        entry.start(),
                        entry.len(),
                    ) {
                        return Err(error);
                    }
                    accum[layer_index].skipped += 1;
                    dropped.push(DroppedField {
                        rank: layer.rank(),
                        source: layer.source(),
                        target: entry.target(),
                        component: entry.component(),
                        start: entry.start(),
                        len: entry.len(),
                        reason,
                    });
                }
            }
        }
    }

    let mut entries: Vec<MergedFieldOverride> = Vec::new();
    for ((raw_target, raw_component), candidates) in &groups {
        let target = LocalEntityId::new(*raw_target);
        let component = ComponentTypeId::from_raw(*raw_component);
        let segments = paint_group(candidates, &mut tracker, &budgets)?;
        let mut owned = alloc::vec![0u64; candidates.len()];
        for segment in &segments {
            owned[segment.owner] += u64::from(segment.len);
        }
        for (index, candidate) in candidates.iter().enumerate() {
            let stat = &mut accum[candidate.layer_index];
            stat.hit_bytes += owned[index];
            if owned[index] == u64::from(candidate.entry.len()) {
                stat.hit += 1;
            } else if owned[index] == 0 {
                stat.shadowed += 1;
            } else {
                stat.trimmed += 1;
            }
        }
        for segment in segments {
            let entry = candidates[segment.owner].entry;
            let offset = (segment.start - entry.start()) as usize;
            let end = offset + segment.len as usize;
            let payload = entry.payload()[offset..end].to_vec();
            let layer = &layers[candidates[segment.owner].layer_index];
            entries.push(MergedFieldOverride::new(
                target,
                component,
                segment.start,
                payload,
                layer.rank(),
                layer.source(),
            ));
        }
    }

    let mut layer_stats = Vec::with_capacity(order.len());
    let mut report = OverrideReport {
        layout_fingerprint: plan.fingerprint(),
        entity_count: plan.entity_count(),
        generation: plan.generation(),
        obsolete_layers,
        encoded_bytes,
        ..OverrideReport::default()
    };
    for &layer_index in &order {
        let layer = &layers[layer_index];
        let stat = accum[layer_index];
        report.declared_entries += stat.declared;
        report.hit_entries += stat.hit;
        report.trimmed_entries += stat.trimmed;
        report.shadowed_entries += stat.shadowed;
        report.skipped_entries += stat.skipped;
        report.hit_bytes += stat.hit_bytes;
        layer_stats.push(OverrideLayerStat {
            rank: layer.rank(),
            source: layer.source(),
            generation: layer.generation(),
            declared: stat.declared,
            hit: stat.hit,
            trimmed: stat.trimmed,
            shadowed: stat.shadowed,
            skipped: stat.skipped,
            hit_bytes: stat.hit_bytes,
            obsolete: stat.obsolete,
        });
    }
    report.layers = layer_stats;
    report.dropped = dropped;
    Ok(MergedOverrides { entries, report })
}

/// Paints one `(target, component)` group into disjoint owned segments.
///
/// Boundaries are the union of every candidate's start and end, so the result is
/// minimal and canonical; each elementary range is owned by the highest-ranked
/// candidate covering it.
fn paint_group(
    candidates: &[Candidate<'_>],
    tracker: &mut BudgetTracker,
    budgets: &OverrideBudgets,
) -> Result<Vec<Segment>, PrefabOverrideError> {
    let mut points: Vec<u32> = Vec::with_capacity(candidates.len() * 2);
    for candidate in candidates {
        points.push(candidate.entry.start());
        points.push(candidate.entry.end() as u32);
    }
    points.sort_unstable();
    points.dedup();
    let pairs = points.len().saturating_sub(1);
    tracker.reserve_work(
        (pairs as u64).saturating_mul(candidates.len() as u64),
        budgets,
    )?;

    let mut segments: Vec<Segment> = Vec::new();
    for window in points.windows(2) {
        let (start, end) = (window[0], window[1]);
        let mut owner: Option<usize> = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if candidate.entry.start() > start || candidate.entry.end() < u64::from(end) {
                continue;
            }
            let wins = match owner {
                None => true,
                Some(current) => candidates[current].order < candidate.order,
            };
            if wins {
                owner = Some(index);
            }
        }
        let Some(owner) = owner else { continue };
        match segments.last_mut() {
            Some(last) if last.owner == owner && last.start + last.len == start => {
                last.len += end - start;
            }
            _ => segments.push(Segment {
                start,
                len: end - start,
                owner,
            }),
        }
    }
    Ok(segments)
}

/// Carries merged fields across a layout change, per field.
///
/// A field survives when its span still maps onto `plan`: the target entity and
/// component exist, the span fits the row width, its start is still aligned, and
/// the component's row-validation hook accepts the exact bytes. Surviving fields
/// keep their payload **unchanged** — no decoding and re-encoding, so a value the
/// caller authored is bit-identical before and after the rebuild. Everything else
/// is dropped individually with its reason.
#[must_use]
pub fn retain_across_plans(entries: &[MergedFieldOverride], plan: &OverridePlan) -> RetainOutcome {
    let mut kept = Vec::with_capacity(entries.len());
    let mut dropped = Vec::new();
    for entry in entries {
        match check_span(
            plan,
            entry.target(),
            entry.component(),
            entry.start(),
            entry.payload(),
        ) {
            Ok(()) => kept.push(entry.clone()),
            Err(reason) => dropped.push(DroppedField {
                rank: entry.layer(),
                source: entry.source(),
                target: entry.target(),
                component: entry.component(),
                start: entry.start(),
                len: entry.len(),
                reason,
            }),
        }
    }
    RetainOutcome {
        entries: kept,
        dropped,
    }
}

/// One authored override entry that could not be carried across a layout change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DroppedOverride {
    kind: RetainedEntryKind,
    target: LocalEntityId,
    component: Option<ComponentTypeId>,
    path: Option<FieldPath>,
    reason: DropReason,
}

impl DroppedOverride {
    /// Whether the dropped entry was a property write or a structural op.
    #[must_use]
    pub const fn kind(&self) -> RetainedEntryKind {
        self.kind
    }

    /// The entity the entry targeted.
    #[must_use]
    pub const fn target(&self) -> LocalEntityId {
        self.target
    }

    /// The component the entry touched, when it named one.
    #[must_use]
    pub const fn component(&self) -> Option<ComponentTypeId> {
        self.component
    }

    /// The field path of a property write, when it had one.
    #[must_use]
    pub fn path(&self) -> Option<&FieldPath> {
        self.path.as_ref()
    }

    /// Why the entry could not be carried.
    #[must_use]
    pub const fn reason(&self) -> DropReason {
        self.reason
    }
}

/// Which kind of authored override an entry is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetainedEntryKind {
    /// A sparse property write (`OverrideSet::properties`).
    Property,
    /// A structural op on an existing entity or component.
    Structural,
    /// A structural op that creates or removes a whole entity.
    Entity,
}

/// The authored override set after a layout change, with per-entry drops.
///
/// This is the drop-in replacement for the all-or-nothing rebuild decision:
/// instead of asking "does the whole set still validate against the new plan?"
/// and either keeping everything or erasing everything, each entry is checked on
/// its own. Retained entries keep their authored values untouched (same
/// [`OverrideValue`] bits, same structural payload), so an instance the user
/// edited does not silently lose the parameters whose target still exists.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OverrideRetention {
    set: OverrideSet,
    dropped: Vec<DroppedOverride>,
    retained_properties: usize,
    retained_structural: usize,
}

impl OverrideRetention {
    /// The retained authored overrides.
    #[must_use]
    pub const fn set(&self) -> &OverrideSet {
        &self.set
    }

    /// Consumes the outcome, returning the retained set and the dropped entries.
    #[must_use]
    pub fn into_parts(self) -> (OverrideSet, Vec<DroppedOverride>) {
        (self.set, self.dropped)
    }

    /// The entries that could not be carried, in authored order.
    #[must_use]
    pub fn dropped(&self) -> &[DroppedOverride] {
        &self.dropped
    }

    /// Number of retained property writes.
    #[must_use]
    pub const fn retained_properties(&self) -> usize {
        self.retained_properties
    }

    /// Number of retained structural ops.
    #[must_use]
    pub const fn retained_structural(&self) -> usize {
        self.retained_structural
    }

    /// Number of dropped entries.
    #[must_use]
    pub fn dropped_count(&self) -> usize {
        self.dropped.len()
    }

    /// Whether nothing at all survived.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    /// Whether every authored entry survived unchanged.
    #[must_use]
    pub fn is_fully_preserved(&self) -> bool {
        self.dropped.is_empty()
    }
}

/// How much of an entry's address a retention pass re-checks.
///
/// The two scopes answer different questions about the same authored set, and the
/// difference is exactly the information the caller has:
///
/// - [`RetentionScope::TargetOnly`] — "is the entity still there?" A rebuild path
///   that knows the new plan's entities but not its row layout can only ask this.
///   It is the same predicate `OverrideSet::validate_for_plan` applies to a
///   property today (the set does not carry the base template's component
///   inventory), so switching such a caller from all-or-nothing to per-entry
///   retention changes *how many* entries survive, never *which predicate* decides.
/// - [`RetentionScope::TargetAndComponent`] — "is the entity still there **and**
///   does the component still have a row?" Requires a plan with declared layouts
///   ([`OverridePlan::add_layout`] or [`OverridePlan::verify_plan`]), so it is the
///   scope for a byte-span layer stack, not for a typed instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetentionScope {
    /// Re-check the target entity only; never drop an entry for its component.
    TargetOnly,
    /// Re-check the target entity and require a declared row layout per component.
    TargetAndComponent,
}

/// Carries an authored [`OverrideSet`] across a layout change, entry by entry.
///
/// A property survives when its target entity still exists in `plan` and its
/// component still has a declared row layout; a structural op survives when the
/// entity or component it names still exists. Surviving entries are copied
/// verbatim — the rewritten set is byte-for-byte the same value for those
/// entries, so a rebuild with an unchanged layout returns a set equal to its
/// input.
///
/// This is the additive migration step for the rebuild path: the existing
/// all-or-nothing decision keeps its current semantics, and a caller that has the
/// target [`OverridePlan`] can switch to per-entry retention without changing
/// [`OverrideSet`] or [`InstantiationPlan`].
///
/// This entry point is [`RetentionScope::TargetAndComponent`]: a missing row
/// layout drops the entry. A caller whose plan carries no row ABI at all — a
/// rebuilt instance knows its base plan's entities but not its column layout —
/// wants [`retain_override_set_with`] with [`RetentionScope::TargetOnly`], which
/// keeps exactly the entries the address-level `OverrideSet::validate_for_plan`
/// gate would have kept.
#[must_use]
pub fn retain_override_set(set: &OverrideSet, plan: &OverridePlan) -> OverrideRetention {
    retain_override_set_with(set, plan, RetentionScope::TargetAndComponent)
}

/// Carries an authored [`OverrideSet`] across a layout change, entry by entry,
/// re-checking only the part of an entry's address that `scope` names.
///
/// [`RetentionScope::TargetOnly`] is the address-level rule: an entry survives
/// when the local entity it names is addressable in `plan` (a base local, or a
/// reserved-segment id the instance created itself). It deliberately does not ask
/// whether the component still has a row layout, because that question is only
/// answerable from a row ABI the caller may not have; asking it anyway would drop
/// every property whose component the plan does not declare, which for a plan
/// derived from [`InstantiationPlan`] is *every* component.
///
/// Either scope copies surviving entries verbatim and reports each drop with its
/// [`DropReason`], so a caller can state "kept N, dropped M" without re-deriving
/// the decision.
#[must_use]
pub fn retain_override_set_with(
    set: &OverrideSet,
    plan: &OverridePlan,
    scope: RetentionScope,
) -> OverrideRetention {
    let mut retained = OverrideSet::new();
    let mut dropped = Vec::new();
    let mut retained_properties = 0;
    let mut retained_structural = 0;
    for property in set.properties() {
        match check_target(plan, property.target, Some(property.component), scope) {
            None => {
                retained.set_property(property.clone());
                retained_properties += 1;
            }
            Some(reason) => dropped.push(DroppedOverride {
                kind: RetainedEntryKind::Property,
                target: property.target,
                component: Some(property.component),
                path: Some(property.path.clone()),
                reason,
            }),
        }
    }
    for op in set.structural() {
        let (kind, target, component) = match op {
            StructuralOp::AddEntity { local, .. } | StructuralOp::RemoveEntity { local } => {
                (RetainedEntryKind::Entity, *local, None)
            }
            StructuralOp::AddComponent {
                target, component, ..
            }
            | StructuralOp::RemoveComponent { target, component } => {
                (RetainedEntryKind::Structural, *target, Some(*component))
            }
        };
        match check_target(plan, target, component, scope) {
            None => {
                retained.push_structural(op.clone());
                retained_structural += 1;
            }
            Some(reason) => dropped.push(DroppedOverride {
                kind,
                target,
                component,
                path: None,
                reason,
            }),
        }
    }
    OverrideRetention {
        set: retained,
        dropped,
        retained_properties,
        retained_structural,
    }
}

/// Why `target`/`component` cannot be addressed in `plan`, if it cannot.
fn check_target(
    plan: &OverridePlan,
    target: LocalEntityId,
    component: Option<ComponentTypeId>,
    scope: RetentionScope,
) -> Option<DropReason> {
    // Reserved-segment ids belong to entities the instance added itself, so they
    // are always addressable even though no base plan declares them.
    let reserved = target.0 >= LocalEntityId::RESERVED_BASE;
    if !reserved && !plan.contains_local(target) {
        return Some(DropReason::UnknownTarget);
    }
    if scope == RetentionScope::TargetOnly {
        return None;
    }
    match component {
        Some(component) if plan.layout(component).is_none() => Some(DropReason::UnknownComponent),
        _ => None,
    }
}

/// Total canonical encoded size of a layer stack, header included.
#[must_use]
pub fn override_layers_encoded_size(layers: &[OverrideLayer]) -> u64 {
    let mut size = STACK_HEADER_BYTES;
    for layer in layers {
        size = size.saturating_add(layer.encoded_size());
    }
    size
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Encodes a layer stack into its canonical byte form.
///
/// The output depends only on `(plan fingerprint, layers sorted by rank)`: two
/// stacks that differ only in the order of the `layers` slice encode to the same
/// bytes. Entry order inside a layer is a caller contract checked here, not
/// silently repaired.
///
/// # Errors
///
/// Rejects a duplicate layer rank, a stack that contradicts the source ladder,
/// unsorted or overlapping entries, a layer or entry count that does not fit the
/// `u32` framing, and a field payload larger than `u32`.
pub fn encode_override_layers(
    plan: &OverridePlan,
    layers: &[OverrideLayer],
) -> Result<Vec<u8>, PrefabOverrideError> {
    let order = canonical_layer_order(layers)?;
    for &index in &order {
        validate_layer_entries(&layers[index])?;
    }
    let capacity = usize::try_from(override_layers_encoded_size(layers)).unwrap_or(0);
    let mut out = Vec::with_capacity(capacity);
    out.extend_from_slice(&OVERRIDE_MAGIC);
    push_u16(&mut out, OVERRIDE_FORMAT_VERSION);
    push_u16(&mut out, 0);
    push_u64(&mut out, plan.fingerprint());
    push_u32(&mut out, plan.entity_count());
    push_u32(&mut out, plan.generation());
    push_u32(
        &mut out,
        u32::try_from(order.len()).map_err(|_| PrefabOverrideError::LayerCountOverflow {
            layers: order.len(),
        })?,
    );
    push_u32(&mut out, 0);
    for &index in &order {
        let layer = &layers[index];
        out.push(layer.source().tag());
        out.extend_from_slice(&[0, 0, 0]);
        push_u32(&mut out, layer.rank().raw());
        push_u32(&mut out, layer.generation());
        push_u32(
            &mut out,
            u32::try_from(layer.entry_count()).map_err(|_| {
                PrefabOverrideError::LayerCountOverflow {
                    layers: layer.entry_count(),
                }
            })?,
        );
        for entry in layer.entries() {
            push_u32(&mut out, entry.target().0);
            push_u64(&mut out, entry.component().raw());
            push_u32(&mut out, entry.start());
            push_u32(&mut out, entry.len());
            out.extend_from_slice(entry.payload());
        }
    }
    Ok(out)
}

/// Bounded little-endian reader over one encoded layer stack.
struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], PrefabOverrideError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(PrefabOverrideError::DecodeEof {
                offset: self.offset as u64,
            })?;
        if end > self.bytes.len() {
            return Err(PrefabOverrideError::DecodeEof {
                offset: self.offset as u64,
            });
        }
        let slice = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    fn fixed<const N: usize>(&mut self) -> Result<[u8; N], PrefabOverrideError> {
        let offset = self.offset as u64;
        let slice = self.take(N)?;
        <[u8; N]>::try_from(slice).map_err(|_| PrefabOverrideError::DecodeEof { offset })
    }

    fn u16(&mut self) -> Result<u16, PrefabOverrideError> {
        Ok(u16::from_le_bytes(self.fixed()?))
    }

    fn u32(&mut self) -> Result<u32, PrefabOverrideError> {
        Ok(u32::from_le_bytes(self.fixed()?))
    }

    fn u64(&mut self) -> Result<u64, PrefabOverrideError> {
        Ok(u64::from_le_bytes(self.fixed()?))
    }
}

/// Decodes a canonical layer stack.
///
/// Decoding is checked against `plan` structurally (budgets, framing, canonical
/// entry order) and never rewrites a span: whether the payload belongs to this
/// layout is decided by [`DecodedLayers::require_plan`], so a caller that wants
/// migration can run [`retain_across_plans`] instead of guessing.
///
/// # Errors
///
/// Rejects a short payload, bad magic/version/padding, an unknown source tag, a
/// layer/entry that does not fit the budgets, unsorted or overlapping entries,
/// and trailing bytes.
pub fn decode_override_layers(
    bytes: &[u8],
    plan: &OverridePlan,
    budgets: OverrideBudgets,
) -> Result<DecodedLayers, PrefabOverrideError> {
    // `plan` is not consulted here on purpose: decoding must stay layout
    // agnostic so a captured stack can be decoded and migrated. Whether the
    // payload belongs to this layout is `DecodedLayers::require_plan`'s job.
    let _ = plan;
    let mut tracker = BudgetTracker::default();
    tracker.reserve_bytes(bytes.len() as u64, &budgets)?;
    let mut reader = Reader::new(bytes);
    let magic = reader.take(4)?;
    if magic != OVERRIDE_MAGIC {
        let mut found = [0u8; 4];
        found.copy_from_slice(magic);
        return Err(PrefabOverrideError::BadMagic { found });
    }
    let version = reader.u16()?;
    if version != OVERRIDE_FORMAT_VERSION {
        return Err(PrefabOverrideError::UnsupportedFormatVersion {
            found: version,
            supported: OVERRIDE_FORMAT_VERSION,
        });
    }
    if reader.u16()? != 0 {
        return Err(PrefabOverrideError::NonZeroReserved { offset: 6 });
    }
    let plan_fingerprint = reader.u64()?;
    let entity_count = reader.u32()?;
    let generation = reader.u32()?;
    let layer_count = reader.u32()? as usize;
    if reader.u32()? != 0 {
        return Err(PrefabOverrideError::NonZeroReserved { offset: 28 });
    }
    tracker.reserve_layers(layer_count, &budgets)?;

    let mut layers = Vec::with_capacity(layer_count.min(budgets.max_layers));
    for _ in 0..layer_count {
        tracker.reserve_work(WORK_PER_LAYER, &budgets)?;
        let tag = reader.take(1)?[0];
        let source =
            OverrideSource::from_tag(tag).ok_or(PrefabOverrideError::BadSourceTag { tag })?;
        let reserved = reader.take(3)?;
        if reserved != [0, 0, 0] {
            return Err(PrefabOverrideError::NonZeroReserved {
                offset: (reader.offset - 3) as u64,
            });
        }
        let rank = LayerRank::new(reader.u32()?);
        let layer_generation = reader.u32()?;
        let entry_count = reader.u32()? as usize;
        tracker.reserve_entries(entry_count as u64, &budgets)?;
        let mut entries = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            tracker.reserve_work(WORK_PER_ENTRY, &budgets)?;
            let target = LocalEntityId::new(reader.u32()?);
            let component = ComponentTypeId::from_raw(reader.u64()?);
            let start = reader.u32()?;
            let len = reader.u32()? as usize;
            let payload = reader.take(len)?.to_vec();
            entries.push(LayerEntry::new(target, component, start, payload)?);
        }
        let layer = OverrideLayer {
            source,
            rank,
            generation: layer_generation,
            entries,
        };
        validate_layer_entries(&layer)?;
        layers.push(layer);
    }
    let _ = canonical_layer_order(&layers)?;
    if reader.offset != bytes.len() {
        return Err(PrefabOverrideError::TrailingBytes {
            bytes: bytes.len() - reader.offset,
        });
    }
    Ok(DecodedLayers {
        layers,
        plan_fingerprint,
        entity_count,
        generation,
    })
}
