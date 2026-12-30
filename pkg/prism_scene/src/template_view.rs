//! Zero-copy borrowed view over PRST template wire bytes (design §22.1).
//!
//! [`TemplateView`] is the allocation-light decoding path for baked scene
//! templates. It validates the exact same wire grammar as
//! [`decode_template`](crate::decode_template) — magic, version, header,
//! archetype table, column directory, field slots, hierarchy, nested slots,
//! residency annotations and the dependency closure — but it leaves every
//! component column payload borrowed from the caller's buffer instead of copying
//! it into an owned `Arc<[u8]>` column.
//!
//! That matters for two runtime situations:
//!
//! - an mmap-backed asset can be validated and inspected without faulting in
//!   copies of its column bytes;
//! - a structural template can be spawned straight from the mapped bytes
//!   through [`spawn_from_view`](crate::spawn_from_view), skipping the owned
//!   [`SceneTemplate`] intermediate entirely.
//!
//! The view is *self-validating* rather than *trusted*: decoding rejects every
//! structural defect the owned decoder rejects, and [`TemplateView::validate`]
//! re-runs the semantic descriptor checks so a view can never describe a state
//! the runtime would refuse.
//!
//! Scope boundary (design §22.1): the view borrows column bytes; it does not
//! reinterpret them. Turning an opaque column into typed ECS components still
//! requires a materializer that owns the row layout.

use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;

use prism_asset::StableGuid;

use crate::identity::{LocalEntityId, NameTable};
use crate::plan_codec::{decode_plan_view, ColumnView, PlanView};
use crate::residency::{ResidencyPlan, ResidencyTier};
use crate::template::{NestedSlot, SceneTemplate, TemplateError};
use crate::template_codec::{TemplateCodecError, TemplateDecodeLimits, MAGIC, VERSION};

/// A validated template descriptor whose column payloads borrow the wire bytes.
///
/// Everything in this type is either borrowed from the decoded buffer
/// ([`TemplateView::plan`] column bytes and [`TemplateView::names`] keys) or a
/// small index-shaped table. Decoding it therefore never allocates per-column
/// storage, which is the property that makes mmap-backed templates cheap.
///
/// Construct one with [`decode_template_view`]; build the owned descriptor with
/// [`TemplateView::to_template`]; spawn structure directly with
/// [`spawn_from_view`](crate::spawn_from_view).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateView<'a> {
    /// The PRST wire version the bytes declared (1 or 2).
    pub wire_version: u16,
    /// The template's stable asset identity.
    pub guid: StableGuid,
    /// Semantic content schema, independent of the wire version.
    pub schema: u32,
    /// The flattened instantiation plan, with borrowed column payloads.
    pub plan: PlanView<'a>,
    /// Template-local names, in wire (author) order.
    pub names: Box<[(&'a str, LocalEntityId)]>,
    /// Nested instance slots, in wire order.
    pub nested: Box<[NestedSlot]>,
    /// Per-entity residency annotations, in wire order.
    pub tiers: Box<[(LocalEntityId, ResidencyTier)]>,
    /// The dependency closure, in canonical ascending order.
    pub deps: Box<[StableGuid]>,
}

impl TemplateView<'_> {
    /// Validates the complete descriptor, returning the first structural defect.
    ///
    /// This runs the same checks, with the same precedence, as
    /// [`SceneTemplate::validate`]: identity, content schema, plan invariants,
    /// name targets, residency targets, nested slots and the dependency
    /// closure. Decoding already performs these checks, so this is the guard for
    /// views assembled by hand.
    ///
    /// One deliberate difference: name targets are checked in wire order rather
    /// than in the owned name table's sorted order, so when several names are
    /// invalid the reported local may differ. Accept/reject behavior is
    /// identical either way.
    pub fn validate(&self) -> Result<(), TemplateError> {
        if self.guid.is_nil() {
            return Err(TemplateError::NilGuid);
        }
        if self.schema == 0 {
            return Err(TemplateError::InvalidSchema);
        }
        self.plan
            .validate()
            .map_err(TemplateError::InvalidPlan)?;
        for &(name, local) in self.names.iter() {
            if name.is_empty() || !self.contains_local(local) {
                return Err(TemplateError::InvalidNameTarget(local));
            }
        }
        for &(local, _) in self.tiers.iter() {
            if !self.contains_local(local) {
                return Err(TemplateError::InvalidTierTarget(local));
            }
        }
        let mut nested_roots = BTreeSet::new();
        for slot in self.nested.iter() {
            if slot.template.is_nil() {
                return Err(TemplateError::NilNestedTemplate);
            }
            if slot.template == self.guid {
                return Err(TemplateError::SelfNestedTemplate);
            }
            if !self.contains_local(slot.root) {
                return Err(TemplateError::InvalidNestedRoot(slot.root));
            }
            if !nested_roots.insert(slot.root) {
                return Err(TemplateError::DuplicateNestedRoot(slot.root));
            }
        }
        let mut deps = BTreeSet::new();
        let mut previous = None;
        for dependency in self.deps.iter().copied() {
            if dependency.is_nil() {
                return Err(TemplateError::NilDependency);
            }
            if dependency == self.guid {
                return Err(TemplateError::SelfDependency);
            }
            if let Some(previous) = previous
                && dependency < previous
            {
                return Err(TemplateError::NonCanonicalDependencyOrder {
                    previous,
                    current: dependency,
                });
            }
            previous = Some(dependency);
            if !deps.insert(dependency) {
                return Err(TemplateError::DuplicateDependency(dependency));
            }
        }
        for slot in self.nested.iter() {
            if !deps.contains(&slot.template) {
                return Err(TemplateError::MissingNestedDependency(slot.template));
            }
        }
        Ok(())
    }

    /// Materializes the owned descriptor, copying every column payload exactly
    /// once.
    ///
    /// The result is validated with [`SceneTemplate::validate`], so callers get
    /// the authoritative owned-path verdict and error precedence.
    pub fn to_template(&self) -> Result<SceneTemplate, TemplateError> {
        let mut names = NameTable::new();
        for &(name, local) in self.names.iter() {
            names.insert(String::from(name), local);
        }
        let mut tiers = ResidencyPlan::new();
        for &(local, tier) in self.tiers.iter() {
            tiers.set(local, tier);
        }
        let template = SceneTemplate {
            guid: self.guid,
            schema: self.schema,
            plan: self.plan.to_plan(),
            names,
            nested: self.nested.clone(),
            tiers,
            deps: self.deps.clone(),
        };
        template.validate()?;
        Ok(template)
    }

    /// Total number of base-segment entities this template instantiates.
    #[must_use]
    pub fn entity_count(&self) -> u32 {
        self.plan.entity_count
    }

    /// Whether `local` names a base entity in this template.
    ///
    /// Reserved structural-override ids are never part of the base set.
    #[must_use]
    pub fn contains_local(&self, local: LocalEntityId) -> bool {
        !local.is_reserved() && local.index() < self.plan.entity_count
    }

    /// Resolves a template-local name to its local entity.
    #[must_use]
    pub fn resolve_name(&self, name: &str) -> Option<LocalEntityId> {
        self.names
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, local)| *local)
    }

    /// Number of nested instance slots.
    #[must_use]
    pub fn nested_count(&self) -> usize {
        self.nested.len()
    }

    /// Number of dependency GUIDs.
    #[must_use]
    pub fn dependency_count(&self) -> usize {
        self.deps.len()
    }

    /// Total borrowed column payload bytes across every group.
    ///
    /// Useful for budgeting and for asserting that a decode added no copies.
    #[must_use]
    pub fn column_byte_len(&self) -> usize {
        self.plan
            .groups
            .iter()
            .flat_map(|group| group.columns.iter())
            .map(ColumnView::byte_len)
            .sum()
    }
}

/// Decodes a template, borrowing every column payload from `bytes`.
///
/// The checks are the same as [`decode_template`](crate::decode_template):
/// limits, magic, PRST version (1 or 2), header, the embedded PRSP plan, the
/// local name table, nested slots, residency annotations, the dependency
/// closure, trailing bytes and full semantic validation.
///
/// Version 1 wire data is accepted and reports a content schema of 1, matching
/// the owned decoder.
///
/// # Errors
///
/// Returns [`TemplateCodecError`] for malformed, truncated, oversized or
/// semantically invalid input. No partially decoded value is returned.
pub fn decode_template_view<'a>(
    bytes: &'a [u8],
    limits: TemplateDecodeLimits,
) -> Result<TemplateView<'a>, TemplateCodecError> {
    if bytes.len() > limits.max_bytes {
        return Err(TemplateCodecError::ResourceLimit("template bytes"));
    }
    let mut reader = ViewReader::new(bytes);
    if reader.take(4)? != MAGIC {
        return Err(TemplateCodecError::BadMagic);
    }
    let wire_version = reader.u16()?;
    if wire_version != 1 && wire_version != VERSION {
        return Err(TemplateCodecError::UnsupportedVersion(wire_version));
    }
    let guid = reader.guid()?;
    let schema = if wire_version == 1 { 1 } else { reader.u32()? };
    let plan_len = reader.count("plan bytes", limits.max_plan_bytes)?;
    let plan_bytes = reader.take(plan_len)?;
    let plan = decode_plan_view(plan_bytes, limits.plan).map_err(TemplateCodecError::InvalidPlan)?;

    let name_count = reader.count("names", limits.max_names)?;
    let mut names = Vec::with_capacity(name_count);
    let mut seen_names = BTreeSet::new();
    for _ in 0..name_count {
        let name = reader.str(limits.max_name_bytes)?;
        let local = LocalEntityId::new(reader.u32()?);
        if !seen_names.insert(name) {
            return Err(TemplateCodecError::InvalidValue("duplicate name"));
        }
        names.push((name, local));
    }

    let nested_count = reader.count("nested", limits.max_nested)?;
    let mut nested = Vec::with_capacity(nested_count);
    for _ in 0..nested_count {
        nested.push(NestedSlot::new(
            LocalEntityId::new(reader.u32()?),
            reader.guid()?,
        ));
    }

    let tier_count = reader.count("tiers", limits.max_tiers)?;
    let mut tiers = Vec::with_capacity(tier_count);
    let mut seen_tiers = BTreeSet::new();
    for _ in 0..tier_count {
        let local = LocalEntityId::new(reader.u32()?);
        let tier = match reader.u8()? {
            0 => ResidencyTier::Interactive,
            1 => ResidencyTier::Streamed,
            2 => ResidencyTier::Proxy,
            _ => return Err(TemplateCodecError::InvalidValue("residency tier")),
        };
        if !seen_tiers.insert(local) {
            return Err(TemplateCodecError::InvalidValue("duplicate tier"));
        }
        tiers.push((local, tier));
    }

    let dependency_count = reader.count("dependencies", limits.max_dependencies)?;
    let mut deps = Vec::with_capacity(dependency_count);
    for _ in 0..dependency_count {
        deps.push(reader.guid()?);
    }
    if !reader.is_empty() {
        return Err(TemplateCodecError::TrailingBytes);
    }

    let view = TemplateView {
        wire_version,
        guid,
        schema,
        plan,
        names: names.into_boxed_slice(),
        nested: nested.into_boxed_slice(),
        tiers: tiers.into_boxed_slice(),
        deps: deps.into_boxed_slice(),
    };
    view.validate()
        .map_err(TemplateCodecError::InvalidTemplate)?;
    Ok(view)
}

/// A panic-free, bounds-checked cursor over the borrowed wire buffer.
///
/// Unlike a copying reader this returns sub-slices of the original buffer, which
/// is what keeps column payloads borrowed.
struct ViewReader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> ViewReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], TemplateCodecError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(TemplateCodecError::Truncated)?;
        let value = self
            .bytes
            .get(self.offset..end)
            .ok_or(TemplateCodecError::Truncated)?;
        self.offset = end;
        Ok(value)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], TemplateCodecError> {
        let mut value = [0u8; N];
        value.copy_from_slice(self.take(N)?);
        Ok(value)
    }

    fn u8(&mut self) -> Result<u8, TemplateCodecError> {
        Ok(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16, TemplateCodecError> {
        Ok(u16::from_le_bytes(self.array::<2>()?))
    }

    fn u32(&mut self) -> Result<u32, TemplateCodecError> {
        Ok(u32::from_le_bytes(self.array::<4>()?))
    }

    fn guid(&mut self) -> Result<StableGuid, TemplateCodecError> {
        Ok(StableGuid::from_u128(u128::from_le_bytes(
            self.array::<16>()?,
        )))
    }

    fn count(&mut self, kind: &'static str, max: usize) -> Result<usize, TemplateCodecError> {
        let value = self.u32()? as usize;
        if value > max {
            return Err(TemplateCodecError::ResourceLimit(kind));
        }
        Ok(value)
    }

    fn str(&mut self, max: usize) -> Result<&'a str, TemplateCodecError> {
        let len = self.count("name bytes", max)?;
        core::str::from_utf8(self.take(len)?)
            .map_err(|_| TemplateCodecError::InvalidValue("name utf8"))
    }

    fn is_empty(&self) -> bool {
        self.offset == self.bytes.len()
    }
}
