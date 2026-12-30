//! Row-level change metadata for a reload diff between two plan revisions.
//!
//! The coarse strategy marks a whole archetype group as dirty as soon as one row
//! of any column differs. That is safe but narrows nothing: a 10 000-entity
//! group with one changed field rewrites 10 000 rows. This module replaces the
//! coarse verdict with a per-row one — **without** changing the safety
//! direction, and without ever reinterpreting an opaque byte.
//!
//! Three properties define the contract:
//!
//! - **Row slicing comes from a declaration, never from a guess.** A plan column
//!   is `(component, opaque bytes)`; the wire format declares no row width. A
//!   [`RowWidths`] table supplies the missing ABI — the same [`RowLayout`] a
//!   materializer registers — and a row is the fixed-width slice
//!   `bytes[offset..offset + size]`. No field is decoded, no alignment is relied
//!   on and no byte is read as a Rust value: the only operations applied to a
//!   payload are slicing and hashing.
//! - **The verdict only ever narrows.** Every case this module cannot decide
//!   safely (missing or unusable row width, a column that is not a whole number
//!   of rows, an irregular column directory, a row-set change) falls back to
//!   whole-group marking and records the reason. A group's dirty set is
//!   therefore either a *subset* of what the coarse strategy marks, or exactly
//!   the coarse answer — never larger.
//! - **The answer is a pure function of the inputs.** Group order, row order and
//!   input order do not matter: groups are paired by signature in canonical
//!   `(signature, sorted locals)` order, rows are compared by
//!   [`LocalEntityId`] and never by position, and two runs over the same bytes
//!   produce bit-identical results.
//!
//! Budgets are checked on metadata alone, before a single row is hashed, so a
//! rejected diff never yields a partial set.

use core::cmp::Ordering;

use alloc::vec::Vec;

use crate::identity::LocalEntityId;
use crate::materialize::RowLayout;
use crate::overrides::ComponentTypeId;
use crate::plan_codec::{ArchetypeGroupView, PlanView};

/// Offset basis of the primary [`row_digest`] lane (FNV-1a 64).
const DIGEST_OFFSET_A: u64 = 0xcbf2_9ce4_8422_2325;
/// Multiplier of the primary [`row_digest`] lane (FNV-1a 64).
const DIGEST_PRIME_A: u64 = 0x0000_0100_0000_01b3;
/// Offset basis of the secondary [`row_digest`] lane.
const DIGEST_OFFSET_B: u64 = 0x9e37_79b9_7f4a_7c15;
/// Multiplier of the secondary [`row_digest`] lane (a distinct odd constant).
const DIGEST_PRIME_B: u64 = 0xff51_afd7_ed55_8ccd;

/// The 128-bit content digest of one row's bytes.
///
/// The function is the whole of the row-level decision: two rows are "equal"
/// exactly when their digests are equal, so everything this module claims about
/// collisions rests on it.
///
/// # Why FNV-1a, and why two lanes
///
/// - **No new dependency.** The crate is tested and built with `--offline`, and
///   a cryptographic hash (`blake3`, `sha2`) is not a dependency of
///   `prism_scene`; adding one is out of scope for a diff heuristic. `FNV-1a 64`
///   is already the content digest of [`TemplateVersion`], so the codebase keeps
///   one hash vocabulary rather than two.
/// - **A pure byte function.** It reads the input as bytes only — no `unsafe`,
///   no alignment, no native-endian reinterpretation, no per-field knowledge.
///   That is exactly the constraint that made row-level diffing of opaque
///   payloads impossible before: the digest needs *no* semantic assumption.
/// - **128 bits from two independent lanes.** A single 64-bit lane has a
///   birthday bound near `2^32` rows, which is reachable for a large bake; two
///   lanes with different offset bases and different odd multipliers put an
///   accidental collision at roughly `2^-128` per compared pair. The lanes are
///   independent byte functions, not one function applied twice.
/// - **Non-cryptographic, and documented as such.** FNV-1a is trivially
///   forgeable by an adversary who can choose payload bytes. Row-level metadata
///   is a *write-set refinement*, not a security boundary: a collision can only
///   ever cause a row that should have been rewritten to be skipped — which is
///   why the caller-facing contract is stated in terms of "changed implies
///   digest-different", never "unchanged implies equal". A caller that needs a
///   cryptographic guarantee must compare bytes itself; the crate-internal
///   digest hook exists only so this module's collision stance is testable.
///
/// The digest folds the row length in first, so the function is injective across
/// lengths as well as contents (`b"ab"` and `b"ab\0"` differ).
///
/// [`TemplateVersion`]: crate::template_hot_reload::TemplateVersion
#[must_use]
pub fn row_digest(bytes: &[u8]) -> u128 {
    let mut primary = DIGEST_OFFSET_A ^ (bytes.len() as u64);
    let mut secondary = DIGEST_OFFSET_B ^ (bytes.len() as u64).wrapping_mul(DIGEST_PRIME_B);
    for &byte in bytes {
        primary = (primary ^ u64::from(byte)).wrapping_mul(DIGEST_PRIME_A);
        secondary = (secondary ^ u64::from(byte)).wrapping_mul(DIGEST_PRIME_B);
    }
    (u128::from(primary) << 64) | u128::from(secondary)
}

/// The row ABI of one template revision, keyed by component.
///
/// A plan column carries the component it belongs to and the bytes of every row
/// concatenated, but not the row width. This table is the caller's declaration
/// of that width, and it should be the *same* [`RowLayout`] the materializer
/// registered for the component: the diff then slices rows exactly the way the
/// entity values were encoded.
///
/// Declaring a width a column was not baked with is undetectable in general (the
/// total byte length is the only cross-check) and produces a wrong row split;
/// the declaration is therefore an ABI obligation of the caller, not an
/// inference. Duplicate declarations keep the last one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RowWidths {
    entries: Vec<(ComponentTypeId, RowLayout)>,
}

impl RowWidths {
    /// An empty table: every column falls back to whole-group marking.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Declares (or replaces) the row layout of one component.
    #[must_use]
    pub fn with(mut self, component: ComponentTypeId, layout: RowLayout) -> Self {
        self.entries.retain(|entry| entry.0 != component);
        let position = self
            .entries
            .binary_search_by_key(&component, |entry| entry.0)
            .unwrap_or_else(|position| position);
        self.entries.insert(position, (component, layout));
        self
    }

    /// Declares every `(component, layout)` pair of `entries`.
    #[must_use]
    pub fn with_all(
        mut self,
        entries: impl IntoIterator<Item = (ComponentTypeId, RowLayout)>,
    ) -> Self {
        for (component, layout) in entries {
            self = self.with(component, layout);
        }
        self
    }

    /// The declared layout of `component`, if any.
    #[must_use]
    pub fn layout(&self, component: ComponentTypeId) -> Option<RowLayout> {
        self.entries
            .binary_search_by_key(&component, |entry| entry.0)
            .ok()
            .map(|position| self.entries[position].1)
    }

    /// Number of declared components.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing is declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Bounds applied while a row-level diff is computed.
///
/// All four bounds are fail-closed: exceeding one rejects the whole diff instead
/// of truncating it, and the check runs on metadata before any row is hashed, so
/// no partial result ever escapes. A bound of `usize::MAX` means "unbounded";
/// counter saturation therefore always trips a finite bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowDiffBudget {
    /// Maximum rows visited on both sides (`previous + next`).
    pub max_rows: usize,
    /// Maximum payload bytes fed to the digest.
    pub max_digest_bytes: usize,
    /// Maximum work units (see [`RowDiffCost::work`]).
    pub max_work: usize,
    /// Maximum result entries (group records plus recorded rows).
    pub max_entries: usize,
}

impl Default for RowDiffBudget {
    fn default() -> Self {
        Self {
            max_rows: 1_048_576,
            max_digest_bytes: 64 * 1024 * 1024,
            max_work: 4_194_304,
            max_entries: 1_048_576,
        }
    }
}

/// Which bound of a [`RowDiffBudget`] a diff exhausted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RowDiffScope {
    /// [`RowDiffBudget::max_rows`].
    Rows,
    /// [`RowDiffBudget::max_digest_bytes`].
    DigestBytes,
    /// [`RowDiffBudget::max_work`].
    Work,
    /// [`RowDiffBudget::max_entries`].
    Entries,
}

impl RowDiffScope {
    /// Every scope, in the fixed order the diff checks them.
    ///
    /// The order is part of the contract: when several bounds are exhausted, the
    /// first one in this order is the one reported.
    pub const ALL: [Self; 4] = [Self::Rows, Self::DigestBytes, Self::Work, Self::Entries];

    /// The bound `budget` sets for this scope.
    #[must_use]
    pub const fn limit(self, budget: RowDiffBudget) -> usize {
        match self {
            Self::Rows => budget.max_rows,
            Self::DigestBytes => budget.max_digest_bytes,
            Self::Work => budget.max_work,
            Self::Entries => budget.max_entries,
        }
    }

    /// What `cost` measured for this scope.
    #[must_use]
    pub const fn used(self, cost: RowDiffCost) -> usize {
        match self {
            Self::Rows => cost.rows,
            Self::DigestBytes => cost.digest_bytes,
            Self::Work => cost.work,
            Self::Entries => cost.entries,
        }
    }
}

/// What a row-level diff costs against a [`RowDiffBudget`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowDiffCost {
    /// Rows visited on both sides: every `previous` row plus every `next` row.
    pub rows: usize,
    /// Payload bytes fed to the digest.
    ///
    /// Only groups that stay row-level contribute, and each contributes
    /// `2 * rows * width` (both sides of every row). The count is a function of
    /// the plan's shape only, never of which rows happen to differ, so it is
    /// reproducible.
    pub digest_bytes: usize,
    /// Work units: one per group record, one per column inspected (both sides)
    /// and one per row visited (both sides).
    pub work: usize,
    /// Result entries: one per group record plus one per recorded row.
    pub entries: usize,
}

/// A refused row-level diff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowDiffReject {
    /// The bound that was exhausted.
    pub scope: RowDiffScope,
    /// The bound's value in the [`RowDiffBudget`].
    pub limit: usize,
    /// What the diff needed.
    pub required: usize,
}

/// Why one group could not be diffed row by row.
///
/// Declaring one of these is the only way a group leaves the row-level path, and
/// every variant marks the whole group exactly like the coarse strategy did.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RowFallbackKind {
    /// No [`RowWidths`] entry for the column's component.
    MissingRowWidth,
    /// The declared [`RowLayout`] cannot describe rows: zero size, zero or
    /// non-power-of-two alignment, or a size that is not a multiple of it — the
    /// same rule the materializer applies.
    InvalidRowWidth,
    /// The column's byte length is not exactly `rows * width`.
    IrregularColumn,
    /// The column directory is not `columns[i].component == signature[i]`, the
    /// column count differs from the signature length, a local repeats, a local
    /// is out of range, or two groups of one revision share
    /// `(signature, sorted locals)`.
    IrregularGroup,
    /// The two revisions have different row counts for the same signature.
    RowCountChanged,
    /// Same row count, different row identities (`LocalEntityId` sets differ).
    LocalSetChanged,
}

/// One fallback instance: its reason plus the component that caused it.
///
/// `component` is `Some` for the width and column reasons and `None` for the
/// group- and row-set-level reasons, where no single component is at fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RowFallback {
    kind: RowFallbackKind,
    component: Option<ComponentTypeId>,
}

impl RowFallback {
    /// A fallback that is not attributable to one component.
    #[must_use]
    pub const fn new(kind: RowFallbackKind) -> Self {
        Self {
            kind,
            component: None,
        }
    }

    /// A fallback caused by `component`.
    #[must_use]
    pub const fn of(kind: RowFallbackKind, component: ComponentTypeId) -> Self {
        Self {
            kind,
            component: Some(component),
        }
    }

    /// The reason.
    #[must_use]
    pub const fn kind(self) -> RowFallbackKind {
        self.kind
    }

    /// The component at fault, when the reason names one.
    #[must_use]
    pub const fn component(self) -> Option<ComponentTypeId> {
        self.component
    }
}

/// One archetype group's row-level verdict.
///
/// `previous_locals` and `next_locals` are the sorted row identities of each
/// revision, so the record identifies the group without depending on group
/// order. `changed` rows exist in both revisions and differ; `added` rows exist
/// only in the next revision; `removed` rows only in the previous one.
///
/// For a row-level group, `unchanged + changed + added == next_locals` and
/// `changed ∪ removed` is what disappeared from the old row set. For a fallback
/// group, `changed ∪ added == next_locals` and `unchanged` is empty: the whole
/// group is dirty, which is precisely the coarse answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowGroupDiff {
    signature: Vec<ComponentTypeId>,
    previous_locals: Vec<LocalEntityId>,
    next_locals: Vec<LocalEntityId>,
    unchanged: Vec<LocalEntityId>,
    changed: Vec<LocalEntityId>,
    added: Vec<LocalEntityId>,
    removed: Vec<LocalEntityId>,
    fallback: Option<RowFallback>,
}

impl RowGroupDiff {
    /// The group's archetype signature, sorted.
    #[must_use]
    pub fn signature(&self) -> &[ComponentTypeId] {
        &self.signature
    }

    /// The group's row identities in the previous revision, sorted.
    #[must_use]
    pub fn previous_locals(&self) -> &[LocalEntityId] {
        &self.previous_locals
    }

    /// The group's row identities in the next revision, sorted.
    #[must_use]
    pub fn next_locals(&self) -> &[LocalEntityId] {
        &self.next_locals
    }

    /// Rows whose bytes are identical in both revisions.
    #[must_use]
    pub fn unchanged(&self) -> &[LocalEntityId] {
        &self.unchanged
    }

    /// Rows present in both revisions whose bytes differ.
    #[must_use]
    pub fn changed(&self) -> &[LocalEntityId] {
        &self.changed
    }

    /// Rows only the next revision has.
    #[must_use]
    pub fn added(&self) -> &[LocalEntityId] {
        &self.added
    }

    /// Rows only the previous revision has.
    #[must_use]
    pub fn removed(&self) -> &[LocalEntityId] {
        &self.removed
    }

    /// Why the group fell back to whole-group marking, if it did.
    #[must_use]
    pub const fn fallback(&self) -> Option<RowFallback> {
        self.fallback
    }

    /// Whether the group was marked as a whole.
    #[must_use]
    pub const fn is_fallback(&self) -> bool {
        self.fallback.is_some()
    }

    /// Whether the caller has to write anything for this group.
    ///
    /// True when at least one row has to be written (`changed` or `added`).
    /// A group that only lost rows needs no write: the rows are gone from the
    /// next revision, so removing them is a structural decision the caller
    /// already owns.
    #[must_use]
    pub fn needs_rewrite(&self) -> bool {
        !self.changed.is_empty() || !self.added.is_empty()
    }

    /// Whether `local` is provably unchanged, so the caller must not rewrite it.
    #[must_use]
    pub fn is_unchanged(&self, local: LocalEntityId) -> bool {
        self.unchanged.contains(&local)
    }

    /// Number of rows this record covers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.unchanged.len() + self.changed.len() + self.added.len() + self.removed.len()
    }

    /// Whether the record covers no row.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Row counts summed over every group of a [`RowChangeSet`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowCounts {
    /// Rows provably unchanged.
    pub unchanged: usize,
    /// Rows that exist in both revisions and differ.
    pub changed: usize,
    /// Rows only the next revision has.
    pub added: usize,
    /// Rows only the previous revision has.
    pub removed: usize,
}

impl RowCounts {
    /// Rows the caller has to write (`changed + added`).
    #[must_use]
    pub const fn dirty(self) -> usize {
        self.changed + self.added
    }
}

/// Row-level change metadata for one revision pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowChangeSet {
    groups: Vec<RowGroupDiff>,
    fallbacks: Vec<(RowFallback, usize)>,
    cost: RowDiffCost,
}

impl RowChangeSet {
    /// One record per group present in either revision, in canonical
    /// `(signature, previous locals, next locals)` order.
    #[must_use]
    pub fn groups(&self) -> &[RowGroupDiff] {
        &self.groups
    }

    /// The priced cost of the diff.
    #[must_use]
    pub const fn cost(&self) -> RowDiffCost {
        self.cost
    }

    /// Number of group records.
    #[must_use]
    pub fn len(&self) -> usize {
        self.groups.len()
    }

    /// Whether the diff covers no group at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    /// Fallback reasons with their group counts, sorted by reason.
    #[must_use]
    pub fn fallbacks(&self) -> &[(RowFallback, usize)] {
        &self.fallbacks
    }

    /// How many groups fell back for exactly `fallback`.
    #[must_use]
    pub fn fallback_count(&self, fallback: RowFallback) -> usize {
        self.fallbacks
            .iter()
            .find(|(recorded, _)| *recorded == fallback)
            .map_or(0, |(_, count)| *count)
    }

    /// How many groups fell back for `kind`, across every component.
    #[must_use]
    pub fn fallback_count_of(&self, kind: RowFallbackKind) -> usize {
        self.fallbacks
            .iter()
            .filter(|(fallback, _)| fallback.kind == kind)
            .map(|(_, count)| *count)
            .sum()
    }

    /// Total number of groups that fell back to whole-group marking.
    #[must_use]
    pub fn fallback_total(&self) -> usize {
        self.fallbacks.iter().map(|(_, count)| *count).sum()
    }

    /// Row counts over every group.
    #[must_use]
    pub fn counts(&self) -> RowCounts {
        let mut counts = RowCounts::default();
        for group in &self.groups {
            counts.unchanged += group.unchanged.len();
            counts.changed += group.changed.len();
            counts.added += group.added.len();
            counts.removed += group.removed.len();
        }
        counts
    }

    /// Every provably unchanged row, sorted.
    #[must_use]
    pub fn unchanged_rows(&self) -> Vec<LocalEntityId> {
        self.collect_rows(|group| &group.unchanged)
    }

    /// Every changed row, sorted. These must be rewritten.
    #[must_use]
    pub fn changed_rows(&self) -> Vec<LocalEntityId> {
        self.collect_rows(|group| &group.changed)
    }

    /// Every added row, sorted. These must be written.
    #[must_use]
    pub fn added_rows(&self) -> Vec<LocalEntityId> {
        self.collect_rows(|group| &group.added)
    }

    /// Every removed row, sorted.
    #[must_use]
    pub fn removed_rows(&self) -> Vec<LocalEntityId> {
        self.collect_rows(|group| &group.removed)
    }

    /// Every row the caller has to write: `changed ∪ added`, sorted.
    #[must_use]
    pub fn dirty_rows(&self) -> Vec<LocalEntityId> {
        let mut rows = self.changed_rows();
        rows.extend(self.added_rows());
        rows.sort_unstable();
        rows.dedup();
        rows
    }

    /// Whether `local` is provably unchanged.
    ///
    /// This is the "must not rewrite" query: it is true only for a row that
    /// exists in both revisions inside a group that stayed row-level and whose
    /// bytes digest equal. A row missing from the diff answers `false` in both
    /// directions.
    #[must_use]
    pub fn is_unchanged(&self, local: LocalEntityId) -> bool {
        self.groups.iter().any(|group| group.is_unchanged(local))
    }

    fn collect_rows(
        &self,
        field: impl Fn(&RowGroupDiff) -> &[LocalEntityId],
    ) -> Vec<LocalEntityId> {
        let mut rows: Vec<LocalEntityId> = self
            .groups
            .iter()
            .flat_map(|group| field(group).iter().copied())
            .collect();
        rows.sort_unstable();
        rows
    }
}

/// Computes row-level change metadata for a revision pair.
///
/// `previous` and `next` need not pass [`PlanView::validate`]: any structural
/// irregularity is detected here and turned into a counted [`RowFallback`],
/// which is what makes the fallback paths testable and keeps the function safe
/// on untrusted-but-decodable input. A validated pair never falls back for
/// structural reasons.
///
/// # Errors
/// Returns [`RowDiffReject`] when one of the four [`RowDiffBudget`] bounds would
/// be exceeded. The check runs on metadata (group pairing, row counts, column
/// widths, entry counts) before a single byte is hashed, so a rejected diff has
/// no partial result to clean up.
pub fn diff_rows(
    previous: &PlanView<'_>,
    next: &PlanView<'_>,
    widths: &RowWidths,
    budget: RowDiffBudget,
) -> Result<RowChangeSet, RowDiffReject> {
    diff_rows_with(previous, next, widths, budget, &row_digest)
}

/// [`diff_rows`] with an injectable row digest.
///
/// `hash` replaces [`row_digest`] for the row comparison. It exists so the
/// module's collision stance is testable: a digest that maps distinct rows to the
/// same value must be observable as "the changed row was reported unchanged".
pub(crate) fn diff_rows_with(
    previous: &PlanView<'_>,
    next: &PlanView<'_>,
    widths: &RowWidths,
    budget: RowDiffBudget,
    hash: &dyn Fn(&[u8]) -> u128,
) -> Result<RowChangeSet, RowDiffReject> {
    let previous_groups = group_metas(&previous.groups, previous.entity_count);
    let next_groups = group_metas(&next.groups, next.entity_count);
    let pairs = pair_groups(&previous_groups, &next_groups);

    let mut cost = RowDiffCost::default();
    let mut fallbacks: Vec<(RowFallback, usize)> = Vec::new();
    let mut plans: Vec<PairPlan> = Vec::with_capacity(pairs.len());

    for pair in &pairs {
        let prev = pair.previous.map(|index| &previous_groups[index]);
        let next = pair.next.map(|index| &next_groups[index]);
        let prev_rows = prev.map_or(0, |meta| meta.locals.len());
        let next_rows = next.map_or(0, |meta| meta.locals.len());
        let columns = prev.map_or(0, |meta| meta.group.columns.len())
            + next.map_or(0, |meta| meta.group.columns.len());
        cost.rows = cost
            .rows
            .saturating_add(prev_rows.saturating_add(next_rows));
        cost.work = cost
            .work
            .saturating_add(1)
            .saturating_add(columns)
            .saturating_add(prev_rows)
            .saturating_add(next_rows);

        let plan = match (prev, next) {
            (Some(prev), Some(next)) => match paired_plan(prev, next, widths) {
                Ok(sizes) => PairPlan {
                    fallback: None,
                    sizes,
                    added: Vec::new(),
                    removed: Vec::new(),
                },
                Err(fallback) => PairPlan {
                    fallback: Some(fallback),
                    sizes: Vec::new(),
                    added: unmatched(&next.locals, &prev.locals),
                    removed: unmatched(&prev.locals, &next.locals),
                },
            },
            (None, Some(next)) => PairPlan {
                fallback: None,
                sizes: Vec::new(),
                added: next.locals.clone(),
                removed: Vec::new(),
            },
            (Some(prev), None) => PairPlan {
                fallback: None,
                sizes: Vec::new(),
                added: Vec::new(),
                removed: prev.locals.clone(),
            },
            (None, None) => PairPlan::empty(),
        };

        cost.entries = cost
            .entries
            .saturating_add(1)
            .saturating_add(next_rows)
            .saturating_add(plan.removed.len());
        if let Some(fallback) = plan.fallback {
            fallbacks.push((fallback, 1));
        }
        if plan.fallback.is_none() && prev.is_some() && next.is_some() {
            let width = plan
                .sizes
                .iter()
                .fold(0usize, |total, size| total.saturating_add(*size));
            cost.digest_bytes = cost
                .digest_bytes
                .saturating_add(prev_rows.saturating_mul(width).saturating_mul(2));
        }
        plans.push(plan);
    }

    for scope in RowDiffScope::ALL {
        let used = scope.used(cost);
        let limit = scope.limit(budget);
        if used > limit {
            return Err(RowDiffReject {
                scope,
                limit,
                required: used,
            });
        }
    }

    let mut groups: Vec<RowGroupDiff> = Vec::with_capacity(pairs.len());
    for (pair, plan) in pairs.iter().zip(plans.iter()) {
        let (prev, next) = (
            pair.previous.map(|index| &previous_groups[index]),
            pair.next.map(|index| &next_groups[index]),
        );
        groups.push(emit_pair(prev, next, plan, hash));
    }
    groups.sort_unstable_by(|left, right| {
        (&left.signature, &left.previous_locals, &left.next_locals).cmp(&(
            &right.signature,
            &right.previous_locals,
            &right.next_locals,
        ))
    });

    Ok(RowChangeSet {
        groups,
        fallbacks: canonical_counts(fallbacks),
        cost,
    })
}

/// What one pair of groups needs to be emitted, priced during the metadata pass.
struct PairPlan {
    fallback: Option<RowFallback>,
    sizes: Vec<usize>,
    added: Vec<LocalEntityId>,
    removed: Vec<LocalEntityId>,
}

impl PairPlan {
    const fn empty() -> Self {
        Self {
            fallback: None,
            sizes: Vec::new(),
            added: Vec::new(),
            removed: Vec::new(),
        }
    }
}

/// One pairing: both sides, or one side for an added/removed group.
#[derive(Clone, Copy)]
struct Pair {
    previous: Option<usize>,
    next: Option<usize>,
}

/// A group's canonical identity: signature plus sorted row identities.
struct GroupMeta<'g, 'v> {
    group: &'g ArchetypeGroupView<'v>,
    signature: Vec<ComponentTypeId>,
    locals: Vec<LocalEntityId>,
    irregular: bool,
}

impl<'g, 'v> GroupMeta<'g, 'v> {
    fn of(group: &'g ArchetypeGroupView<'v>, entity_count: u32) -> Self {
        let signature = group.signature.components().to_vec();
        let mut locals = group.locals.to_vec();
        locals.sort_unstable();
        let duplicate_local = locals.windows(2).any(|pair| pair[0] == pair[1]);
        let out_of_range = locals
            .iter()
            .any(|local| local.is_reserved() || local.index() >= entity_count);
        let columns_regular = group.columns.len() == signature.len()
            && group
                .columns
                .iter()
                .zip(signature.iter())
                .all(|(column, component)| column.component == *component);
        Self {
            group,
            signature,
            locals,
            irregular: duplicate_local || out_of_range || !columns_regular,
        }
    }
}

/// Builds the canonical metadata of every group, flagging ambiguous pairs.
fn group_metas<'g, 'v>(
    groups: &'g [ArchetypeGroupView<'v>],
    entity_count: u32,
) -> Vec<GroupMeta<'g, 'v>> {
    let mut metas: Vec<GroupMeta<'g, 'v>> = groups
        .iter()
        .map(|group| GroupMeta::of(group, entity_count))
        .collect();
    // Two groups of one revision with the same `(signature, sorted locals)` make
    // pairing ambiguous, so both are marked irregular. A validated plan cannot
    // reach this (locals are unique across a plan), but a hand-built or
    // truncated view can.
    let order = canonical_order(&metas);
    for window in order.windows(2) {
        let (left, right) = (window[0], window[1]);
        if metas[left].signature == metas[right].signature
            && metas[left].locals == metas[right].locals
        {
            metas[left].irregular = true;
            metas[right].irregular = true;
        }
    }
    metas
}

/// Group indices sorted by `(signature, sorted locals)`.
fn canonical_order(metas: &[GroupMeta<'_, '_>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..metas.len()).collect();
    order.sort_unstable_by(|&left, &right| {
        let left = &metas[left];
        let right = &metas[right];
        left.signature
            .cmp(&right.signature)
            .then_with(|| left.locals.cmp(&right.locals))
    });
    order
}

/// Pairs groups by signature in canonical order.
///
/// Groups sharing a signature are paired position by position in sorted-locals
/// order, so a pairing never depends on how the caller wrote the groups down.
/// Extra groups on either side become added or removed rows.
fn pair_groups(previous: &[GroupMeta<'_, '_>], next: &[GroupMeta<'_, '_>]) -> Vec<Pair> {
    let previous_order = canonical_order(previous);
    let next_order = canonical_order(next);
    let mut pairs: Vec<Pair> = Vec::with_capacity(previous_order.len().max(next_order.len()));
    let mut left = 0usize;
    let mut right = 0usize;
    while left < previous_order.len() || right < next_order.len() {
        match (previous_order.get(left), next_order.get(right)) {
            (None, None) => break,
            (None, Some(&next_index)) => {
                pairs.push(Pair {
                    previous: None,
                    next: Some(next_index),
                });
                right += 1;
            }
            (Some(&previous_index), None) => {
                pairs.push(Pair {
                    previous: Some(previous_index),
                    next: None,
                });
                left += 1;
            }
            (Some(&previous_index), Some(&next_index)) => {
                let ordering = previous[previous_index]
                    .signature
                    .cmp(&next[next_index].signature);
                match ordering {
                    Ordering::Less => {
                        pairs.push(Pair {
                            previous: Some(previous_index),
                            next: None,
                        });
                        left += 1;
                    }
                    Ordering::Greater => {
                        pairs.push(Pair {
                            previous: None,
                            next: Some(next_index),
                        });
                        right += 1;
                    }
                    Ordering::Equal => {
                        pairs.push(Pair {
                            previous: Some(previous_index),
                            next: Some(next_index),
                        });
                        left += 1;
                        right += 1;
                    }
                }
            }
        }
    }
    pairs
}

/// Decides whether a same-signature pair can be diffed row by row.
///
/// The checks run in this fixed order and the first failure wins, so the
/// reported reason is reproducible:
/// group regularity, row count, row identities, then per-column width and byte
/// length.
fn paired_plan(
    previous: &GroupMeta<'_, '_>,
    next: &GroupMeta<'_, '_>,
    widths: &RowWidths,
) -> Result<Vec<usize>, RowFallback> {
    if previous.irregular || next.irregular {
        return Err(RowFallback::new(RowFallbackKind::IrregularGroup));
    }
    if previous.locals.len() != next.locals.len() {
        return Err(RowFallback::new(RowFallbackKind::RowCountChanged));
    }
    if previous.locals != next.locals {
        return Err(RowFallback::new(RowFallbackKind::LocalSetChanged));
    }
    let rows = previous.locals.len();
    let mut sizes = Vec::with_capacity(previous.group.columns.len());
    for (left, right) in previous.group.columns.iter().zip(next.group.columns.iter()) {
        let component = left.component;
        if component != right.component {
            return Err(RowFallback::new(RowFallbackKind::IrregularGroup));
        }
        let Some(layout) = widths.layout(component) else {
            return Err(RowFallback::of(RowFallbackKind::MissingRowWidth, component));
        };
        let Some(size) = usable_width(layout) else {
            return Err(RowFallback::of(RowFallbackKind::InvalidRowWidth, component));
        };
        let expected = rows.saturating_mul(size);
        if left.bytes.len() != expected || right.bytes.len() != expected {
            return Err(RowFallback::of(RowFallbackKind::IrregularColumn, component));
        }
        sizes.push(size);
    }
    Ok(sizes)
}

/// The row width a declared [`RowLayout`] describes, if it describes one.
///
/// The rule is the materializer's: a zero size, a zero or non-power-of-two
/// alignment, or a size that is not a multiple of the alignment cannot describe
/// a baked row.
fn usable_width(layout: RowLayout) -> Option<usize> {
    if layout.size == 0
        || layout.alignment == 0
        || !layout.alignment.is_power_of_two()
        || !layout.size.is_multiple_of(layout.alignment)
    {
        return None;
    }
    Some(layout.size)
}

/// Emits one record from a priced pair, hashing rows only for row-level pairs.
fn emit_pair(
    previous: Option<&GroupMeta<'_, '_>>,
    next: Option<&GroupMeta<'_, '_>>,
    plan: &PairPlan,
    hash: &dyn Fn(&[u8]) -> u128,
) -> RowGroupDiff {
    let signature = previous
        .or(next)
        .map_or_else(Vec::new, |meta| meta.signature.clone());
    let previous_locals = previous.map_or_else(Vec::new, |meta| meta.locals.clone());
    let next_locals = next.map_or_else(Vec::new, |meta| meta.locals.clone());

    let (unchanged, changed) = match (previous, next) {
        (Some(previous), Some(next)) if plan.fallback.is_none() => {
            compare_rows(previous, next, &plan.sizes, hash)
        }
        // A fallback cannot name the changed rows, so every row the next
        // revision declares is dirty: rows both revisions share are `changed`,
        // the rest are already `added`, and a row appears in exactly one list.
        (Some(_previous), Some(next)) => {
            let added = &plan.added;
            (
                Vec::new(),
                next.locals
                    .iter()
                    .copied()
                    .filter(|local| added.binary_search(local).is_err())
                    .collect(),
            )
        }
        _ => (Vec::new(), Vec::new()),
    };

    RowGroupDiff {
        signature,
        previous_locals,
        next_locals,
        unchanged,
        changed,
        added: plan.added.clone(),
        removed: plan.removed.clone(),
        fallback: plan.fallback,
    }
}

/// Compares the rows of a row-level pair by `LocalEntityId`.
///
/// Rows are matched by identity, never by position: the two revisions may list
/// their locals in any order, and the column blobs follow that declaration
/// order. A row is unchanged only when every column's two slices digest equal.
fn compare_rows(
    previous: &GroupMeta<'_, '_>,
    next: &GroupMeta<'_, '_>,
    sizes: &[usize],
    hash: &dyn Fn(&[u8]) -> u128,
) -> (Vec<LocalEntityId>, Vec<LocalEntityId>) {
    let mut previous_rows: Vec<(LocalEntityId, usize)> = previous
        .group
        .locals
        .iter()
        .copied()
        .enumerate()
        .map(|(row, local)| (local, row))
        .collect();
    previous_rows.sort_unstable();
    let mut next_rows: Vec<(LocalEntityId, usize)> = next
        .group
        .locals
        .iter()
        .copied()
        .enumerate()
        .map(|(row, local)| (local, row))
        .collect();
    next_rows.sort_unstable();

    let mut unchanged: Vec<LocalEntityId> = Vec::with_capacity(next_rows.len());
    let mut changed: Vec<LocalEntityId> = Vec::new();
    for ((local, previous_row), (_, next_row)) in previous_rows.iter().zip(next_rows.iter()) {
        // A slice that is not a whole row is treated as changed: the
        // conservativeness direction forbids reporting an unknown row as
        // unchanged.
        let differs = sizes.iter().enumerate().any(|(column, size)| {
            row_bytes(previous.group, column, *previous_row, *size).is_none_or(|left| {
                row_bytes(next.group, column, *next_row, *size)
                    .is_none_or(|right| hash(left) != hash(right))
            })
        });
        if differs {
            changed.push(*local);
        } else {
            unchanged.push(*local);
        }
    }
    (unchanged, changed)
}

/// The bytes of one row of one column, or `None` if the slice is not a row.
///
/// A missing slice would mean the metadata pass's length check was wrong, and
/// the caller turns that into "differs" — the conservative direction.
fn row_bytes<'v>(
    group: &ArchetypeGroupView<'v>,
    column: usize,
    row: usize,
    size: usize,
) -> Option<&'v [u8]> {
    let start = row.checked_mul(size)?;
    let end = start.checked_add(size)?;
    group.columns.get(column)?.bytes.get(start..end)
}

/// The rows of `left` that `right` does not contain, both sorted.
fn unmatched(left: &[LocalEntityId], right: &[LocalEntityId]) -> Vec<LocalEntityId> {
    let mut rest: Vec<LocalEntityId> = Vec::new();
    let mut cursor = 0usize;
    for local in left {
        while cursor < right.len() && right[cursor] < *local {
            cursor += 1;
        }
        if cursor < right.len() && right[cursor] == *local {
            cursor += 1;
        } else {
            rest.push(*local);
        }
    }
    rest
}

/// Sorts fallback records by reason and merges equal ones into counts.
fn canonical_counts(mut entries: Vec<(RowFallback, usize)>) -> Vec<(RowFallback, usize)> {
    entries.sort_unstable_by_key(|(fallback, _)| *fallback);
    let mut merged: Vec<(RowFallback, usize)> = Vec::with_capacity(entries.len());
    for (fallback, count) in entries {
        match merged.last_mut() {
            Some((last, total)) if *last == fallback => *total += count,
            _ => merged.push((fallback, count)),
        }
    }
    merged
}
