//! Interest management (AOI) for interest-scoped world replication.
//!
//! This module owns the *decision* layer of world replication: which subjects
//! one observer currently cares about. It deliberately does not encode or touch
//! the wire format. Instead it exposes two restriction helpers that project the
//! authoritative [`SceneTreeState`] and [`ResidencyState`] onto an interest
//! snapshot, so the existing delta encoders can keep doing the encoding.
//!
//! Design points that the rest of the crate relies on:
//!
//! - Range membership is measured from the nearest point of a subject's
//!   axis-aligned bounds, which keeps a large object interesting while any part
//!   of it is inside the radius.
//! - Cone membership is measured from the centre of those bounds against the
//!   observer's forward axis, using integer tangent ratios. A subject counts as
//!   inside the cone when the angle between its centre offset and the forward
//!   axis is at most `atan(numerator / denominator)`.
//! - Every threshold has hysteresis: an outside subject enters at the tighter
//!   `enter` threshold and an inside subject only leaves once it crosses the
//!   looser `leave` threshold. Bouncing exactly on the boundary therefore never
//!   flips membership.
//! - Output order is canonical: every collection is a `BTreeSet` keyed by
//!   [`AoiTarget`], so the same world and observer always produce the same
//!   ordered change set regardless of input order.
//!
//! All arithmetic is checked and fails closed: an overflow or a degenerate
//! ratio makes the subject *not* interesting rather than wrapping around.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use prism_world_persist::{LocalInstanceId, SceneTreeKey};
use prism_world_stream::{AabbI64, GlobalPos};

use crate::residency_delta::{ResidencyError, ResidencyState, ResidencyVersion, ResidentTree};
use crate::scene_tree_delta::{SceneTreeEntry, SceneTreeError, SceneTreeState, SceneTreeVersion};

/// Stable identity of one subject whose replication is interest-scoped.
///
/// An [`AoiTarget::Entity`] carries the engine entity bits exactly as they
/// appear in [`prism_world_persist::EntityBinding`]; that makes entity interest
/// and residency bindings speak the same identity without a side table.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum AoiTarget {
    /// One engine entity, identified by its engine entity bits.
    Entity(u64),
    /// A whole scene tree, including every instance it currently holds.
    Tree(SceneTreeKey),
    /// One instance inside one scene tree.
    Instance {
        /// Tree that owns the instance.
        tree: SceneTreeKey,
        /// Local instance identity inside that tree.
        local: LocalInstanceId,
    },
}

/// One subject offered to an observer, with the bounds used for the decision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AoiSubject {
    target: AoiTarget,
    bounds: AabbI64,
}

impl AoiSubject {
    /// Creates a subject.
    pub const fn new(target: AoiTarget, bounds: AabbI64) -> Self {
        Self { target, bounds }
    }

    /// Returns the subject identity.
    pub const fn target(&self) -> AoiTarget {
        self.target
    }

    /// Returns the subject bounds used for range and cone tests.
    pub const fn bounds(&self) -> AabbI64 {
        self.bounds
    }
}

/// A positive integer tangent ratio used by cone tests.
///
/// The ratio is the tangent of the cone half-angle: `numerator / denominator`.
/// It is kept as an exact fraction so AOI decisions never depend on floating
/// point rounding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AoiRatio {
    numerator: i64,
    denominator: i64,
}

impl AoiRatio {
    /// Creates a tangent ratio from a positive numerator and denominator.
    ///
    /// # Errors
    ///
    /// Returns [`AoiError::InvalidTangent`] unless both parts are positive.
    pub const fn new(numerator: i64, denominator: i64) -> Result<Self, AoiError> {
        if numerator <= 0 || denominator <= 0 {
            return Err(AoiError::InvalidTangent {
                numerator,
                denominator,
            });
        }
        Ok(Self {
            numerator,
            denominator,
        })
    }

    /// Returns the numerator of the tangent ratio.
    pub const fn numerator(&self) -> i64 {
        self.numerator
    }

    /// Returns the denominator of the tangent ratio.
    pub const fn denominator(&self) -> i64 {
        self.denominator
    }

    /// Returns true when `self` is strictly narrower than `other`.
    fn narrower_than(&self, other: &Self) -> Option<bool> {
        let left = i128::from(self.numerator).checked_mul(i128::from(other.denominator))?;
        let right = i128::from(other.numerator).checked_mul(i128::from(self.denominator))?;
        Some(left < right)
    }
}

/// An observer's view cone, with separate enter and leave tangents.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AoiCone {
    forward: GlobalPos,
    enter: AoiRatio,
    leave: AoiRatio,
}

impl AoiCone {
    /// Creates a cone with hysteresis in angular width.
    ///
    /// # Errors
    ///
    /// Returns [`AoiError::ZeroForwardAxis`] when `forward` is the zero vector,
    /// and [`AoiError::InvertedConeHysteresis`] when `leave` is narrower than
    /// `enter`.
    pub fn new(forward: GlobalPos, enter: AoiRatio, leave: AoiRatio) -> Result<Self, AoiError> {
        if forward.x == 0 && forward.y == 0 && forward.z == 0 {
            return Err(AoiError::ZeroForwardAxis);
        }
        match leave.narrower_than(&enter) {
            Some(false) => {}
            Some(true) => return Err(AoiError::InvertedConeHysteresis),
            None => return Err(AoiError::RatioOverflow),
        }
        Ok(Self {
            forward,
            enter,
            leave,
        })
    }

    /// Returns the forward axis of the cone.
    pub const fn forward(&self) -> GlobalPos {
        self.forward
    }

    /// Returns the tangent ratio used when a subject enters.
    pub const fn enter(&self) -> AoiRatio {
        self.enter
    }

    /// Returns the tangent ratio used when a subject leaves.
    pub const fn leave(&self) -> AoiRatio {
        self.leave
    }
}

/// One observer: a position, a range band, an optional cone and an optional
/// prefetch band.
///
/// The leave radius is always `enter_radius + hysteresis`, so a subject that is
/// already inside keeps being interesting until it exits the wider band. The
/// prefetch band is strictly wider than the leave band and is only a hint: it
/// never makes a subject a member, it only lets a caller classify speculative
/// work.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AoiObserver {
    position: GlobalPos,
    enter_radius: i64,
    leave_radius: i64,
    prefetch_radius: Option<i64>,
    cone: Option<AoiCone>,
}

impl AoiObserver {
    /// Creates an observer with a range band and a hysteresis margin.
    ///
    /// # Errors
    ///
    /// Returns [`AoiError::InvalidRadius`] when `enter_radius` is not positive,
    /// [`AoiError::InvalidHysteresis`] when `hysteresis` is negative, and
    /// [`AoiError::RadiusOverflow`] when `enter_radius + hysteresis` overflows.
    pub const fn new(
        position: GlobalPos,
        enter_radius: i64,
        hysteresis: i64,
    ) -> Result<Self, AoiError> {
        if enter_radius <= 0 {
            return Err(AoiError::InvalidRadius {
                radius: enter_radius,
            });
        }
        if hysteresis < 0 {
            return Err(AoiError::InvalidHysteresis { margin: hysteresis });
        }
        let leave_radius = match enter_radius.checked_add(hysteresis) {
            Some(value) => value,
            None => return Err(AoiError::RadiusOverflow),
        };
        Ok(Self {
            position,
            enter_radius,
            leave_radius,
            prefetch_radius: None,
            cone: None,
        })
    }

    /// Attaches a view cone. The cone is already validated by [`AoiCone::new`].
    pub fn with_cone(mut self, cone: AoiCone) -> Self {
        self.cone = Some(cone);
        self
    }

    /// Attaches a speculative prefetch band strictly wider than the leave band.
    ///
    /// # Errors
    ///
    /// Returns [`AoiError::InvalidPrefetchRadius`] unless `radius` is greater
    /// than the observer's leave radius.
    pub fn with_prefetch(mut self, radius: i64) -> Result<Self, AoiError> {
        if radius <= self.leave_radius {
            return Err(AoiError::InvalidPrefetchRadius {
                radius,
                leave_radius: self.leave_radius,
            });
        }
        self.prefetch_radius = Some(radius);
        Ok(self)
    }

    /// Returns the observer position.
    pub const fn position(&self) -> GlobalPos {
        self.position
    }

    /// Returns the radius used when a subject enters.
    pub const fn enter_radius(&self) -> i64 {
        self.enter_radius
    }

    /// Returns the radius used when a subject leaves.
    pub const fn leave_radius(&self) -> i64 {
        self.leave_radius
    }

    /// Returns the speculative prefetch radius, when configured.
    pub const fn prefetch_radius(&self) -> Option<i64> {
        self.prefetch_radius
    }

    /// Returns the view cone, when configured.
    pub const fn cone(&self) -> Option<&AoiCone> {
        self.cone.as_ref()
    }

    /// Decides whether `subject` is interesting, honouring hysteresis.
    ///
    /// `currently_inside` must be the membership of the previous evaluation for
    /// the same subject; it selects the tighter enter band or the looser leave
    /// band.
    pub fn observes(&self, subject: &AoiSubject, currently_inside: bool) -> bool {
        let radius = if currently_inside {
            self.leave_radius
        } else {
            self.enter_radius
        };
        if !inside_range(self.position, subject.bounds, radius) {
            return false;
        }
        match &self.cone {
            None => true,
            Some(cone) => {
                let ratio = if currently_inside {
                    cone.leave
                } else {
                    cone.enter
                };
                inside_cone(self.position, subject.bounds, cone.forward, ratio)
            }
        }
    }

    /// Returns true when `subject` sits inside the speculative prefetch band.
    ///
    /// The prefetch band uses the loose leave thresholds so that a prefetched
    /// subject does not flap at its own outer edge.
    pub fn prefetches(&self, subject: &AoiSubject) -> bool {
        let Some(radius) = self.prefetch_radius else {
            return false;
        };
        if !inside_range(self.position, subject.bounds, radius) {
            return false;
        }
        match &self.cone {
            None => true,
            Some(cone) => inside_cone(self.position, subject.bounds, cone.forward, cone.leave),
        }
    }
}

/// How one subject relates to the current interest snapshot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AoiClass {
    /// The subject is a member and must be replicated.
    Interested,
    /// The subject is outside the interest band but inside the prefetch band.
    Prefetched,
    /// The subject is irrelevant this tick.
    Outside,
}

/// One immutable interest snapshot.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AoiInterest {
    members: BTreeSet<AoiTarget>,
    prefetched: BTreeSet<AoiTarget>,
}

impl AoiInterest {
    /// Creates an empty snapshot.
    pub const fn new() -> Self {
        Self {
            members: BTreeSet::new(),
            prefetched: BTreeSet::new(),
        }
    }

    /// Returns true when `target` is a member of this snapshot.
    pub fn contains(&self, target: AoiTarget) -> bool {
        self.members.contains(&target)
    }

    /// Returns true when `target` is a speculative prefetch target.
    pub fn prefetches(&self, target: AoiTarget) -> bool {
        self.prefetched.contains(&target)
    }

    /// Returns the number of members.
    pub fn member_count(&self) -> usize {
        self.members.len()
    }

    /// Returns the number of speculative prefetch targets.
    pub fn prefetch_count(&self) -> usize {
        self.prefetched.len()
    }

    /// Returns true when nothing is interesting.
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Iterates over members in canonical order.
    pub fn members(&self) -> impl Iterator<Item = AoiTarget> + '_ {
        self.members.iter().copied()
    }

    /// Iterates over speculative prefetch targets in canonical order.
    pub fn prefetched(&self) -> impl Iterator<Item = AoiTarget> + '_ {
        self.prefetched.iter().copied()
    }

    /// Returns true when the whole tree is a member.
    pub fn contains_tree(&self, tree: SceneTreeKey) -> bool {
        self.members.contains(&AoiTarget::Tree(tree))
    }

    /// Returns true when any instance of `tree` is a member.
    pub fn contains_instance_of(&self, tree: SceneTreeKey) -> bool {
        any_instance(&self.members, tree)
    }

    /// Returns true when any instance of `tree` is a prefetch target.
    pub fn prefetches_instance_of(&self, tree: SceneTreeKey) -> bool {
        any_instance(&self.prefetched, tree)
    }
}

/// Which interest members entered, left and stayed during one evaluation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AoiChangeSet {
    entered: Vec<AoiTarget>,
    left: Vec<AoiTarget>,
    retained: Vec<AoiTarget>,
    prefetched: Vec<AoiTarget>,
}

impl AoiChangeSet {
    /// Returns the targets that became members, in canonical order.
    pub fn entered(&self) -> &[AoiTarget] {
        &self.entered
    }

    /// Returns the targets that stopped being members, in canonical order.
    pub fn left(&self) -> &[AoiTarget] {
        &self.left
    }

    /// Returns the targets that stayed members, in canonical order.
    pub fn retained(&self) -> &[AoiTarget] {
        &self.retained
    }

    /// Returns the speculative prefetch targets, in canonical order.
    pub fn prefetched(&self) -> &[AoiTarget] {
        &self.prefetched
    }

    /// Returns true when membership did not change.
    pub fn is_empty(&self) -> bool {
        self.entered.is_empty() && self.left.is_empty()
    }
}

/// One pending interest evaluation that has not been committed yet.
///
/// Previewing and committing separately is what keeps the connection
/// fail-closed: budget checks run between the two, and an over-budget evaluation
/// leaves the previous snapshot untouched.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AoiPreview {
    interest: AoiInterest,
    change: AoiChangeSet,
}

impl AoiPreview {
    /// Returns the snapshot this preview would commit.
    pub fn interest(&self) -> &AoiInterest {
        &self.interest
    }

    /// Returns the membership change this preview would commit.
    pub fn change(&self) -> &AoiChangeSet {
        &self.change
    }

    /// Returns the number of members in the previewed snapshot.
    pub fn member_count(&self) -> usize {
        self.interest.member_count()
    }
}

/// Per-connection interest filter with explicit pin/unpin overrides.
///
/// A pin forces a target to stay a member and an unpin forces it out, both
/// regardless of geometry. Overrides are evaluated before geometry and are
/// exclusive: naming one target in both lists is an error instead of a silent
/// precedence rule.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AoiFilter {
    observer: AoiObserver,
    pinned: BTreeSet<AoiTarget>,
    unpinned: BTreeSet<AoiTarget>,
    interest: AoiInterest,
}

impl AoiFilter {
    /// Creates a filter with an empty interest snapshot.
    pub fn new(observer: AoiObserver) -> Self {
        Self {
            observer,
            pinned: BTreeSet::new(),
            unpinned: BTreeSet::new(),
            interest: AoiInterest::new(),
        }
    }

    /// Returns the current observer.
    pub fn observer(&self) -> &AoiObserver {
        &self.observer
    }

    /// Replaces the observer; membership is recomputed on the next preview.
    pub fn set_observer(&mut self, observer: AoiObserver) {
        self.observer = observer;
    }

    /// Returns the last committed interest snapshot.
    pub fn interest(&self) -> &AoiInterest {
        &self.interest
    }

    /// Forces `target` to stay a member.
    ///
    /// # Errors
    ///
    /// Returns [`AoiError::OverrideConflict`] when the target is currently
    /// unpinned.
    pub fn pin(&mut self, target: AoiTarget) -> Result<(), AoiError> {
        if self.unpinned.contains(&target) {
            return Err(AoiError::OverrideConflict(target));
        }
        self.pinned.insert(target);
        Ok(())
    }

    /// Forces `target` out of the interest set.
    ///
    /// # Errors
    ///
    /// Returns [`AoiError::OverrideConflict`] when the target is currently
    /// pinned.
    pub fn unpin(&mut self, target: AoiTarget) -> Result<(), AoiError> {
        if self.pinned.contains(&target) {
            return Err(AoiError::OverrideConflict(target));
        }
        self.unpinned.insert(target);
        Ok(())
    }

    /// Removes any pin or unpin override for `target`.
    ///
    /// Returns true when an override existed.
    pub fn clear_override(&mut self, target: AoiTarget) -> bool {
        let pinned = self.pinned.remove(&target);
        let unpinned = self.unpinned.remove(&target);
        pinned || unpinned
    }

    /// Evaluates the observer against `subjects` without committing anything.
    ///
    /// # Errors
    ///
    /// Returns [`AoiError::DuplicateSubject`] when one target is offered twice.
    pub fn preview(&self, subjects: &[AoiSubject]) -> Result<AoiPreview, AoiError> {
        let mut ordered: BTreeMap<AoiTarget, AabbI64> = BTreeMap::new();
        for subject in subjects {
            if ordered.insert(subject.target(), subject.bounds()).is_some() {
                return Err(AoiError::DuplicateSubject(subject.target()));
            }
        }
        let mut members = BTreeSet::new();
        let mut prefetched = BTreeSet::new();
        for (target, bounds) in &ordered {
            if self.pinned.contains(target) {
                members.insert(*target);
                continue;
            }
            if self.unpinned.contains(target) {
                continue;
            }
            let subject = AoiSubject::new(*target, *bounds);
            if self
                .observer
                .observes(&subject, self.interest.contains(*target))
            {
                members.insert(*target);
            } else if self.observer.prefetches(&subject) {
                prefetched.insert(*target);
            }
        }
        let change = AoiChangeSet {
            entered: members
                .difference(&self.interest.members)
                .copied()
                .collect(),
            left: self
                .interest
                .members
                .difference(&members)
                .copied()
                .collect(),
            retained: members
                .intersection(&self.interest.members)
                .copied()
                .collect(),
            prefetched: prefetched.iter().copied().collect(),
        };
        Ok(AoiPreview {
            interest: AoiInterest {
                members,
                prefetched,
            },
            change,
        })
    }

    /// Commits a preview as the new interest snapshot.
    pub fn commit(&mut self, preview: AoiPreview) {
        self.interest = preview.interest;
    }

    /// Evaluates and commits in one step, returning the membership change.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`AoiFilter::preview`].
    pub fn evaluate(&mut self, subjects: &[AoiSubject]) -> Result<AoiChangeSet, AoiError> {
        let preview = self.preview(subjects)?;
        let change = preview.change.clone();
        self.commit(preview);
        Ok(change)
    }
}

/// Classifies one scene instance against a snapshot and the residency bindings.
///
/// Whole-tree interest wins over per-instance interest, and entity interest is
/// resolved through the authoritative residency bindings so an observer that
/// only names entities still replicates their instances.
pub fn classify_scene_instance(
    interest: &AoiInterest,
    residency: &ResidencyState,
    tree: SceneTreeKey,
    local: LocalInstanceId,
) -> AoiClass {
    if interest.members.contains(&AoiTarget::Tree(tree)) {
        return AoiClass::Interested;
    }
    if interest
        .members
        .contains(&AoiTarget::Instance { tree, local })
    {
        return AoiClass::Interested;
    }
    if interest.prefetched.contains(&AoiTarget::Tree(tree))
        || interest
            .prefetched
            .contains(&AoiTarget::Instance { tree, local })
    {
        return AoiClass::Prefetched;
    }
    let mut class = AoiClass::Outside;
    let Some(tree_state) = residency.tree(tree) else {
        return class;
    };
    for binding in tree_state.bindings() {
        if binding.local != local {
            continue;
        }
        if interest
            .members
            .contains(&AoiTarget::Entity(binding.entity))
        {
            return AoiClass::Interested;
        }
        if interest
            .prefetched
            .contains(&AoiTarget::Entity(binding.entity))
        {
            class = AoiClass::Prefetched;
        }
    }
    class
}

/// Classifies a whole scene tree against a snapshot and residency bindings.
pub fn classify_tree(
    interest: &AoiInterest,
    residency: &ResidencyState,
    tree: SceneTreeKey,
) -> AoiClass {
    if interest.members.contains(&AoiTarget::Tree(tree)) || interest.contains_instance_of(tree) {
        return AoiClass::Interested;
    }
    if interest.prefetched.contains(&AoiTarget::Tree(tree)) || interest.prefetches_instance_of(tree)
    {
        return AoiClass::Prefetched;
    }
    let mut class = AoiClass::Outside;
    if let Some(tree_state) = residency.tree(tree) {
        for binding in tree_state.bindings() {
            if interest
                .members
                .contains(&AoiTarget::Entity(binding.entity))
            {
                return AoiClass::Interested;
            }
            if interest
                .prefetched
                .contains(&AoiTarget::Entity(binding.entity))
            {
                class = AoiClass::Prefetched;
            }
        }
    }
    class
}

/// Returns the AOI subject that governs replication of one scene-tree change.
///
/// A per-instance change (`local` is `Some`) resolves to the instance when the
/// observer names it, then to the whole tree, then to a bound entity. A
/// whole-tree change (`local` is `None`) resolves to the whole tree, then to the
/// smallest instance of that tree, then to the smallest bound entity, which
/// matches the precedence [`classify_tree`] uses to decide the change is
/// interesting at all.
///
/// The whole-tree key is the fallback when no member matches, so the result is
/// always a usable key: callers can look it up in the interest grid without a
/// second error path for "interesting but unnameable".
pub fn replication_subject(
    interest: &AoiInterest,
    residency: &ResidencyState,
    tree: SceneTreeKey,
    local: Option<LocalInstanceId>,
) -> AoiTarget {
    if let Some(local) = local {
        let instance = AoiTarget::Instance { tree, local };
        if interest.members.contains(&instance) {
            return instance;
        }
    }
    if interest.members.contains(&AoiTarget::Tree(tree)) {
        return AoiTarget::Tree(tree);
    }
    if let Some(local) = local {
        if let Some(entity) = bound_entity(residency, tree, Some(local)) {
            return AoiTarget::Entity(entity);
        }
        return AoiTarget::Tree(tree);
    }
    if let Some(local) = smallest_instance_member(interest, tree) {
        return AoiTarget::Instance { tree, local };
    }
    if let Some(entity) = bound_entity(residency, tree, None) {
        return AoiTarget::Entity(entity);
    }
    AoiTarget::Tree(tree)
}

/// Returns the smallest bound entity of `tree`, optionally for one local id.
fn bound_entity(
    residency: &ResidencyState,
    tree: SceneTreeKey,
    local: Option<LocalInstanceId>,
) -> Option<u64> {
    let tree_state = residency.tree(tree)?;
    let mut found: Option<u64> = None;
    for binding in tree_state.bindings() {
        if local.is_some_and(|local| binding.local != local) {
            continue;
        }
        found = Some(match found {
            Some(entity) => entity.min(binding.entity),
            None => binding.entity,
        });
    }
    found
}

/// Returns the smallest instance of `tree` that is a direct interest member.
fn smallest_instance_member(interest: &AoiInterest, tree: SceneTreeKey) -> Option<LocalInstanceId> {
    let mut found: Option<LocalInstanceId> = None;
    for member in interest.members() {
        let AoiTarget::Instance {
            tree: member_tree,
            local,
        } = member
        else {
            continue;
        };
        if member_tree != tree {
            continue;
        }
        found = Some(match found {
            Some(current) => current.min(local),
            None => local,
        });
    }
    found
}

/// Projects a scene tree state onto an interest snapshot.
///
/// Trees whose instances are all outside the snapshot are omitted entirely, and
/// instance state is cloned verbatim for the instances that stay. The returned
/// state carries `version` so the caller can diff it against its published
/// baseline with the normal encoder.
///
/// # Errors
///
/// Returns the same canonicalisation and allocation errors as
/// [`SceneTreeState::new`].
pub fn restrict_scene_state(
    authoritative: &SceneTreeState,
    residency: &ResidencyState,
    interest: &AoiInterest,
    version: SceneTreeVersion,
) -> Result<SceneTreeState, SceneTreeError> {
    let mut trees = Vec::new();
    for entry in authoritative.trees() {
        let mut instances = Vec::new();
        for instance in entry.instances() {
            if classify_scene_instance(interest, residency, entry.key(), instance.local())
                != AoiClass::Outside
            {
                instances.push(instance.clone());
            }
        }
        if instances.is_empty() {
            continue;
        }
        trees.push(SceneTreeEntry::new(entry.key(), instances)?);
    }
    SceneTreeState::new(version, trees)
}

/// Projects a residency state onto an interest snapshot.
///
/// Sector residency is an area-level statement and is replicated unchanged.
/// Trees and bindings are scoped: a tree is kept when the whole tree, one of its
/// instances, or one of its bound entities is interested, and otherwise only the
/// bindings of interested entities (or interested instances) survive.
///
/// # Errors
///
/// Returns the same canonicalisation and allocation errors as
/// [`ResidencyState::new`].
pub fn restrict_residency_state(
    authoritative: &ResidencyState,
    interest: &AoiInterest,
    version: ResidencyVersion,
) -> Result<ResidencyState, ResidencyError> {
    let sectors: Vec<_> = authoritative.sectors().collect();
    let mut trees = Vec::new();
    for entry in authoritative.trees() {
        let whole = interest.contains_tree(entry.key());
        let mut bindings = Vec::new();
        if whole {
            bindings.extend_from_slice(entry.bindings());
        } else {
            for binding in entry.bindings() {
                let entity = AoiTarget::Entity(binding.entity);
                let instance = AoiTarget::Instance {
                    tree: entry.key(),
                    local: binding.local,
                };
                if interest.contains(entity)
                    || interest.contains(instance)
                    || interest.prefetches(entity)
                    || interest.prefetches(instance)
                {
                    bindings.push(*binding);
                }
            }
        }
        let interested_instance = interest.contains_instance_of(entry.key())
            || interest.prefetches_instance_of(entry.key());
        let prefetched_tree = interest.prefetched.contains(&AoiTarget::Tree(entry.key()));
        if !whole && bindings.is_empty() && !interested_instance && !prefetched_tree {
            continue;
        }
        trees.push(ResidentTree::new(
            entry.key(),
            entry.variant().cloned(),
            bindings,
        )?);
    }
    ResidencyState::new(version, sectors, trees)
}

/// Errors produced by interest evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AoiError {
    /// The entry radius is not positive.
    InvalidRadius {
        /// The rejected radius.
        radius: i64,
    },
    /// The hysteresis margin is negative.
    InvalidHysteresis {
        /// The rejected margin.
        margin: i64,
    },
    /// `enter_radius + hysteresis` overflowed an `i64`.
    RadiusOverflow,
    /// A cone tangent ratio was not a positive fraction.
    InvalidTangent {
        /// The rejected numerator.
        numerator: i64,
        /// The rejected denominator.
        denominator: i64,
    },
    /// The cone's forward axis was the zero vector.
    ZeroForwardAxis,
    /// Comparing two tangent ratios overflowed an `i128`.
    RatioOverflow,
    /// The leave tangent was narrower than the enter tangent.
    InvertedConeHysteresis,
    /// The prefetch radius did not exceed the leave radius.
    InvalidPrefetchRadius {
        /// The rejected radius.
        radius: i64,
        /// The observer's leave radius.
        leave_radius: i64,
    },
    /// A target was pinned and unpinned at the same time.
    OverrideConflict(AoiTarget),
    /// The subject list named one target twice.
    DuplicateSubject(AoiTarget),
}

impl AoiError {
    /// Returns a stable machine-readable label.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::InvalidRadius { .. } => "invalid_radius",
            Self::InvalidHysteresis { .. } => "invalid_hysteresis",
            Self::RadiusOverflow => "radius_overflow",
            Self::InvalidTangent { .. } => "invalid_tangent",
            Self::ZeroForwardAxis => "zero_forward_axis",
            Self::RatioOverflow => "ratio_overflow",
            Self::InvertedConeHysteresis => "inverted_cone_hysteresis",
            Self::InvalidPrefetchRadius { .. } => "invalid_prefetch_radius",
            Self::OverrideConflict(_) => "override_conflict",
            Self::DuplicateSubject(_) => "duplicate_subject",
        }
    }
}

/// Returns true when any member of `targets` names an instance of `tree`.
fn any_instance(targets: &BTreeSet<AoiTarget>, tree: SceneTreeKey) -> bool {
    targets.iter().any(|target| match target {
        AoiTarget::Instance { tree: owner, .. } => *owner == tree,
        _ => false,
    })
}

/// Distance from `position` to the nearest point of `bounds`, per axis.
fn axis_gap(value: i64, min: i64, max: i64) -> i128 {
    if value < min {
        i128::from(min) - i128::from(value)
    } else if value > max {
        i128::from(value) - i128::from(max)
    } else {
        0
    }
}

/// Squared distance from `position` to the nearest point of `bounds`.
pub(crate) fn nearest_distance_squared(position: GlobalPos, bounds: AabbI64) -> Option<i128> {
    let dx = axis_gap(position.x, bounds.min.x, bounds.max.x);
    let dy = axis_gap(position.y, bounds.min.y, bounds.max.y);
    let dz = axis_gap(position.z, bounds.min.z, bounds.max.z);
    let squared = dx
        .checked_mul(dx)?
        .checked_add(dy.checked_mul(dy)?)?
        .checked_add(dz.checked_mul(dz)?)?;
    Some(squared)
}

/// Integer midpoint of an inclusive `i64` axis.
fn midpoint(min: i64, max: i64) -> i64 {
    let sum = i128::from(min) + i128::from(max);
    (sum / 2) as i64
}

/// Returns true when the subject bounds are within `radius` of the observer.
fn inside_range(position: GlobalPos, bounds: AabbI64, radius: i64) -> bool {
    let Some(distance) = nearest_distance_squared(position, bounds) else {
        return false;
    };
    let Some(limit) = i128::from(radius).checked_mul(i128::from(radius)) else {
        return false;
    };
    distance <= limit
}

/// Returns true when the subject centre lies inside the cone.
fn inside_cone(position: GlobalPos, bounds: AabbI64, forward: GlobalPos, ratio: AoiRatio) -> bool {
    let cx = midpoint(bounds.min.x, bounds.max.x);
    let cy = midpoint(bounds.min.y, bounds.max.y);
    let cz = midpoint(bounds.min.z, bounds.max.z);
    let dx = i128::from(cx) - i128::from(position.x);
    let dy = i128::from(cy) - i128::from(position.y);
    let dz = i128::from(cz) - i128::from(position.z);
    let Some(dot) = project(dx, dy, dz, forward) else {
        return false;
    };
    if dot <= 0 {
        return false;
    }
    let Some(distance_squared) = square_sum(dx, dy, dz) else {
        return false;
    };
    let Some(axis_squared) = square_sum(
        i128::from(forward.x),
        i128::from(forward.y),
        i128::from(forward.z),
    ) else {
        return false;
    };
    let Some(scaled) = distance_squared.checked_mul(axis_squared) else {
        return false;
    };
    let Some(dot_squared) = dot.checked_mul(dot) else {
        return false;
    };
    let Some(lateral_squared) = scaled.checked_sub(dot_squared) else {
        return false;
    };
    if lateral_squared < 0 {
        return false;
    }
    let numerator = i128::from(ratio.numerator);
    let denominator = i128::from(ratio.denominator);
    let Some(widened) = lateral_squared.checked_mul(denominator) else {
        return false;
    };
    let Some(lhs) = widened.checked_mul(denominator) else {
        return false;
    };
    let Some(squared) = dot.checked_mul(dot) else {
        return false;
    };
    let Some(narrowed) = squared.checked_mul(numerator) else {
        return false;
    };
    let Some(rhs) = narrowed.checked_mul(numerator) else {
        return false;
    };
    lhs <= rhs
}

/// Dot product of an offset and a forward axis.
fn project(dx: i128, dy: i128, dz: i128, forward: GlobalPos) -> Option<i128> {
    dx.checked_mul(i128::from(forward.x))?
        .checked_add(dy.checked_mul(i128::from(forward.y))?)?
        .checked_add(dz.checked_mul(i128::from(forward.z))?)
}

/// Sum of squares of a three-axis vector.
fn square_sum(x: i128, y: i128, z: i128) -> Option<i128> {
    x.checked_mul(x)?
        .checked_add(y.checked_mul(y)?)?
        .checked_add(z.checked_mul(z)?)
}
