//! Distance-banded update rates: the interest grid.
//!
//! [`crate::aoi`] answers *whether* one observer cares about a subject. This
//! module answers *how often* that care is allowed to turn into bytes.
//!
//! An [`InterestGrid`] sorts every offered [`AoiSubject`] into one
//! [`UpdateTier`] ring by its integer squared distance, and each ring carries a
//! [`RateTier`] release policy. A subject is only *eligible* on ticks its ring
//! admits; the byte budget in [`crate::bandwidth`] still decides whether the
//! eligible work actually ships. The two decisions are deliberately orthogonal:
//! this module never looks at bytes, so a budget deferral can neither promote
//! nor demote a ring, and a ring change never re-sends a version that the
//! baseline already advanced past.
//!
//! # Why a miss must not lose state
//!
//! Down-gating is only safe because a miss does not queue anything. The caller
//! collects the work that authoritatively differs this tick, asks
//! [`InterestGrid::preview`] which of those subjects may go out now, and simply
//! drops the rest. Next tick the work is recollected from the authoritative
//! state, so the released frame always carries the *latest* version, never a
//! backlog of stale ones. If a subject changes five times while its ring is
//! closed, exactly one frame goes out and it carries the fifth value.
//!
//! Because nothing accumulates, the only state a ring miss leaves behind is a
//! flag: [`InterestPreview::pending`] names the subjects that have unsent work.
//! [`RateTier::max_silence`] bounds how long that flag may stay up, so a subject
//! can never be starved permanently by an unlucky period/phase choice.
//!
//! # Round protocol
//!
//! [`InterestGrid::preview`] is pure: it computes the next state without
//! touching the grid. [`InterestGrid::commit`] installs it. A caller that errors
//! out between the two leaves the grid exactly as it was, which is how
//! `prism_world_network` keeps its "refusal has zero side effects" rule.

use alloc::collections::{BTreeMap, BTreeSet};

use prism_world_stream::{AabbI64, GlobalPos};

use crate::aoi::{nearest_distance_squared, AoiSubject, AoiTarget};

/// Update-rate band of one AOI subject.
///
/// The declaration order is the distance order: [`UpdateTier::Critical`] is the
/// innermost ring and [`UpdateTier::Ignored`] the outermost. Ring comparisons in
/// [`InterestGridConfig::classify`] rely on it.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum UpdateTier {
    /// Innermost ring: eligible on every tick.
    Critical,
    /// Middle ring: eligible once per `near` period.
    Near,
    /// Outermost ring: eligible once per `far` period.
    Far,
    /// Beyond every ring: never eligible, so its updates never reach the client.
    Ignored,
}

impl UpdateTier {
    /// Every tier, from the closest ring to the farthest.
    pub const ALL: [Self; 4] = [Self::Critical, Self::Near, Self::Far, Self::Ignored];

    /// Returns the ring index, `0` being the closest ring.
    pub const fn rank(self) -> u8 {
        match self {
            Self::Critical => 0,
            Self::Near => 1,
            Self::Far => 2,
            Self::Ignored => 3,
        }
    }

    /// Returns the stable lower-case label used by diagnostics and tests.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Critical => "critical",
            Self::Near => "near",
            Self::Far => "far",
            Self::Ignored => "ignored",
        }
    }

    /// Returns true when this tier replicates at all.
    pub const fn is_replicated(self) -> bool {
        !matches!(self, Self::Ignored)
    }
}

/// One enter/leave radius pair separating two adjacent rings.
///
/// A subject leaves a ring only once it is farther than [`Self::leave`], and
/// enters it once it is closer than or equal to [`Self::enter`]. Keeping
/// `leave > enter` is what stops a subject that sits on the boundary from
/// flipping its update frequency every tick.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TierBoundary {
    enter: i64,
    leave: i64,
}

impl TierBoundary {
    /// Creates one ring boundary whose outward radius is at least its inward one.
    ///
    /// # Errors
    ///
    /// Returns [`InterestError::InvalidTierRadius`] when `enter` is not positive
    /// and [`InterestError::InvertedTierHysteresis`] when `leave < enter`.
    pub const fn new(enter: i64, leave: i64) -> Result<Self, InterestError> {
        if enter <= 0 {
            return Err(InterestError::InvalidTierRadius { radius: enter });
        }
        if leave < enter {
            return Err(InterestError::InvertedTierHysteresis { enter, leave });
        }
        Ok(Self { enter, leave })
    }

    /// Creates a boundary without hysteresis: `leave == enter`.
    ///
    /// # Errors
    ///
    /// Returns [`InterestError::InvalidTierRadius`] when `enter` is not positive.
    pub const fn exact(enter: i64) -> Result<Self, InterestError> {
        Self::new(enter, enter)
    }

    /// Returns the radius a subject must be at or inside to enter the ring.
    pub const fn enter(&self) -> i64 {
        self.enter
    }

    /// Returns the radius a subject may reach before it leaves the ring.
    pub const fn leave(&self) -> i64 {
        self.leave
    }

    /// Returns the hysteresis width, `0` when the boundary has none.
    pub const fn hysteresis(&self) -> i64 {
        self.leave - self.enter
    }

    /// Returns true when `distance_squared` is inside this boundary.
    fn within(&self, distance_squared: i128, inside: bool) -> bool {
        let radius = if inside { self.leave } else { self.enter };
        let Some(limit) = i128::from(radius).checked_mul(i128::from(radius)) else {
            return false;
        };
        distance_squared <= limit
    }
}

/// How often one ring is allowed to release a new version of a subject.
///
/// A release is admitted when the current tick is at least [`Self::period`]
/// ticks past the last release and the tick lands on this ring's phase for the
/// subject. The phase is per subject (see [`stagger_of`]), so subjects inside one
/// ring spread over the ticks of a period instead of bursting together.
///
/// [`Self::max_silence`] is the liveness bound: once a subject has been silent
/// that long, the very next tick with pending work is admitted whatever the
/// phase says. It must be at least [`Self::period`]; setting it equal to the
/// period makes the phase inert and admits strictly every `period` ticks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RateTier {
    period: u32,
    phase: u32,
    max_silence: u32,
}

impl RateTier {
    /// Creates one ring release policy.
    ///
    /// # Errors
    ///
    /// Returns [`InterestError::InvalidPeriod`] when `period` is zero,
    /// [`InterestError::PhaseOutOfRange`] when `phase >= period` and
    /// [`InterestError::InvalidMaxSilence`] when `max_silence < period`.
    pub const fn new(period: u32, phase: u32, max_silence: u32) -> Result<Self, InterestError> {
        if period == 0 {
            return Err(InterestError::InvalidPeriod { period });
        }
        if phase >= period {
            return Err(InterestError::PhaseOutOfRange { period, phase });
        }
        if max_silence < period {
            return Err(InterestError::InvalidMaxSilence {
                period,
                max_silence,
            });
        }
        Ok(Self {
            period,
            phase,
            max_silence,
        })
    }

    /// Creates the every-tick policy used by the innermost ring.
    pub const fn every_tick() -> Self {
        Self {
            period: 1,
            phase: 0,
            max_silence: 1,
        }
    }

    /// Returns the minimum number of ticks between two releases.
    pub const fn period(&self) -> u32 {
        self.period
    }

    /// Returns the tick phase this ring prefers, before per-subject staggering.
    pub const fn phase(&self) -> u32 {
        self.phase
    }

    /// Returns the upper bound on ticks a subject may stay silent.
    pub const fn max_silence(&self) -> u32 {
        self.max_silence
    }

    /// Returns the effective phase of `target` inside this period.
    pub const fn stagger(&self, target: AoiTarget) -> u32 {
        stagger_of(target) % self.period
    }

    /// Returns true when a subject with pending work may release on `now`.
    ///
    /// `last_admitted` is the tick the baseline last advanced for the subject;
    /// `None` means it has never been released and is therefore admitted
    /// immediately. `stagger` is the subject's phase offset inside the period.
    pub fn admits(&self, now: u64, last_admitted: Option<u64>, stagger: u32) -> bool {
        let Some(last) = last_admitted else {
            return true;
        };
        if now <= last {
            return false;
        }
        let elapsed = now - last;
        let period = u64::from(self.period);
        if elapsed < period {
            return false;
        }
        if elapsed >= u64::from(self.max_silence) {
            return true;
        }
        let phase = u64::from(self.phase);
        let offset = u64::from(stagger % self.period);
        (now % period + offset) % period == phase
    }
}

/// The three release policies, one per replicated ring.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TierRates {
    critical: RateTier,
    near: RateTier,
    far: RateTier,
}

impl TierRates {
    /// Creates the rate set, checking that the rings get monotonically rarer.
    ///
    /// # Errors
    ///
    /// Returns [`InterestError::CriticalTierNotImmediate`] unless the critical
    /// ring runs every tick, and [`InterestError::TierRateNotIncreasing`] when
    /// the near period is not longer than the critical one or the far period is
    /// shorter than the near one.
    pub const fn new(
        critical: RateTier,
        near: RateTier,
        far: RateTier,
    ) -> Result<Self, InterestError> {
        if critical.period() != 1 || critical.phase() != 0 {
            return Err(InterestError::CriticalTierNotImmediate {
                period: critical.period(),
                phase: critical.phase(),
            });
        }
        if near.period() <= critical.period() {
            return Err(InterestError::TierRateNotIncreasing {
                tier: UpdateTier::Near,
                period: near.period(),
                previous: critical.period(),
            });
        }
        if far.period() < near.period() {
            return Err(InterestError::TierRateNotIncreasing {
                tier: UpdateTier::Far,
                period: far.period(),
                previous: near.period(),
            });
        }
        Ok(Self {
            critical,
            near,
            far,
        })
    }

    /// Returns the policy of `tier`, or `None` for [`UpdateTier::Ignored`].
    pub const fn for_tier(&self, tier: UpdateTier) -> Option<RateTier> {
        match tier {
            UpdateTier::Critical => Some(self.critical),
            UpdateTier::Near => Some(self.near),
            UpdateTier::Far => Some(self.far),
            UpdateTier::Ignored => None,
        }
    }

    /// Returns the innermost ring policy.
    pub const fn critical(&self) -> RateTier {
        self.critical
    }

    /// Returns the middle ring policy.
    pub const fn near(&self) -> RateTier {
        self.near
    }

    /// Returns the outermost ring policy.
    pub const fn far(&self) -> RateTier {
        self.far
    }
}

/// Ring geometry plus release policy of one observer's interest grid.
///
/// Rings must nest: the critical leave radius may not exceed the near enter
/// radius, and the near leave radius may not exceed the far enter radius. Any
/// gap is deliberate: a subject in the gap between an inner leave radius and the
/// next enter radius keeps whatever ring it already had, which is exactly the
/// hysteresis this pair of radii exists for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InterestGridConfig {
    critical: TierBoundary,
    near: TierBoundary,
    far: TierBoundary,
    rates: TierRates,
}

impl InterestGridConfig {
    /// Creates one observer grid configuration.
    ///
    /// # Errors
    ///
    /// Returns [`InterestError::TierBandsOverlap`] when an inner leave radius
    /// reaches past the next enter radius, leaving a subject two rings to belong
    /// to at once.
    pub const fn new(
        critical: TierBoundary,
        near: TierBoundary,
        far: TierBoundary,
        rates: TierRates,
    ) -> Result<Self, InterestError> {
        if critical.leave() > near.enter() {
            return Err(InterestError::TierBandsOverlap {
                inner: UpdateTier::Critical,
                outer: UpdateTier::Near,
                inner_leave: critical.leave(),
                outer_enter: near.enter(),
            });
        }
        if near.leave() > far.enter() {
            return Err(InterestError::TierBandsOverlap {
                inner: UpdateTier::Near,
                outer: UpdateTier::Far,
                inner_leave: near.leave(),
                outer_enter: far.enter(),
            });
        }
        Ok(Self {
            critical,
            near,
            far,
            rates,
        })
    }

    /// Returns the critical ring boundary.
    pub const fn critical(&self) -> TierBoundary {
        self.critical
    }

    /// Returns the near ring boundary.
    pub const fn near(&self) -> TierBoundary {
        self.near
    }

    /// Returns the far ring boundary.
    pub const fn far(&self) -> TierBoundary {
        self.far
    }

    /// Returns the rate set of this grid.
    pub const fn rates(&self) -> TierRates {
        self.rates
    }

    /// Returns the policy of `tier`, or `None` for [`UpdateTier::Ignored`].
    pub const fn rate(&self, tier: UpdateTier) -> Option<RateTier> {
        self.rates.for_tier(tier)
    }

    /// Returns the largest radius this grid still replicates, `0` when none.
    pub const fn replicate_radius(&self) -> i64 {
        self.far.leave()
    }

    /// Returns the ring `bounds` belongs to when the subject was last in
    /// `previous`.
    ///
    /// The walk goes outward-in so the closest matching ring wins, and each ring
    /// picks its loose leave radius exactly when `previous` was that ring or
    /// closer. A subject that fails the far ring is [`UpdateTier::Ignored`],
    /// including when the distance itself overflows: an unclassifiable subject
    /// is treated as irrelevant rather than silently admitted.
    pub fn classify(
        &self,
        position: GlobalPos,
        bounds: AabbI64,
        previous: UpdateTier,
    ) -> UpdateTier {
        let Some(distance) = nearest_distance_squared(position, bounds) else {
            return UpdateTier::Ignored;
        };
        if !self.far.within(distance, previous <= UpdateTier::Far) {
            return UpdateTier::Ignored;
        }
        if !self.near.within(distance, previous <= UpdateTier::Near) {
            return UpdateTier::Far;
        }
        if !self
            .critical
            .within(distance, previous <= UpdateTier::Critical)
        {
            return UpdateTier::Near;
        }
        UpdateTier::Critical
    }
}

/// Which configured limit a [`InterestGridBounds::validate`] call rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InterestBoundKind {
    /// The number of offered subjects.
    Subjects,
    /// The number of subjects carrying work in one tick.
    Work,
    /// The number of subjects with unsent work.
    Pending,
}

impl InterestBoundKind {
    /// Returns the stable lower-case label used by diagnostics and tests.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Subjects => "subjects",
            Self::Work => "work",
            Self::Pending => "pending",
        }
    }
}

/// Bounded capacities of one interest grid.
///
/// Every counter is checked before the grid mutates, so an oversized tick is
/// refused with the grid untouched.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InterestGridBounds {
    max_subjects: usize,
    max_work: usize,
    max_pending: usize,
}

impl InterestGridBounds {
    /// Default bounds: 4096 subjects, 4096 worked subjects, 512 pending.
    pub const DEFAULT: Self = Self::new(4096, 4096, 512);

    /// Creates one bound set. The values are checked by [`Self::validate`].
    pub const fn new(max_subjects: usize, max_work: usize, max_pending: usize) -> Self {
        Self {
            max_subjects,
            max_work,
            max_pending,
        }
    }

    /// Returns the maximum number of offered subjects.
    pub const fn max_subjects(&self) -> usize {
        self.max_subjects
    }

    /// Returns the maximum number of subjects carrying work in one tick.
    pub const fn max_work(&self) -> usize {
        self.max_work
    }

    /// Returns the maximum number of subjects with unsent work.
    pub const fn max_pending(&self) -> usize {
        self.max_pending
    }

    /// Returns the first configured limit that is not positive.
    pub const fn validate(&self) -> Result<(), InterestError> {
        if self.max_subjects == 0 {
            return Err(InterestError::InvalidBound {
                kind: InterestBoundKind::Subjects,
                requested: 0,
            });
        }
        if self.max_work == 0 {
            return Err(InterestError::InvalidBound {
                kind: InterestBoundKind::Work,
                requested: 0,
            });
        }
        if self.max_pending == 0 {
            return Err(InterestError::InvalidBound {
                kind: InterestBoundKind::Pending,
                requested: 0,
            });
        }
        Ok(())
    }

    /// Returns the bound a requested count violates, if any.
    const fn check(&self, kind: InterestBoundKind, requested: usize) -> Result<(), InterestError> {
        let limit = match kind {
            InterestBoundKind::Subjects => self.max_subjects,
            InterestBoundKind::Work => self.max_work,
            InterestBoundKind::Pending => self.max_pending,
        };
        if requested > limit {
            return Err(InterestError::LimitExceeded {
                kind,
                limit,
                requested,
            });
        }
        Ok(())
    }
}

impl Default for InterestGridBounds {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Committed rate state of one subject.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SubjectRate {
    /// Ring the subject was last classified into.
    tier: UpdateTier,
    /// Tick the baseline last released, `None` before the first release.
    last_admitted: Option<u64>,
    /// True when the subject has work the grid did not release.
    pending: bool,
}

impl SubjectRate {
    /// State of a subject the grid has never seen.
    const UNSEEN: Self = Self {
        tier: UpdateTier::Ignored,
        last_admitted: None,
        pending: false,
    };
}

/// One candidate interest-grid round: ring assignments and release decisions.
///
/// Produced by [`InterestGrid::preview`], installed by [`InterestGrid::commit`].
/// Until the commit the grid itself is unchanged, so a caller may abandon a
/// preview at no cost.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InterestPreview {
    subjects: BTreeMap<AoiTarget, SubjectRate>,
    worked: BTreeSet<AoiTarget>,
    admitted: BTreeSet<AoiTarget>,
}

impl InterestPreview {
    /// Returns true when `target` may release this tick.
    ///
    /// Only subjects carrying work can be admitted, so an idle subject is
    /// `false` even on a tick its ring would allow.
    pub fn is_admitted(&self, target: AoiTarget) -> bool {
        self.admitted.contains(&target)
    }

    /// Returns the admitted targets in canonical order.
    pub fn admitted(&self) -> &BTreeSet<AoiTarget> {
        &self.admitted
    }

    /// Returns the work-carrying targets this round did not release.
    ///
    /// These keep their old `last_admitted`, so the next tick recollects their
    /// work from the authoritative state and releases whatever version is
    /// current then.
    pub fn deferred(&self) -> impl Iterator<Item = AoiTarget> + '_ {
        self.worked.difference(&self.admitted).copied()
    }

    /// Returns the number of subjects with unsent work.
    pub fn pending(&self) -> usize {
        self.subjects.values().filter(|rate| rate.pending).count()
    }

    /// Returns the number of subjects in the grid.
    pub fn subject_count(&self) -> usize {
        self.subjects.len()
    }

    /// Returns the ring of `target`, `None` when the grid does not track it.
    pub fn tier_of(&self, target: AoiTarget) -> Option<UpdateTier> {
        self.subjects.get(&target).map(|rate| rate.tier)
    }

    /// Returns the tick the baseline last released `target`, if ever.
    pub fn last_admitted(&self, target: AoiTarget) -> Option<u64> {
        self.subjects
            .get(&target)
            .and_then(|rate| rate.last_admitted)
    }

    /// Returns true when `target` has work this round.
    pub fn is_worked(&self, target: AoiTarget) -> bool {
        self.worked.contains(&target)
    }

    /// Returns the number of subjects per ring, indexed by [`UpdateTier::rank`].
    pub fn tier_counts(&self) -> [usize; UpdateTier::ALL.len()] {
        let mut counts = [0usize; UpdateTier::ALL.len()];
        for rate in self.subjects.values() {
            let index = usize::from(rate.tier.rank());
            counts[index] = counts[index].saturating_add(1);
        }
        counts
    }
}

/// Per-observer interest grid: ring assignment plus release schedule.
///
/// The grid is observer-local state, so it lives next to one connection's AOI
/// filter rather than inside the shared scene. Its map is a [`BTreeMap`] keyed by
/// [`AoiTarget`], which keeps every observable ordering canonical and therefore
/// makes two runs over the same input byte-identical.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InterestGrid {
    config: InterestGridConfig,
    bounds: InterestGridBounds,
    subjects: BTreeMap<AoiTarget, SubjectRate>,
}

impl InterestGrid {
    /// Creates an empty grid after validating `bounds`.
    ///
    /// # Errors
    ///
    /// Returns [`InterestError::InvalidBound`] for any non-positive bound.
    pub fn new(
        config: InterestGridConfig,
        bounds: InterestGridBounds,
    ) -> Result<Self, InterestError> {
        bounds.validate()?;
        Ok(Self {
            config,
            bounds,
            subjects: BTreeMap::new(),
        })
    }

    /// Returns the grid configuration.
    pub const fn config(&self) -> &InterestGridConfig {
        &self.config
    }

    /// Returns the grid bounds.
    pub const fn bounds(&self) -> &InterestGridBounds {
        &self.bounds
    }

    /// Returns the ring of `target`, `None` when the grid does not track it.
    pub fn tier_of(&self, target: AoiTarget) -> Option<UpdateTier> {
        self.subjects.get(&target).map(|rate| rate.tier)
    }

    /// Returns the tick the baseline last released `target`, if ever.
    pub fn last_admitted(&self, target: AoiTarget) -> Option<u64> {
        self.subjects
            .get(&target)
            .and_then(|rate| rate.last_admitted)
    }

    /// Returns true when `target` has work the grid has not released.
    pub fn is_pending(&self, target: AoiTarget) -> bool {
        self.subjects.get(&target).is_some_and(|rate| rate.pending)
    }

    /// Returns the number of subjects with unsent work.
    pub fn pending(&self) -> usize {
        self.subjects.values().filter(|rate| rate.pending).count()
    }

    /// Iterates over the subjects with unsent work in canonical order.
    pub fn pending_subjects(&self) -> impl Iterator<Item = AoiTarget> + '_ {
        self.subjects
            .iter()
            .filter(|(_, rate)| rate.pending)
            .map(|(target, _)| *target)
    }

    /// Returns the number of tracked subjects.
    pub fn subject_count(&self) -> usize {
        self.subjects.len()
    }

    /// Returns true when the grid tracks nothing.
    pub fn is_empty(&self) -> bool {
        self.subjects.is_empty()
    }

    /// Returns the number of tracked subjects per ring, by [`UpdateTier::rank`].
    pub fn tier_counts(&self) -> [usize; UpdateTier::ALL.len()] {
        let mut counts = [0usize; UpdateTier::ALL.len()];
        for rate in self.subjects.values() {
            let index = usize::from(rate.tier.rank());
            counts[index] = counts[index].saturating_add(1);
        }
        counts
    }

    /// Computes the next round without mutating the grid.
    ///
    /// `subjects` is the full set the observer currently cares about and
    /// `worked` the subset whose authoritative state differs from what the
    /// baseline already sent this tick. Both are reclassified from scratch:
    /// `worked` is not a queue, so the release decision always describes the
    /// state as it is now.
    ///
    /// # Errors
    ///
    /// Returns [`InterestError::LimitExceeded`] when the offered subjects or the
    /// worked set exceed their bounds, [`InterestError::DuplicateSubject`] when
    /// `subjects` names one target twice and [`InterestError::UnclassifiedWork`]
    /// when `worked` names a target that `subjects` omits.
    pub fn preview(
        &self,
        now: u64,
        position: GlobalPos,
        subjects: &[AoiSubject],
        worked: &BTreeSet<AoiTarget>,
    ) -> Result<InterestPreview, InterestError> {
        let map = self.classify_all(position, subjects)?;
        self.release(now, map, worked)
    }

    /// Computes a resynchronisation round: every offered subject is treated as
    /// released at `now`.
    ///
    /// Without this a resync would be followed by an immediate second send on
    /// the next tick, because the newly created baseline would look like it
    /// never released anything.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::preview`] for the subject set.
    pub fn preview_snapshot(
        &self,
        now: u64,
        position: GlobalPos,
        subjects: &[AoiSubject],
    ) -> Result<InterestPreview, InterestError> {
        let mut map = self.classify_all(position, subjects)?;
        let mut admitted = BTreeSet::new();
        for (target, rate) in &mut map {
            *rate = SubjectRate {
                tier: rate.tier,
                last_admitted: Some(now),
                pending: false,
            };
            admitted.insert(*target);
        }
        Ok(InterestPreview {
            subjects: map,
            worked: admitted.clone(),
            admitted,
        })
    }

    /// Installs one preview.
    ///
    /// The committed map is the preview's offered set, so a subject that left
    /// the observer's interest is dropped here and returns fresh (unclassified,
    /// never released) if it ever comes back. That also bounds the map by
    /// [`InterestGridBounds::max_subjects`] instead of letting it grow with
    /// history.
    pub fn commit(&mut self, preview: InterestPreview) {
        self.subjects = preview.subjects;
    }

    /// Classifies every offered subject, pruning nothing yet.
    fn classify_all(
        &self,
        position: GlobalPos,
        subjects: &[AoiSubject],
    ) -> Result<BTreeMap<AoiTarget, SubjectRate>, InterestError> {
        self.bounds
            .check(InterestBoundKind::Subjects, subjects.len())?;
        let mut map = BTreeMap::new();
        for subject in subjects {
            let target = subject.target();
            if map.contains_key(&target) {
                return Err(InterestError::DuplicateSubject(target));
            }
            let previous = self
                .subjects
                .get(&target)
                .copied()
                .unwrap_or(SubjectRate::UNSEEN);
            let tier = self
                .config
                .classify(position, subject.bounds(), previous.tier);
            // `pending` is derived by the release pass below, never carried
            // over: a round without work must clear it, otherwise a subject
            // that stopped changing would stay flagged forever.
            map.insert(
                target,
                SubjectRate {
                    tier,
                    last_admitted: previous.last_admitted,
                    pending: false,
                },
            );
        }
        Ok(map)
    }

    /// Applies the release policy to a classified map.
    fn release(
        &self,
        now: u64,
        mut map: BTreeMap<AoiTarget, SubjectRate>,
        worked: &BTreeSet<AoiTarget>,
    ) -> Result<InterestPreview, InterestError> {
        self.bounds.check(InterestBoundKind::Work, worked.len())?;
        let mut admitted = BTreeSet::new();
        for target in worked {
            let Some(rate) = map.get_mut(target) else {
                return Err(InterestError::UnclassifiedWork(*target));
            };
            let release = match self.config.rate(rate.tier) {
                Some(policy) => policy.admits(now, rate.last_admitted, stagger_of(*target)),
                None => false,
            };
            if release {
                rate.last_admitted = Some(now);
                rate.pending = false;
                admitted.insert(*target);
            } else {
                rate.pending = true;
            }
        }
        let pending = map.values().filter(|rate| rate.pending).count();
        self.bounds.check(InterestBoundKind::Pending, pending)?;
        Ok(InterestPreview {
            subjects: map,
            worked: worked.iter().copied().collect(),
            admitted,
        })
    }
}

/// Deterministic per-subject phase offset inside a ring period.
///
/// Derived from the target identity alone with the SplitMix64 finaliser, so the
/// same subject lands on the same phase on every platform and every run, and the
/// spread of work inside one ring does not depend on iteration order. Universe
/// entity ids are already near-sequential, so the finaliser's avalanche step
/// matters: without it every subject would share a phase.
pub const fn stagger_of(target: AoiTarget) -> u32 {
    let (seed, salt) = match target {
        AoiTarget::Entity(entity) => (entity, 0x9e37_79b9_7f4a_7c15_u64),
        AoiTarget::Tree(tree) => (
            fold_template(tree.template.0) ^ tree.id.rotate_left(17),
            0xc2b2_ae3d_27d4_eb4f_u64,
        ),
        AoiTarget::Instance { tree, local } => (
            fold_template(tree.template.0) ^ tree.id.rotate_left(17) ^ local.0.rotate_left(41),
            0x1656_67b1_9e37_79f9_u64,
        ),
    };
    let mut mixed = seed ^ salt;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^= mixed >> 31;
    (mixed >> 32) as u32
}

/// Folds the 128-bit template id into 64 bits, high half mixed with the low.
const fn fold_template(template: u128) -> u64 {
    (template as u64) ^ ((template >> 64) as u64).rotate_left(29)
}

/// Rejection reasons of the interest grid.
///
/// Every variant carries the rejected values so a log line or test message can
/// name the exact configuration that failed. Each concern gets its own variant
/// instead of one merged "invalid configuration" error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InterestError {
    /// A ring boundary radius was not positive.
    InvalidTierRadius {
        /// The rejected radius.
        radius: i64,
    },
    /// A ring boundary left radius was smaller than its enter radius.
    InvertedTierHysteresis {
        /// The enter radius.
        enter: i64,
        /// The leave radius, smaller than `enter`.
        leave: i64,
    },
    /// Two adjacent rings overlapped, so one subject could match both.
    TierBandsOverlap {
        /// The inner ring.
        inner: UpdateTier,
        /// The outer ring.
        outer: UpdateTier,
        /// The inner ring's leave radius.
        inner_leave: i64,
        /// The outer ring's enter radius, smaller than `inner_leave`.
        outer_enter: i64,
    },
    /// A release period was zero.
    InvalidPeriod {
        /// The rejected period.
        period: u32,
    },
    /// A release phase was not smaller than its period.
    PhaseOutOfRange {
        /// The period.
        period: u32,
        /// The rejected phase.
        phase: u32,
    },
    /// The maximum silence was shorter than the release period.
    InvalidMaxSilence {
        /// The period.
        period: u32,
        /// The rejected maximum silence.
        max_silence: u32,
    },
    /// The critical ring was not configured to run every tick.
    CriticalTierNotImmediate {
        /// The critical period.
        period: u32,
        /// The critical phase.
        phase: u32,
    },
    /// Ring periods did not grow strictly monotonically with distance.
    TierRateNotIncreasing {
        /// The ring whose period was too short.
        tier: UpdateTier,
        /// The rejected period.
        period: u32,
        /// The period of the closer ring.
        previous: u32,
    },
    /// A configured bound was not positive.
    InvalidBound {
        /// The rejected bound.
        kind: InterestBoundKind,
        /// The rejected value.
        requested: usize,
    },
    /// A requested count exceeded its configured bound.
    LimitExceeded {
        /// The exceeded bound.
        kind: InterestBoundKind,
        /// The configured limit.
        limit: usize,
        /// The requested count.
        requested: usize,
    },
    /// The same target was offered twice in one round.
    DuplicateSubject(AoiTarget),
    /// A worked target was absent from the offered subject set.
    UnclassifiedWork(AoiTarget),
}

impl InterestError {
    /// Returns the stable lower-case label of this variant.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::InvalidTierRadius { .. } => "invalid-tier-radius",
            Self::InvertedTierHysteresis { .. } => "inverted-tier-hysteresis",
            Self::TierBandsOverlap { .. } => "tier-bands-overlap",
            Self::InvalidPeriod { .. } => "invalid-period",
            Self::PhaseOutOfRange { .. } => "phase-out-of-range",
            Self::InvalidMaxSilence { .. } => "invalid-max-silence",
            Self::CriticalTierNotImmediate { .. } => "critical-tier-not-immediate",
            Self::TierRateNotIncreasing { .. } => "tier-rate-not-increasing",
            Self::InvalidBound { .. } => "invalid-bound",
            Self::LimitExceeded { .. } => "limit-exceeded",
            Self::DuplicateSubject(_) => "duplicate-subject",
            Self::UnclassifiedWork(_) => "unclassified-work",
        }
    }
}

impl core::fmt::Display for InterestError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[cfg(test)]
#[path = "../text/unit/interest_grid_tests.rs"]
mod interest_grid_tests;
