//! Executable evidence for distance-banded update rates (the interest grid).
//!
//! Every tier case drives the production planner ([`ConnectionReplication::plan`]):
//! a real [`SceneTreeState`] is mutated, the AOI projection runs, the interest
//! grid decides which subjects are eligible, and the byte budget decides which
//! eligible ops ship. The frames are then decoded with the shipped encoder, so
//! the evidence covers the exact bytes a remote client would receive.
//!
//! The load-bearing cases are:
//!
//! * `far_tier_merges_five_changes_into_one_latest_frame` — the core difficulty
//!   of the slice: a rate-limited subject must ship the *newest* value once, not
//!   a backlog of five.
//! * `far_tier_silence_is_bounded_by_max_silence` — a far subject that keeps
//!   changing can never be starved permanently.
//! * `tier_change_never_resends_a_version` — crossing rings neither duplicates a
//!   version nor re-sends an old one.
//! * `budget_deferral_does_not_change_tier` — the grid and the byte budget never
//!   account for the same op twice.
//! * `grid_limits_fail_closed` — an oversized round leaves the connection
//!   byte-identical.

use alloc::vec;
use alloc::vec::Vec;

use prism_world_persist::{EntityBinding, LocalInstanceId, PersistentId, SceneTreeKey, TemplateId};
use prism_world_stream::{AabbI64, GlobalPos, SectorId};

use super::*;
use crate::{
    AoiError, AoiObserver, AoiSubject, AoiTarget, ConnectionReplication, InstanceState,
    InstanceVariantState, OverrideDelta, ReplicationBudget, ReplicationError, ResidencyError,
    ResidencyState, ResidencyVersion, ResidentTree, SceneTreeEntry, SceneTreeError, SceneTreeState,
    SceneTreeVersion,
};

/// Failure marker for the `Result`-based test style used by this crate. Debug is
/// written out by hand so every payload stays reachable in assertion messages.
enum TestFailure {
    /// Interest evaluation failed.
    Aoi(AoiError),
    /// Replication planning failed when it was expected to succeed.
    Replication(ReplicationError),
    /// Grid configuration or classification failed.
    Interest(InterestError),
    /// The scene tree encoder rejected a state or delta.
    Scene(SceneTreeError),
    /// The residency encoder rejected a state.
    Residency(ResidencyError),
    /// A fixture helper was misused; the string names the broken assumption.
    Fixture(&'static str),
}

impl core::fmt::Debug for TestFailure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Aoi(error) => write!(formatter, "aoi error: {error:?}"),
            Self::Replication(error) => write!(formatter, "replication error: {error:?}"),
            Self::Interest(error) => write!(formatter, "interest error: {error:?}"),
            Self::Scene(error) => write!(formatter, "scene error: {error:?}"),
            Self::Residency(error) => write!(formatter, "residency error: {error:?}"),
            Self::Fixture(reason) => write!(formatter, "fixture: {reason}"),
        }
    }
}

impl From<AoiError> for TestFailure {
    fn from(value: AoiError) -> Self {
        Self::Aoi(value)
    }
}

impl From<ReplicationError> for TestFailure {
    fn from(value: ReplicationError) -> Self {
        Self::Replication(value)
    }
}

impl From<InterestError> for TestFailure {
    fn from(value: InterestError) -> Self {
        Self::Interest(value)
    }
}

impl From<SceneTreeError> for TestFailure {
    fn from(value: SceneTreeError) -> Self {
        Self::Scene(value)
    }
}

impl From<ResidencyError> for TestFailure {
    fn from(value: ResidencyError) -> Self {
        Self::Residency(value)
    }
}

const TEMPLATE: TemplateId = TemplateId(11);

/// Observer reach: members stay up to 500 away and leave at 520.
const OBSERVER_ENTER: i64 = 500;

/// Observer hysteresis, matching the style of [`crate::aoi`].
const OBSERVER_HYSTERESIS: i64 = 20;

/// Critical ring: enter at 60, leave at 80.
const CRITICAL: (i64, i64) = (60, 80);

/// Near ring: enter at 200, leave at 240.
const NEAR: (i64, i64) = (200, 240);

/// Far ring: enter at 400, leave at 470.
const FAR: (i64, i64) = (400, 470);

/// Near ring period, in ticks.
const NEAR_PERIOD: u32 = 4;

/// Upper bound on ticks a near subject may stay silent.
const NEAR_SILENCE: u32 = 8;

/// Far ring period, in ticks.
const FAR_PERIOD: u32 = 8;

/// Upper bound on ticks a far subject may stay silent.
const FAR_SILENCE: u32 = 16;

fn sector() -> SectorId {
    SectorId::new(0, 0, 0, 0)
}

fn tree(id: u64) -> SceneTreeKey {
    SceneTreeKey::new(TEMPLATE, id)
}

fn point(x: i64) -> GlobalPos {
    GlobalPos::new(x, 0, 0)
}

/// Bounds of a ten-unit-wide subject centred on `x`.
fn bounds_at(x: i64) -> Result<AabbI64, TestFailure> {
    AabbI64::new(point(x - 5), point(x + 5)).ok_or(TestFailure::Fixture("bounds must be ordered"))
}

fn observer() -> Result<AoiObserver, TestFailure> {
    Ok(AoiObserver::new(
        point(0),
        OBSERVER_ENTER,
        OBSERVER_HYSTERESIS,
    )?)
}

/// The grid used by every replication case: 60/80, 200/240, 400/470.
fn grid_config() -> Result<InterestGridConfig, TestFailure> {
    let rates = TierRates::new(
        RateTier::every_tick(),
        RateTier::new(NEAR_PERIOD, 0, NEAR_SILENCE)?,
        RateTier::new(FAR_PERIOD, 0, FAR_SILENCE)?,
    )?;
    Ok(InterestGridConfig::new(
        TierBoundary::new(CRITICAL.0, CRITICAL.1)?,
        TierBoundary::new(NEAR.0, NEAR.1)?,
        TierBoundary::new(FAR.0, FAR.1)?,
        rates,
    )?)
}

fn grid() -> Result<InterestGrid, TestFailure> {
    Ok(InterestGrid::new(
        grid_config()?,
        InterestGridBounds::DEFAULT,
    )?)
}

fn subject_at(entity: u64, x: i64) -> Result<AoiSubject, TestFailure> {
    Ok(AoiSubject::new(AoiTarget::Entity(entity), bounds_at(x)?))
}

fn instance_versioned(local: u64, persistent: u128) -> Result<InstanceState, TestFailure> {
    let variant = InstanceVariantState::new(Some(PersistentId(persistent)), 0)?;
    Ok(InstanceState::new(
        LocalInstanceId(local),
        OverrideDelta::empty(),
        variant,
    )?)
}

fn scene(
    version: u64,
    trees: Vec<(SceneTreeKey, Vec<InstanceState>)>,
) -> Result<SceneTreeState, TestFailure> {
    let mut entries = Vec::new();
    for (key, instances) in trees {
        entries.push(SceneTreeEntry::new(key, instances)?);
    }
    Ok(SceneTreeState::new(SceneTreeVersion(version), entries)?)
}

fn residency(
    version: u64,
    trees: Vec<(SceneTreeKey, Vec<EntityBinding>)>,
) -> Result<ResidencyState, TestFailure> {
    let mut residents = Vec::new();
    for (key, bindings) in trees {
        residents.push(ResidentTree::new(key, None, bindings)?);
    }
    Ok(ResidencyState::new(
        ResidencyVersion(version),
        vec![sector()],
        residents,
    )?)
}

fn binding(entity: u64, local: u64) -> EntityBinding {
    EntityBinding::new(entity, LocalInstanceId(local))
}

/// One planned tick, reduced to what the evidence needs.
#[derive(Debug, Eq, PartialEq)]
struct Round {
    /// Replication generation of this tick.
    tick: u64,
    /// Number of encoded frames.
    frames: usize,
    /// Bytes charged against the tick budget.
    bytes: usize,
    /// Ops the interest grid held back.
    rate_limited: usize,
    /// Variant ids carried by this tick, in delta order.
    versions: Vec<u128>,
}

/// Every round of one scenario.
#[derive(Debug, Eq, PartialEq)]
struct Trace {
    /// The rounds, in tick order.
    rounds: Vec<Round>,
}

impl Trace {
    /// Returns the ticks that shipped at least one frame.
    fn sent_ticks(&self) -> Vec<u64> {
        self.rounds
            .iter()
            .filter(|round| round.frames > 0)
            .map(|round| round.tick)
            .collect()
    }

    /// Returns every variant id that reached the wire, in send order.
    fn sent_versions(&self) -> Vec<u128> {
        self.rounds
            .iter()
            .flat_map(|round| round.versions.iter().copied())
            .collect()
    }

    /// Returns the total bytes shipped by this scenario.
    fn bytes(&self) -> usize {
        self.rounds.iter().map(|round| round.bytes).sum()
    }

    /// Returns the total bytes an un-gated connection would have shipped.
    fn ungated_bytes(&self) -> usize {
        self.rounds
            .iter()
            .filter(|round| !round.versions.is_empty())
            .map(|round| round.bytes)
            .sum()
    }

    /// Returns the total number of rate-limited ops.
    fn rate_limited(&self) -> usize {
        self.rounds.iter().map(|round| round.rate_limited).sum()
    }
}

/// Extracts the variant ids an encoded delta carries.
fn sent_versions(plan: &crate::AoiPlan) -> Vec<u128> {
    plan.scene_tree()
        .map(|delta| {
            delta
                .variant_updates()
                .iter()
                .filter_map(|update| update.variant().persistent().map(|id| id.0))
                .collect()
        })
        .unwrap_or_default()
}

/// Runs one subject that changes variant identity on the given ticks.
///
/// The subject sits at `x`, which fixes its ring. Tick 1 is a resynchronisation,
/// tick `2 + i` applies `changes[i]`, and every later tick replays the last
/// change so the world is static while any pending release comes due.
fn run_variant_scenario(
    grid_state: Option<InterestGrid>,
    x: i64,
    changes: &[u128],
    total_ticks: u64,
) -> Result<Trace, TestFailure> {
    let budget = ReplicationBudget::DEFAULT;
    let subjects = [subject_at(900, x)?];
    let residency_state = residency(1, vec![(tree(1), vec![binding(900, 7)])])?;
    let mut connection = ConnectionReplication::new(observer()?);
    if let Some(grid_state) = grid_state {
        connection.set_interest_grid(grid_state);
    }
    connection.resync(
        &budget,
        1,
        &scene(1, vec![(tree(1), vec![instance_versioned(7, 1000)?])])?,
        &residency_state,
        &subjects,
    )?;

    let mut rounds = Vec::new();
    for tick in 2..=total_ticks {
        let index =
            usize::try_from(tick - 2).map_err(|_| TestFailure::Fixture("tick must fit usize"))?;
        let version = changes
            .get(index)
            .copied()
            .or_else(|| changes.last().copied())
            .ok_or(TestFailure::Fixture("scenario needs one change"))?;
        let scene_state = scene(tick, vec![(tree(1), vec![instance_versioned(7, version)?])])?;
        let plan = connection
            .plan(&budget, tick, &scene_state, &residency_state, &subjects)?
            .plan()
            .cloned()
            .ok_or(TestFailure::Fixture("expected a plan"))?;
        rounds.push(Round {
            tick,
            frames: plan.frames().count(),
            bytes: plan.stats().bytes_used(),
            rate_limited: plan.stats().rate_limited_ops(),
            versions: sent_versions(&plan),
        });
    }
    Ok(Trace { rounds })
}

// ---------------------------------------------------------------- validation --

#[test]
fn tier_boundary_rejects_inverted_and_non_positive_radii() -> Result<(), TestFailure> {
    assert_eq!(
        TierBoundary::new(80, 60),
        Err(InterestError::InvertedTierHysteresis {
            enter: 80,
            leave: 60
        })
    );
    assert_eq!(
        TierBoundary::new(0, 10),
        Err(InterestError::InvalidTierRadius { radius: 0 })
    );
    assert_eq!(
        TierBoundary::new(-5, 10),
        Err(InterestError::InvalidTierRadius { radius: -5 })
    );
    let boundary = TierBoundary::new(60, 80)?;
    assert_eq!(boundary.enter(), 60);
    assert_eq!(boundary.leave(), 80);
    assert_eq!(boundary.hysteresis(), 20);
    assert_eq!(TierBoundary::exact(60)?.hysteresis(), 0);
    assert_eq!(
        InterestError::InvertedTierHysteresis {
            enter: 80,
            leave: 60
        }
        .as_str(),
        "inverted-tier-hysteresis"
    );
    Ok(())
}

#[test]
fn rate_tier_rejects_invalid_configurations() -> Result<(), TestFailure> {
    assert_eq!(
        RateTier::new(0, 0, 0),
        Err(InterestError::InvalidPeriod { period: 0 })
    );
    assert_eq!(
        RateTier::new(4, 4, 8),
        Err(InterestError::PhaseOutOfRange {
            period: 4,
            phase: 4
        })
    );
    assert_eq!(
        RateTier::new(4, 0, 3),
        Err(InterestError::InvalidMaxSilence {
            period: 4,
            max_silence: 3
        })
    );
    // The critical ring must be immediate; a slow inner ring would hide the
    // closest subjects behind the far ring's own rate.
    assert_eq!(
        TierRates::new(
            RateTier::new(2, 0, 2)?,
            RateTier::new(4, 0, 8)?,
            RateTier::new(8, 0, 16)?
        ),
        Err(InterestError::CriticalTierNotImmediate {
            period: 2,
            phase: 0
        })
    );
    // Periods must grow with distance, otherwise a farther ring would be
    // refreshed more often than a closer one.
    assert_eq!(
        TierRates::new(
            RateTier::every_tick(),
            RateTier::new(8, 0, 16)?,
            RateTier::new(4, 0, 8)?
        ),
        Err(InterestError::TierRateNotIncreasing {
            tier: UpdateTier::Far,
            period: 4,
            previous: 8
        })
    );
    let rates = TierRates::new(
        RateTier::every_tick(),
        RateTier::new(NEAR_PERIOD, 0, NEAR_SILENCE)?,
        RateTier::new(FAR_PERIOD, 0, FAR_SILENCE)?,
    )?;
    assert_eq!(rates.critical().period(), 1);
    assert_eq!(rates.near().period(), NEAR_PERIOD);
    assert_eq!(rates.far().period(), FAR_PERIOD);
    assert_eq!(rates.for_tier(UpdateTier::Ignored), None);
    Ok(())
}

#[test]
fn config_rejects_overlapping_bands() -> Result<(), TestFailure> {
    let rates = TierRates::new(
        RateTier::every_tick(),
        RateTier::new(NEAR_PERIOD, 0, NEAR_SILENCE)?,
        RateTier::new(FAR_PERIOD, 0, FAR_SILENCE)?,
    )?;
    assert_eq!(
        InterestGridConfig::new(
            TierBoundary::new(60, 90)?,
            TierBoundary::new(80, 240)?,
            TierBoundary::new(400, 470)?,
            rates
        ),
        Err(InterestError::TierBandsOverlap {
            inner: UpdateTier::Critical,
            outer: UpdateTier::Near,
            inner_leave: 90,
            outer_enter: 80
        })
    );
    // Touching bands are legal: the inner leave radius may equal the outer
    // enter radius, which keeps every distance covered exactly once.
    let touching = InterestGridConfig::new(
        TierBoundary::new(60, 200)?,
        TierBoundary::new(200, 400)?,
        TierBoundary::new(400, 470)?,
        rates,
    )?;
    assert_eq!(touching.replicate_radius(), 470);
    assert_eq!(touching.rate(UpdateTier::Ignored), None);
    Ok(())
}

#[test]
fn bounds_reject_zero_and_oversized_rounds() -> Result<(), TestFailure> {
    assert_eq!(
        InterestGridBounds::new(0, 1, 1).validate(),
        Err(InterestError::InvalidBound {
            kind: InterestBoundKind::Subjects,
            requested: 0
        })
    );
    assert_eq!(InterestGridBounds::new(1, 1, 1).validate(), Ok(()));
    assert_eq!(
        InterestGridBounds::DEFAULT.max_pending(),
        512,
        "default pending bound is the documented value"
    );
    Ok(())
}

// ------------------------------------------------------------- classification --

#[test]
fn classify_walks_outward_in_and_reports_ignored() -> Result<(), TestFailure> {
    let config = grid_config()?;
    let cases = [
        // distance 5: inside the critical enter radius
        (10, UpdateTier::Critical),
        // distance 55: inside the critical enter radius
        (60, UpdateTier::Critical),
        // distance 95: past critical leave 80, inside near enter 200
        (100, UpdateTier::Near),
        // distance 295: past near leave 240, inside far enter 400
        (300, UpdateTier::Far),
        // distance 475: past far leave 470
        (480, UpdateTier::Ignored),
    ];
    for (x, expected) in cases {
        let tier = config.classify(point(0), bounds_at(x)?, UpdateTier::Ignored);
        assert_eq!(tier, expected, "fresh subject at {x}");
    }
    Ok(())
}

#[test]
fn classify_hysteresis_keeps_a_boundary_subject_in_its_ring() -> Result<(), TestFailure> {
    let config = grid_config()?;
    // distance 230 sits between the near enter radius (200) and its leave
    // radius (240): a fresh subject is Far, a subject already in Near stays.
    assert_eq!(
        config.classify(point(0), bounds_at(235)?, UpdateTier::Ignored),
        UpdateTier::Far
    );
    assert_eq!(
        config.classify(point(0), bounds_at(235)?, UpdateTier::Near),
        UpdateTier::Near
    );
    // distance 245 is past the leave radius, so even a Near subject demotes.
    assert_eq!(
        config.classify(point(0), bounds_at(250)?, UpdateTier::Near),
        UpdateTier::Far
    );
    // distance 80 is exactly the critical leave radius: a subject already in
    // Critical keeps its every-tick rate, a fresh one is already Near.
    assert_eq!(
        config.classify(point(0), bounds_at(85)?, UpdateTier::Ignored),
        UpdateTier::Near
    );
    assert_eq!(
        config.classify(point(0), bounds_at(85)?, UpdateTier::Critical),
        UpdateTier::Critical
    );
    // distance 85 is past the leave radius, so even a Critical subject demotes.
    assert_eq!(
        config.classify(point(0), bounds_at(90)?, UpdateTier::Critical),
        UpdateTier::Near
    );
    Ok(())
}

#[test]
fn rate_tier_admits_periodically_and_never_twice_on_one_tick() -> Result<(), TestFailure> {
    let near = RateTier::new(NEAR_PERIOD, 0, NEAR_SILENCE)?;
    // Never released: admitted at once, whatever the phase.
    assert!(near.admits(7, None, 3));
    // Released this very tick: refused, so one tick cannot ship twice.
    assert!(!near.admits(7, Some(7), 0));
    // Released in the future (clock regression): refused, never panic.
    assert!(!near.admits(3, Some(7), 0));
    // Inside the period: refused.
    assert!(!near.admits(9, Some(7), 0));
    // Period elapsed, but the phase of this tick is not the subject's slot:
    // refused while the silence bound is still far away.
    assert!(!near.admits(11, Some(7), 0));
    assert!(!near.admits(12, Some(7), 1));
    // Period elapsed and the phase matches (stagger fills the slot): admitted.
    assert!(near.admits(11, Some(7), 1));
    assert!(near.admits(12, Some(7), 0));
    assert!(near.admits(13, Some(7), 3));
    // Silence reached the bound: admitted even though the phase misses.
    assert!(near.admits(15, Some(7), 0));
    assert_eq!(
        near.stagger(AoiTarget::Entity(1)),
        stagger_of(AoiTarget::Entity(1)) % 4
    );
    Ok(())
}

#[test]
fn stagger_is_stable_and_spread_across_subjects() {
    // Stable: the same identity always lands on the same phase.
    assert_eq!(
        stagger_of(AoiTarget::Entity(42)),
        stagger_of(AoiTarget::Entity(42))
    );
    // Distinct identities do not collapse onto one phase; the avalanche step is
    // what keeps near-sequential entity ids apart.
    assert_ne!(
        stagger_of(AoiTarget::Entity(1)),
        stagger_of(AoiTarget::Entity(2))
    );
    let phases: alloc::collections::BTreeSet<u32> = (0..16)
        .map(|entity| stagger_of(AoiTarget::Entity(entity)) % FAR_PERIOD)
        .collect();
    assert!(
        phases.len() >= 4,
        "expected a spread over far phases, got {phases:?}"
    );
    // Tree and instance identities are mixed too, not aliased onto entities.
    assert_ne!(
        stagger_of(AoiTarget::Tree(tree(1))),
        stagger_of(AoiTarget::Instance {
            tree: tree(1),
            local: LocalInstanceId(0)
        })
    );
}

// ------------------------------------------------------------- the grid API --

#[test]
fn preview_is_pure_and_commit_installs_it() -> Result<(), TestFailure> {
    let mut grid_state = grid()?;
    let subjects = [subject_at(900, 300)?];
    let mut worked = alloc::collections::BTreeSet::new();
    worked.insert(AoiTarget::Entity(900));

    let preview = grid_state.preview(2, point(0), &subjects, &worked)?;
    assert_eq!(
        preview.tier_of(AoiTarget::Entity(900)),
        Some(UpdateTier::Far)
    );
    assert!(preview.is_admitted(AoiTarget::Entity(900)));
    assert_eq!(preview.pending(), 0);
    // Nothing is installed yet.
    assert_eq!(grid_state.tier_of(AoiTarget::Entity(900)), None);
    assert!(grid_state.is_empty());

    grid_state.commit(preview);
    assert_eq!(
        grid_state.tier_of(AoiTarget::Entity(900)),
        Some(UpdateTier::Far)
    );
    assert_eq!(grid_state.last_admitted(AoiTarget::Entity(900)), Some(2));

    // The same tick again is refused: one tick ships at most once.
    let preview = grid_state.preview(2, point(0), &subjects, &worked)?;
    assert!(!preview.is_admitted(AoiTarget::Entity(900)));
    assert_eq!(preview.pending(), 1);
    assert!(preview.is_worked(AoiTarget::Entity(900)));
    assert_eq!(
        preview.deferred().collect::<Vec<_>>(),
        vec![AoiTarget::Entity(900)]
    );
    grid_state.commit(preview);
    assert!(grid_state.is_pending(AoiTarget::Entity(900)));
    assert_eq!(grid_state.last_admitted(AoiTarget::Entity(900)), Some(2));

    // A tick without work clears the pending flag: it describes the current
    // state, it is not a queue.
    let idle = alloc::collections::BTreeSet::new();
    let preview = grid_state.preview(3, point(0), &subjects, &idle)?;
    assert_eq!(preview.pending(), 0);
    grid_state.commit(preview);
    assert!(!grid_state.is_pending(AoiTarget::Entity(900)));
    Ok(())
}

#[test]
fn preview_rejects_work_for_an_unoffered_subject() -> Result<(), TestFailure> {
    let grid_state = grid()?;
    let subjects = [subject_at(900, 10)?];
    let mut worked = alloc::collections::BTreeSet::new();
    worked.insert(AoiTarget::Entity(901));
    assert_eq!(
        grid_state.preview(2, point(0), &subjects, &worked),
        Err(InterestError::UnclassifiedWork(AoiTarget::Entity(901)))
    );
    let duplicate = [subject_at(900, 10)?, subject_at(900, 20)?];
    assert_eq!(
        grid_state.preview(2, point(0), &duplicate, &worked),
        Err(InterestError::DuplicateSubject(AoiTarget::Entity(900)))
    );
    Ok(())
}

#[test]
fn commit_drops_subjects_that_are_no_longer_offered() -> Result<(), TestFailure> {
    let mut grid_state = grid()?;
    let both = [subject_at(900, 10)?, subject_at(901, 20)?];
    let preview = grid_state.preview_snapshot(2, point(0), &both)?;
    assert_eq!(preview.subject_count(), 2);
    assert_eq!(preview.tier_counts(), [2, 0, 0, 0]);
    grid_state.commit(preview);
    assert_eq!(grid_state.subject_count(), 2);

    // Offering one subject drops the other, so the map is bounded by the
    // offered set instead of growing with history.
    let one = [subject_at(900, 10)?];
    let preview = grid_state.preview_snapshot(3, point(0), &one)?;
    grid_state.commit(preview);
    assert_eq!(grid_state.subject_count(), 1);
    assert_eq!(grid_state.tier_of(AoiTarget::Entity(901)), None);
    assert_eq!(grid_state.tier_counts(), [1, 0, 0, 0]);
    Ok(())
}

// ------------------------------------------------------- replication evidence --

#[test]
fn far_tier_merges_five_changes_into_one_latest_frame() -> Result<(), TestFailure> {
    // The subject sits at distance 295, so its ring opens once per eight ticks
    // and never later than sixteen.
    let changes = [2_u128, 3, 4, 5, 6];
    let trace = run_variant_scenario(Some(grid()?), 300, &changes, 40)?;

    let sent = trace.sent_ticks();
    assert_eq!(
        sent.len(),
        1,
        "five far-tier changes must merge into one frame, got {sent:?}"
    );
    assert!(
        sent[0] <= 1 + u64::from(FAR_SILENCE),
        "the merged frame must arrive within the silence bound, got {}",
        sent[0]
    );
    assert_eq!(
        trace.sent_versions(),
        vec![6],
        "the frame must carry the fifth value, not a queued older one"
    );
    // The baseline never advances while the subject is gated, so the change is
    // re-offered every tick and every tick until the release is rate limited.
    assert_eq!(
        trace.rate_limited(),
        usize::try_from(sent[0] - 2).map_err(|_| TestFailure::Fixture("tick fits usize"))?,
        "every tick between the first change and the release must be rate limited"
    );

    // The same scenario without a grid ships every version on every tick, which
    // is exactly the byte cost the ring avoids.
    let ungated = run_variant_scenario(None, 300, &changes, 6)?;
    assert_eq!(ungated.sent_versions(), vec![2, 3, 4, 5, 6]);
    assert_eq!(ungated.rate_limited(), 0);
    assert!(
        ungated.ungated_bytes() >= 4 * trace.bytes(),
        "the ring must save at least four fifths of the bytes: gated {} vs ungated {}",
        trace.bytes(),
        ungated.ungated_bytes()
    );
    Ok(())
}

#[test]
fn far_tier_silence_is_bounded_by_max_silence() -> Result<(), TestFailure> {
    // A far subject that changes on every single tick: the ring must still let
    // it through at least once per max_silence ticks, forever.
    let changes: Vec<u128> = (0..40).map(|step| 2000 + step).collect();
    let last_change = 1 + u64::from(
        u32::try_from(changes.len()).map_err(|_| TestFailure::Fixture("scenario too long"))?,
    );
    let trace = run_variant_scenario(Some(grid()?), 300, &changes, last_change)?;

    let sent = trace.sent_ticks();
    assert!(
        sent.len() >= 2,
        "a permanently changing far subject must be released repeatedly, got {sent:?}"
    );
    let mut previous = 1;
    for tick in &sent {
        assert!(
            tick - previous <= u64::from(FAR_SILENCE),
            "silence between {previous} and {tick} exceeds {FAR_SILENCE}"
        );
        previous = *tick;
    }
    // Every release carries the version that was current at that tick.
    let versions = trace.sent_versions();
    assert_eq!(versions.len(), sent.len(), "one frame per release");
    for (version, tick) in versions.iter().zip(sent.iter()) {
        let expected =
            changes[usize::try_from(tick - 2).map_err(|_| TestFailure::Fixture("tick"))?];
        assert_eq!(
            *version, expected,
            "release at {tick} carried a stale value"
        );
    }
    Ok(())
}

#[test]
fn critical_and_near_tiers_release_at_their_own_rate() -> Result<(), TestFailure> {
    // Critical: every tick that changes.
    let changes: Vec<u128> = (0..6).map(|step| 3000 + step).collect();
    let trace = run_variant_scenario(Some(grid()?), 10, &changes, 7)?;
    assert_eq!(trace.sent_ticks(), vec![2, 3, 4, 5, 6, 7]);
    assert_eq!(trace.rate_limited(), 0);

    // Near: at most once per four ticks, spread by the per-subject phase.
    let trace = run_variant_scenario(Some(grid()?), 150, &changes, 30)?;
    let sent = trace.sent_ticks();
    assert!(
        sent.len() >= 2,
        "near ring must release repeatedly: {sent:?}"
    );
    // Every release waits at most the silence bound, the first one included
    // because the resync snapshot counts as the previous release.
    let mut previous = 1;
    for tick in &sent {
        assert!(
            tick - previous <= u64::from(NEAR_SILENCE),
            "near silence between {previous} and {tick} exceeds {NEAR_SILENCE}"
        );
        previous = *tick;
    }
    // Never faster than the period.
    for pair in sent.windows(2) {
        assert!(
            pair[1] - pair[0] >= u64::from(NEAR_PERIOD),
            "near ring released twice inside one period: {pair:?}"
        );
    }
    Ok(())
}

#[test]
fn tier_change_never_resends_a_version() -> Result<(), TestFailure> {
    // The subject alternates between the critical ring and the far ring while
    // changing every tick. Promotion must not duplicate the version the far ring
    // held back, and the far ring must not re-send what critical already sent.
    let budget = ReplicationBudget::DEFAULT;
    let residency_state = residency(1, vec![(tree(1), vec![binding(900, 7)])])?;
    let positions = [10_i64, 300, 10, 300, 10, 300];
    let changes = [2_u128, 3, 4, 5, 6, 7];

    let mut connection = ConnectionReplication::new(observer()?);
    connection.set_interest_grid(grid()?);
    connection.resync(
        &budget,
        1,
        &scene(1, vec![(tree(1), vec![instance_versioned(7, 1000)?])])?,
        &residency_state,
        &[subject_at(900, positions[0])?],
    )?;

    let mut sent = Vec::new();
    let mut tiers = Vec::new();
    let mut previous_version = 0_u128;
    for (index, (x, version)) in positions.iter().zip(changes.iter()).enumerate() {
        let tick = 2 + u64::try_from(index).map_err(|_| TestFailure::Fixture("index"))?;
        let subjects = [subject_at(900, *x)?];
        let scene_state = scene(
            tick,
            vec![(tree(1), vec![instance_versioned(7, *version)?])],
        )?;
        let plan = connection
            .plan(&budget, tick, &scene_state, &residency_state, &subjects)?
            .plan()
            .cloned()
            .ok_or(TestFailure::Fixture("expected a plan"))?;
        let versions = sent_versions(&plan);
        // A release may never repeat a version, and may never carry one older
        // than the newest change already applied.
        for carried in &versions {
            assert!(
                *carried > previous_version,
                "version {carried} repeated or regressed past {previous_version}"
            );
            assert_eq!(*carried, *version, "release carried a stale version");
        }
        sent.extend(versions);
        tiers.push(
            connection
                .grid()
                .and_then(|grid_state| grid_state.tier_of(AoiTarget::Entity(900)))
                .ok_or(TestFailure::Fixture("grid must track the subject"))?,
        );
        previous_version = *version;
    }

    // Critical ticks release, far ticks wait, and the release after a promotion
    // carries the newest value rather than the one the far ring skipped.
    assert_eq!(sent, vec![2, 4, 6]);
    assert_eq!(
        tiers,
        vec![
            UpdateTier::Critical,
            UpdateTier::Far,
            UpdateTier::Critical,
            UpdateTier::Far,
            UpdateTier::Critical,
            UpdateTier::Far
        ]
    );
    Ok(())
}

#[test]
fn ignored_tier_is_an_aoi_member_that_never_replicates() -> Result<(), TestFailure> {
    // Distance 475 is inside the observer's 500 enter radius but outside the
    // grid's 470 replicate radius: the subject stays an interest member, so its
    // ops are built and then held back forever.
    let changes = [2_u128, 3, 4, 5, 6];
    let budget = ReplicationBudget::DEFAULT;
    let subjects = [subject_at(900, 480)?];
    let residency_state = residency(1, vec![(tree(1), vec![binding(900, 7)])])?;
    let mut connection = ConnectionReplication::new(observer()?);
    connection.set_interest_grid(grid()?);
    connection.resync(
        &budget,
        1,
        &scene(1, vec![(tree(1), vec![instance_versioned(7, 1000)?])])?,
        &residency_state,
        &subjects,
    )?;

    let mut rate_limited = 0;
    for (index, version) in changes.iter().enumerate() {
        let tick = 2 + u64::try_from(index).map_err(|_| TestFailure::Fixture("index"))?;
        let scene_state = scene(
            tick,
            vec![(tree(1), vec![instance_versioned(7, *version)?])],
        )?;
        let plan = connection
            .plan(&budget, tick, &scene_state, &residency_state, &subjects)?
            .plan()
            .cloned()
            .ok_or(TestFailure::Fixture("expected a plan"))?;
        assert_eq!(plan.frames().count(), 0, "ignored tier must ship nothing");
        assert_eq!(plan.stats().deferred_ops(), 0, "nothing is queued");
        rate_limited = plan.stats().rate_limited_ops();
    }
    assert_eq!(rate_limited, 1);
    let grid_state = connection
        .grid()
        .ok_or(TestFailure::Fixture("grid must be attached"))?;
    assert_eq!(
        grid_state.tier_of(AoiTarget::Entity(900)),
        Some(UpdateTier::Ignored)
    );
    assert_eq!(grid_state.last_admitted(AoiTarget::Entity(900)), Some(1));
    assert_eq!(
        grid_state.pending(),
        1,
        "the held-back work is visible as pending, not as a silent drop"
    );
    Ok(())
}

#[test]
fn budget_deferral_does_not_change_tier() -> Result<(), TestFailure> {
    // Two critical subjects both change on tick 2. A budget that fits exactly one
    // op must defer the second, and the grid must not react to that at all.
    let budget = ReplicationBudget::DEFAULT;
    let subjects = [subject_at(900, 10)?, subject_at(901, 20)?];
    let residency_state = residency(1, vec![(tree(1), vec![binding(900, 7), binding(901, 8)])])?;
    let scene_state = scene(
        2,
        vec![(
            tree(1),
            vec![instance_versioned(7, 2000)?, instance_versioned(8, 2001)?],
        )],
    )?;
    let mut connection = ConnectionReplication::new(observer()?);
    connection.set_interest_grid(grid()?);
    connection.resync(
        &budget,
        1,
        &scene(
            1,
            vec![(
                tree(1),
                vec![instance_versioned(7, 1000)?, instance_versioned(8, 1000)?],
            )],
        )?,
        &residency_state,
        &subjects,
    )?;

    // Calibrate on a tick where only the first subject changed, so the
    // calibration frame carries exactly one op and its size is the budget that
    // fits one op of this shape.
    let single_scene = scene(
        2,
        vec![(
            tree(1),
            vec![instance_versioned(7, 2000)?, instance_versioned(8, 1000)?],
        )],
    )?;
    let single = connection
        .clone()
        .plan(&budget, 2, &single_scene, &residency_state, &subjects)?
        .plan()
        .cloned()
        .ok_or(TestFailure::Fixture("expected a plan"))?;
    assert_eq!(
        single.stats().selected_ops(),
        1,
        "the calibration tick must carry one op"
    );
    let one_op = single.stats().bytes_used();
    assert!(one_op > 0, "the calibration tick must ship bytes");

    let tight = ReplicationBudget::new(256, 4096, one_op, 512);
    let plan = connection
        .plan(&tight, 2, &scene_state, &residency_state, &subjects)?
        .plan()
        .cloned()
        .ok_or(TestFailure::Fixture("expected a plan"))?;
    assert_eq!(plan.stats().selected_ops(), 1);
    assert_eq!(plan.stats().deferred_ops(), 1);
    assert_eq!(
        plan.stats().rate_limited_ops(),
        0,
        "a budget deferral is not a rate limit"
    );

    // Both subjects were admitted by the grid: the ring decision is independent
    // of the byte budget and cannot be undone by it.
    let grid_state = connection
        .grid()
        .ok_or(TestFailure::Fixture("grid must be attached"))?;
    for entity in [900_u64, 901] {
        assert_eq!(
            grid_state.tier_of(AoiTarget::Entity(entity)),
            Some(UpdateTier::Critical)
        );
        assert_eq!(
            grid_state.last_admitted(AoiTarget::Entity(entity)),
            Some(2),
            "the grid admitted both; the budget deferred one"
        );
    }
    Ok(())
}

#[test]
fn rate_limited_ops_are_recollected_with_the_newest_state() -> Result<(), TestFailure> {
    // A far subject changes twice while its ring is closed. The second change
    // must not create a second queued op: the release carries only the newest
    // value and the baseline jumps straight to it.
    let budget = ReplicationBudget::DEFAULT;
    let subjects = [subject_at(900, 300)?];
    let residency_state = residency(1, vec![(tree(1), vec![binding(900, 7)])])?;
    let mut connection = ConnectionReplication::new(observer()?);
    connection.set_interest_grid(grid()?);
    connection.resync(
        &budget,
        1,
        &scene(1, vec![(tree(1), vec![instance_versioned(7, 1000)?])])?,
        &residency_state,
        &subjects,
    )?;

    // Tick 2 and 3 change the variant; both are held back.
    for (tick, version) in [(2_u64, 2001_u128), (3, 2002)] {
        let scene_state = scene(tick, vec![(tree(1), vec![instance_versioned(7, version)?])])?;
        let plan = connection
            .plan(&budget, tick, &scene_state, &residency_state, &subjects)?
            .plan()
            .cloned()
            .ok_or(TestFailure::Fixture("expected a plan"))?;
        assert_eq!(plan.frames().count(), 0);
        assert_eq!(plan.stats().rate_limited_ops(), 1);
        assert_eq!(plan.stats().offered_ops(), 1, "one op, not a growing queue");
    }

    // Run until the ring opens, then verify the single release is the newest
    // value and that the baseline moved to it (no second release follows).
    let mut release = None;
    for tick in 4..=1 + u64::from(FAR_SILENCE) + 2 {
        let scene_state = scene(tick, vec![(tree(1), vec![instance_versioned(7, 2002)?])])?;
        let plan = connection
            .plan(&budget, tick, &scene_state, &residency_state, &subjects)?
            .plan()
            .cloned()
            .ok_or(TestFailure::Fixture("expected a plan"))?;
        let versions = sent_versions(&plan);
        if !versions.is_empty() {
            assert!(release.is_none(), "the baseline must not release twice");
            release = Some((tick, versions));
        }
    }
    let (tick, versions) = release.ok_or(TestFailure::Fixture("ring never opened"))?;
    assert!(tick <= 1 + u64::from(FAR_SILENCE) + 2);
    assert_eq!(
        versions,
        vec![2002],
        "the release must carry the newest value"
    );
    Ok(())
}

#[test]
fn resync_marks_subjects_released() -> Result<(), TestFailure> {
    // A grid attached before the resync treats every subject as delivered at the
    // resync tick, so the next tick cannot build a second copy of the snapshot.
    let budget = ReplicationBudget::DEFAULT;
    let subjects = [subject_at(900, 300)?];
    let residency_state = residency(1, vec![(tree(1), vec![binding(900, 7)])])?;
    let scene_state = scene(1, vec![(tree(1), vec![instance_versioned(7, 1000)?])])?;
    let mut connection = ConnectionReplication::new(observer()?);
    connection.set_interest_grid(grid()?);
    connection.resync(&budget, 1, &scene_state, &residency_state, &subjects)?;
    assert_eq!(
        connection
            .grid()
            .and_then(|grid_state| grid_state.last_admitted(AoiTarget::Entity(900))),
        Some(1),
        "the resync snapshot counts as a release"
    );

    // Attaching the grid after a resync leaves it empty, so the first change is
    // admitted immediately even in the far ring.
    let mut late = ConnectionReplication::new(observer()?);
    late.resync(&budget, 1, &scene_state, &residency_state, &subjects)?;
    late.set_interest_grid(grid()?);
    assert_eq!(
        late.grid()
            .and_then(|grid_state| grid_state.tier_of(AoiTarget::Entity(900))),
        None
    );
    Ok(())
}

#[test]
fn grid_limits_fail_closed_before_mutating() -> Result<(), TestFailure> {
    let budget = ReplicationBudget::DEFAULT;
    let subjects = [subject_at(900, 10)?, subject_at(901, 20)?];
    let residency_state = residency(1, vec![(tree(1), vec![binding(900, 7), binding(901, 8)])])?;
    let scene_state = scene(
        2,
        vec![(
            tree(1),
            vec![instance_versioned(7, 2000)?, instance_versioned(8, 2001)?],
        )],
    )?;

    // Subject limit. The grid is attached after the resync because the resync
    // snapshot classifies the same subject list and would trip the bound first.
    let mut connection = ConnectionReplication::new(observer()?);
    connection.resync(
        &budget,
        1,
        &scene(
            1,
            vec![(
                tree(1),
                vec![instance_versioned(7, 1000)?, instance_versioned(8, 1000)?],
            )],
        )?,
        &residency_state,
        &subjects,
    )?;
    connection.set_interest_grid(InterestGrid::new(
        grid_config()?,
        InterestGridBounds::new(1, 8, 8),
    )?);
    let before = connection.clone();
    let error = connection
        .plan(&budget, 2, &scene_state, &residency_state, &subjects)
        .err()
        .ok_or(TestFailure::Fixture("expected a subject-limit refusal"))?;
    assert_eq!(
        error,
        ReplicationError::Interest(InterestError::LimitExceeded {
            kind: InterestBoundKind::Subjects,
            limit: 1,
            requested: 2
        })
    );
    assert_eq!(
        before, connection,
        "a refusal must not mutate the connection"
    );

    // Work limit: two subjects carry work, only one is allowed.
    let mut connection = ConnectionReplication::new(observer()?);
    connection.set_interest_grid(InterestGrid::new(
        grid_config()?,
        InterestGridBounds::new(8, 1, 8),
    )?);
    connection.resync(
        &budget,
        1,
        &scene(
            1,
            vec![(
                tree(1),
                vec![instance_versioned(7, 1000)?, instance_versioned(8, 1000)?],
            )],
        )?,
        &residency_state,
        &subjects,
    )?;
    let before = connection.clone();
    assert_eq!(
        connection
            .plan(&budget, 2, &scene_state, &residency_state, &subjects)
            .err(),
        Some(ReplicationError::Interest(InterestError::LimitExceeded {
            kind: InterestBoundKind::Work,
            limit: 1,
            requested: 2
        }))
    );
    assert_eq!(before, connection);

    // Pending limit: both far subjects are held back, and only one pending
    // subject is allowed.
    let far_subjects = [subject_at(900, 300)?, subject_at(901, 320)?];
    let far_scene = scene(
        2,
        vec![(
            tree(1),
            vec![instance_versioned(7, 2000)?, instance_versioned(8, 2001)?],
        )],
    )?;
    let mut connection = ConnectionReplication::new(observer()?);
    connection.set_interest_grid(InterestGrid::new(
        grid_config()?,
        InterestGridBounds::new(8, 8, 1),
    )?);
    connection.resync(
        &budget,
        1,
        &scene(
            1,
            vec![(
                tree(1),
                vec![instance_versioned(7, 1000)?, instance_versioned(8, 1000)?],
            )],
        )?,
        &residency_state,
        &far_subjects,
    )?;
    let before = connection.clone();
    assert_eq!(
        connection
            .plan(&budget, 2, &far_scene, &residency_state, &far_subjects)
            .err(),
        Some(ReplicationError::Interest(InterestError::LimitExceeded {
            kind: InterestBoundKind::Pending,
            limit: 1,
            requested: 2
        }))
    );
    assert_eq!(before, connection);
    Ok(())
}

#[test]
fn two_identical_runs_are_field_identical() -> Result<(), TestFailure> {
    let changes = [7_u128, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let first = run_variant_scenario(Some(grid()?), 300, &changes, 30)?;
    let second = run_variant_scenario(Some(grid()?), 300, &changes, 30)?;
    assert_eq!(first, second, "the same input must produce the same rounds");

    // Grid state and its derived counters are identical too.
    let left = grid()?;
    let right = grid()?;
    assert_eq!(left, right);
    assert_eq!(
        left.config()
            .classify(point(0), bounds_at(300)?, UpdateTier::Ignored),
        right
            .config()
            .classify(point(0), bounds_at(300)?, UpdateTier::Ignored)
    );
    Ok(())
}
