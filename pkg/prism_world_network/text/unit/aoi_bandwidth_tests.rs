//! Executable evidence for interest scoping and the per-connection tick budget.
//!
//! Every case drives the production planner ([`ConnectionReplication::plan`])
//! against real [`SceneTreeState`] / [`ResidencyState`] values and then decodes
//! the produced frames with the shipped wire encoders, so the evidence covers
//! the same byte path a remote client sees.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use prism_world_persist::{EntityBinding, LocalInstanceId, PersistentId, TemplateId};
use prism_world_stream::{AabbI64, GlobalPos, SectorId};

use super::*;
use crate::{
    decode_scene_tree_frame, AoiObserver, AoiSubject, AoiTarget, InstanceRef, InstanceState,
    InstanceVariantState, OverrideDelta, ResidencyApplyOutcome, ResidencyAssembly, ResidencyBudget,
    ResidencyChunkAssembler, ResidencyDelta, ResidencyFrame, ResidentTree, SceneTreeApplyOutcome,
    SceneTreeAssembly, SceneTreeBudget, SceneTreeChunkAssembler, SceneTreeDelta, SceneTreeFrame,
    SceneTreeState, SceneTreeVersion,
};

/// Failure marker for the `Result`-based test style used by this crate.
enum TestFailure {
    /// Interest evaluation or an override operation failed.
    Aoi(AoiError),
    /// Replication planning failed when it was expected to succeed.
    Replication(ReplicationError),
    /// The scene tree encoder or decoder failed.
    Scene(SceneTreeError),
    /// The residency encoder or decoder failed.
    Residency(ResidencyError),
    /// A fixture helper was misused; the string names the broken assumption.
    Fixture(&'static str),
}

impl core::fmt::Debug for TestFailure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Aoi(error) => write!(formatter, "aoi: {error:?}"),
            Self::Replication(error) => write!(formatter, "replication: {error:?}"),
            Self::Scene(error) => write!(formatter, "scene tree: {error:?}"),
            Self::Residency(error) => write!(formatter, "residency: {error:?}"),
            Self::Fixture(note) => write!(formatter, "fixture: {note}"),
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

/// Observer at the origin: enters at 100, leaves at 120.
fn observer() -> Result<AoiObserver, TestFailure> {
    Ok(AoiObserver::new(point(0), 100, 20)?)
}

fn subject(entity: u64, x: i64) -> Result<AoiSubject, TestFailure> {
    Ok(AoiSubject::new(AoiTarget::Entity(entity), bounds_at(x)?))
}

fn instance(local: u64) -> Result<InstanceState, TestFailure> {
    Ok(InstanceState::new(
        LocalInstanceId(local),
        OverrideDelta::empty(),
        InstanceVariantState::none(),
    )?)
}

fn instance_with_variant(local: u64, persistent: u128) -> Result<InstanceState, TestFailure> {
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

fn plan_of(tick: AoiTick) -> Result<AoiPlan, TestFailure> {
    tick.plan().cloned().ok_or(TestFailure::Fixture(
        "expected a plan, got a resync directive",
    ))
}

/// Publishes generation one so later ticks run against a known client view.
fn seeded(
    budget: &ReplicationBudget,
    scene_state: &SceneTreeState,
    residency_state: &ResidencyState,
    subjects: &[AoiSubject],
) -> Result<ConnectionReplication, TestFailure> {
    let mut connection = ConnectionReplication::new(observer()?);
    connection.resync(budget, 1, scene_state, residency_state, subjects)?;
    Ok(connection)
}

fn scene_protocol(budget: &ReplicationBudget) -> SceneTreeBudget {
    SceneTreeBudget::new(
        budget.max_tick_bytes(),
        usize::from(u16::MAX),
        usize::from(u16::MAX),
        usize::from(MAX_SCENE_TREE_CHUNKS),
    )
}

fn residency_protocol(budget: &ReplicationBudget) -> ResidencyBudget {
    ResidencyBudget::new(
        budget.max_tick_bytes(),
        usize::from(u16::MAX),
        usize::from(u16::MAX),
        usize::from(u16::MAX),
        usize::from(u16::MAX),
    )
}

fn decode_scene(
    frames: &[Vec<u8>],
    protocol: &SceneTreeBudget,
) -> Result<SceneTreeDelta, TestFailure> {
    let mut assembler = SceneTreeChunkAssembler::new(*protocol);
    let mut complete = None;
    for frame in frames {
        if let SceneTreeFrame::DeltaChunk(chunk) =
            decode_scene_tree_frame(frame, protocol).map_err(TestFailure::Scene)?
            && let SceneTreeAssembly::Complete(delta) =
                assembler.push(chunk).map_err(TestFailure::Scene)?
        {
            complete = Some(delta);
        }
    }
    complete.ok_or(TestFailure::Fixture("scene frames did not form one delta"))
}

fn decode_residency(
    frames: &[Vec<u8>],
    protocol: &ResidencyBudget,
) -> Result<ResidencyDelta, TestFailure> {
    let mut assembler = ResidencyChunkAssembler::new(*protocol);
    let mut complete = None;
    for frame in frames {
        match crate::decode_frame(frame, protocol).map_err(TestFailure::Residency)? {
            ResidencyFrame::DeltaChunk(chunk) => {
                if let ResidencyAssembly::Complete(delta) =
                    assembler.push(chunk).map_err(TestFailure::Residency)?
                {
                    complete = Some(delta);
                }
            }
            ResidencyFrame::ResyncRequest(_) => {}
        }
    }
    complete.ok_or(TestFailure::Fixture(
        "residency frames did not form one delta",
    ))
}

fn scene_removals(delta: Option<&SceneTreeDelta>) -> Vec<InstanceRef> {
    delta
        .map(|delta| delta.sections().instance_removals.clone())
        .unwrap_or_default()
}

fn scene_additions(delta: Option<&SceneTreeDelta>) -> Vec<InstanceRef> {
    delta
        .map(|delta| {
            delta
                .sections()
                .instance_additions
                .iter()
                .map(|add| InstanceRef::new(add.tree(), add.local()))
                .collect()
        })
        .unwrap_or_default()
}

fn reference(id: u64) -> InstanceRef {
    InstanceRef::new(tree(1), LocalInstanceId(id))
}

fn frames_of(plan: &AoiPlan) -> usize {
    plan.scene_frames().len() + plan.residency_frames().len()
}

/// Twenty boundary bounces while the world itself never changes must not
/// produce a single frame.
#[test]
fn hysteresis_bounce_never_emits_frames() -> Result<(), TestFailure> {
    let budget = ReplicationBudget::DEFAULT;
    let first_scene = scene(1, vec![(tree(1), vec![instance(1)?, instance(2)?])])?;
    let first_residency = residency(1, vec![(tree(1), vec![binding(100, 1), binding(101, 2)])])?;
    let near = vec![subject(100, 50)?, subject(101, 50)?];
    let mut connection = seeded(&budget, &first_scene, &first_residency, &near)?;
    assert_eq!(connection.scene().tree_count(), 1);
    assert_eq!(connection.published(), 1);

    let mut frames = 0;
    let mut tick = 1;
    for round in 0..20 {
        tick += 1;
        // 105 sits exactly on the enter boundary; 106 is one unit outside it but
        // still inside the leave band, so only hysteresis keeps the subject a
        // member. Alternating them is a pure boundary bounce.
        let x = if round % 2 == 0 { 106 } else { 105 };
        let bounce_scene = scene(tick, vec![(tree(1), vec![instance(1)?, instance(2)?])])?;
        let bounce_residency = residency(
            tick,
            vec![(tree(1), vec![binding(100, 1), binding(101, 2)])],
        )?;
        let subjects = vec![subject(100, x)?, subject(101, x)?];
        let plan = plan_of(connection.plan(
            &budget,
            tick,
            &bounce_scene,
            &bounce_residency,
            &subjects,
        )?)?;
        assert_eq!(plan.stats().offered_ops(), 0, "round {round} produced ops");
        assert!(plan.retractions().is_empty(), "round {round} retracted");
        assert_eq!(plan.stats().deferred_ops(), 0, "round {round} deferred");
        frames += frames_of(&plan);
    }

    assert_eq!(frames, 0, "hysteresis must absorb every boundary bounce");
    assert_eq!(
        connection.published(),
        1,
        "a silent tick must not move the client generation"
    );
    Ok(())
}

/// With room for exactly one op the new entry wins, the state change waits, and
/// the following tick carries it.
#[test]
fn budget_keeps_the_highest_priority_op() -> Result<(), TestFailure> {
    let wide = ReplicationBudget::DEFAULT;
    let first_scene = scene(1, vec![(tree(1), vec![instance(1)?])])?;
    let first_residency = residency(1, vec![(tree(1), vec![binding(100, 1), binding(102, 2)])])?;
    let near = vec![subject(100, 50)?, subject(102, 50)?];
    let mut connection = seeded(&wide, &first_scene, &first_residency, &near)?;

    let changed_scene = scene(
        2,
        vec![(tree(1), vec![instance_with_variant(1, 5)?, instance(2)?])],
    )?;
    let changed_residency = residency(2, vec![(tree(1), vec![binding(100, 1), binding(102, 2)])])?;

    let raw = SceneTreeDelta::between(connection.scene(), &changed_scene)?;
    assert_eq!(raw.sections().instance_additions.len(), 1);
    assert_eq!(raw.sections().variant_updates.len(), 1);
    let add = raw.sections().instance_additions[0].clone();
    let update = raw.sections().variant_updates[0];
    let add_cost = scene_op_cost(&SceneOp::InstanceAdd(add))?;
    let update_cost = scene_op_cost(&SceneOp::VariantUpdate(update))?;

    let budget = ReplicationBudget::new(8, 32, FRAME_OVERHEAD + DELTA_BODY_HEADER + add_cost, 8);
    assert!(
        budget.max_tick_bytes() < FRAME_OVERHEAD + DELTA_BODY_HEADER + add_cost + update_cost,
        "fixture must not fit both ops"
    );

    let planned =
        plan_of(connection.plan(&budget, 2, &changed_scene, &changed_residency, &near)?)?;
    let delta = planned
        .scene_tree()
        .ok_or(TestFailure::Fixture("expected one scene frame"))?;
    assert_eq!(delta.sections().instance_additions.len(), 1);
    assert!(delta.sections().variant_updates.is_empty());
    assert!(planned.residency_frames().is_empty());
    assert_eq!(planned.stats().selected(TrafficPriority::NewlyEntered), 1);
    assert_eq!(planned.stats().selected(TrafficPriority::StateChanged), 0);
    assert_eq!(planned.stats().deferred_ops(), 1);
    assert!(planned.stats().bytes_used() <= budget.max_tick_bytes());

    // The very next tick, with room, the postponed change is finally sent.
    let follow_scene = scene(
        3,
        vec![(tree(1), vec![instance_with_variant(1, 5)?, instance(2)?])],
    )?;
    let follow_residency = residency(3, vec![(tree(1), vec![binding(100, 1), binding(102, 2)])])?;
    let catch_up = plan_of(connection.plan(&wide, 3, &follow_scene, &follow_residency, &near)?)?;
    let delta = catch_up
        .scene_tree()
        .ok_or(TestFailure::Fixture("expected the deferred frame"))?;
    assert_eq!(delta.sections().variant_updates.len(), 1);
    assert!(delta.sections().instance_additions.is_empty());
    assert_eq!(catch_up.stats().selected(TrafficPriority::StateChanged), 1);
    assert_eq!(catch_up.stats().deferred_ops(), 0);
    Ok(())
}

/// Leaving the interest band is never encoded as a `remove`; only an
/// authoritative deletion is.
#[test]
fn culling_never_emits_a_phantom_remove() -> Result<(), TestFailure> {
    let budget = ReplicationBudget::DEFAULT;
    let first_scene = scene(1, vec![(tree(1), vec![instance(1)?, instance(2)?])])?;
    let first_residency = residency(1, vec![(tree(1), vec![binding(100, 1), binding(101, 2)])])?;
    let both = vec![subject(100, 50)?, subject(101, 50)?];
    let mut connection = seeded(&budget, &first_scene, &first_residency, &both)?;
    assert_eq!(connection.scene().tree_count(), 1);

    // Tick two: entity 101 walks far away. Nothing changed in the world, so the
    // only diff is the projection shrinking.
    let same_scene = scene(2, vec![(tree(1), vec![instance(1)?, instance(2)?])])?;
    let same_residency = residency(2, vec![(tree(1), vec![binding(100, 1), binding(101, 2)])])?;
    let only_100 = vec![subject(100, 50)?, subject(101, 50_000)?];
    let culled = plan_of(connection.plan(&budget, 2, &same_scene, &same_residency, &only_100)?)?;

    assert!(scene_removals(culled.scene_tree()).is_empty());
    assert!(culled.retractions().contains(&AoiRetraction::Instance {
        tree: tree(1),
        local: LocalInstanceId(2),
    }));
    assert_eq!(
        culled.stats().selected(TrafficPriority::LeaveNotification),
        0
    );
    assert_eq!(culled.stats().retractions(), 1);
    assert!(
        culled
            .scene_tree()
            .map(SceneTreeDelta::is_empty)
            .unwrap_or(true),
        "a retraction must not leave a scene delta behind"
    );

    // Tick three: entity 101 comes back. Because the baseline dropped it in tick
    // two, it re-enters as a plain add instead of add/remove/add churn.
    let back_scene = scene(3, vec![(tree(1), vec![instance(1)?, instance(2)?])])?;
    let back_residency = residency(3, vec![(tree(1), vec![binding(100, 1), binding(101, 2)])])?;
    let returned = plan_of(connection.plan(&budget, 3, &back_scene, &back_residency, &both)?)?;
    assert!(scene_removals(returned.scene_tree()).is_empty());
    assert_eq!(
        scene_additions(returned.scene_tree()),
        vec![reference(2)],
        "plan={returned:?}"
    );
    assert_eq!(returned.stats().selected(TrafficPriority::NewlyEntered), 1);

    // Tick four: the instance is really gone. This one must be a `remove`.
    let gone_scene = scene(4, vec![(tree(1), vec![instance(1)?])])?;
    let gone_residency = residency(4, vec![(tree(1), vec![binding(100, 1)])])?;
    let gone = plan_of(connection.plan(&budget, 4, &gone_scene, &gone_residency, &both)?)?;
    assert_eq!(scene_removals(gone.scene_tree()), vec![reference(2)]);
    assert!(gone.retractions().is_empty());
    assert_eq!(gone.stats().selected(TrafficPriority::LeaveNotification), 1);
    Ok(())
}

/// An unknown client view is answered with a directive, then a base-zero
/// snapshot that the shipped decoder and state machine accept.
#[test]
fn unknown_view_requires_resync() -> Result<(), TestFailure> {
    let budget = ReplicationBudget::DEFAULT;
    let near = vec![subject(100, 50)?];
    let first_scene = scene(1, vec![(tree(1), vec![instance(1)?])])?;
    let first_residency = residency(1, vec![(tree(1), vec![binding(100, 1)])])?;
    let mut connection = ConnectionReplication::new(observer()?);

    let tick = connection.plan(&budget, 1, &first_scene, &first_residency, &near)?;
    let directive = match tick {
        AoiTick::ResyncRequired(directive) => directive,
        AoiTick::Plan(_) => return Err(TestFailure::Fixture("first contact must resync")),
    };
    assert!(directive.scene_tree());
    assert!(directive.residency());
    assert_eq!(connection.published(), 0);
    assert_eq!(connection.scene().tree_count(), 0);

    let snapshot = connection.resync(&budget, 1, &first_scene, &first_residency, &near)?;
    let delta = snapshot
        .scene_tree()
        .ok_or(TestFailure::Fixture("resync must carry a delta"))?;
    assert!(delta.is_full_snapshot());
    assert_eq!(delta.base(), SceneTreeVersion::EMPTY);
    assert_eq!(delta.target(), SceneTreeVersion(1));
    assert_eq!(connection.published(), 1);

    let decoded = decode_scene(snapshot.scene_frames(), &scene_protocol(&budget))?;
    let mut client = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    assert!(matches!(
        client.apply(&decoded)?,
        SceneTreeApplyOutcome::Applied { .. }
    ));
    assert_eq!(client, *connection.scene());

    let residency_delta =
        decode_residency(snapshot.residency_frames(), &residency_protocol(&budget))?;
    let mut client_residency = ResidencyState::empty(ResidencyVersion::EMPTY);
    assert!(matches!(
        client_residency.apply(&residency_delta)?,
        ResidencyApplyOutcome::Applied { .. }
    ));
    assert_eq!(client_residency, *connection.residency());

    // Forgetting the view again stops frames but keeps the baseline intact.
    connection.mark_unknown();
    let second_scene = scene(2, vec![(tree(1), vec![instance(1)?])])?;
    let second_residency = residency(2, vec![(tree(1), vec![binding(100, 1)])])?;
    match connection.plan(&budget, 2, &second_scene, &second_residency, &near)? {
        AoiTick::ResyncRequired(directive) => assert!(directive.any()),
        AoiTick::Plan(plan) => {
            assert!(plan.is_empty(), "unknown view must not send frames");
            return Err(TestFailure::Fixture("unknown view must not plan"));
        }
    }
    assert_eq!(connection.published(), 1);

    let recovered = connection.resync(&budget, 2, &second_scene, &second_residency, &near)?;
    let delta = recovered
        .scene_tree()
        .ok_or(TestFailure::Fixture("resync must carry a delta"))?;
    assert!(delta.is_full_snapshot());
    assert_eq!(delta.target(), SceneTreeVersion(2));
    Ok(())
}

/// Each of the four budgets rejects its overrun dimension without emitting any
/// part of a plan.
#[test]
fn every_budget_dimension_fails_closed() -> Result<(), TestFailure> {
    let near = vec![subject(100, 50)?, subject(101, 50)?, subject(102, 50)?];
    let three_instances = scene(
        1,
        vec![(tree(1), vec![instance(1)?, instance(2)?, instance(3)?])],
    )?;
    let three_bindings = residency(
        1,
        vec![(
            tree(1),
            vec![binding(100, 1), binding(101, 2), binding(102, 3)],
        )],
    )?;

    // Connections: room for one, and the second registration is refused.
    let mut hub = AoiReplicationHub::new();
    let one_connection = ReplicationBudget::new(1, 32, 16 * 1024, 32);
    hub.register(
        SessionId(1),
        ConnectionReplication::new(observer()?),
        &one_connection,
    )?;
    let refused = hub.register(
        SessionId(2),
        ConnectionReplication::new(observer()?),
        &one_connection,
    );
    assert_eq!(
        refused,
        Err(ReplicationError::BudgetExceeded {
            kind: ReplicationBudgetKind::Connections,
            limit: 1,
            requested: 2,
        })
    );
    assert_eq!(hub.len(), 1);

    // Interest items: room for two, the third subject is refused.
    let mut narrow = ConnectionReplication::new(observer()?);
    let two_interest = ReplicationBudget::new(8, 2, 16 * 1024, 8);
    let refused = narrow
        .plan(&two_interest, 1, &three_instances, &three_bindings, &near)
        .err()
        .ok_or(TestFailure::Fixture("interest overrun must be refused"))?;
    assert_eq!(
        refused,
        ReplicationError::BudgetExceeded {
            kind: ReplicationBudgetKind::InterestItems,
            limit: 2,
            requested: 3,
        }
    );
    assert_eq!(narrow.published(), 0);
    assert_eq!(narrow.filter().interest().member_count(), 0);
    assert_eq!(narrow.scene().tree_count(), 0);

    // Tick bytes: one op is the whole payload. The byte-exact budget accepts it
    // and one byte less is refused before any frame exists.
    let single_scene = scene(1, vec![(tree(1), vec![instance(1)?])])?;
    let single_residency = residency(1, vec![(tree(1), vec![binding(100, 1)])])?;
    let single = vec![subject(100, 50)?];
    let mut tick_bytes = seeded(
        &ReplicationBudget::DEFAULT,
        &single_scene,
        &single_residency,
        &single,
    )?;
    let changed_single = scene(2, vec![(tree(1), vec![instance_with_variant(1, 5)?])])?;
    let changed_single_residency = residency(2, vec![(tree(1), vec![binding(100, 1)])])?;
    let raw = SceneTreeDelta::between(tick_bytes.scene(), &changed_single)?;
    let cost = scene_op_cost(&SceneOp::VariantUpdate(raw.sections().variant_updates[0]))?;
    let exact = FRAME_OVERHEAD + DELTA_BODY_HEADER + cost;
    let mut refuses = tick_bytes.clone();
    let refused = refuses
        .plan(
            &ReplicationBudget::new(8, 8, exact - 1, 8),
            2,
            &changed_single,
            &changed_single_residency,
            &single,
        )
        .err()
        .ok_or(TestFailure::Fixture("tick byte underrun must be refused"))?;
    assert!(
        matches!(
            refused,
            ReplicationError::BudgetExceeded {
                kind: ReplicationBudgetKind::TickBytes,
                ..
            }
        ),
        "unexpected error: {refused:?}"
    );
    assert_eq!(refuses.published(), 1);
    assert_eq!(refuses.scene(), tick_bytes.scene());
    let accepted = plan_of(tick_bytes.plan(
        &ReplicationBudget::new(8, 8, exact, 8),
        2,
        &changed_single,
        &changed_single_residency,
        &single,
    )?)?;
    assert_eq!(accepted.stats().selected_ops(), 1);
    assert_eq!(accepted.stats().deferred_ops(), 0);
    assert!(accepted.stats().bytes_used() <= exact);

    // Pending ops: room for two postponed ops accepts two and refuses three.
    let base = seeded(
        &ReplicationBudget::DEFAULT,
        &three_instances,
        &three_bindings,
        &near,
    )?;
    let changed = scene(
        2,
        vec![(
            tree(1),
            vec![
                instance_with_variant(1, 7)?,
                instance_with_variant(2, 8)?,
                instance_with_variant(3, 9)?,
            ],
        )],
    )?;
    let changed_bindings = residency(
        2,
        vec![(
            tree(1),
            vec![binding(100, 1), binding(101, 2), binding(102, 3)],
        )],
    )?;
    let raw = SceneTreeDelta::between(base.scene(), &changed)?;
    let one_op = FRAME_OVERHEAD
        + DELTA_BODY_HEADER
        + scene_op_cost(&SceneOp::VariantUpdate(raw.sections().variant_updates[0]))?;
    let mut tolerant = base.clone();
    let partial = plan_of(tolerant.plan(
        &ReplicationBudget::new(8, 32, one_op, 2),
        2,
        &changed,
        &changed_bindings,
        &near,
    )?)?;
    assert_eq!(partial.stats().selected_ops(), 1);
    assert_eq!(partial.stats().deferred_ops(), 2);

    let mut strict = base.clone();
    let refused = strict
        .plan(
            &ReplicationBudget::new(8, 32, one_op, 1),
            2,
            &changed,
            &changed_bindings,
            &near,
        )
        .err()
        .ok_or(TestFailure::Fixture("pending overrun must be refused"))?;
    assert_eq!(
        refused,
        ReplicationError::BudgetExceeded {
            kind: ReplicationBudgetKind::PendingOps,
            limit: 1,
            requested: 2,
        }
    );
    assert_eq!(strict.published(), 1);
    assert_eq!(strict.scene(), base.scene());
    assert_eq!(strict.residency(), base.residency());
    Ok(())
}

/// Reordering subject lists, instance lists, and connection registration
/// produces byte-identical frames.
#[test]
fn planning_is_deterministic() -> Result<(), TestFailure> {
    let budget = ReplicationBudget::DEFAULT;
    let scene_forward = scene(
        1,
        vec![
            // Instances deliberately out of order: the encoder canonicalises.
            (tree(1), vec![instance(2)?, instance(1)?]),
            (tree(2), vec![instance(3)?]),
        ],
    )?;
    let residency_forward = residency(
        1,
        vec![
            (tree(1), vec![binding(100, 1), binding(101, 2)]),
            (tree(2), vec![binding(102, 3)]),
        ],
    )?;

    let subjects_forward = vec![
        subject(100, 50)?,
        subject(101, 50)?,
        subject(102, 50)?,
        subject(103, 50)?,
    ];
    let mut subjects_backward = subjects_forward.clone();
    subjects_backward.reverse();

    let mut hub_forward = AoiReplicationHub::new();
    hub_forward.register(
        SessionId(1),
        seeded(
            &budget,
            &scene_forward,
            &residency_forward,
            &subjects_forward,
        )?,
        &budget,
    )?;
    hub_forward.register(
        SessionId(2),
        seeded(
            &budget,
            &scene_forward,
            &residency_forward,
            &subjects_backward,
        )?,
        &budget,
    )?;
    let mut hub_backward = AoiReplicationHub::new();
    hub_backward.register(
        SessionId(2),
        seeded(
            &budget,
            &scene_forward,
            &residency_forward,
            &subjects_forward,
        )?,
        &budget,
    )?;
    hub_backward.register(
        SessionId(1),
        seeded(
            &budget,
            &scene_forward,
            &residency_forward,
            &subjects_backward,
        )?,
        &budget,
    )?;

    let mut map_forward = BTreeMap::new();
    map_forward.insert(SessionId(1), subjects_forward.clone());
    map_forward.insert(SessionId(2), subjects_backward);
    let mut map_backward = BTreeMap::new();
    map_backward.insert(SessionId(1), {
        let mut subjects = subjects_forward.clone();
        subjects.reverse();
        subjects
    });
    map_backward.insert(SessionId(2), subjects_forward.clone());

    // One extra instance appears in each tree: both connections have real work,
    // so the comparison below cannot pass on empty plans.
    let scene_grown = scene(
        3,
        vec![
            (tree(1), vec![instance(2)?, instance(4)?, instance(1)?]),
            (tree(2), vec![instance(3)?]),
        ],
    )?;
    let residency_grown = residency(
        3,
        vec![
            (
                tree(1),
                vec![binding(103, 4), binding(101, 2), binding(100, 1)],
            ),
            (tree(2), vec![binding(102, 3)]),
        ],
    )?;

    let first = hub_forward.tick(&budget, 3, &scene_grown, &residency_grown, &map_forward)?;
    for id in [SessionId(1), SessionId(2)] {
        let plan = first
            .get(&id)
            .ok_or(TestFailure::Fixture("missing plan"))?
            .plan()
            .ok_or(TestFailure::Fixture("expected a plan"))?;
        assert!(
            !plan.scene_frames().is_empty(),
            "connection {id:?} must carry the new instance"
        );
    }
    assert!(
        hub_forward
            .tick(&budget, 3, &scene_grown, &residency_grown, &map_forward)
            .is_err(),
        "a repeated generation must not be planned twice"
    );

    let reordered = hub_backward.tick(&budget, 3, &scene_grown, &residency_grown, &map_backward)?;

    for id in [SessionId(1), SessionId(2)] {
        let left = first.get(&id).ok_or(TestFailure::Fixture("missing plan"))?;
        let right = reordered
            .get(&id)
            .ok_or(TestFailure::Fixture("missing reordered plan"))?;
        assert_eq!(left, right, "connection {id:?} changed with input order");
        let left_plan = left.plan().ok_or(TestFailure::Fixture("expected a plan"))?;
        let right_plan = right
            .plan()
            .ok_or(TestFailure::Fixture("expected a plan"))?;
        assert_eq!(left_plan.scene_frames(), right_plan.scene_frames());
        assert_eq!(left_plan.residency_frames(), right_plan.residency_frames());
        assert_eq!(left_plan.retractions(), right_plan.retractions());
    }

    // Two identical runs on a fresh hub are byte-identical as well.
    let mut replay = AoiReplicationHub::new();
    replay.register(
        SessionId(1),
        seeded(
            &budget,
            &scene_forward,
            &residency_forward,
            &subjects_forward,
        )?,
        &budget,
    )?;
    replay.register(
        SessionId(2),
        seeded(
            &budget,
            &scene_forward,
            &residency_forward,
            &subjects_forward,
        )?,
        &budget,
    )?;
    let again = replay.tick(&budget, 3, &scene_grown, &residency_grown, &map_forward)?;
    assert_eq!(first, again);
    Ok(())
}

/// Pins pull distant subjects in, unpins push near subjects out, and the two
/// overrides are exclusive.
#[test]
fn pin_and_unpin_override_geometry() -> Result<(), TestFailure> {
    let budget = ReplicationBudget::DEFAULT;
    let scene_state = scene(1, vec![(tree(1), vec![instance(1)?])])?;
    let residency_state = residency(1, vec![(tree(1), vec![binding(100, 1)])])?;
    let far = vec![subject(100, 50_000)?];
    let mut connection = seeded(&budget, &scene_state, &residency_state, &far)?;
    assert_eq!(connection.published(), 1);
    assert_eq!(connection.scene().tree_count(), 0);

    connection.filter_mut().pin(AoiTarget::Entity(100))?;
    let with_pin = plan_of(connection.plan(&budget, 2, &scene_state, &residency_state, &far)?)?;
    assert_eq!(scene_additions(with_pin.scene_tree()), vec![reference(1)]);
    assert_eq!(
        with_pin.stats().selected(TrafficPriority::NewlyEntered),
        2,
        "the tree registration and its instance are both first entries"
    );

    assert!(connection
        .filter_mut()
        .clear_override(AoiTarget::Entity(100)));
    let same_scene = scene(3, vec![(tree(1), vec![instance(1)?])])?;
    let same_residency = residency(3, vec![(tree(1), vec![binding(100, 1)])])?;
    let dropped = plan_of(connection.plan(&budget, 3, &same_scene, &same_residency, &far)?)?;
    assert!(scene_removals(dropped.scene_tree()).is_empty());
    assert!(dropped
        .retractions()
        .contains(&AoiRetraction::Tree(tree(1))));

    // An unpin forces a nearby subject out of the interest set.
    let near_scene = scene(4, vec![(tree(1), vec![instance(1)?])])?;
    let near_residency = residency(4, vec![(tree(1), vec![binding(100, 1)])])?;
    let near = vec![subject(100, 50)?];
    connection.filter_mut().unpin(AoiTarget::Entity(100))?;
    let suppressed = plan_of(connection.plan(&budget, 4, &near_scene, &near_residency, &near)?)?;
    assert_eq!(suppressed.stats().offered_ops(), 0);
    assert!(suppressed.retractions().is_empty());

    let conflict = connection.filter_mut().pin(AoiTarget::Entity(100));
    assert_eq!(
        conflict.err(),
        Some(AoiError::OverrideConflict(AoiTarget::Entity(100)))
    );
    Ok(())
}

/// Everything the planner sends decodes into a delta the client state machine
/// accepts, and the client ends up byte-identical with the connection baseline.
#[test]
fn client_state_follows_every_frame() -> Result<(), TestFailure> {
    let budget = ReplicationBudget::DEFAULT;
    let near = vec![subject(100, 50)?, subject(101, 50)?];
    let first_scene = scene(1, vec![(tree(1), vec![instance(1)?, instance(2)?])])?;
    let first_residency = residency(1, vec![(tree(1), vec![binding(100, 1), binding(101, 2)])])?;

    let mut connection = ConnectionReplication::new(observer()?);
    let snapshot = connection.resync(&budget, 1, &first_scene, &first_residency, &near)?;
    let mut client = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    client.apply(&decode_scene(
        snapshot.scene_frames(),
        &scene_protocol(&budget),
    )?)?;
    let mut client_residency = ResidencyState::empty(ResidencyVersion::EMPTY);
    client_residency.apply(&decode_residency(
        snapshot.residency_frames(),
        &residency_protocol(&budget),
    )?)?;
    assert_eq!(client, *connection.scene());

    let changed_scene = scene(
        2,
        vec![(tree(1), vec![instance_with_variant(1, 5)?, instance(2)?])],
    )?;
    let raw = SceneTreeDelta::between(connection.scene(), &changed_scene)?;
    let one_op = FRAME_OVERHEAD
        + DELTA_BODY_HEADER
        + scene_op_cost(&SceneOp::VariantUpdate(raw.sections().variant_updates[0]))?;
    let tight = ReplicationBudget::new(8, 32, one_op, 8);

    let settled_scene = scene(
        3,
        vec![(tree(1), vec![instance_with_variant(1, 5)?, instance(2)?])],
    )?;
    let settled_residency = residency(3, vec![(tree(1), vec![binding(100, 1), binding(101, 2)])])?;

    let rounds = [
        (2u64, &changed_scene, &first_residency, &tight),
        (3u64, &settled_scene, &settled_residency, &budget),
    ];
    for (tick, scene_state, residency_state, active) in rounds {
        let plan = plan_of(connection.plan(active, tick, scene_state, residency_state, &near)?)?;
        if !plan.scene_frames().is_empty() {
            let delta = decode_scene(plan.scene_frames(), &scene_protocol(active))?;
            client.apply(&delta)?;
        }
        if !plan.residency_frames().is_empty() {
            let delta = decode_residency(plan.residency_frames(), &residency_protocol(active))?;
            client_residency.apply(&delta)?;
        }
    }

    assert_eq!(client, *connection.scene());
    assert_eq!(client_residency, *connection.residency());
    assert_eq!(
        client.version(),
        SceneTreeVersion(2),
        "an unchanged round publishes nothing, so the client generation holds"
    );
    Ok(())
}
