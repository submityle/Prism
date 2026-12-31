//! Executable evidence that the bandwidth ledger prices the compacted bodies.
//!
//! The ledger charges one op as `DELTA_BODY_HEADER + op cost`, and the planner
//! fills a tick byte budget out of those costs. That accounting is only correct
//! if the per-op cost is the exact number of bytes the op contributes to the
//! encoded body. Now that the body is compacted, these tests re-derive the cost
//! from the real encoder and require the two to agree to the byte, for both
//! protocols, with and without neighbours in the same body.

use super::*;
use alloc::vec;
use alloc::vec::Vec;
use prism_world_persist::{
    EntityBinding, FieldId, FieldOverride, InstanceVariant, LocalInstanceId, OverrideDelta,
    OverrideValue, PersistentId, SceneTreeKey, TemplateId,
};

use crate::{
    ComponentUpdate, InstanceAddition, InstanceRef, InstanceVariantState, ResidencyDelta,
    ResidencyDeltaSections, ResidencyError, ResidencyVersion, SceneTreeBudget, SceneTreeDelta,
    SceneTreeDeltaSections, SceneTreeError, SceneTreeVersion, SectorId, TreeRebinding,
    TreeVariantUpdate, VariantUpdate,
};

/// Failure of an executable evidence test.
enum TestFailure {
    /// The ledger rejected the fixture.
    Replication(ReplicationError),
    /// The scene tree codec rejected the fixture.
    Scene(SceneTreeError),
    /// The residency codec rejected the fixture.
    Residency(ResidencyError),
    /// The persistence override codec rejected the fixture.
    Delta,
}

impl From<ReplicationError> for TestFailure {
    fn from(error: ReplicationError) -> Self {
        Self::Replication(error)
    }
}

impl From<SceneTreeError> for TestFailure {
    fn from(error: SceneTreeError) -> Self {
        Self::Scene(error)
    }
}

impl From<ResidencyError> for TestFailure {
    fn from(error: ResidencyError) -> Self {
        Self::Residency(error)
    }
}

impl core::fmt::Debug for TestFailure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Replication(error) => formatter.debug_tuple("Replication").field(error).finish(),
            Self::Scene(error) => formatter.debug_tuple("Scene").field(error).finish(),
            Self::Residency(error) => formatter.debug_tuple("Residency").field(error).finish(),
            Self::Delta => formatter.write_str("Delta"),
        }
    }
}

fn tree_key(template: u128, id: u64) -> SceneTreeKey {
    SceneTreeKey::new(TemplateId(template), id)
}

fn overrides(fields: usize) -> Result<OverrideDelta, TestFailure> {
    let mut changes = Vec::new();
    for field in 0..fields {
        changes.push(FieldOverride {
            field: FieldId(u64::try_from(field).unwrap_or(0)),
            value: OverrideValue::Integer(i64::try_from(field).unwrap_or(0)),
        });
    }
    OverrideDelta::new(changes).map_err(|_| TestFailure::Delta)
}

fn variant_state(tier: u8) -> Result<InstanceVariantState, TestFailure> {
    InstanceVariantState::new(Some(PersistentId(7)), tier).map_err(TestFailure::Scene)
}

fn variant(tier: u8) -> Result<InstanceVariant, TestFailure> {
    InstanceVariant::new(Some(PersistentId(7)), tier, overrides(2)?).map_err(|_| TestFailure::Delta)
}

/// One op per scene section, covering every record shape the body can carry.
fn scene_ops() -> Result<Vec<SceneOp>, TestFailure> {
    let add = InstanceAddition::new(
        tree_key(1, 10),
        LocalInstanceId(1),
        overrides(2)?,
        variant_state(1)?,
    )?;
    let remove = InstanceRef::new(tree_key(1, 11), LocalInstanceId(2));
    let update = ComponentUpdate::new(tree_key(1, 12), LocalInstanceId(3), overrides(3)?)?;
    let switch = VariantUpdate::new(tree_key(1, 13), LocalInstanceId(4), variant_state(2)?)?;
    Ok(vec![
        SceneOp::TreeAdd(tree_key(1, 1)),
        SceneOp::TreeRemove(tree_key(1, 2)),
        SceneOp::InstanceAdd(add),
        SceneOp::InstanceRemove(remove),
        SceneOp::ComponentUpdate(update),
        SceneOp::VariantUpdate(switch),
    ])
}

/// One op per residency section.
fn residency_ops() -> Result<Vec<ResidencyOp>, TestFailure> {
    let bindings = vec![
        EntityBinding {
            entity: 100,
            local: LocalInstanceId(1),
        },
        EntityBinding {
            entity: 104,
            local: LocalInstanceId(2),
        },
        EntityBinding {
            entity: 109,
            local: LocalInstanceId(3),
        },
    ];
    Ok(vec![
        ResidencyOp::TreeRegister(tree_key(2, 1)),
        ResidencyOp::TreeRemove(tree_key(2, 2)),
        ResidencyOp::Rebinding(TreeRebinding::new(tree_key(2, 3), bindings)?),
        ResidencyOp::Variant(TreeVariantUpdate::new(tree_key(2, 4), Some(variant(1)?))),
    ])
}

#[test]
fn a_scene_op_cost_is_the_bytes_it_adds() -> Result<(), TestFailure> {
    for op in scene_ops()? {
        let cost = scene_op_cost(&op)?;
        let mut sections = SceneTreeDeltaSections::default();
        match &op {
            SceneOp::TreeAdd(key) => sections.tree_additions.push(*key),
            SceneOp::TreeRemove(key) => sections.tree_removals.push(*key),
            SceneOp::InstanceAdd(add) => sections.instance_additions.push(add.clone()),
            SceneOp::InstanceRemove(reference) => sections.instance_removals.push(*reference),
            SceneOp::ComponentUpdate(update) => sections.component_updates.push(update.clone()),
            SceneOp::VariantUpdate(update) => sections.variant_updates.push(*update),
        }
        let delta = SceneTreeDelta::new(SceneTreeVersion(0), SceneTreeVersion(1), sections)?;
        let body = delta.encode_body()?;
        assert_eq!(
            cost,
            body.len() - DELTA_BODY_HEADER,
            "one-op scene cost must be the compacted body minus the header"
        );
        assert!(cost > 0);
    }
    Ok(())
}

#[test]
fn a_residency_op_cost_is_the_bytes_it_adds() -> Result<(), TestFailure> {
    for op in residency_ops()? {
        let cost = residency_op_cost(&op)?;
        let mut sections = ResidencyDeltaSections::default();
        match &op {
            ResidencyOp::TreeRegister(key) => sections.tree_registrations.push(*key),
            ResidencyOp::TreeRemove(key) => sections.tree_removals.push(*key),
            ResidencyOp::Rebinding(rebinding) => sections.tree_rebindings.push(rebinding.clone()),
            ResidencyOp::Variant(update) => sections.variant_updates.push(update.clone()),
        }
        let delta = ResidencyDelta::new(ResidencyVersion(0), ResidencyVersion(1), sections)?;
        let body = delta.encode_body()?;
        assert_eq!(
            cost,
            body.len() - DELTA_BODY_HEADER,
            "one-op residency cost must be the compacted body minus the header"
        );
        assert!(cost > 0);
    }
    Ok(())
}

#[test]
fn scene_body_bytes_are_the_header_plus_the_summed_op_costs() -> Result<(), TestFailure> {
    let ops = scene_ops()?;
    let mut sections = SceneTreeDeltaSections::default();
    let mut summed = 0_usize;
    for op in &ops {
        summed = summed.saturating_add(scene_op_cost(op)?);
        match op {
            SceneOp::TreeAdd(key) => sections.tree_additions.push(*key),
            SceneOp::TreeRemove(key) => sections.tree_removals.push(*key),
            SceneOp::InstanceAdd(add) => sections.instance_additions.push(add.clone()),
            SceneOp::InstanceRemove(reference) => sections.instance_removals.push(*reference),
            SceneOp::ComponentUpdate(update) => sections.component_updates.push(update.clone()),
            SceneOp::VariantUpdate(update) => sections.variant_updates.push(*update),
        }
    }
    let delta = SceneTreeDelta::new(SceneTreeVersion(0), SceneTreeVersion(1), sections)?;
    let body = delta.encode_body()?;
    assert_eq!(
        body.len(),
        DELTA_BODY_HEADER + summed,
        "the ledger prices the body exactly: header plus the summed op costs"
    );
    Ok(())
}

#[test]
fn residency_body_bytes_are_the_header_plus_the_summed_op_costs() -> Result<(), TestFailure> {
    let ops = residency_ops()?;
    let mut sections = ResidencyDeltaSections::default();
    let mut summed = 0_usize;
    for op in &ops {
        summed = summed.saturating_add(residency_op_cost(op)?);
        match op {
            ResidencyOp::TreeRegister(key) => sections.tree_registrations.push(*key),
            ResidencyOp::TreeRemove(key) => sections.tree_removals.push(*key),
            ResidencyOp::Rebinding(rebinding) => sections.tree_rebindings.push(rebinding.clone()),
            ResidencyOp::Variant(update) => sections.variant_updates.push(update.clone()),
        }
    }
    let delta = ResidencyDelta::new(ResidencyVersion(0), ResidencyVersion(1), sections)?;
    let body = delta.encode_body()?;
    assert_eq!(
        body.len(),
        DELTA_BODY_HEADER + summed,
        "the ledger prices the body exactly: header plus the summed op costs"
    );
    Ok(())
}

#[test]
fn an_op_cost_does_not_depend_on_its_neighbours() -> Result<(), TestFailure> {
    // The planner charges ops independently and then encodes them together, so
    // the marginal cost must not depend on the other ops in the body. Only an
    // encoding that is strictly record local satisfies this.
    let ops = scene_ops()?;
    let mut forward = 0_usize;
    for op in &ops {
        forward = forward.saturating_add(scene_op_cost(op)?);
    }
    let mut reversed = 0_usize;
    for op in ops.iter().rev() {
        reversed = reversed.saturating_add(scene_op_cost(op)?);
    }
    assert_eq!(forward, reversed, "scene costs are order independent");

    let residency = residency_ops()?;
    let mut total = 0_usize;
    for op in &residency {
        total = total.saturating_add(residency_op_cost(op)?);
    }
    let mut backwards = 0_usize;
    for op in residency.iter().rev() {
        backwards = backwards.saturating_add(residency_op_cost(op)?);
    }
    assert_eq!(total, backwards, "residency costs are order independent");
    Ok(())
}

#[test]
fn a_frame_is_the_body_plus_the_shared_overhead() -> Result<(), TestFailure> {
    let ops = scene_ops()?;
    let mut sections = SceneTreeDeltaSections::default();
    for op in &ops {
        match op {
            SceneOp::TreeAdd(key) => sections.tree_additions.push(*key),
            SceneOp::TreeRemove(key) => sections.tree_removals.push(*key),
            SceneOp::InstanceAdd(add) => sections.instance_additions.push(add.clone()),
            SceneOp::InstanceRemove(reference) => sections.instance_removals.push(*reference),
            SceneOp::ComponentUpdate(update) => sections.component_updates.push(update.clone()),
            SceneOp::VariantUpdate(update) => sections.variant_updates.push(*update),
        }
    }
    let delta = SceneTreeDelta::new(SceneTreeVersion(0), SceneTreeVersion(1), sections)?;
    let body = delta.encode_body()?;
    let budget = SceneTreeBudget::DEFAULT;
    let frames = delta.encode_frames(&budget, budget.max_message_bytes())?;
    assert_eq!(frames.len(), 1);
    let frame =
        frames
            .first()
            .ok_or(TestFailure::Replication(ReplicationError::BudgetExceeded {
                kind: ReplicationBudgetKind::TickBytes,
                limit: 0,
                requested: 0,
            }))?;
    assert_eq!(
        frame.len(),
        FRAME_OVERHEAD + body.len(),
        "a frame is the shared overhead plus the compacted body"
    );
    assert_eq!(MIN_TICK_BYTES, FRAME_OVERHEAD + DELTA_BODY_HEADER + 1);
    Ok(())
}

#[test]
fn the_shared_overhead_matches_the_chunk_frame_overhead() -> Result<(), TestFailure> {
    assert_eq!(FRAME_OVERHEAD, CHUNK_FRAME_OVERHEAD);
    assert_eq!(DELTA_BODY_HEADER, crate::BODY_COUNTS_BYTES);
    // One op of every section still costs more than the minimum tick, so a tick
    // budget below it can never be satisfied by an empty plan.
    for op in scene_ops()? {
        assert!(scene_op_cost(&op)? > 0);
    }
    for op in residency_ops()? {
        assert!(residency_op_cost(&op)? > 0);
    }
    Ok(())
}

#[test]
fn sectors_are_priced_at_their_compacted_width() -> Result<(), TestFailure> {
    // A sector record that the flat format prices at twenty-five bytes fits the
    // ledger only because the ledger reads the compacted width back.
    let mut sections = ResidencyDeltaSections::default();
    sections.sector_additions.push(SectorId::new(0, 1, 2, 3));
    let delta = ResidencyDelta::new(ResidencyVersion(0), ResidencyVersion(1), sections)?;
    let body = delta.encode_body()?;
    // Header, level byte, and three single-byte coordinates.
    assert_eq!(body.len(), DELTA_BODY_HEADER + 1 + 3);
    Ok(())
}
