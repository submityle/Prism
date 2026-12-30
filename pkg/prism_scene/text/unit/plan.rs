//! Unit tests for the `plan` module (migrated from `src/plan.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/plan.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::overrides::{ArchetypeSignature, ComponentTypeId};
use crate::plan::{ArchetypeGroup, Column, FieldSlot, InstantiationPlan, PlanError};
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;

fn comp(raw: u64) -> ComponentTypeId {
    ComponentTypeId::from_raw(raw)
}

fn group(signature: &[u64], locals: &[u32], columns: &[u64]) -> ArchetypeGroup {
    ArchetypeGroup::new(
        ArchetypeSignature::new(signature.iter().map(|&c| comp(c)).collect()),
        locals.iter().map(|&l| LocalEntityId::new(l)).collect(),
        columns
            .iter()
            .map(|&c| Column::new(comp(c), vec![0u8; 4].into_boxed_slice()))
            .collect(),
    )
}

fn base_plan() -> InstantiationPlan {
    InstantiationPlan {
        entity_count: 3,
        groups: Box::new([group(&[1, 2], &[0, 1], &[1, 2]), group(&[3], &[2], &[3])]),
        entity_valued_fields: Box::new([FieldSlot {
            local: LocalEntityId::new(0),
            group: 0,
            column: 1,
            byte_offset: 0,
        }]),
        hierarchy: Box::new([
            (LocalEntityId::new(1), LocalEntityId::new(0)),
            (LocalEntityId::new(2), LocalEntityId::new(0)),
        ]),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

#[test]
fn valid_plan_passes() {
    let plan = base_plan();
    assert_eq!(plan.validate(), Ok(()));
    assert_eq!(plan.group_count(), 2);
    assert_eq!(plan.group_of(LocalEntityId::new(2)), Some(1));
    assert_eq!(plan.group_of(LocalEntityId::new(9)), None);
}

#[test]
fn column_shares_its_blob() {
    let shared: Arc<[u8]> = vec![1u8, 2, 3, 4].into();
    let a = Column::new(comp(1), shared.clone());
    let b = Column::new(comp(1), shared.clone());
    assert_eq!(a.blob, b.blob);
    // `shared` + a + b hold the same allocation.
    assert_eq!(a.shared_count(), 3);
    assert_eq!(a.byte_len(), 4);
}

#[test]
fn rejects_local_out_of_range() {
    let mut plan = base_plan();
    plan.groups[1].locals = Box::new([LocalEntityId::new(7)]);
    assert_eq!(
        plan.validate(),
        Err(PlanError::LocalOutOfRange {
            local: LocalEntityId::new(7)
        })
    );
}

#[test]
fn rejects_duplicate_local() {
    let mut plan = base_plan();
    plan.groups[1].locals = Box::new([LocalEntityId::new(0)]);
    assert_eq!(
        plan.validate(),
        Err(PlanError::DuplicateLocal {
            local: LocalEntityId::new(0)
        })
    );
}

#[test]
fn rejects_local_count_mismatch() {
    let mut plan = base_plan();
    plan.entity_count = 5;
    assert_eq!(
        plan.validate(),
        Err(PlanError::LocalCountMismatch {
            expected: 5,
            found: 3
        })
    );
}

#[test]
fn rejects_column_outside_signature() {
    let mut plan = base_plan();
    plan.groups[0].columns = Box::new([Column::new(comp(99), vec![0u8; 4].into_boxed_slice())]);
    assert_eq!(
        plan.validate(),
        Err(PlanError::ColumnNotInSignature {
            group: 0,
            component: comp(99)
        })
    );
}

#[test]
fn rejects_missing_column_for_declared_component() {
    let mut plan = base_plan();
    plan.groups[0].columns = Box::new([Column::new(comp(1), vec![0u8; 4].into_boxed_slice())]);
    assert_eq!(
        plan.validate(),
        Err(PlanError::ColumnCountMismatch {
            group: 0,
            expected: 2,
            found: 1,
        })
    );
}

#[test]
fn rejects_noncanonical_column_order() {
    let mut plan = base_plan();
    plan.groups[0].columns = Box::new([
        Column::new(comp(2), vec![0u8; 4].into_boxed_slice()),
        Column::new(comp(1), vec![0u8; 4].into_boxed_slice()),
    ]);
    assert_eq!(
        plan.validate(),
        Err(PlanError::ColumnOrderMismatch {
            group: 0,
            column: 0,
            expected: comp(1),
            found: comp(2),
        })
    );
}

#[test]
fn rejects_bad_field_slot() {
    let mut plan = base_plan();
    plan.entity_valued_fields = Box::new([FieldSlot {
        local: LocalEntityId::new(0),
        group: 5,
        column: 0,
        byte_offset: 0,
    }]);
    assert!(matches!(
        plan.validate(),
        Err(PlanError::FieldSlotOutOfRange { .. })
    ));
}

#[test]
fn rejects_unknown_hierarchy_local() {
    let mut plan = base_plan();
    plan.hierarchy = Box::new([(LocalEntityId::new(1), LocalEntityId::new(8))]);
    assert_eq!(
        plan.validate(),
        Err(PlanError::HierarchyUnknownLocal {
            local: LocalEntityId::new(8)
        })
    );
}

#[test]
fn rejects_reserved_base_mismatch() {
    let mut plan = base_plan();
    plan.reserved_local_base = 0;
    assert_eq!(
        plan.validate(),
        Err(PlanError::ReservedBaseMismatch { found: 0 })
    );
}

#[test]
fn requires_one_rooted_hierarchy() {
    let mut plan = base_plan();
    plan.hierarchy = Box::new([(LocalEntityId::new(2), LocalEntityId::new(1))]);
    assert_eq!(
        plan.validate(),
        Err(PlanError::DisconnectedLocal {
            local: LocalEntityId::new(1)
        })
    );

    let mut plan = base_plan();
    plan.hierarchy = Box::new([
        (LocalEntityId::new(1), LocalEntityId::new(0)),
        (LocalEntityId::new(2), LocalEntityId::new(0)),
    ]);
    assert_eq!(plan.validate(), Ok(()));
}

#[test]
fn rejects_root_parent_duplicate_parent_and_cycle() {
    let mut plan = base_plan();
    plan.hierarchy = Box::new([
        (LocalEntityId::new(0), LocalEntityId::new(1)),
        (LocalEntityId::new(1), LocalEntityId::new(0)),
    ]);
    assert_eq!(plan.validate(), Err(PlanError::RootHasParent));

    let mut plan = base_plan();
    plan.hierarchy = Box::new([
        (LocalEntityId::new(1), LocalEntityId::new(0)),
        (LocalEntityId::new(1), LocalEntityId::new(2)),
        (LocalEntityId::new(2), LocalEntityId::new(0)),
    ]);
    assert_eq!(
        plan.validate(),
        Err(PlanError::DuplicateHierarchyChild {
            child: LocalEntityId::new(1)
        })
    );

    let mut plan = base_plan();
    plan.hierarchy = Box::new([
        (LocalEntityId::new(1), LocalEntityId::new(2)),
        (LocalEntityId::new(2), LocalEntityId::new(1)),
    ]);
    assert_eq!(
        plan.validate(),
        Err(PlanError::HierarchyCycle {
            local: LocalEntityId::new(1)
        })
    );
}
