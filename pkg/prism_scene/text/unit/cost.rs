//! Unit tests for the `cost` module (migrated from `src/cost.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/cost.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::overrides::ArchetypeSignature;
use crate::plan::InstantiationPlan;
use crate::plan::{ArchetypeGroup, Column};
use alloc::boxed::Box;
use alloc::vec;

#[test]
fn counts_plan_work_without_decoding_columns() {
    let plan = InstantiationPlan {
        entity_count: 2,
        groups: Box::new([ArchetypeGroup::new(
            ArchetypeSignature::default(),
            Box::new([LocalEntityId::new(0), LocalEntityId::new(1)]),
            Box::new([]),
        )]),
        entity_valued_fields: Box::new([]),
        hierarchy: Box::new([(LocalEntityId::new(1), LocalEntityId::new(0))]),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    };
    let cost = plan.cost();
    assert_eq!(cost.entities, 2);
    assert_eq!(cost.hierarchy_edges, 1);
    assert_eq!(cost.work_units(), 3);
}

#[test]
fn payload_bytes_are_summed_across_columns() {
    let component = crate::ComponentTypeId::from_raw(1);
    let plan = InstantiationPlan {
        entity_count: 1,
        groups: Box::new([ArchetypeGroup::new(
            ArchetypeSignature::new(vec![component]),
            Box::new([LocalEntityId::new(0)]),
            Box::new([Column::new(component, vec![1, 2, 3])]),
        )]),
        entity_valued_fields: Box::new([]),
        hierarchy: Box::new([]),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    };
    assert_eq!(plan.cost().payload_bytes, 3);
}
