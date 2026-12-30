//! Unit tests for the `residency` module (migrated from `src/residency.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/residency.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::residency::{ResidencyPlan, ResidencyTier};
use alloc::vec::Vec;

#[test]
fn default_tier_is_interactive() {
    let plan = ResidencyPlan::new();
    assert_eq!(
        plan.tier_of(LocalEntityId::new(0)),
        ResidencyTier::Interactive
    );
    assert_eq!(ResidencyTier::default(), ResidencyTier::Interactive);
}

#[test]
fn annotations_override_the_default() {
    let mut plan = ResidencyPlan::new();
    assert!(plan.is_empty());
    plan.set(LocalEntityId::new(3), ResidencyTier::Proxy);
    plan.set(LocalEntityId::new(1), ResidencyTier::Streamed);
    assert_eq!(plan.len(), 2);
    assert_eq!(plan.tier_of(LocalEntityId::new(3)), ResidencyTier::Proxy);
    assert_eq!(plan.tier_of(LocalEntityId::new(1)), ResidencyTier::Streamed);
    assert_eq!(
        plan.tier_of(LocalEntityId::new(2)),
        ResidencyTier::Interactive
    );
    assert_eq!(plan.explicit(LocalEntityId::new(2)), None);
}

#[test]
fn iterates_sorted_by_local_id() {
    let mut plan = ResidencyPlan::new();
    plan.set(LocalEntityId::new(5), ResidencyTier::Proxy);
    plan.set(LocalEntityId::new(2), ResidencyTier::Streamed);
    let order: Vec<u32> = plan.iter().map(|(id, _)| id.index()).collect();
    assert_eq!(order, [2, 5]);
}

#[test]
fn reannotating_returns_previous() {
    let mut plan = ResidencyPlan::new();
    assert_eq!(plan.set(LocalEntityId::new(0), ResidencyTier::Proxy), None);
    assert_eq!(
        plan.set(LocalEntityId::new(0), ResidencyTier::Streamed),
        Some(ResidencyTier::Proxy)
    );
}
