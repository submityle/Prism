//! Unit tests for the `streaming` module (migrated from `src/streaming.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/streaming.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::PersistentId;
use crate::residency::ResidencyTier;
use crate::streaming::*;

fn id(value: u128) -> PersistentId {
    PersistentId::from_u128(value)
}

#[test]
fn schedule_is_priority_first_and_budgeted() {
    let scheduler = ResidencyScheduler::new();
    let requests = [
        ResidencyRequest {
            instance: id(2),
            desired: ResidencyTier::Interactive,
            priority: 10,
            entities: 3,
            bytes: 3,
        },
        ResidencyRequest {
            instance: id(1),
            desired: ResidencyTier::Streamed,
            priority: 10,
            entities: 2,
            bytes: 2,
        },
    ];
    let actions = scheduler.schedule(
        &requests,
        ResidencyBudget {
            max_entities: 3,
            max_bytes: 3,
        },
    );
    assert_eq!(actions.len(), 1);
    assert_eq!(actions[0].instance, id(1));
}

#[test]
fn committed_tier_is_used_by_next_frame() {
    let mut scheduler = ResidencyScheduler::new();
    let action = ResidencyAction {
        instance: id(7),
        from: ResidencyTier::Proxy,
        to: ResidencyTier::Streamed,
        entities: 2,
        bytes: 8,
    };
    scheduler.commit_batch(&[action]).unwrap();
    assert_eq!(scheduler.current(id(7)), ResidencyTier::Streamed);
}

#[test]
fn batch_commit_rejects_stale_or_duplicate_actions_without_partial_state() {
    let mut scheduler = ResidencyScheduler::new();
    let first = ResidencyAction {
        instance: id(1),
        from: ResidencyTier::Proxy,
        to: ResidencyTier::Streamed,
        entities: 1,
        bytes: 4,
    };
    let stale = ResidencyAction {
        instance: id(2),
        from: ResidencyTier::Interactive,
        to: ResidencyTier::Proxy,
        entities: 1,
        bytes: 4,
    };
    assert_eq!(
        scheduler.commit_batch(&[first, stale]),
        Err(ResidencyCommitError::StaleSource {
            instance: id(2),
            expected: ResidencyTier::Interactive,
            actual: ResidencyTier::Proxy,
        })
    );
    assert_eq!(scheduler.current(id(1)), ResidencyTier::Proxy);

    let duplicate = ResidencyAction {
        to: ResidencyTier::Interactive,
        ..first
    };
    assert_eq!(
        scheduler.commit_batch(&[first, duplicate]),
        Err(ResidencyCommitError::DuplicateInstance(id(1)))
    );
    assert_eq!(scheduler.current(id(1)), ResidencyTier::Proxy);

    scheduler.commit_batch(&[first]).unwrap();
    assert_eq!(scheduler.current(id(1)), ResidencyTier::Streamed);
}
