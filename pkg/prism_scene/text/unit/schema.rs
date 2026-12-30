//! Unit tests for the `schema` module (migrated from `src/schema.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/schema.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::schema::*;
use crate::SceneTemplate;
use crate::SCENE_TEMPLATE_SCHEMA;
use prism_asset::StableGuid;

#[test]
fn rejects_missing_steps_and_bounded_chain_overflow() {
    let mut template = SceneTemplate::empty(StableGuid::from_u128(77));
    template.schema = 1;
    let empty = SchemaMigrationRegistry::new();
    assert_eq!(
        empty.migrate(template.clone(), SCENE_TEMPLATE_SCHEMA),
        Err(SchemaMigrationError::MissingStep {
            from: 1,
            target: SCENE_TEMPLATE_SCHEMA
        })
    );
    let registry = SchemaMigrationRegistry::default().with_max_steps(0);
    assert_eq!(
        registry.migrate(template, SCENE_TEMPLATE_SCHEMA),
        Err(SchemaMigrationError::StepLimitExceeded { limit: 0 })
    );
}
