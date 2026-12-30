//! Unit tests for the `template` module (migrated from `src/template.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/template.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::overrides::ArchetypeSignature;
use crate::plan::{ArchetypeGroup, InstantiationPlan};
use crate::residency::ResidencyTier;
use crate::template::{NestedSlot, SceneTemplate, TemplateError};
use alloc::boxed::Box;
use prism_asset::StableGuid;

fn guid(seed: u128) -> StableGuid {
    StableGuid::from_u128(seed)
}

/// A valid plan with `n` entities in one empty-signature group.
fn plan_of(n: u32) -> InstantiationPlan {
    let locals: Box<[LocalEntityId]> = (0..n).map(LocalEntityId::new).collect();
    InstantiationPlan {
        entity_count: n,
        groups: Box::new([ArchetypeGroup::new(
            ArchetypeSignature::default(),
            locals,
            Box::new([]),
        )]),
        entity_valued_fields: Box::new([]),
        hierarchy: (1..n)
            .map(|local| (LocalEntityId::new(local), LocalEntityId::new(0)))
            .collect(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

#[test]
fn contains_local_bounds_base_segment_only() {
    let template = SceneTemplate::new(guid(1), plan_of(3));
    assert!(template.contains_local(LocalEntityId::new(0)));
    assert!(template.contains_local(LocalEntityId::new(2)));
    assert!(!template.contains_local(LocalEntityId::new(3)));
    // Reserved ids are never part of the base set.
    assert!(!template.contains_local(LocalEntityId::reserved(0)));
    assert_eq!(template.entity_count(), 3);
}

#[test]
fn names_and_nested_slots_resolve() {
    let mut template = SceneTemplate::new(guid(1), plan_of(4));
    template.names.insert("root", LocalEntityId::new(0));
    template.names.insert("wheel", LocalEntityId::new(3));
    template.nested = Box::new([NestedSlot::new(LocalEntityId::new(1), guid(2))]);
    template.deps = Box::new([guid(2), guid(3)]);

    assert_eq!(template.local_of("wheel"), Some(LocalEntityId::new(3)));
    assert_eq!(template.local_of("missing"), None);
    assert_eq!(
        template.nested_at(LocalEntityId::new(1)),
        Some(&NestedSlot::new(LocalEntityId::new(1), guid(2)))
    );
    assert_eq!(template.nested_at(LocalEntityId::new(2)), None);
    assert_eq!(template.nested_count(), 1);
    assert_eq!(template.dependency_count(), 2);
}

#[test]
fn new_template_starts_empty() {
    let template = SceneTemplate::empty(guid(7));
    assert_eq!(template.nested_count(), 0);
    assert_eq!(template.dependency_count(), 0);
    assert!(template.names.is_empty());
    assert!(template.tiers.is_empty());
    assert_eq!(template.entity_count(), 0);
    assert!(template.plan.validate().is_ok());
}

#[test]
fn validates_overrides_against_the_base_hierarchy() {
    let template = SceneTemplate::new(guid(8), plan_of(2));
    let mut overrides = crate::overrides::OverrideSet::new();
    overrides.push_structural(crate::overrides::StructuralOp::RemoveEntity {
        local: LocalEntityId::new(0),
    });
    assert_eq!(
        template.validate_overrides(&overrides),
        Err(crate::overrides::OverrideError::RemoveEntityHasLiveChild {
            parent: LocalEntityId::new(0),
            child: LocalEntityId::new(1),
        })
    );
}

#[test]
fn validates_descriptor_identity_and_nested_closure() {
    let template_guid = guid(1);
    let mut template = SceneTemplate::new(template_guid, plan_of(2));
    template.names.insert("root", LocalEntityId::new(0));
    template = template.with_tier(LocalEntityId::new(1), ResidencyTier::Proxy);
    template.nested = Box::new([NestedSlot::new(LocalEntityId::new(1), guid(2))]);
    template.deps = Box::new([guid(2)]);
    assert!(template.validate().is_ok());

    template.names.insert("dangling", LocalEntityId::new(2));
    assert_eq!(
        template.validate(),
        Err(TemplateError::InvalidNameTarget(LocalEntityId::new(2)))
    );
}

#[test]
fn rejects_duplicate_nested_roots_and_dependencies() {
    let template_guid = guid(1);
    let mut template = SceneTemplate::new(template_guid, plan_of(2));
    template.nested = Box::new([
        NestedSlot::new(LocalEntityId::new(0), guid(2)),
        NestedSlot::new(LocalEntityId::new(0), guid(3)),
    ]);
    assert_eq!(
        template.validate(),
        Err(TemplateError::DuplicateNestedRoot(LocalEntityId::new(0)))
    );

    template.nested = Box::new([]);
    template.deps = Box::new([guid(2), guid(2)]);
    assert_eq!(
        template.validate(),
        Err(TemplateError::DuplicateDependency(guid(2)))
    );

    template.deps = Box::new([guid(3), guid(2)]);
    assert_eq!(
        template.validate(),
        Err(TemplateError::NonCanonicalDependencyOrder {
            previous: guid(3),
            current: guid(2),
        })
    );

    template.deps = Box::new([]);
    template.nested = Box::new([NestedSlot::new(LocalEntityId::new(0), guid(2))]);
    assert_eq!(
        template.validate(),
        Err(TemplateError::MissingNestedDependency(guid(2)))
    );

    template.deps = Box::new([guid(1)]);
    template.nested = Box::new([]);
    assert_eq!(template.validate(), Err(TemplateError::SelfDependency));

    template.nested = Box::new([NestedSlot::new(LocalEntityId::new(0), guid(1))]);
    assert_eq!(template.validate(), Err(TemplateError::SelfNestedTemplate));
}

#[test]
fn fallible_constructors_validate_before_returning() {
    assert_eq!(
        SceneTemplate::try_empty(StableGuid::NIL),
        Err(TemplateError::NilGuid)
    );
    assert!(SceneTemplate::try_empty(guid(9)).is_ok());
}

#[test]
fn carries_residency_tiers() {
    let template = SceneTemplate::new(guid(1), plan_of(3))
        .with_tier(LocalEntityId::new(2), ResidencyTier::Proxy);
    assert_eq!(
        template.tiers.tier_of(LocalEntityId::new(2)),
        ResidencyTier::Proxy
    );
    assert_eq!(
        template.tiers.tier_of(LocalEntityId::new(0)),
        ResidencyTier::Interactive
    );
}
