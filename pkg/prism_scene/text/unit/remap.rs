//! Unit tests for the `remap` module (migrated from `src/remap.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/remap.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::remap::RemapTable;
use prism_ecs::entity::Entity;

fn entity(index: u32, generation: u32) -> Entity {
    Entity::from_bits((u64::from(generation) << 32) | u64::from(index))
        .expect("generation is non-zero")
}

#[test]
fn push_base_assigns_sequential_ids() {
    let mut table = RemapTable::new();
    assert!(table.is_empty());
    let a = table.push_base(entity(10, 1));
    let b = table.push_base(entity(11, 1));
    assert_eq!(a, LocalEntityId::new(0));
    assert_eq!(b, LocalEntityId::new(1));
    assert_eq!(table.get(a), Some(entity(10, 1)));
    assert_eq!(table.get(b), Some(entity(11, 1)));
    assert_eq!(table.base_len(), 2);
    assert_eq!(table.get(LocalEntityId::new(2)), None);
}

#[test]
fn reserved_segment_is_independent_of_base() {
    let mut table = RemapTable::new();
    table.push_base(entity(0, 1));
    table.push_base(entity(1, 1));

    assert!(table.set_reserved(0, entity(100, 2)));
    assert!(table.set_reserved(1, entity(101, 2)));
    assert_eq!(table.get(LocalEntityId::reserved(0)), Some(entity(100, 2)));
    assert_eq!(table.get(LocalEntityId::reserved(1)), Some(entity(101, 2)));
    // Reserved ids do not disturb the base run.
    assert_eq!(table.get(LocalEntityId::new(0)), Some(entity(0, 1)));
    assert_eq!(table.base_len(), 2);
    assert_eq!(table.reserved_len(), 2);
    assert_eq!(table.len(), 4);
}

#[test]
fn set_routes_by_segment_and_rejects_gaps() {
    let mut table = RemapTable::new();
    assert!(table.set(LocalEntityId::new(0), entity(5, 1)));
    // Exactly one past the end appends.
    assert!(table.set(LocalEntityId::new(1), entity(6, 1)));
    // A gap is rejected.
    assert!(!table.set(LocalEntityId::new(3), entity(9, 1)));

    // Reserved: offset 0 ok, offset 2 (gap) rejected.
    assert!(table.set(LocalEntityId::reserved(0), entity(7, 1)));
    assert!(!table.set(LocalEntityId::reserved(2), entity(8, 1)));
}

#[test]
fn overwrite_keeps_position() {
    let mut table = RemapTable::new();
    table.push_base(entity(0, 1));
    assert!(table.set(LocalEntityId::new(0), entity(0, 2)));
    assert_eq!(table.get(LocalEntityId::new(0)), Some(entity(0, 2)));
    assert_eq!(table.base_len(), 1);
}
