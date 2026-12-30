//! Unit tests for the `identity` module (migrated from `src/identity.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/identity.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::{LocalEntityId, NameTable, PersistentId, PersistentIdBuilder};
use alloc::vec::Vec;
use prism_asset::StableGuid;

fn guid(seed: u128) -> StableGuid {
    StableGuid::from_u128(seed)
}

#[test]
fn local_entity_id_segments_do_not_overlap() {
    assert!(!LocalEntityId::new(0).is_reserved());
    assert!(!LocalEntityId::new(LocalEntityId::RESERVED_BASE - 1).is_reserved());
    assert!(LocalEntityId::reserved(0).is_reserved());
    assert_eq!(
        LocalEntityId::reserved(0).index(),
        LocalEntityId::RESERVED_BASE
    );
    assert_eq!(
        LocalEntityId::reserved(5).index(),
        LocalEntityId::RESERVED_BASE + 5
    );
}

#[test]
fn checked_reserved_rejects_offsets_that_would_overflow() {
    assert_eq!(
        LocalEntityId::checked_reserved(LocalEntityId::MAX_RESERVED_OFFSET),
        Some(LocalEntityId::new(u32::MAX))
    );
    assert_eq!(LocalEntityId::checked_reserved(u32::MAX), None);
}

#[test]
#[should_panic(expected = "reserved local entity offset is out of range")]
fn reserved_rejects_offsets_that_would_wrap() {
    let _ = LocalEntityId::reserved(u32::MAX);
}

#[test]
fn persistent_id_is_deterministic_and_order_sensitive() {
    let chain = [guid(1), guid(2)];
    let path = [LocalEntityId::new(3), LocalEntityId::new(7)];
    let a = PersistentId::derive(&chain, &path);
    let b = PersistentId::derive(&chain, &path);
    assert_eq!(a, b, "same inputs derive the same id");
    assert!(!a.is_nil());

    // A different local path yields a different id.
    let other = PersistentId::derive(&chain, &[LocalEntityId::new(3)]);
    assert_ne!(a, other);

    // A different chain yields a different id.
    let other_chain = PersistentId::derive(&[guid(1), guid(9)], &path);
    assert_ne!(a, other_chain);
}

#[test]
fn chain_and_path_split_is_unambiguous() {
    // Moving a byte between "chain" and "path" must not collide: the
    // separator plus fixed-width encoding prevents it.
    let chain_a = [guid(0)];
    let path_a = [LocalEntityId::new(0x0102_0304)];
    let chain_b = [guid(0)];
    let path_b = [LocalEntityId::new(0x0102_0304)];
    assert_eq!(
        PersistentId::derive(&chain_a, &path_a),
        PersistentId::derive(&chain_b, &path_b)
    );

    // An empty chain with one path step differs from a one-GUID chain with
    // an empty path.
    let with_guid = PersistentId::derive(&[guid(0)], &[]);
    let with_path = PersistentId::derive(&[], &[LocalEntityId::new(0)]);
    assert_ne!(with_guid, with_path);
}

#[test]
fn builder_matches_derive() {
    let chain = [guid(42), guid(99)];
    let path = [LocalEntityId::new(1), LocalEntityId::new(2)];
    let built = PersistentIdBuilder::new()
        .template(chain[0])
        .template(chain[1])
        .local(path[0])
        .local(path[1])
        .finish();
    assert_eq!(built, PersistentId::derive(&chain, &path));
}

#[test]
fn round_trips_raw_value() {
    let id = PersistentId::from_u128(0xdead_beef_0000_0000_0000_0000_cafe_f00d);
    assert_eq!(id.to_u128(), 0xdead_beef_0000_0000_0000_0000_cafe_f00d);
    assert!(!id.is_nil());
    assert!(PersistentId::NIL.is_nil());
}

#[test]
fn name_table_resolves_and_iterates_sorted() {
    let mut names = NameTable::new();
    assert!(names.is_empty());
    names.insert("root", LocalEntityId::new(0));
    names.insert("wheel", LocalEntityId::new(4));
    names.insert("axle", LocalEntityId::new(2));

    assert_eq!(names.len(), 3);
    assert_eq!(names.get("wheel"), Some(LocalEntityId::new(4)));
    assert_eq!(names.get("missing"), None);
    assert!(names.contains("root"));

    let order: Vec<&str> = names.iter().map(|(n, _)| n).collect();
    assert_eq!(order, ["axle", "root", "wheel"]);

    // Re-inserting a name returns the previous binding.
    assert_eq!(
        names.insert("root", LocalEntityId::new(8)),
        Some(LocalEntityId::new(0))
    );
    assert_eq!(names.get("root"), Some(LocalEntityId::new(8)));
}
