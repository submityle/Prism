//! Unit tests for the `path` module (migrated from `src/path.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/path.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::path::{FieldPath, FieldSegment};
use alloc::string::ToString;
use alloc::vec;

#[test]
fn parses_names_and_indices() {
    let path = FieldPath::parse("transform.translation.0.x").unwrap();
    assert_eq!(
        path.segments(),
        &[
            FieldSegment::name("transform"),
            FieldSegment::name("translation"),
            FieldSegment::Index(0),
            FieldSegment::name("x"),
        ]
    );
    assert_eq!(path.len(), 4);
    assert!(!path.is_empty());
}

#[test]
fn empty_string_is_the_empty_path() {
    let path = FieldPath::parse("").unwrap();
    assert!(path.is_empty());
    assert_eq!(path, FieldPath::new());
}

#[test]
fn rejects_degenerate_and_overflowing_segments() {
    assert_eq!(FieldPath::parse("a..b"), None);
    assert_eq!(FieldPath::parse(".a"), None);
    assert_eq!(FieldPath::parse("a."), None);
    // `4294967296` = 2^32, one past `u32::MAX`.
    assert_eq!(FieldPath::parse("a.4294967296"), None);
}

#[test]
fn canonical_form_round_trips() {
    let text = "transform.translation.0.x";
    let path = FieldPath::parse(text).unwrap();
    assert_eq!(path.to_string(), text);
    assert_eq!(path.to_canonical_string(), text);
    assert_eq!(FieldPath::parse(&path.to_string()).unwrap(), path);
}

#[test]
fn from_segments_and_push_agree() {
    let mut path = FieldPath::from_segments(vec![FieldSegment::name("a")]);
    path.push(FieldSegment::index(2));
    assert_eq!(path.to_string(), "a.2");
}
