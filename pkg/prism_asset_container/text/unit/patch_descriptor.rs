//! Descriptor codec tests for `crate::patch`.
//!
//! Mounted from `src/patch.rs` via `#[path]` so the production module carries no
//! inline test block (CODE_RULES §8.3).

use super::*;

#[test]
fn descriptor_round_trips_and_is_canonical() {
    let descriptor = RuntimePatchDescriptor::new(
        4,
        5,
        [1; 32],
        [2; 32],
        [3; 32],
        [4; 32],
        [5; 32],
        vec![StableGuid::from_u128(3), StableGuid::from_u128(9)],
    )
    .expect("fixture is valid");
    let encoded = descriptor.encode().expect("valid descriptor encodes");
    assert_eq!(
        RuntimePatchDescriptor::decode(&encoded).expect("own encoding decodes"),
        descriptor
    );
}

#[test]
fn descriptor_rejects_rollback_duplicate_and_tampering() {
    assert_eq!(
        RuntimePatchDescriptor::new(5, 5, [0; 32], [0; 32], [0; 32], [0; 32], [0; 32], vec![]),
        Err(PatchDescriptorError::TargetNotNewer { base: 5, target: 5 })
    );
    assert_eq!(
        RuntimePatchDescriptor::new(
            1,
            2,
            [0; 32],
            [0; 32],
            [0; 32],
            [0; 32],
            [0; 32],
            vec![StableGuid::from_u128(2), StableGuid::from_u128(2)],
        ),
        Err(PatchDescriptorError::NonCanonicalGuids)
    );
    let descriptor =
        RuntimePatchDescriptor::new(1, 2, [0; 32], [0; 32], [0; 32], [0; 32], [0; 32], vec![])
            .expect("fixture is valid");
    let mut encoded = descriptor.encode().expect("valid descriptor encodes");
    encoded[20] ^= 1;
    assert_eq!(
        RuntimePatchDescriptor::decode(&encoded),
        Err(PatchDescriptorError::HashMismatch)
    );
}

#[test]
fn every_truncated_prefix_is_rejected_without_panicking() {
    let descriptor = RuntimePatchDescriptor::new(
        9,
        10,
        [7; 32],
        [8; 32],
        [9; 32],
        [10; 32],
        [11; 32],
        vec![StableGuid::from_u128(1), StableGuid::from_u128(5)],
    )
    .expect("fixture is valid");
    let encoded = descriptor.encode().expect("valid descriptor encodes");
    for cut in 0..encoded.len() {
        let error = RuntimePatchDescriptor::decode(&encoded[..cut])
            .expect_err("a truncated prefix can never decode");
        // Below the header+digest floor the length check fires first; above it the
        // whole-envelope digest is verified before any field is read, so the digest
        // catches the truncation. Both are typed refusals, and neither reads past
        // the end of the slice.
        if cut < HEADER_LEN + HASH_LEN {
            assert_eq!(
                error,
                PatchDescriptorError::Truncated,
                "prefix {cut} must report Truncated"
            );
        } else {
            assert_eq!(
                error,
                PatchDescriptorError::HashMismatch,
                "prefix {cut} must report HashMismatch"
            );
        }
    }
}

#[test]
fn a_trailing_byte_is_rejected_as_non_canonical() {
    let descriptor =
        RuntimePatchDescriptor::new(1, 2, [0; 32], [0; 32], [0; 32], [0; 32], [0; 32], vec![])
            .expect("fixture is valid");
    let mut encoded = descriptor.encode().expect("valid descriptor encodes");
    encoded.push(0);
    assert_eq!(
        RuntimePatchDescriptor::decode(&encoded),
        Err(PatchDescriptorError::HashMismatch)
    );
}
