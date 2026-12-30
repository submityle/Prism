//! Unit tests for the `persistence_codec` module (migrated from `src/persistence_codec.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/persistence_codec.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::{LocalEntityId, PersistentId};
use crate::overrides::{ArchetypeSignature, ComponentTypeId, OverrideValue, StructuralOp};
use crate::path::{FieldPath, FieldSegment};
use crate::persistence::{PersistedPropertyOverride, SceneInstancePersistence};
use crate::persistence_codec::*;
use prism_asset::StableGuid;
#[test]
fn persistence_snapshot_round_trips_all_record_kinds() {
    let mut path = FieldPath::new();
    path.push(FieldSegment::Name("transform".into()));
    path.push(FieldSegment::Index(2));
    let snapshot = SceneInstancePersistence {
        template: StableGuid::from_u128(7),
        instance: Some(PersistentId::from_u128(8)),
        properties: vec![PersistedPropertyOverride {
            local: LocalEntityId::new(1),
            persistent: None,
            component: ComponentTypeId::from_raw(9),
            path,
            value: OverrideValue::Str("hello".into()),
        }],
        structural: vec![
            StructuralOp::AddEntity {
                local: LocalEntityId::reserved(0),
                parent: LocalEntityId::new(0),
                archetype: ArchetypeSignature::new(vec![ComponentTypeId::from_raw(1)]),
                data: vec![1, 2, 3],
            },
            StructuralOp::AddComponent {
                target: LocalEntityId::new(0),
                component: ComponentTypeId::from_raw(2),
                data: vec![4],
            },
            StructuralOp::RemoveComponent {
                target: LocalEntityId::new(0),
                component: ComponentTypeId::from_raw(3),
            },
            StructuralOp::RemoveEntity {
                local: LocalEntityId::new(4),
            },
        ],
    };
    let encoded = encode_persistence(&snapshot).unwrap();
    assert_eq!(
        decode_persistence(&encoded, PersistenceDecodeLimits::default()).unwrap(),
        snapshot
    );
}

#[test]
fn empty_snapshot_matches_canonical_little_endian_wire_vector() {
    let snapshot = SceneInstancePersistence {
        template: StableGuid::from_u128(0x1716_1514_1312_1110_0f0e_0d0c_0b0a_0908),
        instance: None,
        properties: Vec::new(),
        structural: Vec::new(),
    };
    let expected = [
        b'P', b'R', b'S', b'I', // magic
        1, 0, // wire version
        8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, // GUID LE
        0,  // no instance id
        0, 0, 0, 0, // no property rows
        0, 0, 0, 0, // no structural operations
    ];

    let encoded = encode_persistence(&snapshot).unwrap();
    assert_eq!(encoded, expected);
    assert_eq!(
        decode_persistence(&expected, PersistenceDecodeLimits::default()).unwrap(),
        snapshot
    );
}

#[test]
fn persistence_codec_rejects_truncation_and_budget_overrun() {
    let snapshot = SceneInstancePersistence {
        template: StableGuid::from_u128(1),
        instance: None,
        properties: Vec::new(),
        structural: Vec::new(),
    };
    let encoded = encode_persistence(&snapshot).unwrap();
    assert_eq!(
        decode_persistence(
            &encoded[..encoded.len() - 1],
            PersistenceDecodeLimits::default()
        ),
        Err(PersistenceCodecError::Truncated)
    );
    let limits = PersistenceDecodeLimits {
        max_bytes: encoded.len() - 1,
        ..PersistenceDecodeLimits::default()
    };
    assert_eq!(
        decode_persistence(&encoded, limits),
        Err(PersistenceCodecError::ResourceLimit("snapshot bytes"))
    );
}
