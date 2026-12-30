//! Unit tests for the `template_codec` module (migrated from `src/template_codec.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/template_codec.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::identity::LocalEntityId;
use crate::overrides::ArchetypeSignature;
use crate::plan::{ArchetypeGroup, InstantiationPlan};
use crate::plan_codec::encode_plan;
use crate::residency::ResidencyTier;
use crate::template::NestedSlot;
use crate::template::SceneTemplate;
use crate::template_codec::*;
use alloc::boxed::Box;
use prism_asset::StableGuid;

fn template() -> SceneTemplate {
    let plan = InstantiationPlan {
        entity_count: 1,
        groups: Box::new([ArchetypeGroup::new(
            ArchetypeSignature::default(),
            Box::new([LocalEntityId::new(0)]),
            Box::new([]),
        )]),
        entity_valued_fields: Box::new([]),
        hierarchy: Box::new([]),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    };
    let mut value = SceneTemplate::new(StableGuid::from_u128(1), plan);
    value.names.insert("root", LocalEntityId::new(0));
    value.nested = Box::new([NestedSlot::new(
        LocalEntityId::new(0),
        StableGuid::from_u128(2),
    )]);
    value.tiers.set(LocalEntityId::new(0), ResidencyTier::Proxy);
    value.deps = Box::new([StableGuid::from_u128(2)]);
    value
}

#[test]
fn round_trip_is_deterministic() {
    let value = template();
    let encoded = encode_template(&value).unwrap();
    assert_eq!(encoded, encode_template(&value).unwrap());
    assert_eq!(
        decode_template(&encoded, TemplateDecodeLimits::default()).unwrap(),
        value
    );
}

#[test]
fn rejects_truncation_and_trailing_bytes() {
    let encoded = encode_template(&template()).unwrap();
    assert_eq!(
        decode_template(
            &encoded[..encoded.len() - 1],
            TemplateDecodeLimits::default()
        ),
        Err(TemplateCodecError::Truncated)
    );
    let mut trailing = encoded;
    trailing.push(0);
    assert_eq!(
        decode_template(&trailing, TemplateDecodeLimits::default()),
        Err(TemplateCodecError::TrailingBytes)
    );
}

#[test]
fn enforces_decode_limits_and_wire_headers() {
    let encoded = encode_template(&template()).unwrap();
    let tiny = TemplateDecodeLimits {
        max_bytes: encoded.len() - 1,
        ..TemplateDecodeLimits::default()
    };
    assert_eq!(
        decode_template(&encoded, tiny),
        Err(TemplateCodecError::ResourceLimit("template bytes"))
    );
    let mut bad_magic = encoded.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        decode_template(&bad_magic, TemplateDecodeLimits::default()),
        Err(TemplateCodecError::BadMagic)
    );
    let mut bad_version = encoded;
    bad_version[4..6].copy_from_slice(&3u16.to_le_bytes());
    assert_eq!(
        decode_template(&bad_version, TemplateDecodeLimits::default()),
        Err(TemplateCodecError::UnsupportedVersion(3))
    );
}

#[test]
fn rejects_invalid_template_after_decode() {
    let mut value = template();
    value.nested[0] = NestedSlot::new(LocalEntityId::new(1), StableGuid::from_u128(3));
    let encoded = encode_template(&template()).unwrap();
    let _ = value;
    let mut invalid = encoded;
    // Replace the nested root while preserving the wire shape.
    let root_offset = 4 + 2 + 16 + 4 + 4 + encode_plan(&template().plan).unwrap().len() + 4 + 4 + 4;
    invalid[root_offset..root_offset + 4].copy_from_slice(&1u32.to_le_bytes());
    assert!(matches!(
        decode_template(&invalid, TemplateDecodeLimits::default()),
        Err(TemplateCodecError::InvalidTemplate(_))
    ));
}

#[test]
fn decodes_legacy_wire_v1_as_content_schema_v1() {
    let current = encode_template(&template()).unwrap();
    let mut legacy = current[..22].to_vec();
    legacy[4..6].copy_from_slice(&1u16.to_le_bytes());
    legacy.extend_from_slice(&current[26..]);
    let decoded = decode_template(&legacy, TemplateDecodeLimits::default()).unwrap();
    assert_eq!(decoded.schema, 1);
    assert_eq!(
        crate::SchemaMigrationRegistry::default()
            .migrate(decoded, crate::SCENE_TEMPLATE_SCHEMA)
            .unwrap()
            .schema,
        crate::SCENE_TEMPLATE_SCHEMA
    );
}
