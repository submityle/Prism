//! Unit tests for the `manifest` module (migrated from `src/manifest.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/manifest.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::manifest::*;
use crate::template_codec::TemplateDecodeLimits;
use crate::SceneTemplate;
use prism_asset::StableGuid;

#[test]
fn manifest_round_trip_is_deterministic() {
    let template = SceneTemplate::empty(StableGuid::from_u128(7));
    let manifest = SceneManifest::from_template(&template).unwrap();
    let encoded = encode_manifest(&manifest).unwrap();
    assert_eq!(encoded, encode_manifest(&manifest).unwrap());
    let decoded = decode_manifest(&encoded, ManifestDecodeLimits::default()).unwrap();
    assert_eq!(
        decoded
            .to_template(TemplateDecodeLimits::default())
            .unwrap(),
        template
    );
}

#[test]
fn manifest_rejects_trailing_bytes() {
    let template = SceneTemplate::empty(StableGuid::from_u128(8));
    let manifest = SceneManifest::from_template(&template).unwrap();
    let mut encoded = encode_manifest(&manifest).unwrap();
    encoded.push(1);
    assert_eq!(
        decode_manifest(&encoded, ManifestDecodeLimits::default()),
        Err(ManifestError::TrailingBytes)
    );
}
