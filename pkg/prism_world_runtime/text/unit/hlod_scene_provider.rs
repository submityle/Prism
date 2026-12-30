//! The real HLOD adapter: resident proxies read out of published container
//! scene templates.
//!
//! The fixture is a memory-backed container with two routed templates, so every
//! assertion here is evidence that the adapter goes through the same
//! `with_scene_template_body` path the scene-template bridge uses — including
//! the owned fallback a memory container forces.

use alloc::vec;
use alloc::vec::Vec;

use prism_asset::StableGuid;
use prism_asset_container::{
    ContainerReader, ContainerWriter, ManifestMetadata, OverlaySet, RuntimeManifest,
};
use prism_ecs::component::Component;
use prism_scene::{
    encode_template, ArchetypeGroup, ArchetypeSignature, Column, ComponentTypeId,
    InstantiationPlan, LocalEntityId, ResidencyPlan, SceneTemplate, TemplateDecodeLimits,
    SCENE_TEMPLATE_KIND, SCENE_TEMPLATE_SCHEMA,
};

use crate::{
    HlodAssetKey, HlodProviderBudget, HlodProviderError, HlodProxyProvider, HlodProxyReadError,
    HlodResidencyProvider, HlodSceneProxyGeometry, HlodSceneProxyMode, HlodSceneProxyRoute,
    HlodSceneProxySummary, HlodSceneTemplateReader, SceneTemplateRoute,
};

/// Marker component of the fixture column; the payload bits stay opaque.
#[derive(Debug)]
struct ProxyMarker;

impl Component for ProxyMarker {}

/// Bytes per fixture row: a value plus a target slot.
const ROW: usize = 8;
/// Column bytes of every fixture template (two rows, one column).
const COLUMN_BYTES: u64 = (2 * ROW) as u64;

fn column_blob(seed: u32) -> Vec<u8> {
    let mut blob = Vec::with_capacity(2 * ROW);
    for value in [seed, seed + 1] {
        let mut row = [0u8; ROW];
        row[..4].copy_from_slice(&value.to_le_bytes());
        blob.extend_from_slice(&row);
    }
    blob
}

fn plan(seed: u32) -> InstantiationPlan {
    let component = ComponentTypeId::of::<ProxyMarker>();
    InstantiationPlan {
        entity_count: 2,
        groups: vec![ArchetypeGroup::new(
            ArchetypeSignature::new(vec![component]),
            vec![LocalEntityId::new(0), LocalEntityId::new(1)].into_boxed_slice(),
            vec![Column::new(component, column_blob(seed))].into_boxed_slice(),
        )]
        .into_boxed_slice(),
        hierarchy: vec![(LocalEntityId::new(1), LocalEntityId::new(0))].into_boxed_slice(),
        entity_valued_fields: Vec::new().into_boxed_slice(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

fn template(seed: u32) -> SceneTemplate {
    SceneTemplate {
        guid: StableGuid::from_u128(0x5151 + u128::from(seed)),
        schema: SCENE_TEMPLATE_SCHEMA,
        plan: plan(seed),
        names: Default::default(),
        nested: Vec::new().into_boxed_slice(),
        deps: Vec::new().into_boxed_slice(),
        tiers: ResidencyPlan::new(),
    }
}

/// Two memory-backed container routes, one per fixture template.
struct Routed {
    manifest: RuntimeManifest,
    overlays: OverlaySet,
    guids: [StableGuid; 2],
}

fn routed() -> Routed {
    let templates = [template(11), template(22)];
    let mut overlays = OverlaySet::new();
    let mut guids = [StableGuid::NIL; 2];
    for (index, template) in templates.iter().enumerate() {
        let payload = encode_template(template).expect("fixture template encodes");
        let mut writer = ContainerWriter::new();
        writer
            .add(template.guid, payload)
            .expect("fixture container entry");
        let reader = ContainerReader::new(writer.finish().expect("fixture container"))
            .expect("memory reader");
        let name = if index == 0 { "scene0" } else { "scene1" };
        overlays.mount(name, 10, reader);
        guids[index] = template.guid;
    }
    let mut manifest = overlays
        .runtime_manifest()
        .expect("fixture runtime manifest");
    for (index, guid) in guids.iter().enumerate() {
        manifest
            .set_metadata(
                *guid,
                ManifestMetadata {
                    kind: SCENE_TEMPLATE_KIND,
                    schema: SCENE_TEMPLATE_SCHEMA,
                    ..ManifestMetadata::default()
                },
            )
            .expect("fixture metadata");
        assert!(index < 2);
    }
    Routed {
        manifest,
        overlays,
        guids,
    }
}

fn key(cluster_id: u64, level: u32) -> HlodAssetKey {
    HlodAssetKey::new(cluster_id, level)
}

fn route(asset: HlodAssetKey, guid: StableGuid, declared_bytes: u64) -> HlodSceneProxyRoute {
    HlodSceneProxyRoute::new(
        asset,
        SceneTemplateRoute::new(guid, u64::MAX, TemplateDecodeLimits::default()),
        declared_bytes,
    )
}

/// A reader routing two assets at the two fixture templates.
fn reader() -> HlodSceneTemplateReader {
    let routed = routed();
    let mut reader = HlodSceneTemplateReader::new(routed.manifest, routed.overlays);
    reader.route(route(key(1, 0), routed.guids[0], COLUMN_BYTES));
    reader.route(route(key(2, 0), routed.guids[1], COLUMN_BYTES));
    reader
}

#[test]
fn summary_mode_reports_the_template_identity_and_charges_its_columns() {
    let mut provider = HlodResidencyProvider::new(reader(), HlodProviderBudget::new(4, 4, 1024, 4));
    let outcome = provider.load(key(1, 0)).expect("the routed template loads");
    assert!(!outcome.is_reused());
    let handle = outcome.handle();
    assert_eq!(handle.byte_len(), COLUMN_BYTES);

    let HlodSceneProxyGeometry::Summary(summary) = handle.geometry() else {
        panic!("the default mode is a summary");
    };
    assert_eq!(
        summary,
        &HlodSceneProxySummary {
            guid: StableGuid::from_u128(0x5151 + 11),
            schema: SCENE_TEMPLATE_SCHEMA,
            entity_count: 2,
            column_bytes: COLUMN_BYTES,
            digest: summary.digest,
        }
    );
    assert_ne!(summary.digest, 0, "the digest covers the column bytes");

    let second = provider.load(key(2, 0)).expect("the second route loads");
    let second_handle = second.handle();
    let HlodSceneProxyGeometry::Summary(other) = second_handle.geometry() else {
        panic!("the default mode is a summary");
    };
    assert_ne!(
        summary.digest, other.digest,
        "different columns produce different digests"
    );
    assert_eq!(
        provider.usage().counters.reads,
        2,
        "each asset is decoded once"
    );

    // The bridge counts what it did: a memory container cannot be borrowed.
    let stats = provider.reader().stats();
    assert_eq!(stats.owned_fallbacks, 2);
    assert_eq!(stats.borrowed_hits, 0);
    assert_eq!(stats.memory_fallbacks, 2);
    assert_eq!(stats.column_bytes, 2 * COLUMN_BYTES);
}

#[test]
fn payload_mode_hands_back_the_concatenated_columns() {
    let mut reader = reader();
    reader.set_mode(HlodSceneProxyMode::Payload);
    let mut provider = HlodResidencyProvider::new(reader, HlodProviderBudget::new(4, 4, 1024, 4));
    let handle = provider
        .load(key(1, 0))
        .expect("the routed template loads")
        .handle();

    let HlodSceneProxyGeometry::Payload(bytes) = handle.geometry() else {
        panic!("payload mode hands back bytes");
    };
    assert_eq!(bytes.as_slice().len() as u64, COLUMN_BYTES);
    assert_eq!(bytes.as_slice(), column_blob(11).as_slice());
    assert_eq!(handle.byte_len(), COLUMN_BYTES);
    assert_eq!(provider.usage().bytes, COLUMN_BYTES);
}

#[test]
fn unloading_a_proxy_proves_the_columns_are_gone() {
    let mut provider = HlodResidencyProvider::new(reader(), HlodProviderBudget::new(4, 4, 1024, 4));
    let handle = provider
        .load(key(1, 0))
        .expect("the routed template loads")
        .handle();
    assert!(matches!(
        provider.unload(key(1, 0)),
        Err(HlodProviderError::StillReferenced { references: 1, .. })
    ));
    assert_eq!(provider.usage().destroyed, 0);

    drop(handle);
    match provider
        .unload(key(1, 0))
        .expect("the last reference is gone")
    {
        crate::HlodUnloadOutcome::Released {
            key: released,
            bytes,
        } => {
            assert_eq!(released, key(1, 0));
            assert_eq!(bytes, COLUMN_BYTES);
        }
        other => panic!("unexpected unload outcome: {other:?}"),
    }
    assert_eq!(provider.usage().destroyed, 1);
    assert_eq!(provider.usage().bytes, 0);
    assert!(
        provider.reader().failures().is_empty(),
        "a clean unload records no failure"
    );
}

#[test]
fn an_unrouted_asset_fails_closed_without_a_reservation() {
    let mut provider = HlodResidencyProvider::new(reader(), HlodProviderBudget::new(4, 4, 1024, 4));
    let before = provider.usage().handles;
    assert_eq!(
        provider.load(key(9, 1)).expect_err("no route exists"),
        HlodProviderError::Read(HlodProxyReadError::UnknownAsset { key: key(9, 1) })
    );
    assert_eq!(provider.usage().handles, before);
    assert_eq!(provider.usage().bytes, 0);
}

#[test]
fn a_route_bound_below_the_column_bytes_fails_closed() {
    let routed = routed();
    let mut reader = HlodSceneTemplateReader::new(routed.manifest, routed.overlays);
    reader.route(route(key(1, 0), routed.guids[0], COLUMN_BYTES / 2));
    let mut provider = HlodResidencyProvider::new(reader, HlodProviderBudget::new(4, 4, 1024, 4));

    assert_eq!(
        provider
            .load(key(1, 0))
            .expect_err("the payload exceeds the declared bound"),
        HlodProviderError::Read(HlodProxyReadError::PayloadTooLarge {
            key: key(1, 0),
            actual: COLUMN_BYTES,
            limit: COLUMN_BYTES / 2,
        })
    );
    assert_eq!(provider.usage().handles, 0, "nothing was published");
    assert_eq!(provider.usage().bytes, 0);
    assert_eq!(
        provider
            .reader()
            .failures()
            .iter()
            .map(|(key, code)| (*key, *code))
            .collect::<Vec<_>>(),
        vec![(key(1, 0), crate::HLOD_SCENE_PROXY_CODE_PAYLOAD_TOO_LARGE)],
        "the adapter keeps the classified code for the host to log"
    );
}

#[test]
fn a_payload_that_is_not_a_template_is_classified_not_panicked() {
    let mut overlays = OverlaySet::new();
    let guid = StableGuid::from_u128(0x9999);
    let mut writer = ContainerWriter::new();
    writer
        .add(guid, vec![0u8; COLUMN_BYTES as usize])
        .expect("fixture container entry");
    let container =
        ContainerReader::new(writer.finish().expect("fixture container")).expect("memory reader");
    overlays.mount("corrupt", 10, container);
    let mut manifest = overlays
        .runtime_manifest()
        .expect("fixture runtime manifest");
    manifest
        .set_metadata(
            guid,
            ManifestMetadata {
                kind: SCENE_TEMPLATE_KIND,
                schema: SCENE_TEMPLATE_SCHEMA,
                ..ManifestMetadata::default()
            },
        )
        .expect("fixture metadata");

    let mut reader = HlodSceneTemplateReader::new(manifest, overlays);
    reader.route(route(key(1, 0), guid, COLUMN_BYTES));
    let mut provider = HlodResidencyProvider::new(reader, HlodProviderBudget::new(4, 4, 1024, 4));

    let error = match provider.load(key(1, 0)) {
        Ok(_) => panic!("a zeroed payload is not a scene template"),
        Err(error) => error,
    };
    let HlodProviderError::Read(HlodProxyReadError::Source { key: failed, code }) = error else {
        panic!("the adapter classifies bridge failures as a stable code: {error:?}");
    };
    assert_eq!(failed, key(1, 0));
    assert!(
        code == crate::HLOD_SCENE_PROXY_CODE_TEMPLATE
            || code == crate::HLOD_SCENE_PROXY_CODE_INVALID_TEMPLATE,
        "a decode failure keeps its own code, got {code}"
    );
    assert_eq!(provider.usage().handles, 0, "nothing was published");
    assert_eq!(
        provider
            .reader()
            .failures()
            .iter()
            .map(|(key, code)| (*key, *code))
            .collect::<Vec<_>>(),
        vec![(key(1, 0), crate::HLOD_SCENE_PROXY_CODE_TEMPLATE)]
    );
}
