//! Routed scene-template loads that cannot borrow container bytes: the owned
//! fallback is counted, the route contract still rejects bad payloads, and
//! corrupt input fails closed instead of panicking.

use alloc::vec;
use alloc::vec::Vec;

use prism_asset::StableGuid;
use prism_asset_container::{
    ContainerReader, ContainerWriter, ManifestMetadata, OverlaySet, RuntimeManifest,
};
use prism_ecs::component::Component;
use prism_scene::{
    encode_template, ArchetypeGroup, ArchetypeSignature, Column, ComponentTypeId,
    InstantiationPlan, LocalEntityId, ResidencyPlan, SceneTemplate, SchemaMigrationRegistry,
    TemplateDecodeLimits, TemplateError, SCENE_TEMPLATE_KIND, SCENE_TEMPLATE_SCHEMA,
};

use crate::{
    load_scene_template_report, with_scene_template_body, SceneTemplateBodyError,
    SceneTemplateLoadError, SceneTemplateLoadStats, SceneTemplateMappedSpan, SceneTemplateRoute,
};

/// Component id carried by the fixture column; the payload bits stay opaque.
#[derive(Debug)]
struct BorrowMarker;

impl Component for BorrowMarker {}

/// Bytes per fixture row: a value plus a target slot.
const ROW: usize = 8;

fn row(value: u32) -> [u8; ROW] {
    let mut bytes = [0u8; ROW];
    bytes[..4].copy_from_slice(&value.to_le_bytes());
    bytes
}

fn column_blob() -> Vec<u8> {
    let mut blob = Vec::with_capacity(2 * ROW);
    blob.extend_from_slice(&row(11));
    blob.extend_from_slice(&row(22));
    blob
}

fn plan() -> InstantiationPlan {
    let component = ComponentTypeId::of::<BorrowMarker>();
    InstantiationPlan {
        entity_count: 2,
        groups: vec![ArchetypeGroup::new(
            ArchetypeSignature::new(vec![component]),
            vec![LocalEntityId::new(0), LocalEntityId::new(1)].into_boxed_slice(),
            vec![Column::new(component, column_blob())].into_boxed_slice(),
        )]
        .into_boxed_slice(),
        hierarchy: vec![(LocalEntityId::new(1), LocalEntityId::new(0))].into_boxed_slice(),
        entity_valued_fields: Vec::new().into_boxed_slice(),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

fn sample(deps: Vec<StableGuid>) -> SceneTemplate {
    SceneTemplate {
        guid: StableGuid::from_u128(0x5151),
        schema: SCENE_TEMPLATE_SCHEMA,
        plan: plan(),
        names: Default::default(),
        nested: Vec::new().into_boxed_slice(),
        deps: deps.into_boxed_slice(),
        tiers: ResidencyPlan::new(),
    }
}

/// One memory-backed container route carrying a single template entry.
struct Routed {
    manifest: RuntimeManifest,
    overlays: OverlaySet,
    guid: StableGuid,
    payload: Vec<u8>,
}

fn routed(
    template: &SceneTemplate,
    payload_override: Option<Vec<u8>>,
    schema: u32,
    hard_dependencies: Vec<StableGuid>,
) -> Routed {
    let payload = payload_override
        .unwrap_or_else(|| encode_template(template).expect("fixture template encodes"));
    let guid = template.guid;
    let mut writer = ContainerWriter::new();
    writer.add(guid, payload.clone()).expect("fixture entry");
    let reader =
        ContainerReader::new(writer.finish().expect("fixture container")).expect("memory reader");
    let mut overlays = OverlaySet::new();
    overlays.mount("scene", 10, reader);
    let mut manifest = overlays
        .runtime_manifest()
        .expect("fixture runtime manifest");
    manifest
        .set_metadata(
            guid,
            ManifestMetadata {
                kind: SCENE_TEMPLATE_KIND,
                hard_dependencies,
                schema,
                ..ManifestMetadata::default()
            },
        )
        .expect("fixture metadata");
    Routed {
        manifest,
        overlays,
        guid,
        payload,
    }
}

fn route(routed: &Routed) -> SceneTemplateRoute {
    SceneTemplateRoute::new(routed.guid, u64::MAX, TemplateDecodeLimits::default())
}

/// A memory-backed container cannot expose mapped bytes, so the load falls back
/// to owned columns and says so instead of claiming a zero-copy delivery.
#[test]
fn memory_backed_load_counts_one_owned_fallback() {
    let expected = sample(Vec::new());
    let routed = routed(&expected, None, SCENE_TEMPLATE_SCHEMA, Vec::new());
    let loaded = load_scene_template_report(
        &routed.manifest,
        &routed.overlays,
        route(&routed),
        &SchemaMigrationRegistry::default(),
    )
    .expect("memory route loads");

    assert_eq!(loaded.stats.borrowed_hits, 0);
    assert_eq!(loaded.stats.owned_fallbacks, 1);
    assert_eq!(loaded.stats.memory_fallbacks, 1);
    assert_eq!(loaded.stats.compressed_fallbacks, 0);
    assert_eq!(loaded.stats.migration_fallbacks, 0);
    assert_eq!(loaded.stats.decoded_bytes, routed.payload.len() as u64);
    assert_eq!(loaded.stats.column_bytes, (2 * ROW) as u64);
    assert!(loaded.stats.last_mapped_span.is_none());
    assert!(!loaded.stats.is_zero_copy());

    assert_eq!(loaded.template, expected);
    let columns = &loaded.template.plan.groups[0].columns;
    assert_eq!(columns[0].blob.as_ref(), column_blob().as_slice());
}

/// The visitor sees the decoded owned body with the same identity and column
/// accounting the owned API reports.
#[test]
fn owned_body_reaches_the_visitor_with_column_bytes() {
    let expected = sample(Vec::new());
    let routed = routed(&expected, None, SCENE_TEMPLATE_SCHEMA, Vec::new());
    let mut stats = SceneTemplateLoadStats::default();
    let visited: SceneTemplate = with_scene_template_body(
        &routed.manifest,
        &routed.overlays,
        route(&routed),
        &SchemaMigrationRegistry::default(),
        &mut stats,
        |body| {
            assert!(!body.is_borrowed());
            assert_eq!(body.guid(), routed.guid);
            assert_eq!(body.schema(), SCENE_TEMPLATE_SCHEMA);
            assert_eq!(body.entity_count(), 2);
            assert_eq!(body.column_byte_len(), 2 * ROW);
            body.into_owned()
        },
    )
    .expect("visitor completes");

    assert_eq!(visited, expected);
    assert_eq!(stats.owned_fallbacks, 1);
    assert_eq!(stats.memory_fallbacks, 1);
}

/// A visitor error is reported as the visit cause, and the delivery that
/// produced the body is still accounted.
#[test]
fn failing_visitor_is_reported_as_a_visit_error() {
    let routed = routed(&sample(Vec::new()), None, SCENE_TEMPLATE_SCHEMA, Vec::new());
    let mut stats = SceneTemplateLoadStats::default();
    let outcome: Result<(), SceneTemplateBodyError<&'static str>> = with_scene_template_body(
        &routed.manifest,
        &routed.overlays,
        route(&routed),
        &SchemaMigrationRegistry::default(),
        &mut stats,
        |_body| Err("visitor rejected the body"),
    );

    assert!(matches!(
        outcome,
        Err(SceneTemplateBodyError::Visit("visitor rejected the body"))
    ));
    assert_eq!(stats.owned_fallbacks, 1);
}

/// Kind, route schema, payload budget, payload GUID and dependency closure are
/// all still enforced, and a rejected route leaves the stats untouched.
#[test]
fn route_checks_still_reject_bad_templates() {
    let template = sample(Vec::new());
    let clean = SceneTemplateLoadStats::default();

    let mut wrong_kind = routed(&template, None, SCENE_TEMPLATE_SCHEMA, Vec::new());
    let mut metadata = wrong_kind
        .manifest
        .metadata(wrong_kind.guid)
        .expect("fixture metadata")
        .clone();
    metadata.kind ^= 1;
    wrong_kind
        .manifest
        .set_metadata(wrong_kind.guid, metadata)
        .expect("kind rewrite");
    let kind = load_scene_template_report(
        &wrong_kind.manifest,
        &wrong_kind.overlays,
        route(&wrong_kind),
        &SchemaMigrationRegistry::default(),
    );
    assert!(matches!(kind, Err(SceneTemplateLoadError::Kind { .. })));

    let newer = routed(&template, None, SCENE_TEMPLATE_SCHEMA + 1, Vec::new());
    assert!(matches!(
        load_scene_template_report(
            &newer.manifest,
            &newer.overlays,
            route(&newer),
            &SchemaMigrationRegistry::default(),
        ),
        Err(SceneTemplateLoadError::Schema { .. })
    ));

    let tight = routed(&template, None, SCENE_TEMPLATE_SCHEMA, Vec::new());
    let budget = load_scene_template_report(
        &tight.manifest,
        &tight.overlays,
        SceneTemplateRoute::new(
            tight.guid,
            tight.payload.len().saturating_sub(1) as u64,
            TemplateDecodeLimits::default(),
        ),
        &SchemaMigrationRegistry::default(),
    );
    assert!(matches!(
        budget,
        Err(SceneTemplateLoadError::PayloadTooLarge { .. })
    ));

    // The template declares a dependency the route does not publish.
    let undeclared = routed(
        &sample(vec![StableGuid::from_u128(0x8181)]),
        None,
        SCENE_TEMPLATE_SCHEMA,
        Vec::new(),
    );
    assert!(matches!(
        load_scene_template_report(
            &undeclared.manifest,
            &undeclared.overlays,
            route(&undeclared),
            &SchemaMigrationRegistry::default(),
        ),
        Err(SceneTemplateLoadError::DependencyMismatch)
    ));

    // The route declares a dependency the template does not carry.
    let unbound = routed(
        &sample(Vec::new()),
        None,
        SCENE_TEMPLATE_SCHEMA,
        vec![StableGuid::from_u128(0x8181)],
    );
    assert!(matches!(
        load_scene_template_report(
            &unbound.manifest,
            &unbound.overlays,
            route(&unbound),
            &SchemaMigrationRegistry::default(),
        ),
        Err(SceneTemplateLoadError::DependencyMismatch)
    ));

    // The payload belongs to another template than the routed identity.
    let mut other = sample(Vec::new());
    other.guid = StableGuid::from_u128(0x9999);
    let routed_guid = StableGuid::from_u128(0x5151);
    let mut writer = ContainerWriter::new();
    writer
        .add(
            routed_guid,
            encode_template(&other).expect("mismatched body"),
        )
        .expect("mismatched entry");
    let reader = ContainerReader::new(writer.finish().expect("mismatched container"))
        .expect("memory reader");
    let mut overlays = OverlaySet::new();
    overlays.mount("scene", 10, reader);
    let mut manifest = overlays.runtime_manifest().expect("mismatched manifest");
    manifest
        .set_metadata(
            routed_guid,
            ManifestMetadata {
                kind: SCENE_TEMPLATE_KIND,
                schema: SCENE_TEMPLATE_SCHEMA,
                ..ManifestMetadata::default()
            },
        )
        .expect("mismatched metadata");
    let mut stats = SceneTemplateLoadStats::default();
    let mismatch: Result<(), SceneTemplateBodyError<TemplateError>> = with_scene_template_body(
        &manifest,
        &overlays,
        SceneTemplateRoute::new(routed_guid, u64::MAX, TemplateDecodeLimits::default()),
        &SchemaMigrationRegistry::default(),
        &mut stats,
        |_body| Ok(()),
    );
    assert!(matches!(
        mismatch,
        Err(SceneTemplateBodyError::Load(
            SceneTemplateLoadError::GuidMismatch { route, template }
        )) if route == routed_guid && template == other.guid
    ));
    assert_eq!(stats, clean);
}

/// Garbage, truncated and empty payloads fail closed with a decoder error.
#[test]
fn corrupt_payloads_fail_closed() {
    let template = sample(Vec::new());
    let valid = encode_template(&template).expect("valid body");

    let garbage = routed(
        &template,
        Some(b"NOPE".to_vec()),
        SCENE_TEMPLATE_SCHEMA,
        Vec::new(),
    );
    assert!(matches!(
        load_scene_template_report(
            &garbage.manifest,
            &garbage.overlays,
            route(&garbage),
            &SchemaMigrationRegistry::default(),
        ),
        Err(SceneTemplateLoadError::Template(_))
    ));

    let truncated = routed(
        &template,
        Some(valid[..valid.len() - 4].to_vec()),
        SCENE_TEMPLATE_SCHEMA,
        Vec::new(),
    );
    assert!(matches!(
        load_scene_template_report(
            &truncated.manifest,
            &truncated.overlays,
            route(&truncated),
            &SchemaMigrationRegistry::default(),
        ),
        Err(SceneTemplateLoadError::Template(_))
    ));

    let empty = routed(
        &template,
        Some(Vec::new()),
        SCENE_TEMPLATE_SCHEMA,
        Vec::new(),
    );
    assert!(matches!(
        load_scene_template_report(
            &empty.manifest,
            &empty.overlays,
            route(&empty),
            &SchemaMigrationRegistry::default(),
        ),
        Err(SceneTemplateLoadError::Template(_))
    ));
}

/// Stats reset to their default accounting and a hand-built span answers
/// containment for the mapped evidence in the sibling module.
#[test]
fn stats_reset_and_span_containment() {
    let mut stats = SceneTemplateLoadStats {
        borrowed_hits: 2,
        owned_fallbacks: 0,
        compressed_fallbacks: 0,
        memory_fallbacks: 0,
        migration_fallbacks: 0,
        decoded_bytes: 64,
        column_bytes: 16,
        last_mapped_span: None,
    };
    assert!(stats.is_zero_copy());
    stats.reset();
    assert_eq!(stats, SceneTemplateLoadStats::default());
    assert!(!stats.is_zero_copy());

    let span = SceneTemplateMappedSpan {
        base: 0x1000,
        offset: 0x40,
        len: 0x80,
    };
    assert_eq!(span.start(), Some(0x1040));
    assert_eq!(span.end(), Some(0x10C0));
    assert!(span.contains(0x1040));
    assert!(span.contains(0x10BF));
    assert!(!span.contains(0x10C0));
    assert!(!span.contains(0x103F));
}
