//! Borrowed scene-template loads from a mapped container: the columns point
//! inside the mapping, they decode to the same bytes as the owned path, and
//! every non-borrowable payload is counted as an explicit fallback.

use alloc::vec;
use alloc::vec::Vec;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use prism_asset::StableGuid;
use prism_asset_container::{
    ChunkInput, ChunkPlanner, ChunkPolicy, Codec, ContainerReader, ContainerWriter,
    ManifestMetadata, OverlaySet, RuntimeManifest,
};
use prism_ecs::component::Component;
use prism_scene::{
    encode_template, ArchetypeGroup, ArchetypeSignature, Column, ComponentTypeId,
    InstantiationPlan, LocalEntityId, ResidencyPlan, SceneTemplate, SchemaMigration,
    SchemaMigrationRegistry, TemplateDecodeLimits, SCENE_TEMPLATE_KIND, SCENE_TEMPLATE_SCHEMA,
};

use crate::{
    load_scene_template_report, with_scene_template_body, SceneTemplateBody,
    SceneTemplateLoadStats, SceneTemplateRoute,
};

/// Component id carried by the fixture column; the payload bits stay opaque.
#[derive(Debug)]
struct MappedMarker;

impl Component for MappedMarker {}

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
    let component = ComponentTypeId::of::<MappedMarker>();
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

fn mapped_template(schema: u32) -> SceneTemplate {
    SceneTemplate {
        guid: StableGuid::from_u128(0x6161),
        schema,
        plan: plan(),
        names: Default::default(),
        nested: Vec::new().into_boxed_slice(),
        deps: Vec::new().into_boxed_slice(),
        tiers: ResidencyPlan::new(),
    }
}

/// Every fixture row value, in group and column order.
fn rows(plan: &InstantiationPlan) -> Vec<u32> {
    plan.groups
        .iter()
        .flat_map(|group| group.columns.iter())
        .flat_map(|column| column.blob.chunks_exact(ROW))
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn v2_container(entries: &[(StableGuid, &[u8])], codec: Codec) -> Vec<u8> {
    let total = entries
        .iter()
        .map(|(_, bytes)| bytes.len() as u64)
        .sum::<u64>()
        .max(1);
    let policy = ChunkPolicy {
        max_chunk_size: total.next_multiple_of(64),
        chunk_alignment: 64,
        max_chunks: 2,
    };
    let inputs = entries
        .iter()
        .enumerate()
        .map(|(index, (guid, bytes))| ChunkInput {
            guid: *guid,
            size: bytes.len() as u64,
            alignment: 1,
            dependencies: vec![],
            priority: u32::try_from(index).expect("entry index fits u32"),
        })
        .collect::<Vec<_>>();
    let chunk_plan = ChunkPlanner::new(policy)
        .plan(inputs)
        .expect("single-chunk plan");
    let mut writer = ContainerWriter::new();
    for (guid, bytes) in entries {
        writer.add(*guid, bytes.to_vec()).expect("raw entry");
    }
    writer
        .finish_with_chunk_compression(&chunk_plan, policy.chunk_alignment, codec)
        .expect("v2 container")
}

/// Removes the temporary container on drop.
struct TempContainer {
    path: PathBuf,
}

impl TempContainer {
    fn write(bytes: &[u8]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let path = std::env::temp_dir().join(format!(
            "prism-scene-borrow-{}-{}.prism",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).expect("write temporary container");
        Self { path }
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempContainer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn mount(reader: ContainerReader, guid: StableGuid, schema: u32) -> (RuntimeManifest, OverlaySet) {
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
                schema,
                ..ManifestMetadata::default()
            },
        )
        .expect("fixture metadata");
    (manifest, overlays)
}

/// Writes one template payload into a v2 container with the requested codec and
/// mounts the resulting mapping.
fn mapped_route(
    template: &SceneTemplate,
    codec: Codec,
) -> (
    TempContainer,
    RuntimeManifest,
    OverlaySet,
    StableGuid,
    Vec<u8>,
) {
    let payload = encode_template(template).expect("fixture template encodes");
    let guid = template.guid;
    let file = TempContainer::write(&v2_container(&[(guid, &payload)], codec));
    let reader = ContainerReader::from_mmap_file(file.path()).expect("validated fixture mapping");
    let (manifest, overlays) = mount(reader, guid, template.schema);
    (file, manifest, overlays, guid, payload)
}

fn route(guid: StableGuid) -> SceneTemplateRoute {
    SceneTemplateRoute::new(guid, u64::MAX, TemplateDecodeLimits::default())
}

/// Raw v2 entries are borrowed: the columns alias the mapping window, the span
/// is page aligned, and no owned fallback is counted.
#[test]
fn raw_mapped_payload_borrows_columns_inside_the_mapping() {
    let expected = mapped_template(SCENE_TEMPLATE_SCHEMA);
    let blob = column_blob();
    let (_file, manifest, overlays, guid, payload) = mapped_route(&expected, Codec::Raw);
    let mut stats = SceneTemplateLoadStats::default();

    let captured: (usize, usize) = with_scene_template_body(
        &manifest,
        &overlays,
        route(guid),
        &SchemaMigrationRegistry::default(),
        &mut stats,
        |body| match body {
            SceneTemplateBody::Borrowed(view) => {
                let column = &view.plan.groups[0].columns[0];
                assert_eq!(column.bytes, blob.as_slice());
                Ok((column.bytes.as_ptr() as usize, column.bytes.len()))
            }
            SceneTemplateBody::Owned(_) => Err("expected a borrowed body"),
        },
    )
    .expect("mapped route borrows");

    assert_eq!(stats.borrowed_hits, 1);
    assert_eq!(stats.owned_fallbacks, 0);
    assert_eq!(stats.compressed_fallbacks, 0);
    assert_eq!(stats.memory_fallbacks, 0);
    assert_eq!(stats.decoded_bytes, payload.len() as u64);
    assert_eq!(stats.column_bytes, blob.len() as u64);
    assert!(stats.is_zero_copy());

    let span = stats.last_mapped_span.expect("mapped span recorded");
    assert_eq!(span.base % 4096, 0, "mapping base must be page aligned");
    assert_eq!(span.len, payload.len());
    assert_eq!(span.start(), Some(span.base + span.offset));
    assert!(span.contains(captured.0), "column pointer must be mapped");
    assert_eq!(captured.1, blob.len());

    // The column is a sub-window of the mapping: the pointer distance from the
    // payload start equals the encoded position of the blob inside the payload.
    let blob_offset = payload
        .windows(blob.len())
        .position(|window| window == blob.as_slice())
        .expect("column blob is encoded verbatim");
    assert_eq!(
        captured.0 - span.start().expect("span start"),
        blob_offset,
        "borrowed column must alias the mapped payload at its encoded offset"
    );

    // A second load re-uses the same mapping, so the alias is stable; an owned
    // load necessarily allocates elsewhere.
    let mut second = SceneTemplateLoadStats::default();
    let again: usize = with_scene_template_body(
        &manifest,
        &overlays,
        route(guid),
        &SchemaMigrationRegistry::default(),
        &mut second,
        |body| match body {
            SceneTemplateBody::Borrowed(view) => {
                Ok(view.plan.groups[0].columns[0].bytes.as_ptr() as usize)
            }
            SceneTemplateBody::Owned(_) => Err("expected a borrowed body"),
        },
    )
    .expect("second mapped route borrows");
    assert_eq!(again, captured.0);

    let owned = load_scene_template_report(
        &manifest,
        &overlays,
        route(guid),
        &SchemaMigrationRegistry::default(),
    )
    .expect("owned route loads the same mapping");
    assert_eq!(owned.stats.borrowed_hits, 1);
    assert_ne!(
        owned.template.plan.groups[0].columns[0].blob.as_ptr() as usize,
        captured.0,
        "the owned API copies exactly once out of the mapping, so its blob differs"
    );
    assert_eq!(owned.template.plan, plan());
}

/// The borrowed and owned deliveries instantiate to the same plan and the same
/// component bytes.
#[test]
fn mapped_and_owned_deliveries_are_bit_identical() {
    let expected = mapped_template(SCENE_TEMPLATE_SCHEMA);
    let (_file, manifest, overlays, guid, _payload) = mapped_route(&expected, Codec::Raw);

    let owned = load_scene_template_report(
        &manifest,
        &overlays,
        route(guid),
        &SchemaMigrationRegistry::default(),
    )
    .expect("owned delivery");
    assert_eq!(owned.stats.borrowed_hits, 1);
    assert_eq!(owned.stats.owned_fallbacks, 0);
    assert_eq!(owned.template, expected);

    let mut stats = SceneTemplateLoadStats::default();
    let borrowed_plan: InstantiationPlan = with_scene_template_body(
        &manifest,
        &overlays,
        route(guid),
        &SchemaMigrationRegistry::default(),
        &mut stats,
        |body| match body {
            SceneTemplateBody::Borrowed(view) => Ok(view.plan.to_plan()),
            SceneTemplateBody::Owned(_) => Err("expected a borrowed body"),
        },
    )
    .expect("borrowed delivery");

    assert_eq!(borrowed_plan, owned.template.plan);
    assert_eq!(rows(&borrowed_plan), rows(&owned.template.plan));
    assert_eq!(rows(&borrowed_plan), vec![11, 22]);
    assert_eq!(
        borrowed_plan.groups[0].columns[0].blob.as_ref(),
        owned.template.plan.groups[0].columns[0].blob.as_ref()
    );
}

/// A compressed chunk is not mapped: the load takes the counted owned fallback
/// and still produces identical bytes.
#[test]
fn compressed_chunk_counts_an_owned_fallback() {
    let expected = mapped_template(SCENE_TEMPLATE_SCHEMA);
    let (_file, manifest, overlays, guid, payload) = mapped_route(&expected, Codec::Deflate);
    let mut stats = SceneTemplateLoadStats::default();

    let body_bytes: Vec<u8> = with_scene_template_body(
        &manifest,
        &overlays,
        route(guid),
        &SchemaMigrationRegistry::default(),
        &mut stats,
        |body| match body {
            SceneTemplateBody::Owned(template) => {
                assert_eq!(template, expected);
                Ok(column_blob())
            }
            SceneTemplateBody::Borrowed(_) => Err("expected the owned fallback"),
        },
    )
    .expect("compressed route falls back");

    assert_eq!(stats.borrowed_hits, 0);
    assert_eq!(stats.owned_fallbacks, 1);
    assert_eq!(stats.compressed_fallbacks, 1);
    assert_eq!(stats.memory_fallbacks, 0);
    assert_eq!(stats.migration_fallbacks, 0);
    assert_eq!(stats.decoded_bytes, payload.len() as u64);
    assert_eq!(stats.column_bytes, (2 * ROW) as u64);
    assert!(stats.last_mapped_span.is_none());
    assert!(!stats.is_zero_copy());
    assert_eq!(body_bytes, column_blob());
}

/// A mapped payload whose schema needs a semantic migration must be decoded into
/// owned columns; the fallback is counted as a migration, not as a memory read.
#[test]
fn migrated_mapped_payload_counts_a_migration_fallback() {
    let old = mapped_template(1);
    let (_file, manifest, overlays, guid, _payload) = mapped_route(&old, Codec::Raw);
    let mut migrations = SchemaMigrationRegistry::new();
    migrations
        .register(SchemaMigration {
            from: 1,
            to: SCENE_TEMPLATE_SCHEMA,
            apply: |mut template: SceneTemplate| {
                template.schema = SCENE_TEMPLATE_SCHEMA;
                Ok(template)
            },
        })
        .expect("migration registers");

    let loaded = load_scene_template_report(&manifest, &overlays, route(guid), &migrations)
        .expect("migrated mapped route loads");
    assert_eq!(loaded.template.schema, SCENE_TEMPLATE_SCHEMA);
    assert_eq!(loaded.stats.borrowed_hits, 0);
    assert_eq!(loaded.stats.owned_fallbacks, 1);
    assert_eq!(loaded.stats.migration_fallbacks, 1);
    assert_eq!(loaded.stats.compressed_fallbacks, 0);
    assert_eq!(loaded.stats.memory_fallbacks, 0);
    assert!(loaded.stats.last_mapped_span.is_some());
    assert!(!loaded.stats.is_zero_copy());
    assert_eq!(rows(&loaded.template.plan), vec![11, 22]);
    let span = loaded.stats.last_mapped_span.expect("mapped span recorded");
    assert_eq!(span.base % 4096, 0, "mapping base must be page aligned");
    assert!(span.len > 0);
}
