use prism_asset::StableGuid;
use prism_asset_build_core::{ContentHash, EditableAsset, SourceRecord};
use prism_asset_container::{ContainerReader, OverlaySet, RuntimeManifest};
use prism_scene::{decode_template, TemplateDecodeLimits};
use prism_scene_bake::{
    encode_scene_source, ComponentSchema, SceneSource, SceneSourceCodecLimits, SourceComponent,
    SourceEntity, SCENE_SOURCE_KIND, SCENE_TEMPLATE_SCHEMA,
};
use prism_world_runtime::load_scene_template;
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(1);

fn path(path: &Path) -> &str {
    path.to_str().expect("temporary paths are UTF-8")
}

fn run_cli(arguments: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_prism_asset_build_cli"))
        .arg("--json")
        .args(arguments)
        .output()
        .expect("run asset build CLI");
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let events = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert!(events.len() >= 2);
    assert_eq!(events[0]["event"], "command_started");
    assert_eq!(events.last().unwrap()["event"], "command_succeeded");
    events.last().unwrap()["result"].clone()
}

fn package_payload(package: &Path, manifest: &RuntimeManifest, guid: StableGuid) -> Vec<u8> {
    let route = manifest.route(guid).expect("scene route published");
    let container_path = package.join("containers").join(&route.container_name);
    let reader = ContainerReader::new(fs::read(container_path).unwrap()).unwrap();
    reader.read_all(route.container_guid).unwrap()
}

#[test]
fn saved_scene_cooks_publishes_packages_and_loads_through_runtime_manifest() {
    let temp = tempfile::Builder::new()
        .prefix(&format!(
            "prism-scene-runtime-roundtrip-{}-{}-",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ))
        .tempdir()
        .unwrap();
    let temp = temp.path();
    let workspace = temp.join("workspace");
    fs::create_dir(&workspace).unwrap();
    let store = temp.join("store");
    let cold_package = temp.join("cold-package");
    let warm_package = temp.join("warm-package");

    let asset_id = 0x5151_u128;
    let component = prism_scene::ComponentTypeId::from_raw(0x31);
    let mut schemas = std::collections::BTreeMap::new();
    schemas.insert(
        component,
        ComponentSchema {
            row_bytes: 4,
            entity_reference_offsets: Vec::new(),
        },
    );
    let source = SceneSource {
        guid: StableGuid::from_u128(asset_id),
        entities: vec![SourceEntity {
            local: prism_scene::LocalEntityId::new(0),
            name: Some("root".into()),
            parent: None,
            tier: prism_scene::ResidencyTier::Interactive,
            components: vec![SourceComponent {
                component,
                row: 0x1234_5678_u32.to_le_bytes().to_vec(),
            }],
        }],
        schemas,
        nested: Vec::new(),
        dependencies: Vec::new(),
    };
    let source_bytes = encode_scene_source(&source, SceneSourceCodecLimits::default()).unwrap();
    let authoring = EditableAsset::new(
        prism_asset_build_core::AssetId(asset_id),
        SCENE_SOURCE_KIND,
        0,
        Vec::new(),
        SourceRecord::external(
            "scene-source.json",
            "application/prism-scene-source",
            ContentHash::digest(b"scene source fixture"),
        )
        .unwrap(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        source_bytes,
        None,
    )
    .unwrap();
    authoring
        .write_to_path(workspace.join("scene.prism"))
        .unwrap();

    let build_args = [
        "editable-build",
        "--workspace",
        path(&workspace),
        "--store",
        path(&store),
        "--root",
        "20817",
        "--memory-bytes",
        "2147483648",
    ];
    let cold_build = run_cli(&build_args);
    assert_eq!(cold_build["cache_hits"], 0);
    let cold_pack_args = [
        "package",
        "--workspace",
        path(&workspace),
        "--store",
        path(&store),
        "--root",
        "20817",
        "--output",
        path(&cold_package),
    ];
    run_cli(&cold_pack_args);

    let warm_build = run_cli(&build_args);
    assert_eq!(warm_build["cache_hits"], 1);
    let warm_pack_args = [
        "package",
        "--workspace",
        path(&workspace),
        "--store",
        path(&store),
        "--root",
        "20817",
        "--output",
        path(&warm_package),
    ];
    run_cli(&warm_pack_args);

    let guid = StableGuid::from_u128(asset_id);
    let cold_manifest =
        RuntimeManifest::decode(&fs::read(cold_package.join("manifest.bin")).unwrap()).unwrap();
    let warm_manifest =
        RuntimeManifest::decode(&fs::read(warm_package.join("manifest.bin")).unwrap()).unwrap();
    assert_eq!(cold_manifest, warm_manifest);
    assert_eq!(
        cold_manifest.metadata(guid).unwrap().schema,
        SCENE_TEMPLATE_SCHEMA
    );
    assert_eq!(
        cold_manifest.metadata(guid).unwrap().kind,
        prism_scene::SCENE_TEMPLATE_KIND
    );
    let cold_bytes = package_payload(&cold_package, &cold_manifest, guid);
    let warm_bytes = package_payload(&warm_package, &warm_manifest, guid);
    assert_eq!(cold_bytes, warm_bytes);
    let decoded = decode_template(&cold_bytes, TemplateDecodeLimits::default()).unwrap();
    assert_eq!(decoded.guid, guid);
    assert_eq!(decoded.plan.entity_count, 1);
    assert_eq!(
        decoded.names.get("root"),
        Some(prism_scene::LocalEntityId::new(0))
    );

    let route = cold_manifest.route(guid).unwrap();
    let container_path = cold_package.join("containers").join(&route.container_name);
    let mmap_reader = ContainerReader::from_mmap_file(&container_path).unwrap();
    let mut overlays = OverlaySet::new();
    overlays.mount(route.container_name.clone(), route.priority, mmap_reader);
    let loaded = load_scene_template(
        &cold_manifest,
        &overlays,
        guid,
        16 * 1024 * 1024,
        TemplateDecodeLimits::default(),
    )
    .unwrap();
    assert_eq!(loaded, decoded);
}
