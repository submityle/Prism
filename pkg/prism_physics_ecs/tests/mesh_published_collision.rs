use prism_asset_build_core::{
    ArtifactDescriptor, ArtifactKey, AssetId, BuildRevision, PublishedManifest, RevisionStore,
};
use prism_physics_core::ColliderShape;
use prism_physics_ecs::{
    install_published_collision_mesh, Collider, CollisionMeshBindingError, CollisionMeshPayload,
    CollisionShape, PhysicsWorldResource, COLLISION_MESH_KIND, COLLISION_MESH_SCHEMA,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

const SOURCE: AssetId = AssetId(0x100);
const DERIVED: AssetId = AssetId(0x200);
static NEXT_DIR: AtomicU64 = AtomicU64::new(1);

struct StoreFixture {
    root: PathBuf,
    store: RevisionStore,
}

impl StoreFixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "prism-physics-mesh-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        let store = RevisionStore::open(&root).unwrap();
        let fixture = Self { root, store };
        fixture.publish(0, &payload(0.5));
        fixture
    }

    fn publish(&self, revision: u64, payload: &[u8]) -> PublishedManifest {
        let source_bytes = b"source mesh identity";
        let source_key = ArtifactKey([revision as u8; 32]);
        let source =
            ArtifactDescriptor::for_bytes(source_key, 0x4d45_5348, 1, 4, Vec::new(), source_bytes);
        let derived = ArtifactDescriptor::for_bytes(
            ArtifactKey([revision as u8 + 64; 32]),
            COLLISION_MESH_KIND,
            COLLISION_MESH_SCHEMA,
            4,
            vec![source_key],
            payload,
        );
        let mut transaction = self.store.begin(
            BuildRevision(revision),
            revision.checked_sub(1).map(BuildRevision),
        );
        transaction
            .stage(SOURCE, source, source_bytes.to_vec())
            .unwrap();
        transaction
            .stage(DERIVED, derived, payload.to_vec())
            .unwrap();
        transaction.commit().unwrap()
    }
}

impl Drop for StoreFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn payload(scale: f32) -> Vec<u8> {
    CollisionMeshPayload {
        positions: vec![[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
        indices: vec![0, 1, 2],
    }
    .encode()
    .unwrap()
}

fn collider() -> Collider {
    Collider::analytic(ColliderShape::Sphere { radius: 0.5 })
}

#[test]
fn published_manifest_cas_payload_is_cooked_and_installed_as_triangle_mesh() {
    let fixture = StoreFixture::new();
    let published = fixture.publish(1, &payload(2.0));
    let mut physics = PhysicsWorldResource::default();
    let mut collider = collider();

    let artifact = install_published_collision_mesh(
        &mut physics,
        &mut collider,
        &fixture.store,
        &published,
        SOURCE,
        DERIVED,
    )
    .unwrap();

    assert_eq!(artifact.source_revision, 1);
    assert_eq!(artifact.kind, COLLISION_MESH_KIND);
    assert_eq!(artifact.schema, COLLISION_MESH_SCHEMA);
    let CollisionShape::PublishedMesh {
        handle,
        artifact_key,
        source_revision,
    } = collider.shape
    else {
        panic!("published mesh shape was not installed");
    };
    assert_eq!(artifact_key, artifact.key);
    assert_eq!(source_revision, 1);
    let shape = physics.shapes.get(handle).unwrap();
    assert!(matches!(shape, ColliderShape::TriangleMesh { .. }));
    assert_eq!(physics.shapes.tri_mesh_count(), 1);
}

#[test]
fn failed_candidate_keeps_previous_shape_and_registry_unchanged() {
    let fixture = StoreFixture::new();
    let first = fixture.publish(1, &payload(1.0));
    let mut physics = PhysicsWorldResource::default();
    let mut collider = collider();
    install_published_collision_mesh(
        &mut physics,
        &mut collider,
        &fixture.store,
        &first,
        SOURCE,
        DERIVED,
    )
    .unwrap();
    let old_shape = collider.shape;
    let old_shapes = physics.shapes.len();
    let old_meshes = physics.shapes.tri_mesh_count();

    let malformed = fixture.publish(2, b"not a collision mesh payload");
    assert_eq!(
        install_published_collision_mesh(
            &mut physics,
            &mut collider,
            &fixture.store,
            &malformed,
            SOURCE,
            DERIVED,
        ),
        Err(CollisionMeshBindingError::InvalidPayload)
    );
    assert_eq!(collider.shape, old_shape);
    assert_eq!(physics.shapes.len(), old_shapes);
    assert_eq!(physics.shapes.tri_mesh_count(), old_meshes);
}

#[test]
fn newer_manifest_replaces_shape_atomically_and_older_revision_is_rejected() {
    let fixture = StoreFixture::new();
    let first = fixture.publish(1, &payload(1.0));
    let second = fixture.publish(2, &payload(3.0));
    let mut physics = PhysicsWorldResource::default();
    let mut collider = collider();
    install_published_collision_mesh(
        &mut physics,
        &mut collider,
        &fixture.store,
        &second,
        SOURCE,
        DERIVED,
    )
    .unwrap();
    let current_shape = collider.shape;
    assert_eq!(physics.shapes.tri_mesh_count(), 1);

    assert_eq!(
        install_published_collision_mesh(
            &mut physics,
            &mut collider,
            &fixture.store,
            &first,
            SOURCE,
            DERIVED,
        ),
        Err(CollisionMeshBindingError::StaleRevision)
    );
    assert_eq!(collider.shape, current_shape);
    assert_eq!(physics.shapes.tri_mesh_count(), 1);

    install_published_collision_mesh(
        &mut physics,
        &mut collider,
        &fixture.store,
        &second,
        SOURCE,
        DERIVED,
    )
    .unwrap();
    assert_eq!(collider.shape, current_shape);
    assert_eq!(physics.shapes.tri_mesh_count(), 1);
}

#[test]
fn stale_manifest_is_rejected_even_when_collider_has_no_prior_mesh() {
    let fixture = StoreFixture::new();
    let stale = fixture.publish(1, &payload(1.0));
    let _current = fixture.publish(2, &payload(2.0));
    let mut physics = PhysicsWorldResource::default();
    let mut collider = collider();
    let original_shape = collider.shape;

    assert_eq!(
        install_published_collision_mesh(
            &mut physics,
            &mut collider,
            &fixture.store,
            &stale,
            SOURCE,
            DERIVED,
        ),
        Err(CollisionMeshBindingError::StaleRevision)
    );
    assert_eq!(collider.shape, original_shape);
    assert_eq!(physics.shapes.tri_mesh_count(), 0);
}
