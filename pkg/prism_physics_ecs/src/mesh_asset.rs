//! Published Mesh collision artifacts and their fail-closed runtime consumer.

use prism_asset_build_core::{
    mesh_derived_binding::{bind_mesh_derived_artifact, MeshDerivedBindingError},
    ArtifactQualityGate, AssetId, PublishedManifest, RevisionStore, TransactionState,
};
use prism_physics_core::collider::TriMeshData;
use prism_render_architecture::geometry::{
    MeshConsumer, MeshConsumerBinding, MeshConsumerBindingError, MeshConsumerSelection,
    MeshDerivedArtifact as ConsumerArtifact, MeshRepresentation,
};

use crate::{Collider, CollisionShape, PhysicsWorldResource};

/// Stable artifact kind for cooked collision triangle-mesh payloads.
pub const COLLISION_MESH_KIND: u128 = 0x5052_4953_4d5f_434f_4c4c_4953_494f_4e31;
/// Current canonical little-endian collision payload schema.
pub const COLLISION_MESH_SCHEMA: u32 = 2;
const PAYLOAD_MAGIC: &[u8; 8] = b"PRCOLL\0\x02";
const MAX_VERTICES: usize = 16_777_216;
const MAX_TRIANGLES: usize = 16_777_216;

/// Owned geometry payload encoded in the Collision Mesh v2 CAS format.
#[derive(Clone, Debug, PartialEq)]
pub struct CollisionMeshPayload {
    /// Finite mesh-local positions.
    pub positions: Vec<[f32; 3]>,
    /// Triangle-list indices into `positions`.
    pub indices: Vec<u32>,
}

/// Failure while binding and installing a published collision mesh.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CollisionMeshBindingError {
    /// The published manifest is not the current, durable, CAS-valid publication.
    InvalidPublication,
    /// The manifest does not bind this derived artifact to the source mesh.
    ManifestBinding(MeshDerivedBindingError),
    /// The derived artifact bytes do not match the publication descriptor.
    InvalidArtifactBytes,
    /// The artifact payload is malformed, out of budget, or invalid geometry.
    InvalidPayload,
    /// The candidate is older than the collider's installed published revision.
    StaleRevision,
    /// The shared Mesh consumer contract rejected the candidate identity/revision.
    InvalidConsumerBinding(MeshConsumerBindingError),
}

impl CollisionMeshPayload {
    /// Encodes the bounded canonical Collision Mesh v2 payload.
    pub fn encode(&self) -> Result<Vec<u8>, CollisionMeshBindingError> {
        validate_payload(self)?;
        let triangle_count = self.indices.len() / 3;
        let capacity = 16usize
            .checked_add(
                self.positions
                    .len()
                    .checked_mul(12)
                    .ok_or(CollisionMeshBindingError::InvalidPayload)?,
            )
            .and_then(|bytes| bytes.checked_add(self.indices.len().checked_mul(4)?))
            .ok_or(CollisionMeshBindingError::InvalidPayload)?;
        let mut bytes = Vec::with_capacity(capacity);
        bytes.extend_from_slice(PAYLOAD_MAGIC);
        bytes.extend_from_slice(&(self.positions.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(triangle_count as u32).to_le_bytes());
        for position in &self.positions {
            for component in position {
                bytes.extend_from_slice(&component.to_le_bytes());
            }
        }
        for index in &self.indices {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
        Ok(bytes)
    }

    fn decode(bytes: &[u8]) -> Result<Self, CollisionMeshBindingError> {
        if bytes.len() < 16 || &bytes[..8] != PAYLOAD_MAGIC {
            return Err(CollisionMeshBindingError::InvalidPayload);
        }
        let vertices = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let triangles = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if vertices == 0 || triangles == 0 || vertices > MAX_VERTICES || triangles > MAX_TRIANGLES {
            return Err(CollisionMeshBindingError::InvalidPayload);
        }
        let expected = 16usize
            .checked_add(
                vertices
                    .checked_mul(12)
                    .ok_or(CollisionMeshBindingError::InvalidPayload)?,
            )
            .and_then(|size| size.checked_add(triangles.checked_mul(12)?))
            .ok_or(CollisionMeshBindingError::InvalidPayload)?;
        if bytes.len() != expected {
            return Err(CollisionMeshBindingError::InvalidPayload);
        }
        let mut offset = 16;
        let mut positions = Vec::with_capacity(vertices);
        for _ in 0..vertices {
            let mut position = [0.0; 3];
            for component in &mut position {
                *component = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                offset += 4;
            }
            positions.push(position);
        }
        let mut indices = Vec::with_capacity(triangles * 3);
        for _ in 0..triangles * 3 {
            indices.push(u32::from_le_bytes(
                bytes[offset..offset + 4].try_into().unwrap(),
            ));
            offset += 4;
        }
        let payload = Self { positions, indices };
        validate_payload(&payload)?;
        Ok(payload)
    }
}

/// Validates a durable publication and cooks its collision artifact before
/// atomically changing `collider.shape`. Any error leaves the old shape intact.
pub fn install_published_collision_mesh(
    physics: &mut PhysicsWorldResource,
    collider: &mut Collider,
    store: &RevisionStore,
    published: &PublishedManifest,
    source_asset: AssetId,
    derived_asset: AssetId,
) -> Result<ConsumerArtifact, CollisionMeshBindingError> {
    validate_committed_publication(store, published)?;
    let artifact = bind_mesh_derived_artifact(
        &published.manifest,
        source_asset,
        derived_asset,
        COLLISION_MESH_KIND,
        COLLISION_MESH_SCHEMA,
    )
    .map_err(CollisionMeshBindingError::ManifestBinding)?;
    let descriptor = published
        .manifest
        .entries
        .get(&derived_asset)
        .ok_or(CollisionMeshBindingError::InvalidPublication)?;
    let bytes = store
        .cas()
        .read(descriptor.content_hash)
        .map_err(|_| CollisionMeshBindingError::InvalidArtifactBytes)?;
    if bytes.len() as u64 != descriptor.byte_len {
        return Err(CollisionMeshBindingError::InvalidArtifactBytes);
    }
    let payload = CollisionMeshPayload::decode(&bytes)?;

    if let CollisionShape::PublishedMesh {
        artifact_key,
        source_revision,
        ..
    } = collider.shape
    {
        if artifact.source_revision < source_revision {
            return Err(CollisionMeshBindingError::StaleRevision);
        }
        if artifact.source_revision == source_revision {
            if artifact.key == artifact_key {
                return Ok(artifact);
            }
            return Err(CollisionMeshBindingError::StaleRevision);
        }
    }

    let selected = consumer_selection(artifact)?;
    let MeshConsumerSelection::Derived {
        artifact: selected_artifact,
        ..
    } = selected
    else {
        return Err(CollisionMeshBindingError::InvalidPayload);
    };
    let vertices = payload
        .positions
        .iter()
        .map(|p| glam::Vec3::new(p[0], p[1], p[2]))
        .collect();
    let triangles = payload
        .indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .collect();
    let mesh = TriMeshData::new(vertices, triangles);
    if mesh.mesh().triangle_count() != payload.indices.len() / 3 {
        return Err(CollisionMeshBindingError::InvalidPayload);
    }

    // Publish into the append-only registry only after every validation and cook
    // succeeds; swapping the ECS shape is the single visible commit point.
    let mesh_handle = physics.shapes.insert_tri_mesh(mesh);
    let shape = physics
        .shapes
        .tri_mesh_shape(mesh_handle)
        .ok_or(CollisionMeshBindingError::InvalidPayload)?;
    let handle = physics.shapes.insert(shape);
    collider.shape = CollisionShape::PublishedMesh {
        handle,
        artifact_key: selected_artifact.key,
        source_revision: selected_artifact.source_revision,
    };
    Ok(selected_artifact)
}

fn validate_committed_publication(
    store: &RevisionStore,
    published: &PublishedManifest,
) -> Result<(), CollisionMeshBindingError> {
    let revision = published.manifest.revision;
    let current = store
        .current_revision()
        .map_err(|_| CollisionMeshBindingError::InvalidPublication)?
        .ok_or(CollisionMeshBindingError::InvalidPublication)?;
    if revision.0 == 0 || revision > current {
        return Err(CollisionMeshBindingError::InvalidPublication);
    }
    if revision < current {
        return Err(CollisionMeshBindingError::StaleRevision);
    }
    if store
        .transaction_state(revision)
        .map_err(|_| CollisionMeshBindingError::InvalidPublication)?
        != TransactionState::Committed
    {
        return Err(CollisionMeshBindingError::InvalidPublication);
    }
    let bytes = store
        .manifest_bytes(revision)
        .map_err(|_| CollisionMeshBindingError::InvalidPublication)?;
    if bytes != published.manifest.canonical_bytes() {
        return Err(CollisionMeshBindingError::InvalidPublication);
    }
    ArtifactQualityGate::default()
        .validate_published(published, store.cas())
        .map_err(|_| CollisionMeshBindingError::InvalidPublication)?;
    Ok(())
}

fn consumer_selection(
    artifact: ConsumerArtifact,
) -> Result<MeshConsumerSelection, CollisionMeshBindingError> {
    let binding = MeshConsumerBinding {
        geometry: prism_render_architecture::gpu_scene::GeometryHandle::new(1, 1),
        revision: artifact.source_revision,
        current: MeshRepresentation::StaticLod { level: 0 },
        previous: MeshRepresentation::StaticLod { level: 0 },
        history_valid: false,
        fallback: MeshRepresentation::StaticLod { level: 0 },
        derived: Some(artifact),
    };
    binding
        .select(MeshConsumer::Collision)
        .map_err(CollisionMeshBindingError::InvalidConsumerBinding)
}

fn validate_payload(payload: &CollisionMeshPayload) -> Result<(), CollisionMeshBindingError> {
    if payload.positions.is_empty()
        || payload.indices.is_empty()
        || payload.indices.len() % 3 != 0
        || payload.positions.len() > MAX_VERTICES
        || payload.indices.len() / 3 > MAX_TRIANGLES
        || payload.positions.iter().flatten().any(|v| !v.is_finite())
        || payload
            .indices
            .iter()
            .any(|index| *index as usize >= payload.positions.len())
    {
        return Err(CollisionMeshBindingError::InvalidPayload);
    }
    Ok(())
}
