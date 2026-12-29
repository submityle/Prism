//! Native-mesh staging for ECS-managed M15 topology revisions.
//!
//! The physics bridge runs in the simulation world and cannot mutate render
//! assets or scene registries directly. This adapter validates and converts a
//! complete revision to Prism's native [`Mesh`] before accepting it, then
//! publishes the prepared replacement through a thread-safe mailbox for the
//! render-world owner. A failed conversion leaves the previous revision live.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use prism_mesh::{Indices, Mesh, MeshVertexAttribute, VertexAttributeValues};
use prism_physics_ecs::core::soft::topology::TopologyUpdateConsumer;
use prism_physics_ecs::core::soft::SoftBodyHandle;
use prism_physics_ecs::core::world::WorldTopologyTearUpdate;
use prism_physics_ecs::{M15TopologyAdapter, M15TopologyAdapterError};
use prism_render_driver::{PrimitiveTopology, VertexFormat};

/// A complete, validated native mesh replacement for one soft body.
#[derive(Clone, Debug)]
pub struct PreparedTopologyMesh {
    /// Physics topology revision represented by this mesh.
    pub revision: u64,
    /// Prism-native mesh ready for asset insertion or replacement.
    pub mesh: Arc<Mesh>,
    /// Complete render/collision/CCD state accepted atomically with the mesh.
    /// Staging this data does not install it into a production collision world.
    pub topology: Arc<TopologyUpdateConsumer>,
}

/// Render-side mailbox populated by [`M15NativeMeshAdapter`].
///
/// Consumers should drain changes on the render-owner schedule, commit each
/// replacement to its asset and scene registries, and retain it for retry if
/// that commit fails. Removes are explicit so soft-body retirement releases
/// the downstream identity as well as its mesh asset.
#[derive(Clone, Debug, Default)]
pub struct M15TopologyMeshMailbox {
    inner: Arc<Mutex<MailboxState>>,
}

#[derive(Clone, Debug, Default)]
struct MailboxState {
    live: BTreeMap<SoftBodyHandle, PreparedTopologyMesh>,
    changed: BTreeMap<SoftBodyHandle, PreparedTopologyMesh>,
    removed: Vec<SoftBodyHandle>,
}

impl M15TopologyMeshMailbox {
    /// Returns the last prepared mesh for a live body, sharing its vertex data.
    #[must_use]
    pub fn get(&self, body: SoftBodyHandle) -> Option<PreparedTopologyMesh> {
        self.inner.lock().ok()?.live.get(&body).cloned()
    }

    /// Current live revision without cloning its potentially large mesh.
    #[must_use]
    pub fn revision(&self, body: SoftBodyHandle) -> Option<u64> {
        self.inner
            .lock()
            .ok()?
            .live
            .get(&body)
            .map(|prepared| prepared.revision)
    }

    /// Drains revision changes and retirements in deterministic body order.
    ///
    /// A render consumer should call this only after it can retain pending
    /// work; use [`M15TopologyMeshMailbox::restore`] if a downstream native
    /// scene transaction rejects a drained change.
    pub fn drain(&self) -> Result<M15TopologyMeshBatch, M15TopologyAdapterError> {
        let mut state = self
            .inner
            .lock()
            .map_err(|_| M15TopologyAdapterError::Rejected)?;
        Ok(M15TopologyMeshBatch {
            changed: std::mem::take(&mut state.changed),
            removed: std::mem::take(&mut state.removed),
        })
    }

    /// Restores uncommitted changes after a failed downstream scene/asset
    /// transaction. A newer prepared revision always wins over an older retry.
    pub fn restore(&self, batch: M15TopologyMeshBatch) -> Result<(), M15TopologyAdapterError> {
        let mut state = self
            .inner
            .lock()
            .map_err(|_| M15TopologyAdapterError::Rejected)?;
        for (body, mesh) in batch.changed {
            // A retirement accepted while this drained batch was being
            // committed wins; never resurrect that body's stale revision.
            if !state.live.get(&body).is_some_and(|live| {
                live.revision == mesh.revision && Arc::ptr_eq(&live.mesh, &mesh.mesh)
            }) {
                continue;
            }
            let replace = state
                .changed
                .get(&body)
                .is_none_or(|current| current.revision < mesh.revision);
            if replace {
                state.changed.insert(body, mesh);
            }
        }
        for body in batch.removed {
            if !state.live.contains_key(&body) && !state.removed.contains(&body) {
                state.removed.push(body);
            }
        }
        state
            .removed
            .sort_by_key(|body| (body.index(), body.generation()));
        Ok(())
    }
}

/// Drained native mesh changes awaiting render-scene commit.
#[derive(Clone, Debug, Default)]
pub struct M15TopologyMeshBatch {
    /// New or replaced complete meshes, ordered by soft-body handle.
    pub changed: BTreeMap<SoftBodyHandle, PreparedTopologyMesh>,
    /// Retired soft bodies, sorted by generational handle.
    pub removed: Vec<SoftBodyHandle>,
}

/// Stages complete validated M15 states and their Prism meshes atomically.
#[derive(Clone, Debug, Default)]
pub struct M15NativeMeshAdapter {
    mailbox: M15TopologyMeshMailbox,
}

impl M15NativeMeshAdapter {
    /// Creates an adapter and its cloneable render-owner mailbox.
    #[must_use]
    pub fn new() -> (Self, M15TopologyMeshMailbox) {
        let mailbox = M15TopologyMeshMailbox::default();
        (
            Self {
                mailbox: mailbox.clone(),
            },
            mailbox,
        )
    }
}

impl M15TopologyAdapter for M15NativeMeshAdapter {
    fn register(
        &mut self,
        body: SoftBodyHandle,
        state: &TopologyUpdateConsumer,
    ) -> Result<(), M15TopologyAdapterError> {
        let prepared = prepare_mesh(state)?;
        let mut mailbox = self
            .mailbox
            .inner
            .lock()
            .map_err(|_| M15TopologyAdapterError::Rejected)?;
        mailbox.live.insert(body, prepared.clone());
        mailbox.changed.insert(body, prepared);
        mailbox.removed.retain(|removed| *removed != body);
        Ok(())
    }

    fn apply(
        &mut self,
        update: &WorldTopologyTearUpdate,
        state: &TopologyUpdateConsumer,
    ) -> Result<(), M15TopologyAdapterError> {
        let prepared = prepare_mesh(state)?;
        if prepared.revision != update.update.topology_version {
            return Err(M15TopologyAdapterError::Rejected);
        }
        let mut mailbox = self
            .mailbox
            .inner
            .lock()
            .map_err(|_| M15TopologyAdapterError::Rejected)?;
        let current = mailbox
            .live
            .get(&update.body)
            .ok_or(M15TopologyAdapterError::Rejected)?;
        if prepared.revision
            != current
                .revision
                .checked_add(1)
                .ok_or(M15TopologyAdapterError::Rejected)?
        {
            return Err(M15TopologyAdapterError::Rejected);
        }
        // Commit only after conversion and ordering checks have both succeeded.
        mailbox.live.insert(update.body, prepared.clone());
        mailbox.changed.insert(update.body, prepared);
        Ok(())
    }

    fn remove(&mut self, body: SoftBodyHandle) {
        if let Ok(mut mailbox) = self.mailbox.inner.lock() {
            mailbox.live.remove(&body);
            mailbox.changed.remove(&body);
            if !mailbox.removed.contains(&body) {
                mailbox.removed.push(body);
                mailbox
                    .removed
                    .sort_by_key(|body| (body.index(), body.generation()));
            }
        }
    }
}

fn prepare_mesh(
    state: &TopologyUpdateConsumer,
) -> Result<PreparedTopologyMesh, M15TopologyAdapterError> {
    let snapshot = state.render();
    if snapshot.vertices.is_empty()
        || snapshot.triangles.is_empty()
        || snapshot.vertices.iter().any(|vertex| {
            !vertex.position.is_finite()
                || !vertex.normal.is_finite()
                || !vertex.normal.length_squared().is_finite()
                || vertex.normal.length_squared() <= 1.0e-12
        })
    {
        return Err(M15TopologyAdapterError::Rejected);
    }
    let vertex_count =
        u32::try_from(snapshot.vertices.len()).map_err(|_| M15TopologyAdapterError::Rejected)?;
    let mut indices = Vec::with_capacity(
        snapshot
            .triangles
            .len()
            .checked_mul(3)
            .ok_or(M15TopologyAdapterError::Rejected)?,
    );
    for triangle in &snapshot.triangles {
        if triangle.iter().any(|index| *index >= vertex_count) {
            return Err(M15TopologyAdapterError::Rejected);
        }
        indices.extend_from_slice(triangle);
    }
    u32::try_from(indices.len()).map_err(|_| M15TopologyAdapterError::Rejected)?;
    let mesh = Mesh::new(PrimitiveTopology::TriangleList)
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Position", VertexFormat::Float32x3, 0),
            VertexAttributeValues::Float32x3(
                snapshot
                    .vertices
                    .iter()
                    .map(|vertex| vertex.position.to_array())
                    .collect(),
            ),
        )
        .map_err(|_| M15TopologyAdapterError::Rejected)?
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Normal", VertexFormat::Float32x3, 1),
            VertexAttributeValues::Float32x3(
                snapshot
                    .vertices
                    .iter()
                    .map(|vertex| vertex.normal.to_array())
                    .collect(),
            ),
        )
        .map_err(|_| M15TopologyAdapterError::Rejected)?
        .indexed(Indices::Uint32(indices));
    mesh.validate()
        .map_err(|_| M15TopologyAdapterError::Rejected)?;
    crate::physics_surface::native_mesh_bounds(&mesh).ok_or(M15TopologyAdapterError::Rejected)?;
    Ok(PreparedTopologyMesh {
        revision: snapshot.topology_version,
        mesh: Arc::new(mesh),
        topology: Arc::new(state.clone()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_physics_ecs::core::soft::topology::{TearableMesh, TopologyUpdateConsumer};
    use prism_physics_ecs::Vec3;

    fn state() -> TopologyUpdateConsumer {
        let positions = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
        let mesh = TearableMesh::new(positions.clone(), positions, vec![1.0; 3], vec![[0, 1, 2]])
            .expect("valid source topology");
        TopologyUpdateConsumer::from_mesh(&mesh)
    }

    #[test]
    fn registration_prepares_native_indexed_mesh_and_drain_is_retryable() {
        let (mut adapter, mailbox) = M15NativeMeshAdapter::new();
        let body = SoftBodyHandle::default();
        adapter.register(body, &state()).unwrap();

        let batch = mailbox.drain().unwrap();
        assert_eq!(batch.changed.len(), 1);
        assert_eq!(batch.changed[&body].revision, 0);
        assert_eq!(batch.changed[&body].mesh.vertex_count(), 3);
        assert_eq!(
            batch.changed[&body].mesh.indices(),
            Some(&Indices::Uint32(vec![0, 1, 2]))
        );
        assert!(batch.changed[&body].mesh.validate().is_ok());
        mailbox.restore(batch).unwrap();
        assert_eq!(mailbox.drain().unwrap().changed[&body].revision, 0);
    }

    #[test]
    fn retirement_removes_live_state_and_emits_one_lifecycle_tombstone() {
        let (mut adapter, mailbox) = M15NativeMeshAdapter::new();
        let body = SoftBodyHandle::default();
        adapter.register(body, &state()).unwrap();
        let _ = mailbox.drain().unwrap();
        adapter.remove(body);

        assert!(mailbox.get(body).is_none());
        let batch = mailbox.drain().unwrap();
        assert_eq!(batch.removed, vec![body]);
        assert!(batch.changed.is_empty());
    }

    #[test]
    fn retained_mesh_and_complete_topology_are_shared_without_array_clones() {
        let (mut adapter, mailbox) = M15NativeMeshAdapter::new();
        let body = SoftBodyHandle::default();
        adapter.register(body, &state()).unwrap();
        let batch = mailbox.drain().unwrap();
        let retained = mailbox.get(body).unwrap();
        let staged = &batch.changed[&body];
        assert!(Arc::ptr_eq(&retained.mesh, &staged.mesh));
        assert!(Arc::ptr_eq(&retained.topology, &staged.topology));
        assert_eq!(retained.topology, Arc::new(state()));
        assert_eq!(mailbox.revision(body), Some(staged.revision));
    }

    #[test]
    fn retry_cannot_resurrect_retired_body_even_after_tombstone_was_drained() {
        let (mut adapter, mailbox) = M15NativeMeshAdapter::new();
        let body = SoftBodyHandle::default();
        adapter.register(body, &state()).unwrap();
        let stale = mailbox.drain().unwrap();
        adapter.remove(body);
        let _ = mailbox.drain().unwrap();
        mailbox.restore(stale).unwrap();
        assert!(mailbox.get(body).is_none());
        assert!(mailbox.drain().unwrap().changed.is_empty());
    }

    #[test]
    fn stale_retry_does_not_replace_reregistered_state_or_retire_it() {
        let (mut adapter, mailbox) = M15NativeMeshAdapter::new();
        let body = SoftBodyHandle::default();
        adapter.register(body, &state()).unwrap();
        let stale = mailbox.drain().unwrap();
        adapter.remove(body);
        let removed = mailbox.drain().unwrap();
        adapter.register(body, &state()).unwrap();
        let current = mailbox.drain().unwrap().changed.remove(&body).unwrap();
        mailbox.restore(stale).unwrap();
        mailbox.restore(removed).unwrap();
        let batch = mailbox.drain().unwrap();
        assert!(batch.changed.is_empty());
        assert!(batch.removed.is_empty());
        assert!(Arc::ptr_eq(&mailbox.get(body).unwrap().mesh, &current.mesh));
    }
}
