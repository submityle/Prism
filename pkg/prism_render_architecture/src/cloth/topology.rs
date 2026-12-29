//! Render-side consumer for versioned soft-body topology replacements.
//!
//! prism_physics_core owns tearing decisions and emits one complete
//! replacement for render, collision, and CCD data. This adapter owns the
//! render-architecture side of that boundary: one consumer per world soft
//! body, strict revision ordering, and atomic application delegated to the
//! physics-core validation contract.

use std::collections::HashMap;

use prism_physics_core::soft::topology::{
    TearableMesh, TopologyUpdateConsumer, TopologyUpdateError,
};
use prism_physics_core::soft::SoftBodyHandle;
use prism_physics_core::world::WorldTopologyTearUpdate;

/// Errors returned while routing a world topology update to its consumer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopologyAdapterError {
    /// No render consumer has been registered for the producing soft body.
    UnregisteredBody(SoftBodyHandle),
    /// The registered consumer rejected the complete replacement payload.
    InvalidUpdate(TopologyUpdateError),
}

/// A deterministic render-side registry of topology consumers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TopologyAdapter {
    consumers: HashMap<SoftBodyHandle, TopologyUpdateConsumer>,
}

impl TopologyAdapter {
    /// Creates an empty topology-consumer registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers the initial revision-zero (or current) state for a soft body.
    pub fn register(&mut self, body: SoftBodyHandle, mesh: &TearableMesh) {
        self.consumers
            .insert(body, TopologyUpdateConsumer::from_mesh(mesh));
    }

    /// Removes a consumer when its world soft body is destroyed.
    pub fn unregister(&mut self, body: SoftBodyHandle) -> bool {
        self.consumers.remove(&body).is_some()
    }

    /// Applies one complete world-produced topology update.
    pub fn apply(
        &mut self,
        world_update: WorldTopologyTearUpdate,
    ) -> Result<(), TopologyAdapterError> {
        let body = world_update.body;
        let consumer = self
            .consumers
            .get_mut(&body)
            .ok_or(TopologyAdapterError::UnregisteredBody(body))?;
        consumer
            .apply(world_update.update)
            .map_err(TopologyAdapterError::InvalidUpdate)
    }

    /// Returns the accepted state for a registered soft body.
    #[must_use]
    pub fn get(&self, body: SoftBodyHandle) -> Option<&TopologyUpdateConsumer> {
        self.consumers.get(&body)
    }

    /// Returns the number of registered soft-body consumers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.consumers.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use prism_physics_core::soft::body::SoftBody;
    use prism_physics_core::soft::topology::TopologyTearingConfig;
    use prism_physics_core::{PhysicsWorld, SoftSolverConfig, Solver, WorldConfig, XpbdSolver};

    fn mesh() -> TearableMesh {
        let positions = vec![
            Vec3::ZERO,
            Vec3::X,
            Vec3::X * 2.0,
            Vec3::Y,
            Vec3::X + Vec3::Y,
            Vec3::X * 2.0 + Vec3::Y,
            Vec3::Y * 2.0,
            Vec3::X + Vec3::Y * 2.0,
            (Vec3::X + Vec3::Y) * 2.0,
        ];
        TearableMesh::new(
            positions.clone(),
            positions,
            vec![1.0; 9],
            vec![
                [0, 1, 4],
                [0, 4, 3],
                [1, 2, 5],
                [1, 5, 4],
                [3, 4, 7],
                [3, 7, 6],
                [4, 5, 8],
                [4, 8, 7],
            ],
        )
        .unwrap()
    }

    #[test]
    fn consumes_world_produced_update_atomically() {
        let mut world = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::ZERO));
        let mut body = SoftBody::new(SoftSolverConfig {
            gravity: Vec3::ZERO,
            damping: 0.0,
            substeps: 1,
            iterations: 0,
            ..SoftSolverConfig::default()
        });
        let topology = mesh();
        for position in topology.positions.iter().copied() {
            body.spawn(position, 1.0);
        }
        body.attach_topology(topology, 0.0, 0.0).unwrap();
        body.topology_config = TopologyTearingConfig {
            break_stress: 0.1,
            max_front_steps: 1,
            ..TopologyTearingConfig::default()
        };
        body.particles.set_position(
            prism_physics_core::ParticleHandle::from_index(3),
            Vec3::new(3.0, 0.0, 3.0),
        );
        let handle = world.spawn_soft_body(body);
        let initial = world
            .soft_bodies
            .get(handle)
            .unwrap()
            .topology
            .as_ref()
            .unwrap()
            .clone();
        let mut adapter = TopologyAdapter::new();
        adapter.register(handle, &initial);
        XpbdSolver::new().step(&mut world, 1.0 / 60.0, 1);
        let updates = world.drain_topology_updates();
        assert_eq!(updates.len(), 1);
        adapter.apply(updates[0].clone()).unwrap();
        let consumer = adapter.get(handle).unwrap();
        assert_eq!(consumer.topology_version(), 1);
        assert_eq!(
            consumer.render().topology_version,
            consumer.collision().topology_version
        );
        assert_eq!(
            consumer.collision().ccd_revision,
            consumer.topology_version()
        );
        assert_eq!(consumer.render().triangles, consumer.collision().triangles);
        assert!(!consumer.last_events().is_empty());
        let accepted = consumer.clone();
        assert_eq!(
            adapter.apply(updates[0].clone()),
            Err(TopologyAdapterError::InvalidUpdate(
                TopologyUpdateError::StaleRevision
            ))
        );
        assert_eq!(adapter.get(handle).unwrap(), &accepted);
    }

    #[test]
    fn missing_consumer_is_explicit() {
        let mut world = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::ZERO));
        let handle = world.spawn_soft_body(SoftBody::with_default_config());
        let update = WorldTopologyTearUpdate {
            body: handle,
            update: mesh().tear_update(Vec::new()),
        };
        let mut adapter = TopologyAdapter::new();
        assert_eq!(
            adapter.apply(update),
            Err(TopologyAdapterError::UnregisteredBody(handle))
        );
        assert_eq!(adapter.len(), 0);
    }
}
