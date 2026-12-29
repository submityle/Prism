use super::*;
use crate::M15NativeMeshAdapter;
use prism_physics_ecs::core::soft::particle::ParticleHandle;
use prism_physics_ecs::core::soft::topology::{TearableMesh, TopologyUpdateConsumer};
use prism_physics_ecs::core::soft::SoftBodyHandle;
use prism_physics_ecs::M15TopologyAdapter;

fn fixture() -> (PreparedTopologyMesh, SoftBody) {
    let points = vec![PhysicsVec3::ZERO, PhysicsVec3::X, PhysicsVec3::Y];
    let topology = TearableMesh::new(
        points.clone(),
        points.clone(),
        vec![1.0; 3],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let state = TopologyUpdateConsumer::from_mesh(&topology);
    let (mut adapter, mailbox) = M15NativeMeshAdapter::new();
    let handle = SoftBodyHandle::default();
    adapter.register(handle, &state).unwrap();
    let prepared = mailbox.get(handle).unwrap();
    let mut body = SoftBody::with_default_config();
    for point in points {
        body.spawn(point, 1.0);
    }
    body.attach_topology(topology, 0.0, 0.0).unwrap();
    (prepared, body)
}

#[test]
fn unchanged_frames_share_native_mesh_without_advancing_publication() {
    let (prepared, body) = fixture();
    let mut frame = TopologySurfaceFrame::new(&prepared, &body).unwrap();
    assert!(Arc::ptr_eq(&frame.mesh, &prepared.mesh));
    for _ in 0..8 {
        frame.refresh(&prepared, &body).unwrap();
        assert!(Arc::ptr_eq(&frame.mesh, &prepared.mesh));
        assert_eq!(frame.sequence, 0);
    }
}

#[test]
fn unaccepted_topology_never_leaks_live_particle_columns() {
    let (prepared, mut body) = fixture();
    let mut frame = TopologySurfaceFrame::new(&prepared, &body).unwrap();
    body.particles.set_position(
        ParticleHandle::from_index(1),
        PhysicsVec3::new(1.0, 0.0, 2.0),
    );
    body.topology.as_mut().unwrap().topology_version = 1;
    frame.refresh(&prepared, &body).unwrap();
    assert_eq!(frame.sequence, 0);
    assert!(Arc::ptr_eq(&frame.mesh, &prepared.mesh));
    body.topology = None;
    frame.refresh(&prepared, &body).unwrap();
    assert!(Arc::ptr_eq(&frame.mesh, &prepared.mesh));
}

#[test]
fn same_version_reregistration_advances_publication_identity() {
    let (prepared, body) = fixture();
    let mut frame = TopologySurfaceFrame::new(&prepared, &body).unwrap();
    let replacement = PreparedTopologyMesh {
        mesh: Arc::new((*prepared.mesh).clone()),
        ..prepared.clone()
    };
    frame.refresh(&replacement, &body).unwrap();
    assert_eq!(frame.sequence, 1);
    assert!(Arc::ptr_eq(&frame.mesh, &replacement.mesh));
    frame.refresh(&replacement, &body).unwrap();
    assert_eq!(frame.sequence, 1);
}

#[test]
fn invalid_deformation_is_atomic_and_a_valid_retry_recovers() {
    let (prepared, mut body) = fixture();
    let mut frame = TopologySurfaceFrame::new(&prepared, &body).unwrap();
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        body.particles.set_position(
            ParticleHandle::from_index(1),
            PhysicsVec3::new(value, 0.0, 0.0),
        );
        assert!(frame.refresh(&prepared, &body).is_none());
        assert_eq!(frame.sequence, 0);
        assert!(Arc::ptr_eq(&frame.mesh, &prepared.mesh));
    }
    body.particles.set_position(
        ParticleHandle::from_index(1),
        PhysicsVec3::new(1.0, 0.0, 1.0),
    );
    frame.refresh(&prepared, &body).unwrap();
    assert_eq!(frame.sequence, 1);
    assert!(!Arc::ptr_eq(&frame.mesh, &prepared.mesh));
    let deformed = frame.mesh.clone();
    frame.refresh(&prepared, &body).unwrap();
    assert!(Arc::ptr_eq(&frame.mesh, &deformed));
}

#[test]
fn finite_extreme_deformation_keeps_representable_bounds_and_unit_normals() {
    let (prepared, mut body) = fixture();
    body.particles.set_position(
        ParticleHandle::from_index(1),
        PhysicsVec3::new(f32::MAX, 0.0, 0.0),
    );
    let frame = TopologySurfaceFrame::new(&prepared, &body).unwrap();
    let bounds = super::super::native_mesh_bounds(&frame.mesh).unwrap();
    let lowered =
        crate::visibility::scene_bounds(&bounds, &prism_transform::GlobalTransform::IDENTITY);
    assert!(lowered.radius.is_finite());
    assert!(lowered.radius > 0.0);
    let (_, VertexAttributeValues::Float32x3(normals)) = frame.mesh.attribute(1).unwrap() else {
        panic!("deformed mesh must retain normals");
    };
    for normal in normals {
        assert_eq!(*normal, [0.0, 0.0, 1.0]);
    }
}

#[test]
fn unrepresentable_bounds_reject_atomically_and_recover() {
    let (prepared, mut body) = fixture();
    let mut frame = TopologySurfaceFrame::new(&prepared, &body).unwrap();
    for (index, position) in [PhysicsVec3::splat(-f32::MAX), PhysicsVec3::splat(f32::MAX)]
        .into_iter()
        .enumerate()
    {
        body.particles
            .set_position(ParticleHandle::from_index(index as u32), position);
    }
    assert!(frame.refresh(&prepared, &body).is_none());
    assert_eq!(frame.sequence, 0);
    assert!(Arc::ptr_eq(&frame.mesh, &prepared.mesh));
    body.particles
        .set_position(ParticleHandle::from_index(0), PhysicsVec3::ZERO);
    body.particles
        .set_position(ParticleHandle::from_index(1), PhysicsVec3::X);
    frame.refresh(&prepared, &body).unwrap();
    assert_eq!(frame.sequence, 0);
    assert!(Arc::ptr_eq(&frame.mesh, &prepared.mesh));
}

#[test]
fn collapsed_fans_retain_valid_previous_normals() {
    let (prepared, mut body) = fixture();
    body.particles
        .set_position(ParticleHandle::from_index(2), PhysicsVec3::X * 2.0);
    let frame = TopologySurfaceFrame::new(&prepared, &body).unwrap();
    assert_eq!(frame.mesh.attribute(1), prepared.mesh.attribute(1));
    assert!(frame.mesh.validate().is_ok());
}

#[test]
fn publication_exhaustion_does_not_wrap_or_mutate_cached_mesh() {
    let (prepared, mut body) = fixture();
    let mut frame = TopologySurfaceFrame::new(&prepared, &body).unwrap();
    frame.sequence = u64::MAX;
    body.particles.set_position(
        ParticleHandle::from_index(1),
        PhysicsVec3::new(1.0, 0.0, 1.0),
    );
    assert!(frame.refresh(&prepared, &body).is_none());
    assert_eq!(frame.sequence, u64::MAX);
    assert!(Arc::ptr_eq(&frame.mesh, &prepared.mesh));
}
